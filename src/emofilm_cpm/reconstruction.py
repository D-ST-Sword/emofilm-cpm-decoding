"""Apply frozen reconstruction readouts; no encoder inference or fitting.

Use --stage export-list to print the parent's pack-compatible input inventory.
Its paths are source/pool/weights followed by a validated relative path.
Historical JSON and NPZ files must be copied byte-for-byte. Original absolute
paths in JSON are opaque provenance; no original Python source is needed.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from . import _reconstruction_io as io
from ._reconstruction_kernels import comparisons, deduplicate, score_saved


def historical_components(sources, row, arrays, ids, keys, truth, saved):
    old = sources.archive("weights", row["relative"] + "/predictions.npz")
    require = io.require
    require(set(old) == {"predictions", "targets", "window_ids"}, "Window prediction schema mismatch")
    labels = np.array(arrays["targets"][ids, :, :37])
    pi = row["original"]["predictor_indices"]
    io.exact(old["window_ids"], ids, "historical test IDs")
    io.exact(old["targets"], labels[..., pi], "historical window labels")
    require(old["predictions"].shape == old["targets"].shape and old["predictions"].dtype == np.dtype("float32")
            and np.isfinite(old["predictions"]).all(), "Invalid historical window predictions")
    old_keys, p64, old_truth = deduplicate(old["predictions"], labels, ids, arrays["run_index"], arrays["start_tr"])
    io.exact(old_keys, keys, "restored deduplicated keys")
    io.exact(old_truth, truth, "restored labels")
    require(p64.dtype == np.dtype("float64"), "Historical means must remain float64")
    io.exact(p64.astype(np.float32), saved["component_predictions"], "historical float64 means cast to stored float32")
    return p64, old


def summarize_frames(raw):
    """Original aggregation order, including all historical family members."""
    metrics = ["r", "mse", "r2"]
    runs = raw.groupby(["target", "seed", "subject", "film", "method", "source"])[metrics].mean().reset_index()
    sf = runs.groupby(["target", "subject", "film", "method", "source"])[metrics].mean().reset_index()
    films = sf.groupby(["target", "film", "method", "source"])[metrics].mean().reset_index()
    feeling4 = raw[(raw.target == "feeling") & raw.target_index.isin([25, 26, 29, 30])]
    rows = []
    for (target, method, source), group in films.groupby(["target", "method", "source"]):
        io.require(len(group) == group.film.nunique() == 14, "Incomplete film aggregation")
        for metric in metrics:
            a = group[metric].to_numpy()
            half = stats.sem(a) * stats.t.ppf(.975, len(a)-1)
            rows.append(dict(target=target, method=method, source=source, metric=metric,
                             mean=float(a.mean()), ci_low=float(a.mean()-half), ci_high=float(a.mean()+half), n_films=len(a)))
    summary = pd.DataFrame(rows)
    contrasts = comparisons(films)
    families = {s + suffix: n for s in ("annotation", "neural")
                for suffix, n in (("_primary", 5), ("_equal_dimensions", 4))}
    io.require(contrasts.groupby("family").size().to_dict() == families, "Historical Holm families changed")
    tables = {
        "run_metrics.csv": runs,
        "participant_metrics.csv": sf.groupby(["target", "subject", "method", "source"])[metrics].mean().reset_index(),
        "seed_metrics.csv": runs.groupby(["target", "seed", "film", "method", "source"])[metrics].mean().groupby(["target", "seed", "method", "source"]).mean().reset_index(),
        "feeling4_secondary.csv": feeling4.groupby(["seed", "subject", "film", "method", "source"])[metrics].mean().reset_index(),
        "film_metrics.csv": films, "condition_summary.csv": summary,
        "planned_contrasts.csv": contrasts,
    }
    # Filtering occurs AFTER the five-member Holm family is adjusted.
    tables = {name: frame[frame.method.isin(io.ACTIVE)].reset_index(drop=True) if "method" in frame
              else frame[frame.comparison != "feeling_full_minus_pca2"].reset_index(drop=True)
              for name, frame in tables.items()}
    active_summary = tables["condition_summary.csv"]
    ratio = active_summary[active_summary.metric == "r"].pivot(index=["target", "method"], columns="source", values="mean")
    ratio["neural_annotation_r_ratio"] = ratio.neural / ratio.annotation
    tables["transfer_efficiency_descriptive.csv"] = ratio.reset_index()
    return tables


def compare_frame(actual, expected):
    if list(actual.columns) != list(expected.columns) or actual.shape != expected.shape:
        return dict(passed=False, reason="columns_or_shape")
    checks = {}
    numbers = {"r", "mse", "r2", "mean", "ci_low", "ci_high", "delta_r", "t", "p_raw", "p_holm",
               "p_signflip", "p_signflip_holm", "annotation", "neural", "neural_annotation_r_ratio"}
    for column in actual:
        a, b = actual[column].to_numpy(), expected[column].to_numpy()
        if column in numbers:
            if column.startswith("p_"):
                checks[column] = io.difference(a, b, 0.0, 1e-8)
                checks[column]["passed"] &= bool(
                    ((a >= 0) & (a <= 1)).all() and ((b >= 0) & (b <= 1)).all()
                    and np.array_equal(a < .05, b < .05))
            else:
                checks[column] = io.difference(a, b, 1e-6, 1e-6)
        else:
            checks[column] = dict(passed=bool(np.array_equal(pd.Series(a).fillna(""), pd.Series(b).fillna(""))))
    return dict(passed=all(c["passed"] for c in checks.values()), columns=checks, rows=len(actual))


def compare_references(output, reference, names, sources):
    io.require(reference is not None, "Validated table comparison requires --reference")
    alias = "reference_" + Path(reference).name
    sources.roots[alias] = Path(reference).resolve(strict=True)
    checks = {}
    available = {p.name for p in Path(reference).glob("*.csv")}
    required = {"condition_summary.csv", "film_metrics.csv",
                "planned_contrasts.csv" if "planned_contrasts.csv" in names else "contrasts.csv"}
    io.require(required <= available <= set(names), "Missing/unexpected reference table inventory")
    for name in sorted(available):
        path = sources.add(alias, name)
        expected = pd.read_csv(path)
        if "method" in expected and set(expected.method) & {"pca2"}:
            expected = expected[expected.method.isin(io.ACTIVE)].reset_index(drop=True)
        if "comparison" in expected:
            expected = expected[expected.comparison != "feeling_full_minus_pca2"].reset_index(drop=True)
        checks[name] = compare_frame(pd.read_csv(output / name), expected)
    return checks


def run(args, sources, plan, output, report):
    io.require_readout_reference(args)
    io.require(args.precision != "historical-float64" or args.weights is not None, "Historical float64 needs --weights pre-dedup arrays")
    rows = io.select_rows(plan.rows, args.mode)
    report.update(precision=args.precision, encoder_inference=False, scientific_methods=list(io.ACTIVE),
                  historical_family_sizes={"primary": 5, "equal_dimensions": 4},
                  hidden_family_member="Historical feeling_full_minus_pca2 used only for original Holm adjustment",
                  boundary="Saved component predictions and saved independent LOFO readout coefficients")
    frames = []
    with ExitStack() as stack:
        arrays = io.input_arrays(sources, plan, stack)
        canonical = {}
        for row in rows:
            target, subject = row["task"]["target_component"], row["subject"]
            if subject not in canonical:
                canonical[subject] = io.canonical(arrays, plan.ids[subject])
            keys, truth = canonical[subject]
            saved = io.saved_fold(sources, row, keys, truth)
            p = saved["component_predictions"]
            if args.precision == "historical-float64":
                p, _ = historical_components(sources, row, arrays, plan.ids[subject], keys, truth, saved)
            mapping = plan.maps[target]
            frame, predictions = score_saved(keys, p, truth, mapping, plan.runs, subject, row["task"], plan.columns,
                target, io.GROUPS[target], mapping["predictor_indices"].tolist(), plan.films)
            checks = {m: io.difference(predictions[:, j], saved["predictions"][:, j]) for j, m in enumerate(io.METHODS)}
            dest = output / "scores" / row["relative"]
            dest.mkdir(parents=True)
            current = frame[frame.method.isin(io.ACTIVE)]
            current.to_csv(dest / "feature_scores.csv", index=False)
            np.savez_compressed(dest / "predictions.npz", keys=keys, methods=np.array(io.ACTIVE),
                                predictions=predictions[:, [0, 2]], component_predictions=p,
                                targets=truth[:, io.GROUPS[target]])
            result = dict(task=row["task"], subject=subject, exact_keys_and_labels=True,
                          arithmetic_input_dtype=str(p.dtype), comparisons=checks,
                          passed=all(c["passed"] for c in checks.values()))
            io.save_json(dest / "comparison.json", result)
            report["results"].append(result)
            frames.append(frame)
    if args.mode == "all":
        tables = summarize_frames(pd.concat(frames, ignore_index=True))
        dest = output / "summary"
        dest.mkdir()
        for name, frame in tables.items():
            frame.to_csv(dest / name, index=False)
        report["reference_comparisons"] = compare_references(dest, args.reference, tables, sources)
    report["status"] = ("ALL600_PASS" if args.mode == "all" else "PILOT_PASS") if all(r["passed"] for r in report["results"]) and all(c["passed"] for c in report.get("reference_comparisons", {}).values()) else "DIFFERENCES_REQUIRE_REVIEW"


def dispatch(args, work, extra=None):
    io.require(sys.flags.optimize == 0, "Run without -O; frozen historical kernels contain assertions")
    sys.dont_write_bytecode = True
    sources = io.make_sources(args)
    plan = io.preflight(sources)
    if extra is not None:
        extra(args, sources, plan)
    if args.stage == "export-list":
        inventory = io.export_inventory(sources, plan)
        if args.output:
            output = io.output_path(args.output, sources.roots.values())
            sys.addaudithook(io.output_guard(output))
            output.mkdir()
            io.save_json(output / "inventory.json", inventory)
            print(json.dumps(dict(status="EXPORT_LIST_READY", files=len(inventory["files"]),
                                  inventory=str(output / "inventory.json"))))
        else:
            print(json.dumps(inventory, indent=2))
        return 0
    if args.stage == "preflight":
        print(json.dumps(dict(status="PREFLIGHT_PASS", folds=600, targets=list(io.GROUPS), seeds=io.SEEDS,
                              subjects=30, runs=399, films=14, neural_training=False, readout_refitting=False)))
        return 0
    protected = list(sources.roots.values()) + [Path(__file__).resolve().parent]
    if args.reference:
        protected.append(args.reference)
    if getattr(args, "pilot_report", None):
        protected.append(args.pilot_report.parent)
    output = io.output_path(args.output, protected)
    sys.addaudithook(io.output_guard(output))
    output.mkdir()
    started = time.monotonic()
    report = dict(status="RUNNING", mode=args.mode, inventory_folds=600, selected_folds=len(io.select_rows(plan.rows, args.mode)),
                  results=[], neural_training=False, readout_refitting=False, fmri_preprocessing=False,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
                  implementation_sha256=io.implementation_hashes(),
                  trusted_manifest_sha256=args.manifest_sha256)
    io.save_json(output / "replay_status.json", report)
    try:
        work(args, sources, plan, output, report)
    except Exception as exc:
        report.update(status="FAILED", error=dict(type=type(exc).__name__, message=str(exc)))
    report.update(seconds=time.monotonic()-started, folds_processed=len(report["results"]))
    code = io.finish(output, report, sources)
    print(json.dumps({k: report[k] for k in ("status", "folds_processed", "seconds")}))
    return code


def main(argv=None):
    p = io.parser(__doc__)
    p.add_argument("--precision", choices=("stored-float32", "historical-float64"), default="stored-float32")
    args = p.parse_args(argv)
    if args.stage == "run":
        io.require_readout_reference(args)
    return dispatch(args, run)


if __name__ == "__main__":
    raise SystemExit(main())
