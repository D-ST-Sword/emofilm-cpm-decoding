"""Apply saved joint, single-component, and refitted-omission readouts.

This command does NOT fit those coefficients or infer neural predictions.
Selected-single choices remain the original inner-annotation-validation choices.
Historical fitting and aligned-annotation source versions are reported separately.
"""
from contextlib import ExitStack
import json

import numpy as np
import pandas as pd

from . import _reconstruction_io as io
from ._pool_kernels import metrics, summarize, variants
from .reconstruction import compare_references, dispatch

METRICS = ["r", "mse", "r2"]


def setup(args, sources, plan):
    marker = sources.read("pool", "readouts/complete.json", io.POOL_READOUT_SHA)
    annotation = sources.read("pool", "annotation_matched/complete.json", io.POOL_ANNOTATION_SHA)
    io.require(marker["source_policy_sha256"] == io.POLICY_SHA
        and marker["original_readouts_complete_sha256"] == io.READOUT_SHA
        and set(marker["models_sha256"]) == {t + ".npz" for t in io.GROUPS}, "Pool provenance mismatch")
    fit = pd.read_csv(sources.add("pool", "readouts/fit_manifest.csv"))
    io.require(len(fit) == 630 and set(zip(fit.target, fit.held_out, fit.method)) ==
        {(t, f, m) for t in io.GROUPS for f in plan.films for m in variants(t)}, "Pool fit inventory mismatch")
    plan.pool_maps = {}
    for target in io.GROUPS:
        mapping = sources.archive("pool", "readouts/" + target + ".npz", marker["models_sha256"][target + ".npz"])
        io.validate_maps(mapping, target, plan.films, pool=True)
        plan.pool_maps[target] = mapping
        paths = variants(target)
        for fi, film in enumerate(plan.films):
            losses = []
            for vi, (name, indices) in enumerate(paths.items()):
                row = fit[(fit.target == target) & (fit.held_out == film) & (fit.method == name)].iloc[0]
                io.require(json.loads(row.predictors) == indices and int(row.n_predictors) == len(indices)
                    and json.loads(row.training_films) == [f for f in plan.films if f != film]
                    and row.alpha == mapping["alphas"][fi, vi] and np.isfinite(row.inner_mse), "Pool saved split/selection mismatch")
                losses.append(row.inner_mse)
            io.require(int(mapping["selected_single"][fi]) == 1 + int(np.argmin(losses[1:5])), "Selected-single differs from saved inner validation")
    plan.pool_marker, plan.annotation_marker = marker, annotation


def append_selected(frame, mappings):
    extra = []
    for target in io.GROUPS:
        mapping = mappings[target]
        for fi, film in enumerate(mapping["films"].tolist()):
            name = mapping["methods"].tolist()[int(mapping["selected_single"][fi])]
            rows = frame[(frame.target == target) & (frame.film == film) & (frame.method == name)].copy()
            rows["selected_component"] = name.removeprefix("only_")
            rows["method"] = "selected_single"
            extra.append(rows)
    return pd.concat([frame] + extra, ignore_index=True)


def score_runs(keys, inputs, truth, mapping, target, subject, runs, source, seed=None):
    rows, full = [], np.zeros_like(truth)
    ti = io.GROUPS[target]
    names, films = mapping["methods"].tolist(), mapping["films"].tolist()
    for ri in np.unique(keys[:, 0]):
        run = runs.iloc[int(ri)]
        io.require(run.subject == subject, "Wrong pool subject/run")
        fi, mask = films.index(run.film), keys[:, 0] == ri
        for vi, name in enumerate(names):
            prediction = inputs[mask] @ mapping["weights"][fi, vi] + mapping["intercepts"][fi, vi]
            if name == "full":
                full[mask] = prediction
            m = metrics(prediction, truth[mask])
            for j, index in enumerate(ti):
                row = dict(target=target)
                if seed is not None:
                    row["seed"] = seed
                row.update(subject=subject, film=run.film, run_id=run.run_id, method=name,
                           target_index=index, source=source, n_points=int(mask.sum()),
                           **{k: float(v[j]) for k, v in m.items()})
                rows.append(row)
    return rows, full


def write_tables(raw, output, mappings, neural):
    output.mkdir()
    raw.to_csv(output / "feature_scores.csv", index=False)
    keys = ["source", "target"] + (["seed"] if neural else []) + ["subject", "film", "method"]
    rs = append_selected(raw.groupby(keys)[METRICS].mean().reset_index(), mappings)
    rs.to_csv(output / "run_metrics.csv", index=False)
    names = {"feature_scores.csv", "run_metrics.csv", "film_metrics.csv", "condition_summary.csv", "contrasts.csv"}
    if neural:
        sf = rs.groupby(["source", "target", "subject", "film", "method"])[METRICS].mean().reset_index()
        films = sf.groupby(["source", "target", "film", "method"])[METRICS].mean().reset_index()
        sf.groupby(["source", "target", "subject", "method"])[METRICS].mean().to_csv(output / "participant_metrics.csv")
        rs.groupby(["source", "target", "seed", "film", "method"])[METRICS].mean().groupby(["source", "target", "seed", "method"]).mean().to_csv(output / "seed_metrics.csv")
        names |= {"participant_metrics.csv", "seed_metrics.csv"}
    else:
        films = rs.groupby(["source", "target", "film", "method"])[METRICS].mean().reset_index()
    films.to_csv(output / "film_metrics.csv", index=False)
    summarize(films, output)
    contrasts = pd.read_csv(output / "contrasts.csv")
    prefix = "neural" if neural else "annotation_matched"
    expected = {prefix + "_" + k: n for k, n in (("selected_single", 5), ("fixed_singles", 20),
                                                  ("refitted_omissions", 20), ("gain_specificity", 4))}
    io.require(contrasts.groupby("family").size().to_dict() == expected, "Pool Holm family coverage changed")
    return names


def run(args, sources, plan, output, report):
    io.require_readout_reference(args)
    report.update(encoder_inference=False, boundary="Saved float32 target-excluded component predictions and saved pool coefficients",
                  readout_application="Frozen saved joint/single/refitted-omission coefficients; no fitting",
                  current_scoring_source_sha256=io.POOL_CODE_SHA,
                  historical_fitting_source_sha256=plan.pool_marker["code_sha256"],
                  historical_aligned_annotation_source_sha256=plan.annotation_marker["code_sha256"],
                  historical_annotation_refit_reproduced=False,
                  annotation_scope="Current pinned aligned-annotation arithmetic with saved coefficients; historical source version differs")
    rows = sorted(io.select_rows(plan.rows, args.mode), key=lambda r: (list(io.GROUPS).index(r["task"]["target_component"]), r["relative"]))
    neural, annotation, canonical = [], [], {}
    with ExitStack() as stack:
        arrays = io.input_arrays(sources, plan, stack)
        for row in rows:
            target, subject, seed = row["task"]["target_component"], row["subject"], row["task"]["seed"]
            if subject not in canonical:
                canonical[subject] = io.canonical(arrays, plan.ids[subject])
            keys, truth = canonical[subject]
            saved = io.saved_fold(sources, row, keys, truth)
            mapping = plan.pool_maps[target]
            inputs = np.zeros((len(keys), 37))
            inputs[:, mapping["predictor_indices"]] = saved["component_predictions"]
            scored, full = score_runs(keys, inputs, saved["targets"].astype(float), mapping, target, subject, plan.runs, "neural", seed)
            check = io.difference(full, saved["predictions"][:, 0].astype(float))
            neural.extend(scored)
            report["results"].append(dict(task=row["task"], subject=subject, exact_keys_and_labels=True,
                                          full_prediction_comparison=check, passed=check["passed"]))
        for target in io.GROUPS:
            for subject, (keys, truth) in canonical.items():
                scored, _ = score_runs(keys, truth, truth[:, io.GROUPS[target]], plan.pool_maps[target],
                                       target, subject, plan.runs, "annotation_matched")
                annotation.extend(scored)
    comparisons = {}
    if args.mode == "all":
        for name, records in (("neural", neural), ("annotation_matched", annotation)):
            raw = pd.DataFrame(records)
            # Historical feature rows are target-first and global run-index ordered.
            if name == "annotation_matched":
                order = {r.run_id: i for i, r in plan.runs.iterrows()}
                raw["_target"] = raw.target.map({t: i for i, t in enumerate(io.GROUPS)})
                raw["_run"] = raw.run_id.map(order)
                raw = raw.sort_values(["_target", "_run"], kind="stable").drop(columns=["_target", "_run"]).reset_index(drop=True)
            names = write_tables(raw, output / name, plan.pool_maps, name == "neural")
            comparisons[name] = compare_references(output / name, args.reference / name, sorted(names), sources)
        report["reference_comparisons"] = comparisons
    else:
        pd.DataFrame(neural).to_csv(output / "pilot_neural_features.csv", index=False)
        pd.DataFrame(annotation).to_csv(output / "pilot_annotation_features.csv", index=False)
        report["partial_pilot_no_population_statistics"] = True
    report["status"] = ("ALL600_PASS" if args.mode == "all" else "PILOT_PASS") if all(r["passed"] for r in report["results"]) and all(c["passed"] for stage in comparisons.values() for c in stage.values()) else "DIFFERENCES_REQUIRE_REVIEW"


def main(argv=None):
    args = io.parser(__doc__).parse_args(argv)
    if args.stage == "run":
        io.require_readout_reference(args)
    return dispatch(args, run, setup)


if __name__ == "__main__":
    raise SystemExit(main())
