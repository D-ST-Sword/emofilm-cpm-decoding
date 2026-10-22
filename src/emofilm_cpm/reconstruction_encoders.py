"""Frozen CPU replay of the 600 target-excluded encoders; never train/refit.

Run --mode pilot first. --mode all --pilot-report PATH reuses the five sealed
pilot folds and infers only 595 more. Outputs start at preprocessed ROI windows.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from . import _reconstruction_io as io
from .reconstruction import dispatch, historical_components

TOLERANCES = dict(mean_r=1e-4, item_r=5e-4, prediction_rmse_per_saved_sd=.005)
PILOT_OUTPUTS = frozenset(("window_predictions.npz", "deduplicated.npz", "comparison.json"))


def validate_weights(args, sources, plan):
    io.require(args.weights is not None, "Encoder replay requires --weights")
    for name in ("best_model.pt", "predictions.npz"):
        actual = {str(p.relative_to(sources.roots["weights"])) for p in sources.roots["weights"].glob("*/sub-*/" + name)}
        io.require(actual == {r["relative"] + "/" + name for r in plan.rows}, "Require all 600 recovered encoder artifacts")
    for row in plan.rows:
        io.require(row["original"]["quality"]["valid"] is True
                   and io.digest_string(row["original"]["checkpoint_sha256"]), "Invalid checkpoint metadata")


def load_frozen(sources, row, cfg):
    import torch
    from ._reconstruction_models import TargetExcludedModel
    from ._scoring_definitions import replace_activations
    metadata = row["original"]
    # Validate expected SHA before deserializing even a weights_only checkpoint.
    path = sources.add("weights", row["relative"] + "/best_model.pt", metadata["checkpoint_sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    io.require(isinstance(state, dict) and state and all(isinstance(k, str) and isinstance(v, torch.Tensor)
        and v.device.type == "cpu" and v.dtype == torch.float32 and torch.isfinite(v).all().item()
        for k, v in state.items()), "Require finite CPU float32 state dictionary")
    model = TargetExcludedModel(row["task"]["target_component"], cfg, 400)
    names = replace_activations(model, .01)
    io.require(names == metadata["activation_replacements"] and model.target_indices == metadata["excluded_target_indices"]
        and model.predictor_indices == metadata["predictor_indices"] and model.target not in model.heads
        and not hasattr(model, "emotion_head"), "Frozen model differs from historical target exclusion")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def infer(model, arrays, ids, batch_size=128):
    import torch
    from ._reconstruction_models import window_item
    io.require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()), "Encoder must be frozen/eval")
    io.require(all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters()), "CPU float32 required")
    data = SimpleNamespace(x=arrays["fmri421"], y=arrays["targets"], indices=ids, n_rois=400, augment=False)
    outputs = []
    with torch.inference_mode():
        for first in range(0, len(ids), batch_size):
            x = torch.stack([window_item(data, i)[0] for i in range(first, min(first+batch_size, len(ids)))])
            p = model(x)["components"].float().cpu().numpy()
            io.require(p.shape == (len(x), 20, len(model.predictor_indices)) and np.isfinite(p).all(), "Invalid encoder output")
            outputs.append(p)
    return np.concatenate(outputs)


def prediction_diff(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(passed=False, reason="shape_dtype_nonfinite")
    delta = a.astype(float)-b
    rmse = float(np.sqrt(np.mean(delta**2)))
    scaled = rmse / max(float(b.std()), 1e-12)
    return dict(passed=scaled <= TOLERANCES["prediction_rmse_per_saved_sd"], rmse_per_saved_sd=scaled,
                max_abs=float(np.abs(delta).max()), exact=bool(np.array_equal(a, b)))


def metric_diff(actual, expected, historical=False):
    io.require(set(actual) == set(expected) and all(actual[n] == expected[n] for n in ("n_windows", "n_unique_timepoints")), "Metric identity mismatch")
    checks = {}
    for prefix in ("", "unique_timepoint_"):
        a, b = np.asarray(actual[prefix+"per_dimension_r"], float), np.asarray(expected[prefix+"per_dimension_r"], float)
        io.require(a.ndim == 1 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Undefined correlation")
        am, bm = actual[prefix+"mean_r"], expected[prefix+"mean_r"]
        io.require(abs(a.mean()-am) < 1e-12 and abs(b.mean()-bm) < 1e-12, "Inconsistent mean/item correlations")
        mean, item = abs(am-bm), float(np.abs(a-b).max())
        checks[prefix or "window"] = dict(mean_r_error=mean, max_item_r_error=item,
            passed=mean <= (1e-10 if historical else TOLERANCES["mean_r"]) and item <= (1e-10 if historical else TOLERANCES["item_r"]))
    return dict(passed=all(c["passed"] for c in checks.values()), **checks)


def contract(args):
    import torch
    import pandas
    import scipy
    policy = Path(__file__).resolve().parents[2] / "provenance/input_packs.json"
    return dict(threads=args.threads, torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), pandas=pandas.__version__, scipy=scipy.__version__, tolerances=TOLERANCES,
                code_sha256=io.implementation_hashes(), artifact_policy_sha256=io.sha(policy) if policy.is_file() else None,
                manifest_sha256=args.manifest_sha256)


def validate_pilot_inventory(inventory, sources, plan, rows):
    io.require(inventory.get("schema") == "emofilm-reconstruction-inputs-v1", "Invalid pilot source inventory schema")
    entries = {}
    for entry in inventory["files"]:
        key = (entry["root"], str(io.relative(entry["path"])))
        io.require(key[0] in {"bundle", "source", "pool", "weights"} and key not in entries
                   and type(entry["bytes"]) is int and entry["bytes"] >= 0
                   and io.digest_string(entry["sha256"]), "Invalid/duplicate pilot source inventory entry")
        entries[key] = entry
    # A pilot must cover the independently revalidated preflight and every
    # additional array/checkpoint it consumed, not just its self-reported files.
    required = {key: entry["sha256"] for key, entry in sources.files.items()
                if key[0] in {"bundle", "source", "pool", "weights"}}
    for name in ("fmri421", "targets", "run_index", "start_tr"):
        required[("bundle", "data/windows/" + name + ".npy")] = plan.pre["input_cache_sha256"][name + ".npy"]
    for row in rows:
        rel = row["relative"]
        required[("source", "scores/" + rel + "/predictions.npz")] = row["prediction_sha256"]
        required[("weights", rel + "/best_model.pt")] = row["original"]["checkpoint_sha256"]
        required[("weights", rel + "/predictions.npz")] = None
    io.require(required.keys() <= entries.keys(), "Incomplete pilot source inventory coverage")
    for key, entry in entries.items():
        expected = required.get(key)
        io.require(expected is None or entry["sha256"] == expected, "Pilot source hash differs from canonical input")
        path = sources.add(*key, entry["sha256"])
        io.require(path.stat().st_size == entry["bytes"], "Pilot source size changed")


def reuse_pilot(args, sources, plan):
    io.require(args.pilot_report is not None, "All mode requires --pilot-report; five pilot folds must not run twice")
    path = args.pilot_report.resolve(strict=True)
    sources.roots["pilot"] = path.parent
    sources.add("pilot", path.name)
    report = json.loads(path.read_text())
    io.require(report["status"] == "PILOT_PASS" and report["encoder_contract"] == contract(args)
               and report["mode"] == "pilot" and report["inventory_folds"] == 600
               and report["selected_folds"] == report["folds_processed"] == report["folds_inferred"] == 5
               and report["folds_reused"] == 0 and not report["changed_sources"]
               and report["encoder_inference"] is True and report["neural_training"] is False
               and report["readout_refitting"] is False and report["fmri_preprocessing"] is False, "Incompatible/unverified pilot")
    inventory_path = path.parent / "source_hashes.json"
    io.require(io.sha(inventory_path) == report["source_inventory_sha256"], "Pilot inventory changed")
    sources.add("pilot", inventory_path.name, report["source_inventory_sha256"])
    rows = io.select_rows(plan.rows, "pilot")
    validate_pilot_inventory(json.loads(inventory_path.read_text()), sources, plan, rows)
    expected = {r["relative"]: r for r in rows}
    results = report["results"]
    io.require(len(results) == 5 and {r["relative"] for r in results} == set(expected), "Wrong pilot identities")
    for result in results:
        row = expected[result["relative"]]
        io.require(result["passed"] is True and result["execution"] == "inferred", "Failed/non-inferred pilot")
        io.require(result["task"] == row["task"] and result["subject"] == row["subject"]
                   and result["checkpoint_sha256"] == row["original"]["checkpoint_sha256"], "Pilot task/subject/checkpoint mismatch")
        io.require(result["artifact_directory"] == "folds/" + row["relative"], "Wrong pilot artifact directory")
        io.require(set(result["output_sha256"]) == PILOT_OUTPUTS
                   and all(io.digest_string(h) for h in result["output_sha256"].values()), "Incomplete/invalid pilot output hashes")
        directory = path.parent.joinpath(*io.relative(result["artifact_directory"]).parts)
        io.require(path.parent in directory.resolve().parents, "Pilot artifact escapes")
        for name, expected_sha in result["output_sha256"].items():
            io.require(io.sha(directory / str(io.relative(name))) == expected_sha, "Pilot output hash changed")
            sources.add("pilot", str((directory / name).relative_to(path.parent)), expected_sha)
        comparison = json.loads((directory / "comparison.json").read_text())
        io.require(comparison == {k: v for k, v in result.items() if k != "output_sha256"}, "Pilot result and comparison disagree")
    return [dict(r, execution="reused_pilot", pilot_report=str(path)) for r in results]


def run(args, sources, plan, output, report):
    import torch
    from ._reconstruction_models import quality_from_arrays
    from ._scoring_definitions import metrics_from_arrays
    from ._reconstruction_kernels import deduplicate, score_saved
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    report.update(encoder_inference=True, encoder_contract=contract(args), folds_reused=0, folds_inferred=0,
                  boundary="Stored preprocessed ROI windows and recovered frozen checkpoints",
                  readout_scope="Historical float64 precision-chain check; no new downstream CPU readout analysis")
    rows = io.select_rows(plan.rows, args.mode)
    if args.mode == "all":
        report["results"] = reuse_pilot(args, sources, plan)
        report["folds_reused"] = 5
        reused = {r["relative"] for r in report["results"]}
        rows = [r for r in rows if r["relative"] not in reused]
    with ExitStack() as stack:
        arrays = io.input_arrays(sources, plan, stack, fmri=True)
        for row in rows:
            target, subject = row["task"]["target_component"], row["subject"]
            ids = plan.ids[subject]
            keys, truth = io.canonical(arrays, ids)
            saved = io.saved_fold(sources, row, keys, truth)
            old_p64, old = historical_components(sources, row, arrays, ids, keys, truth, saved)
            labels37 = np.array(arrays["targets"][ids, :, :37])
            labels = labels37[..., row["original"]["predictor_indices"]]
            historical_metrics = metrics_from_arrays(old["predictions"], labels, ids, arrays["run_index"], arrays["start_tr"])
            old_check = metric_diff(historical_metrics, row["original"]["metrics"], historical=True)
            io.require(old_check["passed"], "Historical pre-dedup predictions fail metric reconstruction")
            mapping = plan.maps[target]
            _, restored = score_saved(keys, old_p64, truth, mapping, plan.runs, subject, row["task"], plan.columns,
                target, io.GROUPS[target], mapping["predictor_indices"].tolist(), plan.films)
            chain = {m: io.difference(restored[:, j], saved["predictions"][:, j]) for j, m in enumerate(io.METHODS)}
            model = load_frozen(sources, row, plan.cfg)
            predictions = infer(model, arrays, ids, plan.cfg["batch_size"])
            del model
            metrics = metrics_from_arrays(predictions, labels, ids, arrays["run_index"], arrays["start_tr"])
            quality = quality_from_arrays(predictions, labels, metrics)
            new_keys, p64, new_truth = deduplicate(predictions, labels37, ids, arrays["run_index"], arrays["start_tr"])
            io.exact(new_keys, keys, "new deduplicated keys")
            io.exact(new_truth, truth, "new deduplicated labels")
            checks = dict(window_predictions=prediction_diff(predictions, old["predictions"]),
                          float64_deduplicated_predictions=prediction_diff(p64, old_p64),
                          historical_metrics=metric_diff(metrics, row["original"]["metrics"]))
            dest = output / "folds" / row["relative"]
            dest.mkdir(parents=True)
            np.savez_compressed(dest / "window_predictions.npz", predictions=predictions, targets=labels, window_ids=ids)
            np.savez_compressed(dest / "deduplicated.npz", keys=keys, component_predictions_float64=p64,
                                reference_component_predictions_float64=old_p64, targets_float64=truth[:, row["original"]["predictor_indices"]])
            result = dict(task=row["task"], subject=subject, relative=row["relative"], checkpoint_sha256=row["original"]["checkpoint_sha256"],
                execution="inferred", exact_window_labels_and_ids=True, metrics=metrics, quality=quality,
                historical_metric_reconstruction=old_check, historical_precision_chain=chain, comparisons=checks,
                artifact_directory=str(dest.relative_to(output)),
                passed=quality["valid"] and all(c["passed"] for c in checks.values()) and all(c["passed"] for c in chain.values()))
            io.save_json(dest / "comparison.json", result)
            result["output_sha256"] = {name: io.sha(dest / name) for name in ("window_predictions.npz", "deduplicated.npz", "comparison.json")}
            report["results"].append(result)
            report["folds_inferred"] += 1
    io.save_json(output / "source_hashes.json", sources.inventory())
    report["source_inventory_sha256"] = io.sha(output / "source_hashes.json")
    report["status"] = ("ALL600_PASS" if args.mode == "all" else "PILOT_PASS") if all(r["passed"] for r in report["results"]) else "DIFFERENCES_REQUIRE_REVIEW"


def main(argv=None):
    p = io.parser(__doc__)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--pilot-report", type=Path)
    args = p.parse_args(argv)
    io.require(1 <= args.threads <= 32, "Threads must be 1..32")
    if args.stage == "run":
        import torch
        from . import _reconstruction_models, _scoring_definitions
    return dispatch(args, run, validate_weights)


if __name__ == "__main__":
    raise SystemExit(main())
