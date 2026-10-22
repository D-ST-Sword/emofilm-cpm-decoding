"""Replay the frozen initial4 no-skip mean-component ablations without fitting.

Means use ALL overlapping test windows and time samples, exactly as archived.
Ablation references may share checkpoints with --main-source; historical absolute
provenance strings are recorded but never used as filesystem paths.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from .replay_main import (ArtifactPack, add_arguments, bundle_context, checked_model,
    configure_threads, export_record, fresh_output, local_path, pack_from_args,
    read_json, require, unchanged_inputs, write_json)

PROTOCOL_SHA = "c070f30b3de7f56427905aa9cebad2e10f1a169858a02d3479caf300328dfe17"
SLICES = {"Appraisal": (0, 10), "Expression": (10, 15),
          "Action": (15, 25), "Physiology": (25, 30)}
TARGETS = {"feeling4_noskip": [25, 26, 29, 30], "feeling7_noskip": list(range(25, 32))}
TOLERANCES = {"mean_r_absolute": 1e-4, "item_r_absolute": 5e-4,
              "prediction_rmse_per_saved_sd": .005, "delta_r_absolute": 1e-4}
ARRAY_KEYS = {"non_feeling", "intact", "targets", "window_ids", *SLICES}


def corr(p,y):
    p=p.reshape(-1,p.shape[-1]).astype(float)
    y=y.reshape(-1,y.shape[-1]).astype(float)
    p-=p.mean(0); y-=y.mean(0)
    r=(p*y).sum(0)/np.sqrt((p*p).sum(0)*(y*y).sum(0))
    assert np.isfinite(r).all()
    return r


def test_mean(nf):
    means=nf.mean(dim=(0,1),keepdim=True)
    return means


def mean_block(nf, means, start, a, b):
    block=nf[start:start+128].clone()
    block[...,a:b]=means[...,a:b]
    return block


def strict_array(actual, expected, name):
    import numpy as np
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b),
            f"Exact label/ID mismatch: {name}")


def prediction_difference(actual, expected):
    import numpy as np
    a, b = np.asarray(actual), np.asarray(expected)
    result = {"actual_shape": list(a.shape), "expected_shape": list(b.shape),
              "actual_dtype": str(a.dtype), "expected_dtype": str(b.dtype), "passed": False}
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(result, reason="shape_or_dtype_mismatch")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(result, reason="nonfinite_prediction")
    delta = a.astype(float) - b
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    scaled = rmse / max(float(b.std()), 1e-12)
    return dict(result, exact=bool(np.array_equal(a, b)), max_abs=float(np.max(np.abs(delta))),
                rmse=rmse, rmse_per_saved_sd=scaled,
                passed=scaled <= TOLERANCES["prediction_rmse_per_saved_sd"])


def metric_difference(actual, expected, mean_tolerance=None, item_tolerance=None):
    import numpy as np
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.ndim == 1 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            "Invalid score vectors")
    mean = float(a.mean() - b.mean())
    item = float(np.max(np.abs(a - b)))
    mt = TOLERANCES["mean_r_absolute"] if mean_tolerance is None else mean_tolerance
    it = TOLERANCES["item_r_absolute"] if item_tolerance is None else item_tolerance
    return {"mean_r_delta": mean, "max_item_r_delta": item, "mean_tolerance": mt,
            "item_tolerance": it, "passed": abs(mean) <= mt and item <= it}


def compare_record(arrays, reference, corr, exact_archive=False):
    import numpy as np
    baseline = corr(arrays["intact"], arrays["targets"])
    mt, it = (1e-10, 1e-10) if exact_archive else (None, None)
    report = {"intact": metric_difference(baseline, reference["intact_per_dimension_r"], mt, it),
              "ablations": {}}
    require(abs(float(np.mean(reference["intact_per_dimension_r"])) - reference["intact_r"]) < 1e-12,
            "Historical intact mean differs from item scores")
    scores = {"intact": {"mean_r": float(baseline.mean()), "per_dimension_r": baseline.tolist()}}
    for name in SLICES:
        rr = corr(arrays[name], arrays["targets"])
        archived = reference["ablations"][name]
        require(abs(float(np.mean(archived["per_dimension_r"])) - archived["mean_r"]) < 1e-12
                and abs(reference["intact_r"] - archived["mean_r"] - archived["delta_r"]) < 1e-12,
                "Historical ablation mean/delta inconsistent")
        score_delta = float(baseline.mean() - rr.mean())
        comparison = metric_difference(rr, archived["per_dimension_r"], mt, it)
        comparison["delta_r_error"] = score_delta - archived["delta_r"]
        limit = 1e-10 if exact_archive else TOLERANCES["delta_r_absolute"]
        comparison["passed"] &= abs(comparison["delta_r_error"]) <= limit
        report["ablations"][name] = comparison
        scores[name] = {"mean_r": float(rr.mean()), "per_dimension_r": rr.tolist(), "delta_r": score_delta}
    report["passed"] = report["intact"]["passed"] and all(x["passed"] for x in report["ablations"].values())
    return report, scores


def reconstruct(model, x, ids, n_rois, kernels):
    import numpy as np
    import torch

    require(not getattr(model, "use_skip", True), "Skip model is forbidden")
    model.eval().requires_grad_(False)
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
            "Model must remain eval/frozen")
    require(all(p.device.type == "cpu" and p.dtype == torch.float32 and torch.isfinite(p).all().item()
                for p in model.parameters()), "Require finite CPU-float32 checkpoint parameters")
    parts, intact = [], []
    with torch.inference_mode():
        for begin in range(0, len(ids), 128):
            batch = torch.from_numpy(np.array(x[ids[begin:begin+128], :, :n_rois], dtype=np.float32, copy=True))
            output = model(batch)
            require(output["non_feeling"].shape == (len(batch), 20, 30), "Wrong non_feeling layout")
            parts.append(output["non_feeling"].float().cpu())
            intact.append(output["feeling"].float().cpu().numpy())
        nf = torch.cat(parts)
        means = kernels.test_mean(nf)
        arrays = {"non_feeling": nf.numpy(), "intact": np.concatenate(intact)}
        for name, (a, b) in SLICES.items():
            predicted = []
            for start in range(0, len(nf), 128):
                block = kernels.mean_block(nf, means, start, a, b)
                predicted.append(model.feeling_head(block).float().cpu().numpy())
            arrays[name] = np.concatenate(predicted)
    return arrays, means.numpy()


def list_files(source):
    source = Path(source)
    return [str(path.with_name(name).relative_to(source))
            for path in sorted(source.glob('roi*_feeling*_noskip_seed*/sub-*/complete.json'))
            for name in ('complete.json', 'predictions.npz')]


def export_inventory(source):
    """Reference-only delivery; reuse the main pack via --main-source."""
    return {'files': [export_record(Path(source) / name, 'references/' + name) for name in list_files(source)]}


def ablation_rows(pack, checkpoints, context, allow_partial=False):
    expected = {(roi, condition, seed, subject) for roi in (400, 421) for condition in TARGETS
                for seed in range(4) for subject in context['subjects']}
    rows, seen = [], set()
    for name in sorted(pack.data['files']):
        if not name.startswith('references/') or not name.endswith('/complete.json'):
            continue
        reference = pack.json(name)
        task, subject = reference['task'], reference['subject']
        key = (task['n_rois'], task['condition'], task['seed'], subject)
        require(key in expected and key not in seen, 'Unexpected/duplicate ablation identity')
        seen.add(key)
        require(reference['postprocess_sha256'] == PROTOCOL_SHA and set(reference['ablations']) == set(SLICES),
                'Wrong ablation protocol')
        identity = task['task_id'] + '/' + subject
        require(name == 'references/' + identity + '/complete.json', 'Wrong reference path identity')
        folder = 'checkpoints/' + identity
        metadata = checkpoints.json(folder + '/complete.json')
        require(metadata['task'] == task and metadata['test_subject'] == subject
                and metadata.get('training_revision', 'original_relu') == reference['training_revision'],
                'Ablation checkpoint identity/revision mismatch')
        require(checkpoints.data['files'][folder + '/best_model.pt']['sha256'] == reference['checkpoint_sha256'],
                'Ablation requires the exact historical checkpoint')
        rows.append(dict(folder=folder, reference_folder='references/' + identity, reference=reference, metadata=metadata, key=key))
    require(rows and (allow_partial or seen == expected), 'Incomplete ablation grid; use --allow-partial explicitly')
    return rows, expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--main-source', type=Path, required=True, help='Main checkpoint pack, reused read-only')
    args = parser.parse_args(argv)
    pack = pack_from_args(args, 'ablation')
    checkpoints = ArtifactPack(args.main_source, stage='main')
    output = fresh_output(args.output, pack.root, checkpoints.root, args.bundle, pack.inventory)
    context = bundle_context(args.bundle)
    rows, expected = ablation_rows(pack, checkpoints, context, args.allow_partial)
    selected = rows[:args.max_folds] if args.max_folds else rows
    configure_threads(args.threads)
    kernels = SimpleNamespace(corr=corr, test_mean=test_mean, mean_block=mean_block)
    receipt = dict(status='RUNNING', neural_training=False, selected_folds=len(selected), expected_folds=480,
        all480_replayed=False, batch_size=128, device='cpu', dtype='float32', tolerances=TOLERANCES,
        mean_definition='all overlapping test windows and time samples; not a training or unique-timepoint mean',
        inventory_sha256=pack.sha256, checkpoint_inventory_sha256=checkpoints.sha256, results=[])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'status.json', receipt)
    try:
        for row in selected:
            started = time.monotonic()
            reference, metadata = row['reference'], row['metadata']
            folder, ref_folder = row['folder'], row['reference_folder']
            task, subject = reference['task'], reference['subject']
            ids = context['splits'][subject]['test']
            target_indices = TARGETS[task['condition']]
            target = np.asarray(context['arrays']['targets'][ids])[..., target_indices]
            checkpoints.check(folder + '/best_model.pt', reference['checkpoint_sha256'])
            with np.load(pack.check(ref_folder + '/predictions.npz'), allow_pickle=False) as archive:
                require(set(archive.files) == ARRAY_KEYS, 'Wrong ablation array schema')
                historical = {k: archive[k].copy() for k in archive.files}
            strict_array(historical['window_ids'], ids, 'ablation test IDs')
            strict_array(historical['targets'], target, 'ablation targets')
            with np.load(checkpoints.check(folder + '/predictions.npz'), allow_pickle=False) as archive:
                strict_array(archive['window_ids'], ids, 'main test IDs')
                strict_array(archive['targets'], target, 'main targets')
                saved_main = archive['predictions'].copy()
            model, _, key, indices, loaded = checked_model(checkpoints, folder, context)
            require(loaded == metadata and key == 'feeling' and indices == target_indices
                    and list(model.heads) == ['appraisal', 'expression', 'action', 'physiology'],
                    'Ablation loader or head order differs')
            arrays, means = reconstruct(model, context['arrays']['fmri421'], ids, task['n_rois'], kernels)
            arrays.update(targets=target, window_ids=ids)
            record_check, scores = compare_record(arrays, reference, corr)
            archive_check, _ = compare_record(historical, reference, corr, exact_archive=True)
            comparisons = {k: prediction_difference(arrays[k], historical[k]) for k in ('non_feeling', 'intact', *SLICES)}
            comparisons['main_prediction'] = prediction_difference(arrays['intact'], saved_main)
            saved_check = metric_difference(corr(saved_main, target), metadata['metrics']['per_dimension_r'], 1e-10, 1e-10)
            passed = record_check['passed'] and archive_check['passed'] and saved_check['passed'] and all(c['passed'] for c in comparisons.values())
            result = dict(task=task, subject=subject, training_revision=reference['training_revision'], scores=scores,
                historical_record_comparison=record_check, historical_arrays_vs_record=archive_check,
                main_saved_arrays_vs_record=saved_check, array_comparisons=comparisons, passed=passed,
                checkpoint_sha256=reference['checkpoint_sha256'], seconds=time.monotonic()-started)
            dest = output / task['task_id'] / subject
            dest.mkdir(parents=True)
            np.savez_compressed(dest / 'predictions.npz', **arrays)
            np.save(dest / 'component_means.npy', means, allow_pickle=False)
            write_json(dest / 'comparison.json', result)
            receipt['results'].append(result)
            write_json(output / 'status.json', receipt)
            del model
        complete = {row['key'] for row in selected} == expected
        pack.unchanged()
        checkpoints.unchanged()
        unchanged_inputs(context)
        receipt.update(all480_replayed=complete, inputs_unchanged=True,
            status=('NUMERICAL_REPLAY_PASS' if complete else 'PARTIAL_NUMERICAL_REPLAY_PASS')
            if all(r['passed'] for r in receipt['results']) else 'DIFFERENCES_REQUIRE_REVIEW')
        write_json(output / 'status.json', receipt)
        return 0 if all(r['passed'] for r in receipt['results']) else 1
    except BaseException as exc:
        receipt.update(status='FAILED', error=str(exc), error_type=type(exc).__name__)
        write_json(output / 'status.json', receipt)
        raise


if __name__ == '__main__':
    raise SystemExit(main())

