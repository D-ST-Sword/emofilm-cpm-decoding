"""Frozen other-four-component route inference, reference seeds 4/5/42/456 only.

Both reviewed historical policies are bound exactly; seed123 is never merged.
Only packaged inference definitions are imported. No training or preparation.
"""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

from .replay_main import (ArtifactPack, PROTOCOL_SHA, TOLERANCES, add_arguments,
    bundle_context, configure_threads, export_record, fresh_output, local_path,
    pack_from_args, read_json, require, unchanged_inputs, write_json)

TARGETS = ("appraisal", "expression", "action", "physiology")
REFERENCE_SEEDS = (4, 5, 42, 456)
INDICES = {"appraisal": list(range(10)), "expression": list(range(10, 15)),
           "action": list(range(15, 25)), "feeling": list(range(25, 32)),
           "physiology": list(range(32, 37))}
CODE_HASHES = {
    "component_models.py": "e83240b9dcffaa2fb391fbf4b6729d52d86d2659760b72ed17158cec7cf22f9a",
    "dispatch_components.py": "06f7a3aacaba5f77b858da6689581798439c39bab12d0b3113454a51645eda1e",
    "preflight.py": "a3db1e49c2225d7e2ee5fef2bec2c4d1acdf80ff79991b4cb299727f1fbba4b3",
    "train_components.py": "482d1d86602a7a57b5ba09999ca319265665bcc0ad3a34ed6caa7ee4e56cdd24",
}
ENGINE_HASH = "f732fbd20aa60f10986d6c27594a07345157a0feed75360c65aeec1e56be0398"
POLICIES = json.loads('''
{
  "1fcd11795cb9e149ee7b2c6f7609977047bccfe09eb085f6cc55e5f446a9a05b": {
    "revision": "component_route_controls_v1_20261017",
    "seeds": [
      4,
      5,
      42,
      123
    ],
    "targets": [
      "appraisal",
      "expression",
      "action",
      "physiology"
    ],
    "roi_counts": [
      400,
      421
    ],
    "activation": "LeakyReLU",
    "negative_slope": 0.01,
    "readout_hidden_width": 48,
    "loss": "MSE(target_component) + MSE(all_other_component_predictions)",
    "auxiliary_feeling_definition": "all seven Feeling items",
    "training_hyperparameters": "unchanged from sealed corrected release",
    "checkpoint_selection": "minimum validation total MSE",
    "output_directory": "runs/component_route_controls_4seed_20261017",
    "allowed_gpus": [
      0,
      2,
      3
    ],
    "slots_per_gpu": 6,
    "workers": 2,
    "automatic_retry": false,
    "comparison_unit": "30 paired held-out subjects after averaging the four matched seeds",
    "feeling_reference_stages": [
      "increment_to6_20261015",
      "increment_to8_20261016"
    ],
    "manuscript_result_updates_authorized": false
  },
  "223150e6653523e7a5220e6f659e724b9bca384bcb4fcb6e89b26a9a5b086c0c": {
    "revision": "component_routes_missing32_plus_seed456_20261019",
    "seeds": [
      4,
      5,
      42,
      123,
      456
    ],
    "targets": [
      "appraisal",
      "expression",
      "action",
      "physiology"
    ],
    "roi_counts": [
      400,
      421
    ],
    "activation": "LeakyReLU",
    "negative_slope": 0.01,
    "readout_hidden_width": 48,
    "loss": "MSE(target_component) + MSE(all_other_component_predictions)",
    "auxiliary_feeling_definition": "all seven Feeling items",
    "training_hyperparameters": "unchanged from sealed corrected release",
    "checkpoint_selection": "minimum validation total MSE",
    "output_directory": "runs/routes_resume_20261019",
    "allowed_gpus": [
      0,
      1,
      2
    ],
    "slots_per_gpu": 2,
    "workers": 2,
    "automatic_retry": false,
    "comparison_unit": "paired held-out subjects; retain legacy and new seed records separately",
    "feeling_reference_stages": [
      "increment_to6_20261015",
      "increment_to8_20261016"
    ],
    "manuscript_result_updates_authorized": false
  }
}
''')


def validate_metadata(metadata, folder, context):
    task, subject = metadata["task"], metadata["test_subject"]
    require(task["target_component"] in TARGETS and task["n_rois"] in (400, 421)
            and type(task["use_skip"]) is bool and type(task["seed"]) is int
            and task["seed"] in REFERENCE_SEEDS, "Out-of-scope route")
    expected_task = "roi{}_{}_{}_seed{}".format(task["n_rois"], task["target_component"],
                                              "skip" if task["use_skip"] else "noskip", task["seed"])
    require(task["task_id"] == folder.parent.name == expected_task
            and subject == folder.name and subject in context["subjects"], "Wrong task/fold identity")
    require(metadata["policy_sha256"] in POLICIES and metadata["policy"] == POLICIES[metadata["policy_sha256"]],
            "Unsupported policy; review before adding another historical revision")
    require(metadata["code_sha256"] == CODE_HASHES and metadata["engine_sha256"] == ENGINE_HASH,
            "Archived model/trainer provenance mismatch")
    require(metadata["config_sha256"] == PROTOCOL_SHA, "Protocol mismatch")
    require(metadata["fold_hashes"] == context["folds"][subject], "LOSO fold provenance mismatch")
    hashes = {name: context["training_release"]["data/windows/" + name]["sha256"]
              for name in ("fmri421.npy", "targets.npy", "run_index.npy", "start_tr.npy")}
    require(metadata["input_cache_sha256"] == hashes, "Noncanonical window cache")
    target = task["target_component"]
    auxiliary = [c for c in INDICES if c != target]
    require(metadata["target_indices"] == INDICES[target]
            and metadata["auxiliary_indices"] == [i for c in auxiliary for i in INDICES[c]],
            "Wrong target/auxiliary column order")
    require(metadata["replaced_modules"] == ["heads." + c + ".net.1" for c in auxiliary] + ["feeling_head.1"],
            "LeakyReLU replacement provenance mismatch")
    require(metadata["quality"]["valid"] is True and metadata["quality"]["finite"] is True,
            "Archived completion failed quality checks")


def apply_leaky(model, torch, prefix=""):
    names = []
    for name, child in list(model.named_children()):
        key = prefix + name
        if type(child) is torch.nn.ReLU:
            setattr(model, name, torch.nn.LeakyReLU(.01, inplace=child.inplace))
            names.append(key)
        else:
            names.extend(apply_leaky(child, torch, key + "."))
    return names


def validate_saved(saved, ids, target, np):
    require(np.array_equal(saved["window_ids"], ids), "Saved test IDs/order differ")
    require(np.array_equal(saved["targets"], target), "Saved targets differ from canonical input")
    prediction = np.array(saved["predictions"])
    require(prediction.shape == target.shape and np.isfinite(prediction).all()
            and np.isfinite(target).all(), "Invalid saved predictions/targets")
    return prediction


def compare_arrays(prediction, saved, target, ids, arrays, archived, metrics, np):
    require(prediction.shape == saved.shape and np.isfinite(prediction).all(), "Invalid replay predictions")
    score = metrics(prediction, target, ids, arrays["run_index"], arrays["start_tr"])
    saved_score = metrics(saved, target, ids, arrays["run_index"], arrays["start_tr"])
    means = ("mean_r", "unique_timepoint_mean_r")
    items = ("per_dimension_r", "unique_timepoint_per_dimension_r")
    for key in (*means, *items):
        values = np.asarray(saved_score[key], dtype=float)
        recorded = np.asarray(archived[key], dtype=float)
        require(values.shape == recorded.shape and np.isfinite(values).all()
                and np.isfinite(recorded).all() and np.allclose(values, recorded, atol=1e-10, rtol=0),
                "Saved-array score differs from archived metadata: " + key)
    for key in ("n_windows", "n_unique_timepoints"):
        require(score[key] == saved_score[key] == archived[key], "Score count mismatch")
    # None/constant outputs are failures, never zero-filled or dropped.
    require(all(np.isfinite(np.asarray(score[key], dtype=float)).all() for key in (*means, *items)),
            "Undefined replay correlations")
    mean_deltas = {key: score[key] - saved_score[key] for key in means}
    item_deltas = {key: (np.asarray(score[key]) - saved_score[key]).tolist() for key in items}
    delta = prediction.astype(np.float64) - saved.astype(np.float64)
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    sd = float(saved.astype(np.float64).std())
    require(sd > 0 and np.isfinite(sd), "Undefined global saved-prediction SD")
    scaled = rmse / sd
    passed = (all(abs(d) <= TOLERANCES["mean_r_absolute"] for d in mean_deltas.values())
              and all(max(abs(d) for d in ds) <= TOLERANCES["item_r_absolute"] for ds in item_deltas.values())
              and scaled <= TOLERANCES["prediction_rmse_per_saved_sd"])
    return dict(score=score, saved_score=saved_score, score_deltas=mean_deltas,
                item_deltas=item_deltas, prediction_rmse=rmse, saved_global_sd=sd,
                prediction_rmse_per_saved_sd=scaled, prediction_max_abs=float(np.max(np.abs(delta))),
                prediction_exact=bool(np.array_equal(prediction, saved)), numeric_tolerance_pass=passed)


def list_files(source):
    """Minimal original route files, restricted to the four reference seeds."""
    source = Path(source)
    result = []
    for path in sorted(source.rglob('complete.json')):
        if not re.fullmatch(r'roi(400|421)_(appraisal|expression|action|physiology)_(skip|noskip)_seed(4|5|42|456)', path.parent.parent.name):
            continue
        result.extend(str(path.with_name(n).relative_to(source))
                      for n in ('complete.json', 'best_model.pt', 'predictions.npz'))
    return result


def export_inventory(sources):
    """Accept old/recovered and resumed roots, emitting the parent's pack schema."""
    files, seen = [], set()
    for source in sources:
        for name in list_files(source):
            path = Path(source) / name
            relative = 'checkpoints/' + '/'.join(path.parts[-3:])
            require(relative not in seen, 'Duplicate exported route; choose disjoint sources')
            seen.add(relative)
            files.append(export_record(path, relative))
    require(files, 'No reference route artifacts')
    return {'files': files}


def route_rows(pack, context, seed=None, allow_partial=False):
    seeds = (seed,) if seed is not None else REFERENCE_SEEDS
    expected = {(r, t, skip, s, p) for r in (400, 421) for t in TARGETS for skip in (False, True)
                for s in seeds for p in context['subjects']}
    rows, seen = [], set()
    for row in pack.data['rows']:
        folder = row['folder']
        metadata = pack.json(folder + '/complete.json', row.get('metadata_sha256'))
        validate_metadata(metadata, local_path(pack.root, folder), context)
        task = metadata['task']
        identity = (task['n_rois'], task['target_component'], task['use_skip'], task['seed'], metadata['test_subject'])
        require(identity not in seen, 'Duplicate route identity')
        seen.add(identity)
        if seed is None or task['seed'] == seed:
            rows.append(dict(folder=folder, metadata=metadata, key=identity))
    selected_keys = {r['key'] for r in rows}
    require(rows and selected_keys <= expected and (allow_partial or selected_keys == expected),
            'Incomplete reference route grid; use --allow-partial explicitly')
    return rows, expected


def select_route_rows(rows, coverage=False, max_folds=None):
    if coverage:
        variants = {}
        for row in sorted(rows, key=lambda item: item['folder']):
            metadata = row['metadata']
            task = metadata['task']
            key = (task['n_rois'], task['target_component'], task['use_skip'], metadata['policy_sha256'])
            variants.setdefault(key, row)
        selected = list(variants.values())
        require(max_folds is None or max_folds >= len(selected),
                '--max-folds would truncate route variant coverage')
        return selected
    return rows[:max_folds] if max_folds else rows


def write_route_summaries(results, main_replay, output):
    """Use fresh Feeling comparators; preserve 12/16-contrast Holm families."""
    import pandas as pd
    from itertools import product
    from . import reference as ref
    from .replay_main import digest, validate_main_grid, main_key
    main_replay = Path(main_replay)
    receipt = read_json(main_replay / 'status.json')
    require(receipt['status'] == 'NUMERICAL_REPLAY_PASS' and receipt['all_6300_replayed'] is True,
            'Full successful fresh main replay required for Feeling comparators')
    main_results = receipt['results']
    validate_main_grid([main_key(r['task'], r['subject']) for r in main_results], ref.SUBJECTS, ref.MAIN_CONDITIONS)
    require(digest(main_replay / 'fold_metrics.csv') == receipt['fresh_summary_sha256']['fold_metrics.csv'],
            'Fresh main score table changed')
    rows = [dict(n_rois=r['task']['n_rois'], target=r['task']['target_component'],
                 route='skip' if r['task']['use_skip'] else 'noskip', seed=r['task']['seed'], subject=r['subject'],
                 mean_r=r['score']['mean_r'], unique_r=r['score']['unique_timepoint_mean_r']) for r in results]
    for r in main_results:
        task = r['task']
        if task['condition'] in ref.FEELING_ROUTES and task['seed'] in REFERENCE_SEEDS:
            target, route = task['condition'].split('_')
            rows.append(dict(n_rois=task['n_rois'], target=target, route=route, seed=task['seed'], subject=r['subject'],
                             mean_r=r['score']['mean_r'], unique_r=r['score']['unique_timepoint_mean_r']))
    folds = pd.DataFrame(rows)
    keys = ['n_rois', 'target', 'route', 'seed', 'subject']
    ref._keys(folds, keys, product((400, 421), ref.TARGETS, ('skip', 'noskip'), REFERENCE_SEEDS, ref.SUBJECTS), 'fresh routes')
    subjects = ref._mean(folds, ['n_rois', 'target', 'route', 'subject'], ref.METRICS)
    seeds = ref._mean(folds, ['n_rois', 'target', 'route', 'seed'], ref.METRICS)
    summary_rows = []
    for metric in ref.METRICS:
        for (roi, target), group in subjects.groupby(['n_rois', 'target']):
            wide = group.pivot(index='subject', columns='route', values=metric).reindex(ref.SUBJECTS)
            skip, noskip = wide['skip'], wide['noskip']
            paired = ref.paired_stats(skip, noskip)
            paired.pop('mean_a')
            paired.pop('mean_b')
            require(skip.mean() != 0, 'Undefined squared-r retention')
            summary_rows.append(dict(n_rois=roi, target=target, metric=metric, n_subjects=30, n_seeds=4,
                skip_r=float(skip.mean()), noskip_r=float(noskip.mean()), skip_sd_subject=float(skip.std()),
                noskip_sd_subject=float(noskip.std()), squared_r_retention=float((noskip.mean()/skip.mean())**2), **paired))
    summary = pd.DataFrame(summary_rows)
    for _, group in summary.groupby('metric'):
        summary.loc[group.index, 'p_holm'] = ref.holm(group.p_raw)
    gains = []
    for metric, roi in product(ref.METRICS, (400, 421)):
        wide = subjects[subjects.n_rois == roi].pivot(index='subject', columns=['target', 'route'], values=metric).reindex(ref.SUBJECTS)
        for target, feeling in product(TARGETS, ('feeling4', 'feeling7')):
            paired = ref.paired_stats(wide[(target, 'skip')]-wide[(target, 'noskip')],
                                     wide[(feeling, 'skip')]-wide[(feeling, 'noskip')])
            paired.pop('mean_a')
            paired.pop('mean_b')
            gains.append(dict(metric=metric, n_rois=roi, target=target, reference=feeling, **paired))
    gain_frame = pd.DataFrame(gains)
    for _, group in gain_frame.groupby('metric'):
        gain_frame.loc[group.index, 'p_holm'] = ref.holm(group.p_raw)
    tables = dict(fold_metrics_complete4=folds, participant_metrics=subjects, seed_metrics=seeds,
                  route_summary_complete4=summary, skip_gain_vs_feeling=gain_frame)
    for name, frame in tables.items():
        frame.to_csv(output / (name + '.csv'), index=False)
    ref.verify_routes(output)
    return {name + '.csv': digest(output / (name + '.csv')) for name in tables}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--coverage', action='store_true', help='Pilot: one fold per ROI/target/skip route/policy revision')
    parser.add_argument('--seed', type=int, choices=REFERENCE_SEEDS)
    parser.add_argument('--main-replay', type=Path, help='Fresh complete main replay for Feeling comparators and original Holm families')
    args = parser.parse_args(argv)
    pack = pack_from_args(args, 'routes')
    inputs = [pack.root, args.bundle, pack.inventory]
    if args.main_replay:
        inputs.append(args.main_replay)
    output = fresh_output(args.output, *inputs)
    context = bundle_context(args.bundle)
    rows, expected = route_rows(pack, context, args.seed, args.allow_partial)
    selected = select_route_rows(rows, args.coverage, args.max_folds)
    configure_threads(args.threads)
    import torch
    from ._route_definitions import ComponentRouteModel
    from .metrics import metrics_from_arrays
    receipt = dict(status='RUNNING', neural_training=False, reference_seeds=list(REFERENCE_SEEDS), excluded_seed=123,
        selected_folds=len(selected), expected_folds=len(expected), available_folds=len(rows),
        selection='variant_coverage' if args.coverage else 'explicit_limit' if args.max_folds else 'inventory',
        all_reference_routes_replayed=False,
        full_route_comparisons=False, device='cpu', dtype='float32', batch_size=128, tolerances=TOLERANCES,
        inventory_sha256=pack.sha256, results=[])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'status.json', receipt)
    try:
        for row in selected:
            start = time.monotonic()
            folder, metadata = row['folder'], row['metadata']
            task, subject = metadata['task'], metadata['test_subject']
            require(pack.json(folder + '/complete.json') == metadata, 'Route metadata changed')
            checkpoint = pack.check(folder + '/best_model.pt')
            ids, arrays = context['splits'][subject]['test'], context['arrays']
            target = np.asarray(arrays['targets'][ids])[..., metadata['target_indices']]
            with np.load(pack.check(folder + '/predictions.npz'), allow_pickle=False) as saved:
                original = validate_saved(saved, ids, target, np)
            cfg = context['cfg']
            model = ComponentRouteModel(task['target_component'], n_rois=task['n_rois'], hidden_size=cfg['hidden_dim'],
                n_layers=cfg['n_layers'], n_heads=cfg['n_heads'], dropout=cfg['dropout'], use_skip=task['use_skip'])
            require(apply_leaky(model, torch) == metadata['replaced_modules'], 'Activation replacement mismatch')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            require(all(torch.is_tensor(v) and v.dtype == torch.float32 and torch.isfinite(v).all().item() for v in state.values()),
                    'Nonfinite/non-FP32 checkpoint')
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            predictions = []
            with torch.inference_mode():
                for begin in range(0, len(ids), 128):
                    x = torch.from_numpy(np.array(arrays['fmri421'][ids[begin:begin+128], :, :task['n_rois']], copy=True))
                    predictions.append(model(x)['target'].numpy())
            prediction = np.concatenate(predictions)
            result = compare_arrays(prediction, original, target, ids, arrays, metadata['metrics'], metrics_from_arrays, np)
            result.update(task=task, subject=subject, source=folder, policy_sha256=metadata['policy_sha256'],
                source_sha256={n: pack.data['files'][folder+'/'+n]['sha256'] for n in ('complete.json', 'best_model.pt', 'predictions.npz')},
                seconds=time.monotonic()-start)
            dest = output / task['task_id'] / subject
            dest.mkdir(parents=True)
            np.savez_compressed(dest / 'predictions.npz', predictions=prediction, targets=target, window_ids=ids)
            write_json(dest / 'comparison.json', result)
            receipt['results'].append(result)
            write_json(output / 'status.json', receipt)
            print(json.dumps(dict(done=len(receipt['results']), selected=len(selected), pass_tolerance=result['numeric_tolerance_pass'])), flush=True)
            del model, state
        complete = len(selected) == len(expected) and args.seed is None and not args.allow_partial
        if complete and args.main_replay:
            receipt['fresh_summary_sha256'] = write_route_summaries(receipt['results'], args.main_replay, output)
            receipt['full_route_comparisons'] = True
        else:
            receipt['comparison_limitation'] = 'Original 12-contrast Holm families and Feeling comparisons require all1920 plus --main-replay.'
        pack.unchanged()
        unchanged_inputs(context)
        receipt.update(all_reference_routes_replayed=complete, inputs_unchanged=True,
            status=('NUMERICAL_REPLAY_PASS' if complete else 'PARTIAL_NUMERICAL_REPLAY_PASS')
            if all(r['numeric_tolerance_pass'] for r in receipt['results']) else 'DIFFERENCES_REQUIRE_REVIEW')
        write_json(output / 'status.json', receipt)
        return 0 if all(r['numeric_tolerance_pass'] for r in receipt['results']) else 1
    except BaseException as exc:
        receipt.update(status='FAILED', error=str(exc), error_type=type(exc).__name__)
        write_json(output / 'status.json', receipt)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
