"""Replay frozen main checkpoints from a checksummed, relocatable input pack.

No fitting, preparation or archive imports. Run with ``python -m
emofilm_cpm.replay_main --bundle BUNDLE --source PACK --output NEW_DIRECTORY``.
An inventory may instead be supplied with --inventory and --artifact-root.
Partial inventories require --allow-partial; --max-folds is an explicit pilot.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

SEEDS = (0, 1, 2, 3, 4, 5, 42, 123, 456, 789)
METRIC_NAMES = {'mean_r': 'mean_r', 'unique_r': 'unique_timepoint_mean_r'}
TOLERANCES = {'mean_r_absolute': 1e-4, 'item_r_absolute': 5e-4,
              'prediction_rmse_per_saved_sd': .005}
RELEASE_SHA = '4c286100755fb01e46aa4ef7aee6a7352b052f7891a3719b7044722033959903'
PROTOCOL_SHA = '80326eb2e6abc85ddb1d8912c3a3531d821ce2f880cddfe74c912f9ccd69c263'
REFERENCE_HASHES = {
    'references/fold_metrics.csv': '656e3eae0b19aed8a0aa921c240ad09c69d89f079a568d861b9625aab51acaa5',
    'references/paired_comparisons.csv': '16238a79a3bd4423c3c2a34fdccdbf64b85e5402b7486807dc72f3a492a38396',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def local_path(root, relative):
    from .artifacts import checked_path
    root, rel = Path(root).resolve(), Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts and rel.parts,
            'Expected a relative artifact path: ' + str(relative))
    path = checked_path(root, str(relative)).resolve()
    require(root in path.parents, 'Artifact escapes root: ' + str(relative))
    return path


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    temp.replace(path)


def fresh_output(output, *inputs):
    require(output is not None, 'Specify --output NEW_DIRECTORY')
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), 'Output already exists')
    output = output.resolve()
    package = Path(__file__).resolve().parent
    code_root = package.parent.parent if package.parent.name == 'src' else package
    for source in (*inputs, code_root):
        source = Path(source).resolve()
        require(output != source and source not in output.parents and output not in source.parents,
                'Output overlaps an input or package tree')
    return output


class ArtifactPack:
    """Expected hashes are supplied externally, never derived from loaded weights."""
    def __init__(self, root, inventory=None, manifest_sha256=None, stage=None):
        self.root = Path(root).resolve(strict=True)
        self.inventory = Path(inventory) if inventory else self.root / 'artifacts.json'
        self.sha256 = digest(self.inventory)
        require(manifest_sha256 is None or self.sha256 == manifest_sha256, 'Inventory SHA mismatch')
        self.data = read_json(self.inventory)
        if isinstance(self.data.get('files'), list):
            from .artifacts import verify_tree
            raw = self.data
            require(raw.get('version') == 1, 'Unsupported artifacts manifest')
            if self.inventory.resolve() == (self.root / 'artifacts.json').resolve():
                verify_tree(self.root)
            files = {r['path']: {k: r[k] for k in ('sha256', 'bytes')} for r in raw['files']}
            require(len(files) == len(raw['files']), 'Duplicate artifact path')
            self.data = dict(schema_version=1, stage=stage, files=files, rows=[
                {'folder': str(Path(p).parent)} for p in sorted(files)
                if p.endswith('/complete.json') and p.startswith('checkpoints/')])
        require(self.data.get('schema_version') == 1 and isinstance(self.data.get('files'), dict),
                'Require schema_version=1 and relative files SHA256/bytes mapping')
        require(stage is None or self.data.get('stage') == stage, 'Wrong replay artifact stage')
        self.checked = {}
        for name, info in self.data['files'].items():
            local_path(self.root, name)
            require(isinstance(info, dict) and isinstance(info.get('sha256'), str)
                    and len(info['sha256']) == 64 and all(c in '0123456789abcdef' for c in info['sha256'])
                    and type(info.get('bytes')) is int and info['bytes'] > 0, 'Invalid file manifest entry')

    def check(self, relative, expected=None):
        relative = Path(relative).as_posix()
        require(relative in self.data['files'], 'Unmanifested artifact: ' + relative)
        info = self.data['files'][relative]
        require(expected is None or expected == info['sha256'], 'Scientific/source manifest SHA disagreement')
        path = local_path(self.root, relative)
        require(path.is_file() and path.stat().st_size == info['bytes'], 'Missing/incorrect artifact size: ' + relative)
        require(digest(path) == info['sha256'], 'Artifact SHA mismatch: ' + relative)
        self.checked[relative] = info
        return path

    def json(self, relative, expected=None):
        return read_json(self.check(relative, expected))

    def unchanged(self):
        require(digest(self.inventory) == self.sha256, 'Inventory changed during replay')
        for name in list(self.checked):
            self.check(name)


def list_files(source):
    """Return the declared relative delivery files; no checkpoint loads or writes."""
    return sorted(ArtifactPack(source).data['files'])


def export_record(source, path, expected=None):
    from .artifacts import relative_name
    relative_name(path)
    source = Path(source).resolve(strict=True)
    sha = digest(source)
    require(expected is None or expected == sha, 'Export source SHA mismatch: ' + str(source))
    return dict(source=str(source), path=path, bytes=source.stat().st_size, sha256=sha)


def export_inventory(inventory, references):
    """Author-side allowlist from the reviewed local inventory; does not copy files.

    `references` contains the original ten-seed fold_metrics.csv and
    paired_comparisons.csv. Absolute paths occur only in this author-side return
    value, never in the delivered artifacts.json or scientific metadata edits.
    """
    exported, seen = [], set()
    for row in read_json(inventory)['rows']:
        candidates = [c for c in row['candidates'] if c.get('sizes_match')]
        require(candidates, 'Missing canonical checkpoint candidate')
        candidate = candidates[0]
        folder = Path(candidate['folder'])
        require(digest(folder / 'complete.json') == row['metadata_sha256'], 'Completion changed')
        metadata = read_json(folder / 'complete.json')
        identity = (metadata['task']['task_id'], metadata['test_subject'])
        require(identity not in seen, 'Duplicate export fold')
        seen.add(identity)
        prefix = 'checkpoints/' + '/'.join(identity)
        for name in ('complete.json', 'best_model.pt', 'predictions.npz'):
            expected = row['metadata_sha256'] if name == 'complete.json' else candidate.get('artifact_sha256', {}).get(name)
            item = export_record(folder / name, prefix + '/' + name, expected)
            size_key = {'best_model.pt': 'expected_weight_bytes', 'predictions.npz': 'expected_prediction_bytes'}.get(name)
            require(size_key is None or item['bytes'] == row[size_key], 'Export source size mismatch')
            exported.append(item)
    for name, sha in REFERENCE_HASHES.items():
        exported.append(export_record(Path(references) / Path(name).name, name, sha))
    return {'files': exported}


def bundle_context(bundle, arrays=True):
    bundle = Path(bundle).resolve(strict=True)
    release_path = bundle / 'manifests/release_sha256.json'
    require(digest(release_path) == RELEASE_SHA, 'Unreviewed prepared-input release')
    release = read_json(release_path)
    checks = {'manifests/release_sha256.json': RELEASE_SHA}
    def checked(name):
        path = local_path(bundle, name)
        expected = release[name]['sha256']
        require(digest(path) == expected, 'Prepared-input SHA mismatch: ' + name)
        checks[name] = expected
        return path
    cfg = read_json(checked('config/protocol.json'))
    require(checks['config/protocol.json'] == PROTOCOL_SHA and cfg['training']['batch_size'] == 128,
            'Canonical protocol/batch size differs')
    checked('manifests/columns.json')
    checked('manifests/runs.csv')
    index = read_json(checked('manifests/window_index.json'))
    subjects = index['subjects']
    fold_rows = read_json(checked('manifests/fold_window_hashes.json'))
    folds = {r['test_subject']: r for r in fold_rows}
    require(len(subjects) == len(set(subjects)) == len(fold_rows) == 30 and set(folds) == set(subjects),
            'Not the canonical 30 participant identities')
    tasks = read_json(checked('manifests/tasks_initial4.json'))
    context = dict(bundle=bundle, release=release, cfg=cfg['training'], subjects=subjects,
                   folds=folds, tasks=tasks, checks=checks)
    if not arrays:
        return context
    data = {n: np.load(checked('data/windows/' + n + '.npy'), mmap_mode='r', allow_pickle=False)
            for n in ('fmri421', 'targets', 'subject_code', 'run_index', 'start_tr')}
    require(data['fmri421'].shape == (40253, 20, 421) and data['targets'].shape == (40253, 20, 50)
            and data['fmri421'].dtype == data['targets'].dtype == np.dtype('float32'), 'Wrong all399 inputs')
    for name in ('subject_code', 'run_index', 'start_tr'):
        require(data[name].shape == (40253,) and np.issubdtype(data[name].dtype, np.integer),
                'Invalid window coordinates')
    splits = {}
    for subject, fold in folds.items():
        parts = {}
        for split in ('train', 'validation', 'test'):
            info = fold[split]
            path = local_path(bundle, info['path'])
            require(digest(path) == info['sha256'], 'Fold SHA mismatch')
            checks[info['path']] = info['sha256']
            ids = np.load(path, allow_pickle=False)
            require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
                    and len(ids) == info['n_windows'] and len(ids) == len(np.unique(ids))
                    and np.all((ids >= 0) & (ids < 40253)), 'Invalid fold indices')
            parts[split] = ids
        codes = [set(data['subject_code'][v].tolist()) for v in parts.values()]
        require(not any(codes[a] & codes[b] for a, b in ((0, 1), (0, 2), (1, 2))), 'Subject leakage')
        require(np.array_equal(parts['test'], np.flatnonzero(data['subject_code'] == subjects.index(subject))),
                'Wrong held-out participant/order')
        splits[subject] = parts
    context.update(arrays=data, splits=splits)
    return context


def unchanged_inputs(context):
    for name, expected in context['checks'].items():
        require(digest(local_path(context['bundle'], name)) == expected, 'Prepared input changed')


def main_key(task, subject):
    return int(task['n_rois']), task['condition'], int(task['seed']), subject


def validate_main_grid(keys, subjects, conditions=None):
    keys = list(keys)
    require(len(subjects) == len(set(subjects)) == 30, 'Invalid canonical subject list')
    require(len(keys) == len(set(keys)) == 6300, 'Missing or duplicate main folds')
    conditions = sorted(conditions if conditions is not None else {k[:2] for k in keys})
    require(len(conditions) == 21 and set(keys) == {(r, c, s, p) for r, c in conditions for s in SEEDS for p in subjects},
            'Not the exact 21 x 10 x canonical-30 grid')
    return conditions


def inventory_rows(pack, context, allow_partial=False):
    conditions = {(t['n_rois'], t['condition']) for t in context['tasks']}
    expected = {(r, c, s, p) for r, c in conditions for s in SEEDS for p in context['subjects']}
    result, seen = [], set()
    for row in pack.data['rows']:
        folder = row.get('folder')
        if folder is None:
            candidates = [c for c in row['candidates'] if c.get('sizes_match')]
            require(len(candidates) == 1, 'Select exactly one relative candidate when exporting the inventory')
            folder = candidates[0]['folder']
        local_path(pack.root, folder)
        meta = pack.json(folder + '/complete.json', row.get('metadata_sha256'))
        key = main_key(meta['task'], meta['test_subject'])
        require(key in expected and key not in seen, 'Unexpected or duplicate main fold: ' + repr(key))
        require(meta['task']['task_id'] == f'roi{key[0]}_{key[1]}_seed{key[2]}', 'Wrong main task ID')
        seen.add(key)
        for name in ('best_model.pt', 'predictions.npz'):
            require(folder + '/' + name in pack.data['files'], 'Missing expected artifact fingerprint')
        result.append(dict(folder=folder, metadata=meta, key=key))
    require(result and (allow_partial or seen == expected), 'Incomplete main inventory; use --allow-partial explicitly')
    return result, expected


def close(a, b, label, np, atol=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=atol, rtol=0), 'Numeric receipt mismatch: ' + label)


def checked_model(pack, folder, context):
    from .models import load_checkpoint
    metadata = pack.json(folder + '/complete.json')
    pack.check(folder + '/best_model.pt')
    result = load_checkpoint(local_path(pack.root, folder), context['bundle'] / 'config/protocol.json',
                             context['bundle'] / 'manifests/columns.json', device='cpu')
    require(result[-1] == metadata, 'Completion changed during checkpoint load')
    model = result[0]
    import torch
    model.eval().requires_grad_(False)
    require(all(p.dtype == torch.float32 and torch.isfinite(p).all().item() for p in model.parameters()),
            'Require finite float32 checkpoint parameters')
    return result


def configure_threads(threads):
    require(threads > 0, 'Positive CPU thread count required')
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def add_arguments(parser):
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--max-folds', type=int)
    parser.add_argument('--allow-partial', action='store_true')


def pack_from_args(args, stage):
    require(not (args.source and args.artifact_root), 'Use --source or --artifact-root, not both')
    root = args.source or args.artifact_root
    require(root is not None, 'Specify --source or --artifact-root')
    require(args.max_folds is None or args.max_folds > 0, 'Positive --max-folds required')
    return ArtifactPack(root, args.inventory, args.manifest_sha256, stage)


def write_main_summaries(results, output):
    """Aggregate newly inferred fold scores, using the frozen reference protocol."""
    import pandas as pd
    from scipy import stats
    from . import reference as ref
    rows = []
    for r in results:
        rows.append(dict(n_rois=r['task']['n_rois'], condition=r['task']['condition'],
            seed=r['task']['seed'], subject=r['subject'], revision=r['revision'],
            mean_r=r['score']['mean_r'], unique_r=r['score']['unique_timepoint_mean_r'],
            n_windows=r['score']['n_windows'], n_unique_timepoints=r['score']['n_unique_timepoints']))
    folds = pd.DataFrame(rows)
    validate_main_grid([main_key(r, r['subject']) for r in rows], ref.SUBJECTS, ref.MAIN_CONDITIONS)
    seeds = ref._mean(folds, ['n_rois', 'condition', 'seed'], ref.METRICS)
    subjects = ref._mean(folds, ['n_rois', 'condition', 'subject'], ref.METRICS)
    summary = []
    for roi, condition in ref.MAIN_CONDITIONS:
        sm = seeds[(seeds.n_rois == roi) & (seeds.condition == condition)]
        pm = subjects[(subjects.n_rois == roi) & (subjects.condition == condition)]
        for metric in ref.METRICS:
            values = pm[metric].to_numpy()
            half = stats.t.ppf(.975, len(values) - 1) * stats.sem(values)
            summary.append(dict(n_rois=roi, condition=condition, metric=metric, mean=float(sm[metric].mean()),
                sd_seeds=float(sm[metric].std()), sd_subjects=float(values.std(ddof=1)),
                ci_low=float(values.mean()-half), ci_high=float(values.mean()+half), n_subjects=30, n_seeds=10))
    indexed = subjects.set_index(['n_rois', 'condition', 'subject']).sort_index()
    contrasts = []
    for label, a, b in ref._main_comparisons():
        for metric in ref.METRICS:
            values = ref.paired_stats(indexed.loc[a][metric], indexed.loc[b][metric])
            values['p_uncorrected'] = values.pop('p_raw')
            values['subjects_a_greater'] = values.pop('subjects_positive')
            contrasts.append(dict(comparison=label, metric=metric, a=f'{a[0]}:{a[1]}', b=f'{b[0]}:{b[1]}', **values))
    tables = dict(fold_metrics=folds, seed_metrics=seeds, subject_metrics=subjects,
                  condition_summary=pd.DataFrame(summary), paired_comparisons=pd.DataFrame(contrasts))
    for name, frame in tables.items():
        frame.to_csv(output / (name + '.csv'), index=False)
    ref.verify_main(output)
    return {name + '.csv': digest(output / (name + '.csv')) for name in tables}


def paired(a, b, np, stats):
    d = a - b
    sd = float(d.std(ddof=1))
    require(len(d) == 30 and sd > 0 and np.isfinite(d).all(), 'Undefined participant-paired statistic')
    delta, se = float(d.mean()), sd / np.sqrt(30)
    t = delta / se
    margin = float(stats.t.ppf(.975, 29) * se)
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), delta=delta, t=float(t), df=29,
                p_uncorrected=float(2 * stats.t.sf(abs(t), 29)), ci_low=delta-margin, ci_high=delta+margin,
                dz=delta/sd, subjects_a_greater=int((d > 0).sum()))


def aggregate(main, reference_rows, definitions, subjects, np, stats):
    frozen = {}
    for row in reference_rows:
        key = main_key(row, row['subject'])
        require(key not in frozen, 'Duplicate frozen reference fold')
        frozen[key] = row
    require(set(main) == set(frozen) and len(main) == 6300, 'Replay/frozen ten-seed identities differ')
    conditions = validate_main_grid(main, subjects)
    participant_rows, vectors = [], {}
    for key, row in main.items():
        require(row['revision'] == frozen[key]['revision'], 'Frozen activation revision differs')
        for label, metric in METRIC_NAMES.items():
            close(row['saved_score'][metric], float(frozen[key][label]), 'Frozen score CSV', np)
    for roi, condition in conditions:
        for label, metric in METRIC_NAMES.items():
            new = np.array([np.mean([main[(roi, condition, s, p)]['score'][metric] for s in SEEDS]) for p in subjects])
            old = np.array([np.mean([float(frozen[(roi, condition, s, p)][label]) for s in SEEDS]) for p in subjects])
            vectors[(f'{roi}:{condition}', label)] = new, old
            participant_rows.extend(dict(n_rois=roi, condition=condition, metric=label, subject=p,
                                         replay=float(n), frozen=float(o), delta=float(n-o), seeds=10)
                                    for p, n, o in zip(subjects, new, old))
    contrasts = []
    for definition in definitions:
        a, b, metric = definition['a'], definition['b'], definition['metric']
        replay = paired(vectors[(a, metric)][0], vectors[(b, metric)][0], np, stats)
        original = paired(vectors[(a, metric)][1], vectors[(b, metric)][1], np, stats)
        for key, value in original.items():
            close(value, float(definition[key]), 'Archived paired statistic ' + key, np)
        contrasts.append(dict(comparison=definition['comparison'], metric=metric, a=a, b=b,
            replay=replay, frozen_ten_seeds=original, delta_change=replay['delta']-original['delta'],
            p_change=replay['p_uncorrected']-original['p_uncorrected'],
            sign_changed=bool(np.sign(replay['delta']) != np.sign(original['delta'])),
            nominal_005_decision_changed=(replay['p_uncorrected'] < .05) != (original['p_uncorrected'] < .05)))
    return participant_rows, contrasts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--coverage', action='store_true', help='Pilot: one fold per ROI/condition/activation revision')
    args = parser.parse_args(argv)
    pack = pack_from_args(args, 'main')
    output = fresh_output(args.output, pack.root, args.bundle, pack.inventory)
    context = bundle_context(args.bundle)
    rows, expected = inventory_rows(pack, context, args.allow_partial)
    selected = rows
    if args.coverage:
        variants = {}
        for row in rows:
            meta = row['metadata']
            identity = (meta['task']['n_rois'], meta['task']['condition'], meta.get('training_revision', 'original_relu'))
            variants.setdefault(identity, row)
        selected = list(variants.values())
    if args.max_folds:
        selected = selected[:args.max_folds]
    configure_threads(args.threads)
    import torch
    from .metrics import metrics_from_arrays
    from .replay_routes import compare_arrays
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='RUNNING', neural_training=False, selected_folds=len(selected),
                   expected_folds=len(expected), available_folds=len(rows), all_6300_replayed=False,
                   device='cpu', dtype='float32', batch_size=128, tolerances=TOLERANCES,
                   inventory_sha256=pack.sha256, python=platform.python_version(), torch=torch.__version__, results=[])
    receipt['selection'] = 'variant_coverage' if args.coverage else 'explicit_limit' if args.max_folds else 'inventory'
    write_json(output / 'status.json', receipt)
    try:
        for row in selected:
            started = time.monotonic()
            folder, metadata = row['folder'], row['metadata']
            model, _, key, indices, loaded = checked_model(pack, folder, context)
            require(loaded == metadata, 'Inventory metadata changed')
            subject = metadata['test_subject']
            ids, arrays = context['splits'][subject]['test'], context['arrays']
            target = np.asarray(arrays['targets'][ids])[..., indices]
            with np.load(pack.check(folder + '/predictions.npz'), allow_pickle=False) as saved:
                require(np.array_equal(saved['window_ids'], ids) and np.array_equal(saved['targets'], target),
                        'Saved labels or test IDs differ')
                original = saved['predictions'].copy()
            predictions = []
            with torch.inference_mode():
                for begin in range(0, len(ids), 128):
                    x = torch.from_numpy(np.array(arrays['fmri421'][ids[begin:begin+128], :, :metadata['task']['n_rois']], copy=True))
                    predictions.append(model(x)[key].float().numpy())
            prediction = np.concatenate(predictions)
            result = compare_arrays(prediction, original, target, ids, arrays, metadata['metrics'], metrics_from_arrays, np)
            # Main's predeclared denominator uses the archived array's native SD.
            scaled = result['prediction_rmse'] / max(float(original.std()), 1e-12)
            result['prediction_rmse_per_saved_sd'] = scaled
            result['numeric_tolerance_pass'] = (all(abs(d) <= 1e-4 for d in result['score_deltas'].values())
                and all(max(abs(d) for d in ds) <= 5e-4 for ds in result['item_deltas'].values()) and scaled <= .005)
            result.update(task=metadata['task'], subject=subject, revision=metadata.get('training_revision', 'original_relu'),
                          source=folder, source_sha256={n: pack.data['files'][folder + '/' + n]['sha256']
                          for n in ('complete.json', 'best_model.pt', 'predictions.npz')}, seconds=time.monotonic()-started)
            dest = output / metadata['task']['task_id'] / subject
            dest.mkdir(parents=True)
            np.savez_compressed(dest / 'predictions.npz', predictions=prediction, targets=target, window_ids=ids)
            write_json(dest / 'comparison.json', result)
            receipt['results'].append(result)
            write_json(output / 'status.json', receipt)
            print(json.dumps(dict(done=len(receipt['results']), selected=len(selected), pass_tolerance=result['numeric_tolerance_pass'])), flush=True)
            del model
        complete = {main_key(r['task'], r['subject']) for r in receipt['results']} == expected
        if complete:
            from scipy import stats
            refs = {}
            for name, sha in REFERENCE_HASHES.items():
                with pack.check(name, sha).open(newline='') as stream:
                    refs[name] = list(csv.DictReader(stream))
            definitions = refs['references/paired_comparisons.csv']
            require(len(definitions) == len({(r['comparison'], r['metric'], r['a'], r['b']) for r in definitions}) == 44,
                    'Require preserved 44 contrast identities')
            participants, contrasts = aggregate({main_key(r['task'], r['subject']): r for r in receipt['results']},
                refs['references/fold_metrics.csv'], definitions, context['subjects'], np, stats)
            write_json(output / 'participant_means.json', participants)
            write_json(output / 'paired_44.json', contrasts)
            receipt['fresh_summary_sha256'] = write_main_summaries(receipt['results'], output)
        pack.unchanged()
        unchanged_inputs(context)
        receipt.update(all_6300_replayed=complete, inputs_unchanged=True,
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
