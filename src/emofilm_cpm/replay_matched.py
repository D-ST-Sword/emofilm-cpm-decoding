"""Replay frozen C/S/CS encoders and heads, with no fitting or archive writes."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import _matched_definitions as common
from .replay_main import (ArtifactPack, add_arguments, bundle_context, checked_model, configure_threads,
    digest, export_record, fresh_output, local_path, pack_from_args, read_json, require, unchanged_inputs)

CONTRACT_SHA = 'ba091a83f63286e27c42638017ecf465c2a5f94247b0a932dead455d3bf45c6d'
COMMON_SHA = '06fe2eb009b7f27ee25c0acfab1f66c3cf6a97bf9d5f2000b61537df2f38a41f'


def checked_record(folder, contract, pack, required):
    relative = Path(folder).relative_to(pack.root).as_posix()
    record = pack.json(relative + '/complete.json')
    require(record['contract_sha256'] == contract, 'Mismatched experiment contract')
    for name in required:
        pack.check(relative + '/' + name, record['files'][name])
    return record


def list_files(source):
    """Return only consumed original matched files, including all record metadata."""
    source = Path(source)
    seal = read_json(source / 'seal.json')
    require(digest(source / 'seal.json') == CONTRACT_SHA and seal['files']['common.py'] == COMMON_SHA,
            'Unreviewed matched contract')
    for name in ('manifest.json', 'protocol.json'):
        require(digest(source / name) == seal['files'][name], 'Changed sealed matched input')
    files = {'seal.json', 'manifest.json', 'protocol.json'}
    for row in read_json(source / 'manifest.json')['sources']:
        files.update(row['source_path'] + '/' + name for name in ('complete.json', 'best_model.pt'))
        suffix = f"seed{row['seed']}/{row['subject']}"
        features, results = 'features/' + suffix, 'results/' + suffix
        files.update(features + '/' + name for name in ('complete.json', 'test.npz', 'validation.npz'))
        files.update(results + '/' + name for name in ('complete.json', 'predictions.npz', 'scores.json'))
        record = read_json(local_path(source, results + '/complete.json'))
        for folder in record['head_paths'].values():
            files.update(folder + '/' + name for name in ('complete.json', 'model.pt', 'scaler.npz'))
    for name in files:
        require(local_path(source, name).is_file(), 'Missing matched delivery input: ' + name)
    return sorted(files)


def export_inventory(source):
    return {'files': [export_record(Path(source) / name, name) for name in list_files(source)]}


def infer(model, x):
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(np.array(x[i:i+128], dtype=np.float32, copy=True))).numpy()
                               for i in range(0, len(x), 128)])


def compare(p, saved):
    delta = p.astype(float) - saved
    return {'max_abs': float(np.max(np.abs(delta))),
            'rmse_per_saved_sd': float(np.sqrt(np.mean(delta**2)) / max(saved.std(), 1e-12))}


def current_subcortical(cached, arrays, ids, regenerated=False):
    current = arrays['fmri421'][ids, :, 400:421]
    require(np.array_equal(cached['window_ids'], ids)
            and np.array_equal(cached['y'], arrays['targets'][ids, :, 25:32])
            and cached['S'].shape == current.shape
            and cached['S'].dtype == current.dtype
            and np.isfinite(current).all() and np.isfinite(cached['S']).all()
            and (np.allclose(cached['S'], current, atol=1e-5, rtol=0) if regenerated
                 else np.array_equal(cached['S'], current)),
            'Cached features/labels/IDs mismatch')
    return current


def write_matched_summaries(frame, output):
    """Preserve the original participant bootstrap and two-contrast Holm family."""
    from itertools import product
    from . import reference as ref
    modes = ('saved_arrays', 'head_replay', 'full_chain')
    require(set(frame['mode']) == set(modes), 'Incomplete matched replay modes')
    hashes = {}
    bootstrap = np.random.default_rng(20261020).integers(0, 30, size=(20000, 30))
    for mode in modes:
        folds = frame[frame['mode'] == mode].drop(columns='mode').copy()
        keys = ['seed', 'subject', 'arm', 'definition']
        ref._keys(folds, keys, product(ref.MATCHED_SEEDS, ref.SUBJECTS, ref.ARMS, ref.DEFINITIONS), mode)
        subjects = ref._mean(folds, ['subject', 'arm', 'definition'], ref.MATCHED_METRICS)
        summary, contrasts, seeds = [], [], []
        for definition in ref.DEFINITIONS:
            part = subjects[subjects.definition == definition]
            for arm in ref.ARMS:
                group = part[part.arm == arm]
                row = dict(definition=definition, arm=arm, n_subjects=30, n_seeds=4)
                for metric in ref.MATCHED_METRICS:
                    row[metric + '_mean'] = float(group[metric].mean())
                    row[metric + '_sd'] = float(group[metric].std())
                summary.append(row)
            wide = part.pivot(index='subject', columns='arm', values='r').reindex(ref.SUBJECTS)
            paired = ref.paired_stats(wide.CS, wide.C)
            interval = np.quantile((wide.CS - wide.C).to_numpy()[bootstrap].mean(1), [.025, .975])
            contrasts.append(dict(definition=definition, contrast='CS-C', delta_r=paired['delta'],
                ci95_low=float(interval[0]), ci95_high=float(interval[1]), paired_t=paired['t'],
                paired_p_two_sided=paired['p_raw'], subjects_positive=paired['subjects_positive'], n_subjects=30))
        for seed, definition in product(ref.MATCHED_SEEDS, ref.DEFINITIONS):
            part = folds[(folds.seed == seed) & (folds.definition == definition)]
            means = {arm: float(part[part.arm == arm].r.mean()) for arm in ref.ARMS}
            seeds.append(dict(seed=seed, definition=definition, **means, delta_CS_minus_C=means['CS'] - means['C']))
        contrasts = pd.DataFrame(contrasts)
        contrasts['holm_p_two_contrasts'] = ref.holm(contrasts.paired_p_two_sided)
        tables = dict(seed_subject_scores=folds, participant_seed_averages=subjects,
                      summary=pd.DataFrame(summary), seed_means=pd.DataFrame(seeds), paired_contrasts=contrasts)
        destination = output / mode
        destination.mkdir(exist_ok=False)
        for name, table in tables.items():
            path = destination / (name + '.csv')
            table.to_csv(path, index=False)
            hashes[mode + '/' + path.name] = digest(path)
        ref.verify_matched_temporal(destination)
    return hashes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    add_arguments(ap)
    args = ap.parse_args(argv)
    pack = pack_from_args(args, 'matched')
    args.source = pack.root
    args.output = fresh_output(args.output, pack.root, args.bundle, pack.inventory)
    configure_threads(args.threads)
    context = bundle_context(args.bundle)
    seal = pack.json('seal.json', CONTRACT_SHA)
    require(seal['files']['common.py'] == COMMON_SHA, 'Unreviewed common source fingerprint')
    for name in ['manifest.json', 'protocol.json']:
        pack.check(name, seal['files'][name])
    contract = CONTRACT_SHA
    cfg = read_json(pack.check('protocol.json'))
    manifest = read_json(pack.check('manifest.json'))
    identities = [(r['seed'], r['subject']) for r in manifest['sources']]
    require(len(identities) == len(set(identities)) == 120
            and set(identities) == {(s, p) for s in range(4) for p in context['subjects']},
            'Not exact initial4 x canonical30 matched folds')
    for row in manifest['sources']:
        require(row['fold'] == context['folds'][row['subject']], 'Changed matched fold contract')
    release = context['release']
    arrays = context['arrays']
    runs = list(csv.DictReader((args.bundle / 'manifests/runs.csv').open()))
    films = np.asarray([r['film'] for r in runs])
    selected = manifest['sources'][:args.max_folds] if args.max_folds else manifest['sources']
    args.output.mkdir(parents=True)
    receipt = {'status': 'RUNNING', 'expected_folds': 120, 'selected_folds': len(selected),
               'neural_training': False, 'source_contract_sha256': contract,
               'dtype': 'CPU float32', 'tolerances': {'mean_r_absolute': 1e-4, 'rmse_per_saved_sd': .005},
               'results': [], 'inventory_sha256': pack.sha256,
               'calibration': 'original validation features and saved scalers; current test C and S'}
    score_rows = []
    (args.output / 'status.json').write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        for row in selected:
            started = time.monotonic()
            source = local_path(args.source, row['source_path'])
            if digest(pack.check(row['source_path'] + '/best_model.pt', row['checkpoint_sha256'])) != row['checkpoint_sha256']:
                raise ValueError('Encoder checkpoint mismatch')
            record_dir = args.source / 'results' / f"seed{row['seed']}" / row['subject']
            record = checked_record(record_dir, contract, pack, ('predictions.npz', 'scores.json'))
            if (record['seed'] != row['seed'] or record['subject'] != row['subject']
                    or record['source_checkpoint_sha256'] != row['checkpoint_sha256']):
                raise ValueError('Result provenance does not match source manifest')
            features_dir = args.source / 'features' / f"seed{row['seed']}" / row['subject']
            feature_record = checked_record(features_dir, contract, pack, ('test.npz', 'validation.npz'))
            require(feature_record['source_checkpoint_sha256'] == row['checkpoint_sha256']
                    and feature_record['source_revision'] == row['revision']
                    and feature_record['no_encoder_training'] is True, 'Cached feature provenance differs')
            ids = {}
            for split in ['train', 'validation', 'test']:
                part = row['fold'][split]
                if digest(args.bundle / part['path']) != part['sha256']:
                    raise ValueError('Fold index mismatch')
                ids[split] = np.load(args.bundle / part['path'])
            subjects = [set(arrays['subject_code'][ids[s]].tolist()) for s in ids]
            if any(subjects[a] & subjects[b] for a, b in [(0,1),(0,2),(1,2)]):
                raise ValueError('Subject leakage')
            with np.load(features_dir / 'test.npz') as z:
                cached = {key: z[key].copy() for key in z.files}
            with np.load(features_dir / 'validation.npz') as z:
                calibration = {key: z[key].copy() for key in z.files}
            regenerated = context['prepared_version'] == 2
            s = current_subcortical(cached, arrays, ids['test'], regenerated=regenerated)
            current_subcortical(calibration, arrays, ids['validation'], regenerated=regenerated)
            model, _, _, _, metadata = checked_model(pack, row['source_path'], context)
            require(metadata['task']['seed'] == row['seed'] and metadata['test_subject'] == row['subject']
                    and metadata['task']['n_rois'] == 400
                    and metadata.get('training_revision', 'original_relu') == row['revision'], 'Source encoder identity differs')
            if metadata['task']['condition'] != 'without_feeling' or 'feeling' in model.heads:
                raise ValueError('Source encoder includes Feeling supervision')
            model.requires_grad_(False)
            features = []
            with torch.inference_mode():
                for offset in range(0, len(ids['test']), 128):
                    x = torch.from_numpy(np.array(arrays['fmri421'][ids['test'][offset:offset+128], :, :400], copy=True))
                    features.append(model(x)['features'].numpy())
            del model
            c = np.concatenate(features)
            feature_difference = compare(c, cached['C'])
            with np.load(record_dir / 'predictions.npz') as z:
                original = z['predictions'].copy()
                if (not np.array_equal(z['window_ids'], ids['test'])
                        or not np.array_equal(z['targets'], cached['y'])
                        or list(z['arms']) != cfg['arms']):
                    raise ValueError('Saved result coordinate mismatch')
            original_scores = json.loads((record_dir / 'scores.json').read_text())
            result = {'seed': row['seed'], 'subject': row['subject'], 'features': feature_difference, 'arms': {}}
            outputs = []
            for ai, arm in enumerate(cfg['arms']):
                folder = local_path(args.source, record['head_paths'][arm])
                head_record = checked_record(folder, contract, pack, ('model.pt', 'scaler.npz'))
                expected_checkpoint = None if arm == 'S' else row['checkpoint_sha256']
                if (head_record['provenance']['calibration_subject'] != row['calibration_subject']
                        or head_record['provenance']['source_checkpoint_sha256'] != expected_checkpoint
                        or head_record['arm'] != arm or head_record['seed'] != row['seed']
                        or any(head_record['provenance']['calibration_fold'][k] != row['fold']['validation'][k]
                               for k in ('sha256', 'n_windows'))
                        or head_record['n_calibration_windows'] != len(ids['validation'])):
                    raise ValueError('Readout fitted to wrong subject')
                x_saved = cached[arm] if arm != 'CS' else np.concatenate([cached['C'], cached['S']], axis=-1)
                x_new = c if arm == 'C' else s if arm == 'S' else np.concatenate([c, s], axis=-1)
                x_cal = calibration[arm] if arm != 'CS' else np.concatenate([calibration['C'], calibration['S']], axis=-1)
                with np.load(folder / 'scaler.npz') as z:
                    mean, scale = z['mean'].copy(), z['scale'].copy()
                    if not np.array_equal(z['calibration_window_ids'], ids['validation']):
                        raise ValueError('Readout calibration split mismatch')
                emean, escale = common.standardize_fit(x_cal)
                if not np.array_equal(mean, emean) or not np.array_equal(scale, escale):
                    raise ValueError('Scaler cannot be reconstructed from calibration set')
                head = common.TemporalReadout(x_new.shape[-1], cfg['training'], row['seed'], arm)
                state = torch.load(pack.check(record['head_paths'][arm] + '/model.pt', head_record['files']['model.pt']),
                                   map_location='cpu', weights_only=True)
                require(all(torch.is_tensor(v) and v.dtype == torch.float32 and torch.isfinite(v).all().item()
                            for v in state.values()), 'Nonfinite/non-FP32 readout')
                head.load_state_dict(state, strict=True)
                p_saved_input = infer(head, (x_saved - mean) / scale)
                p_full = infer(head, (x_new - mean) / scale)
                outputs.append(p_full)
                arm_result = {'head_from_saved_features': compare(p_saved_input, original[ai]),
                              'full_chain': compare(p_full, original[ai]), 'scores': {}}
                for label, pred in [('saved_arrays', original[ai]), ('head_replay', p_saved_input), ('full_chain', p_full)]:
                    scores, _, _, _, _ = common.score(pred, cached['y'], ids['test'], arrays['run_index'], arrays['start_tr'], films)
                    arm_result['scores'][label] = scores
                    for definition, values in scores.items():
                        if label == 'saved_arrays' and any(abs(values[m] - original_scores[arm][definition][m]) > 1e-10
                                                           for m in ['r', 'mse', 'pooled_unique_r', 'flattened_window_r']):
                            raise ValueError('Recomputed saved score differs from archived score')
                        score_rows.append({'seed':row['seed'], 'subject':row['subject'], 'arm':arm,
                                           'definition':definition, 'mode':label, **values})
                errors = [abs(arm_result['scores'][mode][d]['r'] - original_scores[arm][d]['r'])
                          for mode in ['head_replay','full_chain'] for d in ['Feeling4','Feeling7']]
                arm_result['pass'] = (max(errors) <= 1e-4 and arm_result['full_chain']['rmse_per_saved_sd'] <= .005
                                      and arm_result['head_from_saved_features']['rmse_per_saved_sd'] <= .005)
                result['arms'][arm] = arm_result
                del head
            result['pass'] = feature_difference['rmse_per_saved_sd'] <= .005 and all(r['pass'] for r in result['arms'].values())
            result['seconds'] = time.monotonic() - started
            dest = args.output / f"seed{row['seed']}" / row['subject']
            dest.mkdir(parents=True)
            np.savez_compressed(dest / 'predictions.npz', predictions=np.stack(outputs), targets=cached['y'], window_ids=ids['test'])
            (dest / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
            receipt['results'].append(result)
            (args.output / 'status.json').write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps({'done':len(receipt['results']), 'total':len(selected), 'seed':row['seed'],
                              'subject':row['subject'], 'pass':result['pass']}), flush=True)
        frame = pd.DataFrame(score_rows)
        frame.to_csv(args.output / 'seed_subject_scores.csv', index=False)
        if len(selected) == 120:
            receipt['summary_sha256'] = write_matched_summaries(frame, args.output)
        pack.unchanged()
        unchanged_inputs(context)
        receipt['all120_replayed'] = len(selected) == 120
        receipt['inputs_unchanged'] = True
        receipt['status'] = ('NUMERICAL_REPLAY_PASS' if len(selected) == 120 else 'PARTIAL_NUMERICAL_REPLAY_PASS') if all(r['pass'] for r in receipt['results']) else 'DIFFERENCES_REQUIRE_REVIEW'
        (args.output / 'status.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(receipt['status'])
        return 0 if all(r['pass'] for r in receipt['results']) else 1

    except BaseException as exc:
        receipt.update(status='FAILED', error=str(exc), error_type=type(exc).__name__)
        (args.output / 'status.json').write_text(json.dumps(receipt, indent=2) + '\n')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
