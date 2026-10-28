"""Prepare the study's 399 runs from the released MNI BOLD derivatives."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .artifacts import digest, relative_name, verify_tree

REGISTRY_SHA256 = 'f32aab2ced3314c44b64931af1e35039b429e74949c24740374731d19172b230'


def registry():
    raw = files('emofilm_cpm').joinpath('upstream_inputs.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != REGISTRY_SHA256:
        raise ValueError('Upstream inventory differs from this release')
    record = json.loads(raw)
    runs = record['runs']
    if (record['version'] != 1 or len(runs) != 399
            or len({r['run_id'] for r in runs}) != 399
            or len({(r['subject'], r['session'], r['film']) for r in runs}) != 399
            or len({r['subject'] for r in runs}) != 30
            or len({r['film'] for r in runs}) != 14
            or len(record['roi_labels']) != 421 or len(record['columns']) != 50):
        raise ValueError('Invalid upstream inventory')
    return record


def source_path(root, spec):
    relative_name(spec['path'])
    path = Path(root) / spec['path']
    # Official git-annex checkouts use symlinks; identity is bound to content.
    if (not path.is_file() or ('bytes' in spec and path.stat().st_size != spec['bytes'])
            or digest(path) != spec['sha256']):
        raise ValueError('Source checksum mismatch: ' + spec['path'])
    return path


@contextmanager
def output_directory(destination, *inputs):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Output already exists; choose a new directory')
    for source in inputs:
        if source is not None:
            source = Path(source).resolve()
            if destination.is_relative_to(source) or source.is_relative_to(destination):
                raise ValueError('Input and output paths overlap')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-', dir=destination.parent))
    try:
        yield temporary
        if destination.exists():
            raise FileExistsError('Output appeared during preparation')
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + '\n')


def verify_sources(bids, annotations, spec):
    from .upstream_clocks import verify_recovered_clocks, _event_timing
    from .upstream_prepare import load_ratings

    ratings = {}
    for film, entry in spec['ratings'].items():
        ratings[film] = load_ratings(source_path(annotations, entry['values']),
                                     source_path(annotations, entry['sidecar']), spec['columns'])
    for row in spec['runs']:
        if 'events' in row:
            path = source_path(bids, row['events'])
            _event_timing(path.read_bytes(), (row['onset'], row['duration']))
    recovered = verify_recovered_clocks(bids, spec)
    return ratings, recovered


def extract(bids, atlases, output, run_id=None):
    from .upstream_roi import extract_run

    spec = registry()
    rows = [r for r in spec['runs'] if run_id is None or r['run_id'] == run_id]
    if not rows:
        raise ValueError('Unknown run identifier')
    maps = {key: source_path(atlases, value) for key, value in spec['atlases'].items()}
    with output_directory(output, bids, atlases) as root:
        records = []
        for row in rows:
            bold = source_path(bids, row['bold'])
            values = extract_run(bold, maps, row['n_volumes'])
            name = f"{row['subject']}_{row['session']}_task-{row['film']}.npz"
            np.savez_compressed(root / name, fmri=values, roi_labels=np.array(spec['roi_labels']))
            records.append(dict(run_id=row['run_id'], path=name, sha256=digest(root / name),
                                bold_sha256=row['bold']['sha256']))
            print('Extracted ' + row['run_id'], flush=True)
        write_json(root / 'roi_manifest.json', dict(upstream_registry_sha256=REGISTRY_SHA256,
                                                   runs=records))


def roi_sources(folder, spec):
    manifest = json.loads((Path(folder) / 'roi_manifest.json').read_text())
    rows = manifest['runs']
    if (manifest['upstream_registry_sha256'] != REGISTRY_SHA256 or len(rows) != 399
            or [r['run_id'] for r in rows] != [r['run_id'] for r in spec['runs']]):
        raise ValueError('Require the ordered 399-run ROI extraction for this release')
    for entry, row in zip(rows, spec['runs']):
        if entry['bold_sha256'] != row['bold']['sha256']:
            raise ValueError('ROI source version mismatch')
        path = source_path(folder, entry)
        with np.load(path, allow_pickle=False) as data:
            if data['roi_labels'].tolist() != spec['roi_labels']:
                raise ValueError('ROI label order mismatch')
            yield data['fmri']


def frozen_rois(prepared, spec):
    verify_tree(prepared, group='prepared')
    for row in spec['runs']:
        with np.load(Path(prepared) / row['data'], allow_pickle=False) as data:
            values = data['fmri']
            actual = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            if actual != row['fmri_sha256']:
                raise ValueError('Frozen ROI values differ from the upstream inventory')
            yield values


def prepare(bids, annotations, output, *, roi_dir=None, prepared=None, compare=False):
    from .upstream_prepare import build_run, build_windows

    if (roi_dir is None) == (prepared is None) or (compare and prepared is None):
        raise ValueError('Choose ROI extraction or the frozen prepared pack')
    spec = registry()
    ratings, recovered = verify_sources(bids, annotations, spec)
    arrays = frozen_rois(prepared, spec) if prepared is not None else roi_sources(roi_dir, spec)
    with output_directory(output, bids, annotations, roi_dir, prepared) as root:
        (root / 'data/runs').mkdir(parents=True)
        rows, comparisons = [], []
        for i, (row, fmri) in enumerate(zip(spec['runs'], arrays)):
            values, times = ratings[row['film']]
            result = build_run(fmri, row['onset'], row['duration'], values, times)
            counts = dict(annotation_n=int(result['annotation_valid'].sum()),
                          spatial_n=int(result['spatial_valid'].sum()),
                          decoding_n=int(result['decoder_valid'].sum()),
                          n_windows=len(result['window_starts']))
            if counts != row['counts'] or len(fmri) != row['n_volumes']:
                raise ValueError('Run sample counts differ: ' + row['run_id'])
            np.savez_compressed(root / row['data'], **result)
            rows.append(dict(run_id=row['run_id'], dataset_row=i, subject=row['subject'],
                             session=row['session'], film=row['film'], n_volumes=len(fmri),
                             tr=1.3, movie_onset=row['onset'], movie_duration=row['duration'],
                             data=row['data'], **counts))
            if compare:
                with np.load(Path(prepared) / row['data'], allow_pickle=False) as reference:
                    comparisons.append(compare_run(result, reference, row['run_id']))
            if (i + 1) % 25 == 0:
                print(f'Prepared {i + 1}/399 runs', flush=True)
        if len(rows) != 399:
            raise ValueError('Preparation did not produce all 399 runs')
        (root / 'manifests').mkdir(exist_ok=True)
        with (root / 'manifests/runs.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(root / 'manifests/columns.json', spec['columns'])
        write_json(root / 'config/upstream_protocol.json', spec['protocol'])
        write_json(root / 'reports/clocks.json', recovered)
        build_windows(root, rows)
        report = dict(upstream_registry_sha256=REGISTRY_SHA256, runs=len(rows),
                      annotation_samples=sum(r['annotation_n'] for r in rows),
                      spatial_samples=sum(r['spatial_n'] for r in rows),
                      decoder_samples=sum(r['decoding_n'] for r in rows),
                      windows=sum(r['n_windows'] for r in rows),
                      roi_source='frozen_prepared' if prepared is not None else 'extracted_bold')
        if compare:
            report['run_comparisons'] = comparisons
            report['window_comparison'] = compare_windows(root, Path(prepared))
        write_json(root / 'reports/preparation.json', report)
    return {k: v for k, v in report.items() if k != 'run_comparisons'}


def compare_run(actual, expected, run_id):
    if set(actual) != set(expected.files):
        raise ValueError('Run fields differ: ' + run_id)
    errors = {}
    for key, value in actual.items():
        other = expected[key]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError('Run shape or dtype differs: ' + run_id + '/' + key)
        tolerance = 1e-6 if key in ('hrf', 'hrf_filtered') else 0
        if not np.allclose(value, other, rtol=0, atol=tolerance, equal_nan=True):
            raise ValueError('Run values differ: ' + run_id + '/' + key)
        if np.issubdtype(value.dtype, np.floating):
            finite = np.isfinite(value) & np.isfinite(other)
            errors[key] = float(np.max(np.abs(value[finite] - other[finite]), initial=0))
    return dict(run_id=run_id, maximum_absolute_difference=errors)


def compare_windows(actual, expected):
    names = ('fmri421', 'targets', 'subject_code', 'run_index', 'start_tr')
    for name in names:
        a = np.load(actual / f'data/windows/{name}.npy', mmap_mode='r')
        b = np.load(expected / f'data/windows/{name}.npy', mmap_mode='r')
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('Window array shape or dtype differs: ' + name)
        for start in range(0, len(a), 256):
            if not np.array_equal(a[start:start+256], b[start:start+256]):
                raise ValueError('Window array differs: ' + name)
    fold_files = sorted((actual / 'manifests/fold_indices').glob('*.npy'))
    if len(fold_files) != 90:
        raise ValueError('Expected 30 folds with three splits each')
    for path in fold_files:
        if digest(path) != digest(expected / 'manifests/fold_indices' / path.name):
            raise ValueError('Fold indices differ: ' + path.name)
    for name in ('folds.json', 'window_index.json'):
        if json.loads((actual / 'manifests' / name).read_text()) != json.loads((expected / 'manifests' / name).read_text()):
            raise ValueError('Fold or window identities differ: ' + name)
    return dict(arrays_equal=list(names), fold_index_files_equal=len(fold_files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    roi = commands.add_parser('extract')
    roi.add_argument('--bids', type=Path, required=True)
    roi.add_argument('--atlases', type=Path, required=True)
    roi.add_argument('--output', type=Path, required=True)
    roi.add_argument('--run-id')
    for name in ('prepare', 'regress'):
        command = commands.add_parser(name)
        command.add_argument('--bids', type=Path, required=True)
        command.add_argument('--annotations', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        sources = command.add_mutually_exclusive_group(required=True)
        sources.add_argument('--prepared', type=Path)
        if name == 'prepare':
            sources.add_argument('--roi-dir', type=Path)
    args = parser.parse_args()
    if args.command == 'extract':
        extract(args.bids, args.atlases, args.output, args.run_id)
    else:
        report = prepare(args.bids, args.annotations, args.output,
                         prepared=args.prepared, roi_dir=getattr(args, 'roi_dir', None),
                         compare=args.command == 'regress')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
