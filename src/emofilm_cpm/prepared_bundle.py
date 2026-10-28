"""Assemble and authenticate regenerated study inputs for checkpoint replay."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .artifacts import checked_path, digest, read_manifest, verify, verify_tree
from .upstream import REGISTRY_SHA256, output_directory, registry, write_json

KIND = 'regenerated-prepared-v1'
REFERENCE = 'reference'
RELEASE = 'manifests/release_sha256.json'
WINDOWS = ('fmri421', 'targets', 'subject_code', 'run_index', 'start_tr')
TOLERANCES = {'fmri': 1e-5, 'hrf': 1e-6, 'hrf_filtered': 1e-6}


def record(root, name):
    path = checked_path(root, name)
    return dict(path=name, bytes=path.stat().st_size, sha256=digest(path))


def changed_names(spec):
    return {row['data'] for row in spec['runs']} | {
        'data/windows/fmri421.npy', RELEASE}


def compare_fields(actual, expected, run_id):
    from .upstream_prepare import validate_run
    validate_run(actual)
    if set(actual) != set(expected.files):
        raise ValueError('Run field mismatch: ' + run_id)
    errors = {}
    for name, value in actual.items():
        ref = expected[name]
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError('Run shape/dtype mismatch: ' + run_id + '/' + name)
        atol = TOLERANCES.get(name, 0.)
        if not np.allclose(value, ref, rtol=0, atol=atol, equal_nan=True):
            raise ValueError('Regenerated run differs from release: ' + run_id + '/' + name)
        if value.dtype.kind == 'f':
            mask = np.isfinite(value) & np.isfinite(ref)
            errors[name] = float(np.max(np.abs(value[mask] - ref[mask]), initial=0))
    return errors


def check_arrays(root, reference, spec):
    arrays = {n: np.load(checked_path(root, f'data/windows/{n}.npy'),
                         mmap_mode='r', allow_pickle=False) for n in WINDOWS}
    subjects = sorted({r['subject'] for r in spec['runs']})
    n = sum(r['counts']['n_windows'] for r in spec['runs'])
    shapes = {'fmri421': (n, 20, 421), 'targets': (n, 20, 50)}
    dtypes = {'fmri421': 'float32', 'targets': 'float32',
              'subject_code': 'int16', 'run_index': 'int16', 'start_tr': 'int32'}
    for name, array in arrays.items():
        if array.shape != shapes.get(name, (n,)) or array.dtype != np.dtype(dtypes[name]):
            raise ValueError('Window shape/dtype mismatch: ' + name)
    offset, maximum = 0, {}
    for ri, row in enumerate(spec['runs']):
        with np.load(checked_path(root, row['data']), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError('Duplicate run fields')
            fields = {k: archive[k] for k in archive.files}
        with np.load(checked_path(reference, row['data']), allow_pickle=False) as expected:
            errors = compare_fields(fields, expected, row['run_id'])
        for name, value in errors.items():
            maximum[name] = max(maximum.get(name, 0.), value)
        starts = fields['window_starts']
        if len(starts) != row['counts']['n_windows'] or len(fields['fmri']) != row['n_volumes']:
            raise ValueError('Run counts differ from release')
        stop = offset + len(starts)
        indices = starts[:, None] + np.arange(20)
        expected = dict(fmri421=fields['fmri'][indices], targets=fields['decoder_target'][indices],
                        start_tr=starts, run_index=np.full(len(starts), ri),
                        subject_code=np.full(len(starts), subjects.index(row['subject'])))
        for name in WINDOWS:
            if not np.array_equal(arrays[name][offset:stop], expected[name]):
                raise ValueError('Window/run mismatch: ' + row['run_id'] + '/' + name)
        offset = stop
    if offset != n:
        raise ValueError('Incomplete window coverage')
    return maximum


def validate_run_manifest(root, spec):
    with checked_path(root, 'manifests/runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(spec['runs']):
        raise ValueError('Incomplete run manifest')
    for i, (row, expected) in enumerate(zip(rows, spec['runs'])):
        for key in ('run_id', 'subject', 'session', 'film', 'data'):
            if row[key] != expected[key]:
                raise ValueError('Run identity/order mismatch: ' + key)
        counts = dict(expected['counts'], dataset_row=i, n_volumes=expected['n_volumes'])
        if any(int(row[k]) != v for k, v in counts.items()):
            raise ValueError('Run count mismatch')
        times = dict(tr=1.3, movie_onset=expected['onset'], movie_duration=expected['duration'])
        if any(float(row[k]) != v for k, v in times.items()):
            raise ValueError('Run timing mismatch')


def expected_release(root, original, changed):
    result = dict(original)
    for name in changed - {RELEASE}:
        if name not in original:
            raise ValueError('Regenerated artifact absent from release: ' + name)
        result[name] = {k: v for k, v in record(root, name).items() if k != 'path'}
    return result


def training_release(bundle, verified=None):
    """Return the authenticated input identities recorded when weights were fitted."""
    bundle = Path(bundle)
    if verified is None:
        verified = verify_tree(bundle, group='prepared')
    source = bundle / REFERENCE if verified['version'] == 2 else bundle
    return json.loads(checked_path(source, RELEASE).read_text())


def verify_regenerated(root, manifest, *, manifest_sha256=None, group=None):
    """Authenticate support bytes and compare every rebuilt run/window to the release."""
    root, manifest = Path(root).resolve(), Path(manifest)
    if group not in (None, 'prepared'):
        raise ValueError('Regenerated inputs cannot authorize a weight pack')
    if manifest_sha256 is not None and digest(manifest) != manifest_sha256:
        raise ValueError('Regenerated manifest checksum mismatch')
    data = json.loads(manifest.read_text())
    if (set(data) != {'version', 'group', 'kind', 'upstream_registry_sha256', 'files'}
            or data['version'] != 2 or data['group'] != 'prepared' or data['kind'] != KIND
            or data['upstream_registry_sha256'] != REGISTRY_SHA256):
        raise ValueError('Invalid regenerated input manifest')
    spec = registry()
    reference = root / REFERENCE
    original = read_manifest(reference, group='prepared')
    changed = changed_names(spec)
    canonical = {r['path']: r for r in original['files']}
    if not changed.issubset(canonical):
        raise ValueError('Regenerated file set differs from release')
    reference_names = {r['data'] for r in spec['runs']} | {RELEASE}
    expected_names = set(canonical) | {REFERENCE + '/' + n for n in reference_names | {'artifacts.json'}}
    if {r['path'] for r in data['files']} != expected_names:
        raise ValueError('Regenerated manifest file set mismatch')
    verify(root, data['files'])
    verify(root, [v for k, v in canonical.items() if k not in changed])
    verify(reference, [canonical[n] for n in sorted(reference_names)])
    actual_names = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual_names != expected_names | {'artifacts.json'}:
        raise ValueError('Unexpected files in regenerated input pack')
    validate_run_manifest(root, spec)
    check_arrays(root, reference, spec)
    original_release = json.loads(checked_path(reference, RELEASE).read_text())
    release = json.loads(checked_path(root, RELEASE).read_text())
    if release != expected_release(root, original_release, changed):
        raise ValueError('Regenerated nested release manifest mismatch')
    return data


def assemble(upstream, prepared, output):
    """Copy authenticated metadata and retain the newly generated scientific arrays."""
    upstream, prepared = Path(upstream).resolve(), Path(prepared).resolve()
    # Only the original fixed release can supply the reference/support material.
    original = read_manifest(prepared, group='prepared')
    verify(prepared, original['files'])
    spec = registry()
    validate_run_manifest(upstream, spec)
    if json.loads(checked_path(upstream, 'config/upstream_protocol.json').read_text()) != spec['protocol']:
        raise ValueError('Upstream preparation protocol mismatch')
    if json.loads(checked_path(upstream, 'manifests/columns.json').read_text()) != spec['columns']:
        raise ValueError('Upstream column order mismatch')
    changed = changed_names(spec)
    for row in original['files']:
        name = row['path']
        if (name.startswith('manifests/fold_')
                or name in ('manifests/folds.json', 'manifests/window_index.json')
                or name in {f'data/windows/{n}.npy' for n in WINDOWS if n != 'fmri421'}):
            if digest(checked_path(upstream, name)) != row['sha256']:
                raise ValueError('Upstream fold/window identity mismatch: ' + name)
    with output_directory(output, upstream, prepared) as root:
        for row in original['files']:
            name = row['path']
            if name == RELEASE:
                continue
            source = upstream if name in changed else prepared
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked_path(source, name), target)
        for name in {r['data'] for r in spec['runs']} | {RELEASE, 'artifacts.json'}:
            target = root / REFERENCE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked_path(prepared, name), target)
        original_release = json.loads(checked_path(prepared, RELEASE).read_text())
        write_json(root / RELEASE, expected_release(root, original_release, changed))
        entries = [record(root, p.relative_to(root).as_posix())
                   for p in sorted(root.rglob('*')) if p.is_file()]
        write_json(root / 'artifacts.json', dict(version=2, group='prepared', kind=KIND,
                   upstream_registry_sha256=REGISTRY_SHA256, files=entries))
        verify_tree(root, group='prepared')
    return dict(status='PASS', runs=len(spec['runs']),
                windows=sum(r['counts']['n_windows'] for r in spec['runs']),
                neural_training=False, output=str(Path(output).resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.upstream, args.prepared, args.output), indent=2))


if __name__ == '__main__':
    main()
