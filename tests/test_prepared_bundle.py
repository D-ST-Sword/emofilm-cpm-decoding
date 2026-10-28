"""Independent regenerated-pack attacks; no scientific validators are mocked.

The tiny release keeps the real 421/50 widths, clocks, masks and window
layout. Only the published registry and its fixed upstream specification are
replaced. Re-signing helpers model an attacker, not a new trusted publisher.
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emofilm_cpm import artifacts, prepared_bundle as bridge, upstream


RELEASE = 'manifests/release_sha256.json'
WINDOWS = ('fmri421', 'targets', 'subject_code', 'run_index', 'start_tr')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def file_record(root, name):
    raw = (root / name).read_bytes()
    return dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def payload_record(root, name):
    return {key: value for key, value in file_record(root, name).items() if key != 'path'}


def read_run(root, name):
    with np.load(root / name, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def save_run(root, name, fields):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **fields)


def synthetic_run(n, index):
    scan = np.arange(n) * 1.3
    film = scan - 2.6
    label = film - 4 * 1.3
    duration = film[-2]
    annotation = np.broadcast_to(np.arange(50, dtype=np.float32), (n, 50)).copy()
    target = annotation.copy() + np.float32(index / 8)
    annotation[film < 0] = np.nan
    target[label < 0] = np.nan
    valid = (film >= 0) & (film < duration)
    decoder_valid = valid & (label >= 0)
    fmri = (np.arange(n * 421).reshape(n, 421) % 251).astype(np.float32) / 512 + index
    fmri[6, 0] = 0
    return dict(
        fmri=fmri, scan_time_s=scan, film_time_s=film,
        annotation=annotation, annotation_valid=valid,
        hrf=np.zeros((n, 50), np.float32), hrf_filtered=np.zeros((n, 50), np.float32),
        spatial_valid=valid & (film >= 10), decoder_target=target,
        decoder_label_time_s=label, decoder_valid=decoder_valid,
        window_starts=np.arange(6, n - 2 - 20 + 1, 5, dtype=np.int64),
    )


def write_windows(root, spec):
    """Independent loop oracle, deliberately not upstream_prepare.build_windows."""
    subjects = sorted({row['subject'] for row in spec['runs']})
    values = {name: [] for name in WINDOWS}
    for index, row in enumerate(spec['runs']):
        fields = read_run(root, row['data'])
        for start in fields['window_starts']:
            values['fmri421'].append(fields['fmri'][start:start + 20])
            values['targets'].append(fields['decoder_target'][start:start + 20])
            values['subject_code'].append(subjects.index(row['subject']))
            values['run_index'].append(index)
            values['start_tr'].append(start)
    folder = root / 'data/windows'
    folder.mkdir(parents=True, exist_ok=True)
    for name, dtype in zip(WINDOWS, ('float32', 'float32', 'int16', 'int16', 'int32')):
        np.save(folder / (name + '.npy'), np.asarray(values[name], dtype=dtype))


def resign(root, *, nested=True):
    """Refresh attacker-controlled checksums, leaving trusted registry pins alone."""
    if nested:
        release = json.loads((root / RELEASE).read_text())
        for name in release:
            release[name] = payload_record(root, name)
        write_json(root / RELEASE, release)
    path = root / 'artifacts.json'
    manifest = json.loads(path.read_text())
    manifest['files'] = [file_record(root, row['path']) for row in manifest['files']]
    write_json(path, manifest)


class PreparedFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / 'published'
        self.upstream = self.root / 'rebuilt'
        self.output = self.root / 'assembled'
        installed = upstream.registry()
        self.spec = dict(protocol=installed['protocol'], columns=installed['columns'], runs=[])
        rows = []
        for index, (subject, film, n) in enumerate(
                (('sub-03', 'A', 32), ('sub-01', 'B', 37), ('sub-02', 'A', 42))):
            fields = synthetic_run(n, index)
            name = f'data/runs/{subject}_{film}.npz'
            counts = dict(annotation_n=int(fields['annotation_valid'].sum()),
                          spatial_n=int(fields['spatial_valid'].sum()),
                          decoding_n=int(fields['decoder_valid'].sum()),
                          n_windows=len(fields['window_starts']))
            row = dict(run_id=f'{subject}_{film}', subject=subject, session='ses-1',
                       film=film, data=name, n_volumes=n, onset=2.6,
                       duration=float(fields['film_time_s'][-2]), counts=counts)
            self.spec['runs'].append(row)
            save_run(self.prepared, name, fields)
            rows.append(dict(run_id=row['run_id'], dataset_row=index, subject=subject,
                             session=row['session'], film=film, data=name, n_volumes=n,
                             tr=1.3, movie_onset=row['onset'], movie_duration=row['duration'],
                             **counts))
        self.run_name = self.spec['runs'][0]['data']
        self.n_windows = sum(row['counts']['n_windows'] for row in self.spec['runs'])
        (self.prepared / 'manifests').mkdir()
        with (self.prepared / 'manifests/runs.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(self.prepared / 'config/upstream_protocol.json', self.spec['protocol'])
        write_json(self.prepared / 'manifests/columns.json', self.spec['columns'])
        write_json(self.prepared / 'config/model.json', dict(n_rois=421, n_targets=50))
        write_windows(self.prepared, self.spec)
        subjects = sorted(row['subject'] for row in self.spec['runs'])
        write_json(self.prepared / 'manifests/window_index.json', dict(
            subjects=subjects, run_ids=[row['run_id'] for row in self.spec['runs']],
            n_windows=self.n_windows, window_length=20, n_rois=421, cortical_indices=[0, 400]))
        folds, hashes = [], []
        codes = np.load(self.prepared / 'data/windows/subject_code.npy')
        (self.prepared / 'manifests/fold_indices').mkdir()
        for i, subject in enumerate(subjects):
            folds.append(dict(test=subject, validation=subjects[(i + 1) % 3],
                              train=[subjects[(i + 2) % 3]]))
            item = dict(test_subject=subject)
            for split, code in (('test', i), ('validation', (i + 1) % 3), ('train', (i + 2) % 3)):
                name = f'manifests/fold_indices/{subject}_{split}.npy'
                indices = np.flatnonzero(codes == code)
                np.save(self.prepared / name, indices)
                item[split] = dict(n_windows=len(indices), path=name,
                                   sha256=file_record(self.prepared, name)['sha256'])
            hashes.append(item)
        write_json(self.prepared / 'manifests/folds.json', folds)
        write_json(self.prepared / 'manifests/fold_window_hashes.json', hashes)
        names = sorted(p.relative_to(self.prepared).as_posix()
                       for p in self.prepared.rglob('*') if p.is_file())
        write_json(self.prepared / RELEASE, {name: payload_record(self.prepared, name) for name in names})
        records = [file_record(self.prepared, name) for name in sorted(names + [RELEASE])]
        write_json(self.prepared / 'artifacts.json', dict(version=1, group='prepared', files=records))
        self.published = {'prepared': dict(files=len(records),
            uncompressed_bytes=sum(row['bytes'] for row in records),
            manifest_sha256=file_record(self.prepared, 'artifacts.json')['sha256'])}
        shutil.copytree(self.prepared, self.upstream)
        (self.upstream / 'artifacts.json').unlink()
        for module, name, value in ((artifacts, 'published_groups', self.published),
                                    (upstream, 'registry', self.spec),
                                    (bridge, 'registry', self.spec)):
            patcher = patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def rebuild(self, delta=np.float32(5e-6)):
        fields = read_run(self.upstream, self.run_name)
        fields['fmri'][6, 0] += delta
        save_run(self.upstream, self.run_name, fields)
        write_windows(self.upstream, self.spec)

    def assemble(self):
        return bridge.assemble(self.upstream, self.prepared, self.output)

    def assert_rejected(self, root=None, pattern=None):
        root = self.output if root is None else root
        manifest = root / 'artifacts.json'
        checksum = file_record(root, 'artifacts.json')['sha256']
        for direct in (False, True):
            for supplied_hash in (None, checksum):
                with self.subTest(direct=direct, supplied_hash=supplied_hash is not None):
                    context = (self.assertRaises(ValueError) if pattern is None
                               else self.assertRaisesRegex(ValueError, pattern))
                    with context:
                        if direct:
                            bridge.verify_regenerated(root, manifest, group='prepared',
                                                       manifest_sha256=supplied_hash)
                        else:
                            artifacts.verify_tree(root, group='prepared', manifest_sha256=supplied_hash)


class RegeneratedBundleTests(PreparedFixture):
    def test_valid_rebuild_keeps_new_fmri_exact_windows_and_pinned_support(self):
        self.rebuild()
        before = {p.relative_to(self.upstream).as_posix(): p.read_bytes()
                  for p in self.upstream.rglob('*') if p.is_file()}
        self.assemble()
        manifest = artifacts.verify_tree(self.output, group='prepared')
        self.assertEqual((manifest['version'], manifest['kind']), (2, 'regenerated-prepared-v1'))
        for name in (self.run_name, 'data/windows/fmri421.npy'):
            self.assertEqual((self.output / name).read_bytes(), (self.upstream / name).read_bytes())
            self.assertNotEqual((self.output / name).read_bytes(), (self.prepared / name).read_bytes())
        changed = {row['data'] for row in self.spec['runs']} | {'data/windows/fmri421.npy', RELEASE}
        original = artifacts.read_manifest(self.prepared, group='prepared')
        for row in original['files']:
            if row['path'] not in changed:
                self.assertEqual((self.output / row['path']).read_bytes(),
                                 (self.prepared / row['path']).read_bytes(), row['path'])
        for name in {row['data'] for row in self.spec['runs']} | {RELEASE, 'artifacts.json'}:
            self.assertEqual((self.output / 'reference' / name).read_bytes(),
                             (self.prepared / name).read_bytes())
        self.assertEqual(before, {p.relative_to(self.upstream).as_posix(): p.read_bytes()
                                 for p in self.upstream.rglob('*') if p.is_file()})
        artifacts.verify_tree(self.prepared, group='prepared')
        errors = bridge.check_arrays(self.output, self.output / 'reference', self.spec)
        self.assertGreater(errors['fmri'], 0)
        self.assertLessEqual(errors['fmri'], 1e-5)
        self.assertFalse(any(p.suffix == '.pt' for p in self.output.rglob('*')))

    def test_report_uses_verified_counts_and_never_claims_training(self):
        report = self.assemble()
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(report['runs'], len(self.spec['runs']))
        self.assertEqual(report['windows'], self.n_windows)
        self.assertIs(report['neural_training'], False)

    def test_changed_support_fails_even_after_resigning_every_local_checksum(self):
        self.assemble()
        path = self.output / 'config/model.json'
        path.write_text('{"n_rois": 400, "n_targets": 50}\n')
        resign(self.output)
        self.assert_rejected(pattern='checksum')

    def test_unsigned_tamper_and_caller_manifest_hash_are_enforced(self):
        self.assemble()
        with self.assertRaisesRegex(ValueError, 'checksum'):
            artifacts.verify_tree(self.output, manifest_sha256='0' * 64, group='prepared')
        path = self.output / self.run_name
        path.write_bytes(path.read_bytes() + b'unsigned')
        self.assert_rejected(pattern='checksum')

    def test_changed_reference_cannot_be_authorized_by_outer_resigning(self):
        self.assemble()
        reference = self.output / 'reference'
        fields = read_run(reference, self.run_name)
        fields['fmri'][6, 0] = .5
        save_run(reference, self.run_name, fields)
        resign(self.output)
        self.assert_rejected(pattern='checksum')

    def test_self_resigned_reference_cannot_replace_the_published_release(self):
        self.assemble()
        reference = self.output / 'reference'
        for root in (reference, self.output):
            fields = read_run(root, self.run_name)
            fields['fmri'][6, 0] = .5
            save_run(root, self.run_name, fields)
        write_windows(self.output, self.spec)
        release = json.loads((reference / RELEASE).read_text())
        release[self.run_name] = payload_record(reference, self.run_name)
        write_json(reference / RELEASE, release)
        manifest = json.loads((reference / 'artifacts.json').read_text())
        manifest['files'] = [file_record(reference, row['path'])
                             if row['path'] in (self.run_name, RELEASE) else row
                             for row in manifest['files']]
        write_json(reference / 'artifacts.json', manifest)
        resign(self.output)
        self.assert_rejected(pattern='published release')

    def test_regenerated_inputs_never_authorize_weight_groups(self):
        self.assemble()
        for group in ('main', 'routes', 'physiology'):
            with self.subTest(group=group):
                with self.assertRaises(ValueError):
                    artifacts.verify_tree(self.output, group=group)
                with self.assertRaises(ValueError):
                    bridge.verify_regenerated(self.output, self.output / 'artifacts.json', group=group)
        manifest = json.loads((self.output / 'artifacts.json').read_text())
        manifest['group'] = 'main'
        write_json(self.output / 'artifacts.json', manifest)
        with self.assertRaises(ValueError):
            artifacts.verify_tree(self.output)

    def test_fmri_over_absolute_tolerance_fails_with_matching_rebuilt_windows(self):
        self.assemble()
        fields = read_run(self.output, self.run_name)
        fields['fmri'][6, 0] = np.float32(2e-5)
        save_run(self.output, self.run_name, fields)
        write_windows(self.output, self.spec)
        resign(self.output)
        self.assert_rejected(pattern='fmri')

    def test_windows_must_be_exactly_from_new_run_not_the_release(self):
        self.rebuild()
        self.assemble()
        name = 'data/windows/fmri421.npy'
        shutil.copyfile(self.prepared / name, self.output / name)
        resign(self.output)
        self.assert_rejected(pattern='Window/run mismatch')

    def test_changed_nested_release_rejected_despite_valid_outer_checksums(self):
        self.assemble()
        original = (self.output / RELEASE).read_bytes()
        for attack in ('changed-support', 'stale-run', 'extra', 'missing'):
            with self.subTest(attack=attack):
                release = json.loads(original)
                if attack == 'changed-support':
                    release['config/model.json']['sha256'] = '0' * 64
                elif attack == 'stale-run':
                    release[self.run_name]['bytes'] += 1
                elif attack == 'extra':
                    release['rogue.bin'] = dict(bytes=0, sha256='0' * 64)
                else:
                    del release[self.run_name]
                write_json(self.output / RELEASE, release)
                resign(self.output, nested=False)
                self.assert_rejected(pattern='nested release')

    def test_unexpected_files_fail_whether_or_not_listed_in_outer_manifest(self):
        self.assemble()
        name = 'unapproved/weights.pt'
        path = self.output / name
        path.parent.mkdir()
        path.write_bytes(b'not a checkpoint')
        self.assert_rejected(pattern='Unexpected files')
        manifest = json.loads((self.output / 'artifacts.json').read_text())
        manifest['files'].append(file_record(self.output, name))
        write_json(self.output / 'artifacts.json', manifest)
        self.assert_rejected(pattern='file set')

    def test_duplicate_missing_and_escaping_manifest_entries_fail(self):
        self.assemble()
        original = (self.output / 'artifacts.json').read_bytes()
        for attack in ('duplicate', 'missing', 'escape'):
            with self.subTest(attack=attack):
                manifest = json.loads(original)
                if attack == 'duplicate':
                    manifest['files'].append(manifest['files'][0].copy())
                elif attack == 'missing':
                    manifest['files'].pop()
                else:
                    manifest['files'][0]['path'] = '../outside'
                write_json(self.output / 'artifacts.json', manifest)
                self.assert_rejected()

    def test_wrong_upstream_registry_or_kind_is_not_self_authorizable(self):
        self.assemble()
        original = (self.output / 'artifacts.json').read_bytes()
        for key, value in (('upstream_registry_sha256', '0' * 64),
                           ('kind', 'regenerated-weights-v1'), ('version', 3)):
            manifest = json.loads(original)
            manifest[key] = value
            write_json(self.output / 'artifacts.json', manifest)
            with self.subTest(key=key):
                self.assert_rejected()

    def test_bad_upstream_fmri_fails_atomically(self):
        self.rebuild(np.float32(2e-5))
        before = {p.name for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, 'fmri'):
            self.assemble()
        self.assertFalse(self.output.exists())
        self.assertEqual({p.name for p in self.root.iterdir()}, before)

    def test_assembly_rejects_changed_upstream_identity_inputs(self):
        names = ('config/upstream_protocol.json', 'manifests/columns.json',
                 'manifests/folds.json', 'manifests/fold_window_hashes.json',
                 'manifests/window_index.json', 'data/windows/targets.npy',
                 'data/windows/subject_code.npy', 'data/windows/run_index.npy',
                 'data/windows/start_tr.npy', 'manifests/fold_indices/sub-01_test.npy')
        for name in names:
            with self.subTest(name=name):
                path = self.upstream / name
                original = path.read_bytes()
                if path.suffix == '.json':
                    write_json(path, dict(changed=True))
                else:
                    values = np.load(path)
                    values.flat[0] += 1
                    np.save(path, values)
                try:
                    with self.assertRaises(ValueError):
                        self.assemble()
                    self.assertFalse(self.output.exists())
                finally:
                    path.write_bytes(original)

    def test_assembly_cannot_use_an_unpublished_reference_or_recursive_bundle(self):
        self.assemble()
        with self.assertRaises(ValueError):
            bridge.assemble(self.upstream, self.output, self.root / 'recursive')
        (self.prepared / 'config/model.json').write_text('{}')
        resign(self.prepared)
        with self.assertRaisesRegex(ValueError, 'published release'):
            bridge.assemble(self.upstream, self.prepared, self.root / 'untrusted')

    def test_assembly_cannot_overwrite_or_overlap_inputs(self):
        for path in (self.prepared, self.upstream, self.upstream / 'nested', self.prepared / 'nested'):
            with self.subTest(path=path), self.assertRaises((FileExistsError, ValueError)):
                bridge.assemble(self.upstream, self.prepared, path)
        self.assemble()
        manifest = (self.output / 'artifacts.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.assemble()
        self.assertEqual((self.output / 'artifacts.json').read_bytes(), manifest)


class ArrayContractTests(PreparedFixture):
    def compare(self, fields):
        with np.load(self.prepared / self.run_name, allow_pickle=False) as expected:
            return bridge.compare_fields(fields, expected, self.spec['runs'][0]['run_id'])

    def test_equal_nan_positions_and_finite_masked_out_labels_are_preserved(self):
        fields = read_run(self.prepared, self.run_name)
        before = {key: value.copy() for key, value in fields.items()}
        errors = self.compare(fields)
        self.assertEqual(errors['fmri'], 0)
        self.assertTrue(np.isnan(fields['decoder_target'][0]).all())
        self.assertTrue(np.isfinite(fields['decoder_target'][-1]).all())
        self.assertFalse(fields['decoder_valid'][-1])
        for key in fields:
            np.testing.assert_array_equal(fields[key], before[key], err_msg=key)

    def test_absolute_fmri_and_hrf_tolerance_boundaries(self):
        for key, tolerance in (('fmri', 1e-5), ('hrf', 1e-6), ('hrf_filtered', 1e-6)):
            for accepted in (True, False):
                fields = read_run(self.prepared, self.run_name)
                value = np.float32(tolerance)
                if not accepted:
                    value = np.nextafter(value, np.float32(np.inf))
                fields[key][6, 0] = value
                with self.subTest(key=key, accepted=accepted):
                    if accepted:
                        self.assertLessEqual(self.compare(fields)[key], tolerance)
                    else:
                        with self.assertRaisesRegex(ValueError, key):
                            self.compare(fields)

    def test_fmri_tolerance_has_no_relative_component(self):
        fields = read_run(self.prepared, self.run_name)
        fields['fmri'][6, 0] = np.float32(1e6)
        reference = self.root / 'large.npz'
        np.savez(reference, **fields)
        fields['fmri'][6, 0] = np.nextafter(fields['fmri'][6, 0], np.float32(np.inf))
        with np.load(reference, allow_pickle=False) as expected:
            with self.assertRaisesRegex(ValueError, 'fmri'):
                bridge.compare_fields(fields, expected, 'large')

    def test_invalid_labels_nonfinite_values_masks_and_schema_are_rejected(self):
        attacks = (
            ('label', 'decoder_target', (6, 0), 1e-7),
            ('masked-label', 'decoder_target', (-1, 0), 1e-7),
            ('annotation', 'annotation', (6, 0), 1e-7),
            ('partial-nan', 'decoder_target', (6, 0), np.nan),
            ('supported-nan', 'decoder_target', 6, np.nan),
            ('new-nan-outside-mask', 'decoder_target', -1, np.nan),
            ('erased-nan', 'decoder_target', 0, 0),
            ('fmri-nan', 'fmri', (6, 0), np.nan),
            ('fmri-inf', 'fmri', (6, 0), np.inf),
            ('hrf-nan', 'hrf', (6, 0), np.nan),
            ('filtered-inf', 'hrf_filtered', (6, 0), np.inf),
            ('invalid-mask', 'decoder_valid', 0, True),
            ('annotation-mask', 'annotation_valid', -1, True),
            ('spatial-mask', 'spatial_valid', 12, False),
            ('wrong-label-clock', 'decoder_label_time_s', 6, 0.1),
            ('wrong-scan-clock', 'scan_time_s', 6, 0.1),
            ('window-start', 'window_starts', 0, 7),
        )
        self.assemble()
        for label, name, index, value in attacks:
            fields = read_run(self.prepared, self.run_name)
            fields[name][index] = value
            with self.subTest(attack=label):
                with self.assertRaises(ValueError):
                    self.compare(fields)
                save_run(self.output, self.run_name, fields)
                resign(self.output)
                self.assert_rejected()
        for attack in ('missing', 'extra', 'dtype', 'shape', 'mask-dtype'):
            fields = read_run(self.prepared, self.run_name)
            if attack == 'missing':
                del fields['hrf']
            elif attack == 'extra':
                fields['unexpected'] = np.zeros(1)
            elif attack == 'dtype':
                fields['fmri'] = fields['fmri'].astype(np.float64)
            elif attack == 'shape':
                fields['fmri'] = fields['fmri'][:, :-1]
            else:
                fields['decoder_valid'] = fields['decoder_valid'].astype(np.int8)
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                self.compare(fields)

    def test_check_arrays_checks_every_window_field_shape_dtype_and_order(self):
        for name in WINDOWS:
            path = self.upstream / f'data/windows/{name}.npy'
            original = np.load(path)
            bad_value = original.copy()
            bad_value.flat[0] += 1
            for attack, value in (('value', bad_value), ('shape', original[:-1]),
                                  ('dtype', original.astype(np.float64)), ('order', original[::-1])):
                with self.subTest(name=name, attack=attack):
                    np.save(path, value)
                    with self.assertRaises(ValueError):
                        bridge.check_arrays(self.upstream, self.prepared, self.spec)
            np.save(path, original)
        bridge.check_arrays(self.upstream, self.prepared, self.spec)


class VersionOneCompatibilityTests(PreparedFixture):
    def test_published_v1_still_supports_caller_digest_and_external_manifest(self):
        digest = self.published['prepared']['manifest_sha256']
        custom = self.root / 'external.json'
        shutil.copyfile(self.prepared / 'artifacts.json', custom)
        moved = self.root / 'moved'
        shutil.copytree(self.prepared, moved)
        for root in (self.prepared, moved):
            for path in (None, custom):
                with self.subTest(root=root, path=path):
                    record = artifacts.verify_tree(root, group='prepared', manifest_path=path,
                                                   manifest_sha256=digest)
                    self.assertEqual(record['version'], 1)
        with self.assertRaises(ValueError):
            artifacts.verify_tree(self.prepared, group='main')
        with self.assertRaises(ValueError):
            artifacts.verify_tree(self.prepared, manifest_sha256='0' * 64)

    def test_v1_self_resigning_is_not_authorized_by_a_caller_supplied_hash(self):
        (self.prepared / 'config/model.json').write_text('{}')
        resign(self.prepared)
        for digest in (None, file_record(self.prepared, 'artifacts.json')['sha256']):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                artifacts.verify_tree(self.prepared, group='prepared', manifest_sha256=digest)

    def test_v1_weight_pack_remains_valid_only_for_its_published_group(self):
        weights = self.root / 'weights'
        weights.mkdir()
        (weights / 'weights.pt').write_bytes(b'fixture checkpoint, never loaded')
        entry = file_record(weights, 'weights.pt')
        write_json(weights / 'artifacts.json', dict(version=1, group='main', files=[entry]))
        self.published['main'] = dict(files=1, uncompressed_bytes=entry['bytes'],
                                     manifest_sha256=file_record(weights, 'artifacts.json')['sha256'])
        self.assertEqual(artifacts.verify_tree(weights, group='main')['version'], 1)
        with self.assertRaises(ValueError):
            artifacts.verify_tree(weights, group='prepared')
        (weights / 'weights.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            artifacts.verify_tree(weights, group='main')


if __name__ == '__main__':
    unittest.main()
