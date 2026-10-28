"""Preparation/window regression without training or modifying source inputs.

Set EMOFILM_PREPARED_ROOT to an authenticated prepared pack for the optional
399-run source regression. No machine-specific source locations are assumed.
"""

import csv
import gzip
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emofilm_cpm import upstream_prepare as prep
from emofilm_cpm._alignment_definitions import spatial_design
from emofilm_cpm._analysis_common import sha256
from emofilm_cpm.alignment import subject_folds, supported_interp, window_starts


COLUMNS = [f'rating_{i:02d}' for i in range(50)]
HAS_NILEARN = importlib.util.find_spec('nilearn') is not None
PREPARED_ROOT = os.environ.get('EMOFILM_PREPARED_ROOT')


def synthetic_inputs(n=96):
    times = np.arange(-10., 151.)
    values = np.sin(times[:, None] / 17 + np.arange(50)[None, :] / 9) + 2
    fmri = np.arange(n * 421, dtype=float).reshape(n, 421) / 1000
    return fmri, 3., 80., values, times


def saved_run():
    """Structural fixture; actual HRF computations are tested separately."""
    fmri, onset, duration, values, times = synthetic_inputs()
    scan = np.arange(len(fmri)) * 1.3
    film = scan - onset
    label = film - 4 * 1.3
    valid = (film >= 0) & (film < duration)
    return {
        'fmri': fmri.astype(np.float32), 'scan_time_s': scan, 'film_time_s': film,
        'annotation': supported_interp(times, values, film).astype(np.float32),
        'annotation_valid': valid.copy(), 'hrf': np.zeros((len(fmri), 50), np.float32),
        'hrf_filtered': np.zeros((len(fmri), 50), np.float32),
        'spatial_valid': valid & (film >= times[0] + 32),
        'decoder_target': supported_interp(times, values, label).astype(np.float32),
        'decoder_label_time_s': label, 'decoder_valid': valid.copy(),
        'window_starts': window_starts(valid),
    }


def stage_runs(root):
    rows, fields = [], []
    (root / 'data/runs').mkdir(parents=True)
    (root / 'manifests').mkdir()
    for index, (subject, film) in enumerate((('sub-03', 'A'), ('sub-01', 'A'),
                                             ('sub-02', 'B'), ('sub-03', 'B'))):
        run_id = f'{subject}_{film}'
        run = saved_run()
        run['fmri'] += index
        row = dict(subject=subject, film=film, run_id=run_id, session='ses-1',
                   data=f'data/runs/{run_id}.npz', n_volumes=len(run['fmri']),
                   n_windows=len(run['window_starts']), tr=1.3)
        np.savez(root / row['data'], **run)
        rows.append(row)
        fields.append(run)
    return rows, fields


class RatingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tsv = self.root / 'ratings.tsv'
        self.sidecar = self.root / 'ratings.json'
        self.values = np.arange(150, dtype=float).reshape(3, 50) / 13
        self.metadata = dict(Columns=COLUMNS, StartTime=-.3, SamplingFrequency=2.5)
        self.write()

    def write(self):
        np.savetxt(self.tsv, self.values, delimiter='\t')
        self.sidecar.write_text(json.dumps(self.metadata), encoding='utf-8')

    def test_plain_and_gzip_keep_source_precision_and_clock(self):
        zipped = self.root / 'ratings.tsv.gz'
        with gzip.open(zipped, 'wt') as stream:
            np.savetxt(stream, self.values, delimiter='\t')
        for path in (self.tsv, zipped):
            with self.subTest(path=path):
                values, times = prep.load_ratings(path, self.sidecar, COLUMNS)
                np.testing.assert_array_equal(values, self.values)
                np.testing.assert_array_equal(times, -.3 + np.arange(3) / 2.5)
                self.assertEqual(values.dtype, np.float64)
                self.assertEqual(times.dtype, np.float64)

    def test_bad_dimensions_short_and_nonfinite_values(self):
        invalid = [np.ones((3, 49)), np.ones((3, 51)), np.ones((1, 50)),
                   np.full((3, 50), np.nan), np.full((3, 50), np.inf)]
        for values in invalid:
            with self.subTest(shape=values.shape):
                self.values = values
                self.write()
                with self.assertRaises(ValueError):
                    prep.load_ratings(self.tsv, self.sidecar, COLUMNS)

    def test_column_identity_order_and_duplicates(self):
        for columns in (COLUMNS[::-1], COLUMNS[:-1], COLUMNS[:49] + [COLUMNS[0]],
                        COLUMNS[:49] + [''], COLUMNS[:49] + [None]):
            with self.subTest(columns=columns):
                self.metadata['Columns'] = columns
                self.write()
                with self.assertRaises(ValueError):
                    prep.load_ratings(self.tsv, self.sidecar, COLUMNS)
                if columns != COLUMNS[::-1]:
                    with self.assertRaises(ValueError):
                        prep.load_ratings(self.tsv, self.sidecar, columns)

    def test_invalid_sample_clock(self):
        for key, value in (('StartTime', np.nan), ('StartTime', np.inf),
                           ('StartTime', True), ('StartTime', [0]), ('StartTime', '0'),
                           ('StartTime', 1e20), ('SamplingFrequency', 0),
                           ('SamplingFrequency', -1), ('SamplingFrequency', np.nan),
                           ('SamplingFrequency', np.inf), ('SamplingFrequency', True),
                           ('SamplingFrequency', 1e-320)):
            with self.subTest(key=key, value=value):
                self.metadata = dict(Columns=COLUMNS, StartTime=0., SamplingFrequency=1.)
                self.metadata[key] = value
                self.write()
                with self.assertRaises(ValueError):
                    prep.load_ratings(self.tsv, self.sidecar, COLUMNS)
        for key in ('StartTime', 'SamplingFrequency'):
            self.metadata = dict(Columns=COLUMNS, StartTime=0., SamplingFrequency=1.)
            del self.metadata[key]
            self.write()
            with self.assertRaises(ValueError):
                prep.load_ratings(self.tsv, self.sidecar, COLUMNS)


@unittest.skipUnless(HAS_NILEARN, 'Spatial preparation requires Nilearn')
class BuildRunTests(unittest.TestCase):
    def test_exact_deployed_buffers_masks_and_spatial_design(self):
        args = synthetic_inputs()
        copies = [value.copy() if isinstance(value, np.ndarray) else value for value in args]
        actual = prep.build_run(*args)
        fmri, onset, duration, values, times = args
        scan = np.arange(len(fmri)) * 1.3
        film = scan - onset
        label = film - 4 * 1.3
        annotation = supported_interp(times, values, film)
        targets = supported_interp(times, values, label)
        valid = np.isfinite(annotation).all(axis=1) & (film >= 0) & (film < duration)
        dvalid = np.isfinite(targets).all(axis=1) & (film >= 0) & (film < duration)
        spatial = dict(dt_seconds=.1, hrf_duration_seconds=32.,
                       filter=dict(detrend=True, standardize=False, high_pass=.01, low_pass=.1))
        hrf, filtered = spatial_design(values, times, film, 1.3, spatial)
        expected = dict(fmri=fmri.astype(np.float32), scan_time_s=scan, film_time_s=film,
                        annotation=annotation.astype(np.float32), annotation_valid=valid,
                        hrf=hrf.astype(np.float32), hrf_filtered=filtered.astype(np.float32),
                        spatial_valid=valid & (film >= times[0] + 32),
                        decoder_target=targets.astype(np.float32), decoder_label_time_s=label,
                        decoder_valid=dvalid, window_starts=window_starts(dvalid))
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
            self.assertEqual(actual[key].dtype, expected[key].dtype)
        for original, copy in zip(args, copies):
            np.testing.assert_array_equal(original, copy)
        for value, mask in (('annotation', 'annotation_valid'), ('decoder_target', 'decoder_valid')):
            self.assertTrue(np.isfinite(actual[value][~actual[mask]]).all())
            self.assertTrue(np.any(actual[value][~actual[mask]] != 0))
        self.assertFalse(np.array_equal(actual['decoder_target'], actual['hrf']))

    def test_no_clock_snapping_or_endpoint_padding(self):
        fmri, _, _, values, times = synthetic_inputs()
        times = times + 10
        onset = 3 * 1.3
        run = prep.build_run(fmri, onset, 80., values, times)
        # Deployed arithmetic places this one boundary just before zero.
        self.assertLess(run['decoder_label_time_s'][7], 0)
        self.assertFalse(run['decoder_valid'][7])
        self.assertTrue(np.isnan(run['decoder_target'][7]).all())
        self.assertEqual(run['window_starts'][0], 8)
        self.assertTrue(np.isfinite(run['decoder_target'][~run['decoder_valid']]).any())

    def test_movie_end_half_open_and_original_unconvolved_delay(self):
        fmri, _, _, _, _ = synthetic_inputs()
        times = np.arange(151.)
        values = np.repeat(times[:, None], 50, axis=1)
        duration = 60 * 1.3
        run = prep.build_run(fmri, 0., duration, values, times)
        self.assertFalse(run['annotation_valid'][60])
        self.assertFalse(run['decoder_valid'][60])
        np.testing.assert_array_equal(run['annotation'][60], np.full(50, duration, np.float32))
        np.testing.assert_array_equal(run['decoder_target'][60],
                                      np.full(50, duration - 4 * 1.3, np.float32))
        np.testing.assert_array_equal(run['decoder_target'][10], np.full(50, 6 * 1.3, np.float32))
        self.assertTrue(run['spatial_valid'][25])
        self.assertFalse(run['spatial_valid'][24])

    def test_invalid_fmri_ratings_timing_and_lengths(self):
        fmri, onset, duration, values, times = synthetic_inputs()
        bad_fmri = [fmri[:, :420], fmri[:, 0], fmri[:0], fmri[:19], fmri[:25],
                    np.full_like(fmri, np.nan), np.full_like(fmri, np.inf),
                    np.full_like(fmri, 1e300), fmri.astype(complex), fmri.astype(bool)]
        for bad in bad_fmri:
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                prep.build_run(bad, onset, duration, values, times)
        for position, bad in ((1, -1), (1, np.inf), (1, np.nan), (1, True), (1, [1]),
                              (2, 0), (2, -1), (2, np.nan), (2, np.inf), (2, False),
                              (1, 1000), (2, 1)):
            args = [fmri, onset, duration, values, times]
            args[position] = bad
            with self.subTest(position=position, value=bad), self.assertRaises(ValueError):
                prep.build_run(*args)
        for a, t in ((values[:, :49], times), (values[:-1], times), (values, times[::-1]),
                     (values, np.zeros_like(times)), (values, times[:, None]),
                     (values, np.full_like(times, np.nan)), (values[:1], times[:1]),
                     (np.full_like(values, np.inf), times)):
            with self.subTest(shape=a.shape), self.assertRaises(ValueError):
                prep.build_run(fmri, onset, duration, a, t)

    def test_protocol_is_fixed_and_returns_independent_settings(self):
        config = prep.protocol()
        self.assertEqual(config['tr_seconds'], 1.3)
        self.assertEqual(config['decoding']['bold_delay_trs'], 4)
        self.assertEqual(config['decoding']['sequence_length'], 20)
        self.assertEqual(config['decoding']['stride'], 5)
        self.assertEqual(config['spatial']['dt_seconds'], .1)
        self.assertEqual(config['spatial']['hrf_duration_seconds'], 32)
        self.assertEqual(config['spatial']['minimum_history_seconds'], 32)
        self.assertEqual(config['spatial']['filter'],
                         dict(detrend=True, standardize=False, high_pass=.01, low_pass=.1))
        config['spatial']['filter']['standardize'] = True
        self.assertFalse(prep.protocol()['spatial']['filter']['standardize'])


class ValidateRunTests(unittest.TestCase):
    def test_finite_invalid_rows_are_accepted_without_mutation(self):
        run = saved_run()
        before = {name: array.copy() for name, array in run.items()}
        self.assertIsNone(prep.validate_run(run))
        for name in run:
            np.testing.assert_array_equal(run[name], before[name])

    def test_segment_relative_stride_resets_and_never_bridges_gap(self):
        run = saved_run()
        mask = run['decoder_valid']
        mask[:] = False
        mask[3:25] = True
        mask[31:65] = True
        run['window_starts'] = np.array([3, 31, 36, 41], np.int64)
        prep.validate_run(run)
        for starts in ([3, 8, 31, 36, 41], [3, 30, 35, 40], [3, 31, 36]):
            run['window_starts'] = np.array(starts, np.int64)
            with self.assertRaisesRegex(ValueError, 'window_starts'):
                prep.validate_run(run)

    def test_negative_off_stride_out_of_range_missing_duplicate_or_reordered_starts(self):
        run = saved_run()
        starts = run['window_starts']
        for bad in (starts - 1, np.r_[-1, starts], np.r_[starts, 96], starts[:-1],
                    starts[::-1], np.r_[starts, starts[-1]], starts.astype(float),
                    starts[:, None], np.array([], np.int64)):
            with self.subTest(starts=bad), self.assertRaisesRegex(ValueError, 'window_starts'):
                prep.validate_run(dict(run, window_starts=bad))

    def test_missing_extra_shapes_dtypes_and_clock_corruption(self):
        run = saved_run()
        for name in run:
            missing = dict(run)
            del missing[name]
            with self.subTest(name=name), self.assertRaises(ValueError):
                prep.validate_run(missing)
            if name != 'window_starts':
                with self.subTest(short=name), self.assertRaises(ValueError):
                    prep.validate_run(dict(run, **{name: run[name][:-1]}))
        with self.assertRaises(ValueError):
            prep.validate_run(dict(run, metadata=np.array(1)))
        for name in ('annotation', 'decoder_target', 'hrf', 'hrf_filtered', 'fmri'):
            with self.subTest(dtype=name), self.assertRaises(ValueError):
                prep.validate_run(dict(run, **{name: run[name].astype(np.float64)}))
        for name in ('scan_time_s', 'film_time_s', 'decoder_label_time_s'):
            for delta in (1e-6, np.inf, np.nan):
                bad = run[name].copy()
                bad[10] += delta
                with self.subTest(clock=name, delta=delta), self.assertRaises(ValueError):
                    prep.validate_run(dict(run, **{name: bad}))
        for name in ('annotation_valid', 'spatial_valid', 'decoder_valid'):
            with self.subTest(mask=name), self.assertRaises(ValueError):
                prep.validate_run(dict(run, **{name: run[name].astype(int)}))

    def test_nonfinite_buffers_and_unsupported_masks(self):
        for name in ('fmri', 'annotation', 'decoder_target', 'hrf', 'hrf_filtered'):
            for value in (np.inf, np.nan):
                run = saved_run()
                run[name][10, 0] = value
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    prep.validate_run(run)
        for name in ('annotation', 'decoder_target'):
            run = saved_run()
            run[name][10] = np.nan
            with self.assertRaises(ValueError):
                prep.validate_run(run)
        for name in ('annotation_valid', 'spatial_valid', 'decoder_valid'):
            run = saved_run()
            run[name][0] = True
            with self.subTest(name=name), self.assertRaises(ValueError):
                prep.validate_run(run)


class WindowTests(unittest.TestCase):
    def test_deployed_layout_arrays_loso_and_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows, runs = stage_runs(root)
            marker = root / 'manifests/runs.csv'
            marker.write_text('existing manifest\n', encoding='utf-8')
            result = prep.build_windows(root, iter(rows))
            folder = root / 'data/windows'
            self.assertEqual({p.name for p in folder.iterdir()},
                             {'fmri421.npy', 'targets.npy', 'subject_code.npy',
                              'run_index.npy', 'start_tr.npy'})
            arrays = {path.stem: np.load(path, mmap_mode='r', allow_pickle=False)
                      for path in folder.glob('*.npy')}
            try:
                offset = 0
                for ri, (row, run) in enumerate(zip(rows, runs)):
                    starts = run['window_starts']
                    indices = starts[:, None] + np.arange(20)
                    end = offset + len(starts)
                    np.testing.assert_array_equal(arrays['fmri421'][offset:end], run['fmri'][indices])
                    np.testing.assert_array_equal(arrays['targets'][offset:end], run['decoder_target'][indices])
                    np.testing.assert_array_equal(arrays['start_tr'][offset:end], starts)
                    np.testing.assert_array_equal(arrays['run_index'][offset:end], ri)
                    np.testing.assert_array_equal(arrays['subject_code'][offset:end],
                                                  result['subjects'].index(row['subject']))
                    offset = end
                self.assertEqual(result, dict(subjects=['sub-01', 'sub-02', 'sub-03'],
                                               run_ids=[r['run_id'] for r in rows],
                                               n_windows=offset, window_length=20,
                                               n_rois=421, cortical_indices=[0, 400]))
                self.assertEqual(json.loads((root / 'manifests/window_index.json').read_text()), result)
                for name, dtype in (('fmri421', np.float32), ('targets', np.float32),
                                    ('run_index', np.int16), ('subject_code', np.int16),
                                    ('start_tr', np.int32)):
                    self.assertEqual(arrays[name].dtype, dtype)
                    self.assertTrue(np.isfinite(arrays[name]).all())
                folds = json.loads((root / 'manifests/folds.json').read_text())
                self.assertEqual(folds, subject_folds([row['subject'] for row in rows]))
                hashes = json.loads((root / 'manifests/fold_window_hashes.json').read_text())
                for fold, entry in zip(folds, hashes):
                    self.assertEqual(entry['test_subject'], fold['test'])
                    partitions = []
                    for split in ('train', 'validation', 'test'):
                        ids = fold[split] if split == 'train' else [fold[split]]
                        expected = np.flatnonzero(np.isin(arrays['subject_code'],
                                                          [result['subjects'].index(s) for s in ids]))
                        path = root / entry[split]['path']
                        actual = np.load(path, allow_pickle=False)
                        np.testing.assert_array_equal(actual, expected)
                        self.assertEqual(actual.dtype, np.int64)
                        self.assertEqual(entry[split]['n_windows'], len(actual))
                        self.assertEqual(entry[split]['sha256'], sha256(path))
                        partitions.extend(actual.tolist())
                    self.assertEqual(sorted(partitions), list(range(offset)))
                self.assertEqual(marker.read_text(), 'existing manifest\n')
            finally:
                for array in arrays.values():
                    array._mmap.close()
            with self.assertRaises(FileExistsError):
                prep.build_windows(root, rows)

    def test_invalid_rows_rejected_before_creating_outputs(self):
        edits = [('run_id', 'wrong'), ('subject', '../escape'), ('film', 'wrong'),
                 ('data', '../outside.npz'), ('data', 'data/runs/sub-01_A.npz'),
                 ('n_windows', 1), ('n_windows', True), ('n_volumes', 95),
                 ('n_volumes', '96'), ('tr', 2.)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows, _ = stage_runs(root)
            for key, value in edits:
                bad = [dict(row) for row in rows]
                bad[0][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    prep.build_windows(root, bad)
                self.assertFalse((root / 'data/windows').exists())
            for bad in ([], rows[:1], rows + [rows[0]], [dict(subject='sub-1')]):
                with self.assertRaises(ValueError):
                    prep.build_windows(root, bad)
                self.assertFalse((root / 'data/windows').exists())

    def test_invalid_saved_starts_and_masks_rejected_before_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows, runs = stage_runs(root)
            for name, bad in (('window_starts', runs[0]['window_starts'] - 1),
                              ('decoder_valid', np.zeros(96, bool))):
                np.savez(root / rows[0]['data'], **dict(runs[0], **{name: bad}))
                with self.assertRaises(ValueError):
                    prep.build_windows(root, rows)
                self.assertFalse((root / 'data/windows').exists())

    def test_existing_destinations_never_overwritten(self):
        for destination in ('data/windows', 'manifests/fold_indices', 'manifests/folds.json',
                            'manifests/window_index.json', 'manifests/fold_window_hashes.json'):
            with self.subTest(destination=destination), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                rows, _ = stage_runs(root)
                path = root / destination
                if path.suffix:
                    path.write_text('preserve', encoding='utf-8')
                else:
                    path.mkdir()
                with self.assertRaises(FileExistsError):
                    prep.build_windows(root, rows)
                if path.suffix:
                    self.assertEqual(path.read_text(), 'preserve')


@unittest.skipUnless(PREPARED_ROOT and HAS_NILEARN,
                     'Set EMOFILM_PREPARED_ROOT and install Nilearn for existing-input regression')
class ExistingInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(PREPARED_ROOT)
        with (cls.root / 'manifests/runs.csv').open(newline='') as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.columns = json.loads((cls.root / 'manifests/columns.json').read_text())

    def test_all_399_runs_from_saved_ratings_preserve_complete_buffers(self):
        self.assertEqual(len(self.rows), 399)
        ratings = {}
        invalid_finite = dict(annotation=0, decoder_target=0)
        for row in self.rows:
            film = row['film']
            if film not in ratings:
                directory = self.root / 'sources/ratings'
                ratings[film] = prep.load_ratings(directory / f'Annot_{film}_stim.tsv.gz',
                                                  directory / f'Annot_{film}_stim.json', self.columns)
            with self.subTest(run=row['run_id']), np.load(self.root / row['data'], allow_pickle=False) as old:
                prep.validate_run(old)
                values, times = ratings[film]
                actual = prep.build_run(old['fmri'], float(row['movie_onset']),
                                        float(row['movie_duration']), values, times)
                self.assertEqual(set(actual), set(old.files))
                for name in actual:
                    self.assertEqual(actual[name].dtype, old[name].dtype, name)
                    if name in ('hrf', 'hrf_filtered'):
                        np.testing.assert_allclose(actual[name], old[name], rtol=0, atol=1e-6, err_msg=name)
                    else:
                        np.testing.assert_array_equal(actual[name], old[name], err_msg=name)
                for name, mask in (('annotation', 'annotation_valid'), ('decoder_target', 'decoder_valid')):
                    invalid_finite[name] += int(np.isfinite(actual[name][~actual[mask]]).all(axis=1).sum())
        self.assertGreater(invalid_finite['decoder_target'], 0)

    def test_existing_window_values_and_run_order(self):
        selected = [i for i, row in enumerate(self.rows) if row['clock_source'] != 'official_func_events']
        for subject in sorted({row['subject'] for row in self.rows})[:3]:
            selected.append(next(i for i, row in enumerate(self.rows) if row['subject'] == subject))
        selected = sorted(set(selected))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'data/runs').mkdir(parents=True)
            rows = []
            for ri in selected:
                row = dict(self.rows[ri])
                row['n_windows'], row['n_volumes'] = int(row['n_windows']), int(row['n_volumes'])
                row['tr'] = float(row['tr'])
                with np.load(self.root / row['data'], allow_pickle=False) as data:
                    np.savez(root / row['data'], **{name: data[name] for name in data.files})
                rows.append(row)
            prep.build_windows(root, rows)
            old = {name: np.load(self.root / f'data/windows/{name}.npy', mmap_mode='r', allow_pickle=False)
                   for name in ('fmri421', 'targets', 'run_index', 'start_tr')}
            new = {name: np.load(root / f'data/windows/{name}.npy', mmap_mode='r', allow_pickle=False)
                   for name in old}
            try:
                for local_index, ri in enumerate(selected):
                    old_ix = np.flatnonzero(old['run_index'] == ri)
                    new_ix = np.flatnonzero(new['run_index'] == local_index)
                    for name in ('fmri421', 'targets', 'start_tr'):
                        np.testing.assert_array_equal(new[name][new_ix], old[name][old_ix])
            finally:
                for array in list(old.values()) + list(new.values()):
                    array._mmap.close()


if __name__ == '__main__':
    unittest.main()
