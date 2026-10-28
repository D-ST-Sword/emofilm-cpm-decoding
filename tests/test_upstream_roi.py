import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import linalg

from emofilm_cpm.upstream_roi import (
    ATAG_LABELS, HO_COLUMNS, ROI_LABELS, VTA_LABELS, extract_run, verify_vta_cache,
)

try:
    import nibabel as nib
    import nilearn
    from nilearn.maskers import NiftiLabelsMasker
    from nilearn.signal import clean
except ImportError:
    nib = None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def population_reference(values):
    result = values - values.mean(axis=0)
    scale = result.std(axis=0)
    scale[scale < np.finfo(np.float64).eps] = 1
    return result / scale


@unittest.skipIf(nib is None, 'Upstream NIfTI dependencies are not installed')
class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.shape = (12, 10, 8)
        self.n = 80
        self.affine = np.diag([2., 2., 2., 1.])
        rng = np.random.default_rng(142)
        self.bold = rng.normal(50, 2, self.shape + (self.n,)).astype(np.float32)
        self.bold_path = self.save('bold', self.bold)
        self.labels = {}
        for name, width in [('schaefer', 400), ('ho', 15)]:
            values = np.zeros(np.prod(self.shape), dtype=np.int16)
            values[1:2 * width + 1] = np.repeat(np.arange(1, width + 1), 2)
            self.labels[name] = values.reshape(self.shape)
        self.maps = {}
        for name, width in [('vta', 2), ('atag', 7)]:
            values = np.zeros((np.prod(self.shape), width), dtype=np.float32)
            values[120:152] = rng.uniform(0.01, 0.9, (32, width))
            self.maps[name] = values.reshape(self.shape + (width,))
        self.atlases = {name: self.save(name, values)
                        for name, values in {**self.labels, **self.maps}.items()}

    def save(self, name, values, affine=None, unit='sec', tr=1.3):
        image = nib.Nifti1Image(values, self.affine if affine is None else affine)
        image.header.set_xyzt_units('mm', unit)
        if values.ndim == 4:
            image.header.set_zooms((2, 2, 2, tr))
        path = self.root / (name + '.nii.gz')
        nib.save(image, path)
        return path

    def extract(self, **kwargs):
        arguments = dict(bold_path=self.bold_path, atlas_paths=self.atlases,
                         expected_volumes=self.n)
        arguments.update(kwargs)
        return extract_run(**arguments)

    def reference(self):
        # 0.12.x directly exercises the original standardize=True behavior.
        legacy = tuple(int(part) for part in nilearn.__version__.split('.')[:2]) < (0, 13)
        blocks = []
        for name in ('schaefer', 'ho'):
            masker = NiftiLabelsMasker(
                labels_img=str(self.atlases[name]), standardize=legacy,
                detrend=True, low_pass=0.10, high_pass=0.01, t_r=1.3,
                reports=False,
            )
            values = masker.fit_transform(str(self.bold_path))
            if not legacy:
                values = population_reference(values)
            blocks.append(values if name == 'schaefer' else values[:, HO_COLUMNS])
        for name in ('vta', 'atag'):
            maps = self.maps[name].reshape(-1, self.maps[name].shape[-1])
            support = np.any(maps != 0, axis=1)
            raw = linalg.lstsq(maps[support], self.bold.reshape(-1, self.n)[support])[0].T
            values = clean(raw, detrend=True, standardize=legacy,
                           standardize_confounds=True, t_r=1.3,
                           low_pass=0.10, high_pass=0.01)
            blocks.append(values if legacy else population_reference(values))
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def test_masker_and_independent_full_support_ols_parity(self):
        actual = self.extract()
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape, (self.n, 421))
        self.assertEqual(len(ROI_LABELS), 421)
        self.assertEqual(HO_COLUMNS, (0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13))
        self.assertEqual(ROI_LABELS[400:412], (
            'Amygdala_L', 'Amygdala_R', 'Caudate_L', 'Caudate_R',
            'Putamen_L', 'Putamen_R', 'Pallidum_L', 'Pallidum_R',
            'Thalamus_L', 'Thalamus_R', 'NAcc_L', 'NAcc_R',
        ))
        self.assertEqual(ROI_LABELS[412:414], VTA_LABELS)
        self.assertEqual(ROI_LABELS[414:], ATAG_LABELS)
        np.testing.assert_allclose(actual, self.reference(), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(actual.std(axis=0), 1, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(actual.mean(axis=0), 0, atol=2e-6)

    def test_integer_and_float_inputs_agree(self):
        values = np.rint(self.bold * 10).astype(np.int16)
        integer = self.save('integer', values)
        floating = self.save('floating', values.astype(np.float32))
        np.testing.assert_array_equal(self.extract(bold_path=integer),
                                      self.extract(bold_path=floating))

    def test_scaled_integer_nifti(self):
        values = np.rint(self.bold * 10).astype(np.int16)
        image = nib.load(self.save('scaled', values))
        image.header.set_slope_inter(0.25, 3.)
        path = self.root / 'scaled.nii.gz'
        nib.save(image, path)
        floating = self.save('scaled_float', nib.load(path).get_fdata(dtype=np.float32))
        np.testing.assert_array_equal(self.extract(bold_path=path),
                                      self.extract(bold_path=floating))

    def test_millisecond_header_and_stored_tr_precision(self):
        milliseconds = self.save('milliseconds', self.bold, unit='msec', tr=1300.)
        np.testing.assert_array_equal(self.extract(), self.extract(bold_path=milliseconds))

    def test_volume_and_tr_mismatch(self):
        for n in (self.n - 1, self.n + 1, 0, 1.5, True):
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.extract(expected_volumes=n)
        for unit, tr in [('unknown', 1.3), ('sec', 1.31), ('msec', 1.3)]:
            with self.subTest(unit=unit, tr=tr), self.assertRaises(ValueError):
                self.extract(bold_path=self.save('bad_clock', self.bold, unit=unit, tr=tr))
        for tr in (0, -1, 5, float('nan'), True):
            with self.subTest(expected_tr=tr), self.assertRaises(ValueError):
                self.extract(expected_tr=tr)

    def test_wrong_dimensionality_and_missing_keys(self):
        with self.assertRaises(ValueError):
            self.extract(bold_path=self.save('three_d', self.bold[..., 0]))
        with self.assertRaises(ValueError):
            self.extract(atlas_paths={key: path for key, path in self.atlases.items() if key != 'ho'})

    def test_affine_and_shape_mismatch_rejected_before_extraction(self):
        for name, values in self.maps.items():
            affine = self.affine.copy()
            affine[0, 3] = 0.001
            for kind, changed, grid in [('affine', values, affine),
                                        ('shape', values[:-1], self.affine)]:
                paths = dict(self.atlases, **{name: self.save('bad_grid', changed, grid)})
                with self.subTest(name=name, kind=kind), patch.object(
                        NiftiLabelsMasker, 'fit_transform') as fit:
                    with self.assertRaises(ValueError):
                        self.extract(atlas_paths=paths)
                    fit.assert_not_called()

    def test_opposite_x_label_affine_matches_historical_masker(self):
        baseline = self.extract()
        affine = self.affine.copy()
        affine[0, 0] = -2
        affine[0, 3] = 2 * (self.shape[0] - 1)
        for name, values in self.labels.items():
            self.atlases[name] = self.save(name + '_flipped', values[::-1], affine)
        np.testing.assert_array_equal(self.extract(), baseline)
        np.testing.assert_allclose(self.extract(), self.reference(), rtol=2e-6, atol=2e-6)

    def test_label_resampling_cannot_drop_rois(self):
        affine = self.affine.copy()
        affine[0, 3] = 2 * self.shape[0]
        self.atlases['ho'] = self.save('disjoint_ho', self.labels['ho'], affine)
        with self.assertRaises(ValueError):
            self.extract()

    def test_labels_must_be_complete_integer_sets(self):
        for name in ('schaefer', 'ho'):
            for value in (0, 0.5, np.nan):
                values = self.labels[name].astype(np.float32)
                values[values == 1] = value
                paths = dict(self.atlases, **{name: self.save('bad_labels', values)})
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.extract(atlas_paths=paths)

    def test_maps_width_support_rank_probability(self):
        for name in ('vta', 'atag'):
            original = self.maps[name]
            duplicate = original.copy()
            duplicate[..., -1] = duplicate[..., 0]
            variants = [original[..., :-1], original[..., 0],
                        np.zeros_like(original), duplicate]
            for value in (-0.1, 1.1, np.nan, np.inf):
                changed = original.copy()
                changed.flat[0] = value
                variants.append(changed)
            for index, values in enumerate(variants):
                paths = dict(self.atlases, **{name: self.save('bad_map', values)})
                with self.subTest(name=name, case=index), self.assertRaises(ValueError):
                    self.extract(atlas_paths=paths)

    def test_nonfinite_bold_rejected_including_outside_roi_support(self):
        for value in (np.nan, np.inf, -np.inf):
            values = self.bold.copy()
            values[-1, -1, -1, -1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.extract(bold_path=self.save('nonfinite', values))

    def test_no_global_warning_or_environment_changes(self):
        import os
        import warnings

        environment = dict(os.environ)
        filters = list(warnings.filters)
        self.extract()
        self.assertEqual(dict(os.environ), environment)
        self.assertEqual(warnings.filters, filters)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache_path = self.root / 'cache.npz'
        self.metadata_path = self.root / 'metadata.json'
        signals = np.empty(2, dtype=object)
        signals[:] = [np.arange(12, dtype=np.float32).reshape(6, 2),
                      np.arange(16, dtype=np.float32).reshape(8, 2)]
        self.cache = dict(vta_timeseries=signals, valid_indices=np.arange(2),
                          subjects=np.array(['sub-S01', 'sub-S02']),
                          films=np.array(['Film', 'Film']), n_volumes=np.array([6, 8]),
                          roi_labels=np.array(VTA_LABELS))
        self.metadata = dict(
            roi_labels=list(VTA_LABELS), reference_dataset_sha256='a' * 64,
            derived_maps=dict(sha256='b' * 64),
            signal_summary=dict(n_runs=2, n_subjects=2, n_timepoints=14),
            extraction=dict(source_derivative='space-MNI_desc-ppres_bold', backend='bbox',
                            detrend=True, high_pass_hz=0.01, low_pass_hz=0.10,
                            tr_seconds=1.3, standardize=True),
        )
        self.expected_runs = [dict(subject='sub-S01', film='Film', n_volumes=6),
                              dict(subject='sub-S02', film='Film', n_volumes=8)]
        self.write_fixture()

    def write_fixture(self):
        np.savez(self.cache_path, **self.cache)
        self.metadata['cache_sha256'] = sha256(self.cache_path)
        self.metadata_path.write_text(json.dumps(self.metadata), encoding='utf-8')
        self.arguments = dict(expected_cache_sha256=sha256(self.cache_path),
                              expected_metadata_sha256=sha256(self.metadata_path),
                              expected_runs=self.expected_runs,
                              expected_reference_sha256='a' * 64,
                              expected_maps_sha256='b' * 64)

    def verify(self, **kwargs):
        return verify_vta_cache(self.cache_path, self.metadata_path,
                                **{**self.arguments, **kwargs})

    def test_valid_cache_with_and_without_expected_runs(self):
        for expected in (self.expected_runs, None):
            runs = self.verify(expected_runs=expected)
            self.assertEqual(len(runs), 2)
            for before, after in zip(self.cache['vta_timeseries'], runs):
                self.assertEqual(after.dtype, np.float32)
                np.testing.assert_array_equal(before, after)

    def test_hashes_checked_before_pickle_loading(self):
        for name in ('expected_cache_sha256', 'expected_metadata_sha256'):
            for wrong in ('c' * 64, '', None):
                with self.subTest(name=name, wrong=wrong), patch(
                        'emofilm_cpm.upstream_roi.np.load') as loader:
                    with self.assertRaises(ValueError):
                        self.verify(**{name: wrong})
                    loader.assert_not_called()
        self.cache_path.write_bytes(self.cache_path.read_bytes() + b'changed')
        with patch('emofilm_cpm.upstream_roi.np.load') as loader:
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.verify()
            loader.assert_not_called()

    def test_metadata_tampering_checked_before_loading(self):
        self.metadata_path.write_text('{}', encoding='utf-8')
        with patch('emofilm_cpm.upstream_roi.np.load') as loader:
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.verify()
            loader.assert_not_called()

    def test_expected_source_and_map_binding(self):
        for name in ('expected_reference_sha256', 'expected_maps_sha256'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.verify(**{name: 'c' * 64})

    def test_wrong_expected_run_order_length_or_identity(self):
        variants = [self.expected_runs[::-1], self.expected_runs[:1],
                    [dict(self.expected_runs[0], n_volumes=7), self.expected_runs[1]],
                    [dict(self.expected_runs[0], subject='sub-S03'), self.expected_runs[1]]]
        for expected in variants:
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                self.verify(expected_runs=expected)

    def test_cache_labels_indices_and_lengths(self):
        cases = [('roi_labels', np.array(VTA_LABELS[::-1])),
                 ('valid_indices', np.array([1, 0])),
                 ('valid_indices', np.array([0., 1.])),
                 ('subjects', np.array(['sub-S01', 'sub-S01'])),
                 ('films', np.array(['Film'])),
                 ('n_volumes', np.array([7, 8])),
                 ('n_volumes', np.array([6., 8.])),
                 ('n_volumes', np.array([0, 8]))]
        for key, value in cases:
            old = self.cache[key]
            self.cache[key] = value
            self.write_fixture()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
            self.cache[key] = old

    def test_cache_missing_array_and_bad_signals(self):
        labels = self.cache.pop('roi_labels')
        self.write_fixture()
        with self.assertRaises(ValueError):
            self.verify()
        self.cache['roi_labels'] = labels
        for values in (np.ones((6, 2)), np.zeros((6, 3)), np.full((6, 2), np.nan)):
            self.cache['vta_timeseries'][0] = values
            self.write_fixture()
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                self.verify()

    def test_metadata_contract(self):
        cases = [('roi_labels', list(VTA_LABELS[::-1])),
                 ('signal_summary', dict(n_runs=3, n_subjects=2, n_timepoints=14)),
                 ('extraction', dict(self.metadata['extraction'], standardize='zscore_sample'))]
        for key, value in cases:
            old = self.metadata[key]
            self.metadata[key] = value
            self.write_fixture()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
            self.metadata[key] = old


if __name__ == '__main__':
    unittest.main()
