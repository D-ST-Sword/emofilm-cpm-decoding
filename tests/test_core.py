import json
from pathlib import Path
import unittest

import numpy as np

from emofilm_cpm import alignment, metrics, residual

ROOT = Path(__file__).resolve().parents[1]


class AlignmentTests(unittest.TestCase):
    def test_no_endpoint_padding(self):
        values = alignment.supported_interp([0, 1, 2], [[10], [20], [30]], [-1, 0, .5, 2, 3])
        np.testing.assert_allclose(values[1:4, 0], [10, 15, 30])
        self.assertTrue(np.isnan(values[[0, 4]]).all())

    def test_bold_delay_direction(self):
        y, valid = alignment.decoder_targets([0, 5.2, 6.5, 9.1], 0,
                                             [0, 1.3, 2.6], [[1], [2], [3]],
                                             movie_duration_seconds=10)
        np.testing.assert_array_equal(valid, [False, True, True, False])
        np.testing.assert_allclose(y[1:3, 0], [1, 2], atol=1e-12)

    def test_movie_end_excluded_despite_supported_delayed_rating(self):
        y, valid = alignment.decoder_targets([9.1, 10., 10.4], 0,
                                             [0, 5, 10], [[1], [2], [3]],
                                             movie_duration_seconds=10)
        np.testing.assert_array_equal(valid, [True, False, False])
        self.assertTrue(np.isnan(y[1:]).all())
        for duration in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                alignment.decoder_targets([0, 1], 0, [0, 1], [[1], [2]],
                                          movie_duration_seconds=duration)

    def test_nonzero_onset_first_delayed_tr_preserves_windows(self):
        tr = 1.3
        for n_scans in (27, 70):
            with self.subTest(n_scans=n_scans):
                y, valid = alignment.decoder_targets(
                    np.arange(n_scans)*tr, 3*tr, [0, 100], [[1], [2]],
                    movie_duration_seconds=100)
                np.testing.assert_array_equal(valid, np.arange(n_scans) >= 7)
                self.assertEqual(y[7, 0], 1.)
                self.assertTrue(np.isnan(y[:7]).all())
                np.testing.assert_array_equal(
                    alignment.window_starts(valid), np.arange(7, n_scans - 19, 5))

    def test_nonzero_onset_last_supported_tr(self):
        tr = 1.3
        y, valid = alignment.decoder_targets(
            np.arange(11)*tr, 3*tr, [0, 2*tr], [[1], [3]],
            movie_duration_seconds=100)
        np.testing.assert_array_equal(np.flatnonzero(valid), [7, 8, 9])
        np.testing.assert_array_equal(y[[7, 9], 0], [1., 3.])
        self.assertTrue(np.isnan(y[10]).all())

    def test_movie_zero_roundoff_and_real_outside(self):
        onset = 3*1.3
        y, valid = alignment.decoder_targets(
            [onset - 1e-8, 3.9, onset, onset + 1e-8], onset,
            [-1, 10], [[1], [12]], movie_duration_seconds=10, delay_trs=0)
        np.testing.assert_array_equal(valid, [False, True, True, True])
        self.assertTrue(np.isnan(y[0]).all())

    def test_nonzero_onset_movie_end_remains_half_open(self):
        tr = 1.3
        end = 7*tr
        y, valid = alignment.decoder_targets(
            [end - 1e-8, end, end + 1e-8], tr, [0, 100], [[0], [100]],
            movie_duration_seconds=6*tr)
        np.testing.assert_array_equal(valid, [True, False, False])
        self.assertTrue(np.isnan(y[1:]).all())

    def test_support_snapping_is_scale_adaptive_not_endpoint_padding(self):
        for scale, origin in ((1e-6, 0.), (1., 0.), (1e3, 0.), (1., 1e6)):
            tr = 1.3*scale
            onset = origin + 3*tr
            lower, upper = .3*scale, 2.6*scale
            for gap in (1e-8, 1e-8*scale):
                with self.subTest(scale=scale, origin=origin, gap=gap):
                    query = np.array([lower-gap, lower, lower+gap,
                                      upper-gap, upper, upper+gap])
                    y, valid = alignment.decoder_targets(
                        onset + 4*tr + query, onset, [lower, upper], [[1], [3]],
                        movie_duration_seconds=100*scale, tr_seconds=tr)
                    np.testing.assert_array_equal(valid, [False, True, True, True, True, False])
                    np.testing.assert_array_equal(y[[1, 4], 0], [1., 3.])
                    self.assertTrue(np.isnan(y[[0, 5]]).all())
                    self.assertGreater(y[2, 0], 1.)
                    self.assertLess(y[3, 0], 3.)
                    strict = alignment.supported_interp([lower, upper], [[1], [3]], query)
                    self.assertTrue(np.isnan(strict[[0, 5]]).all())

    def test_windows_do_not_bridge_gaps(self):
        valid = np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
        np.testing.assert_array_equal(alignment.window_starts(valid, 3, 1), [0, 4, 5])
        self.assertEqual(len(alignment.window_starts(np.zeros(20, dtype=bool))), 0)

    def test_invalid_clocks(self):
        for times in ([0, 0, 1], [2, 1, 0], [0, 1, np.nan]):
            with self.assertRaises(ValueError):
                alignment.supported_interp(times, np.ones((3, 1)), [0])

    def test_loso_subject_disjoint(self):
        subjects = [f'sub-S{i:02}' for i in range(1, 31)]
        folds = alignment.subject_folds(subjects + subjects[:2])
        self.assertEqual(len(folds), 30)
        for f in folds:
            self.assertEqual(len(f['train']), 28)
            self.assertNotIn(f['test'], f['train'])
            self.assertNotIn(f['validation'], f['train'])
            self.assertNotEqual(f['test'], f['validation'])
            self.assertEqual(set(f['train'] + [f['validation'], f['test']]), set(subjects))


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[[0.], [1.], [2.]], [[1.], [2.], [3.]], [[10.], [11.], [12.]]])
        self.p = self.y + np.array([[[.4], [.1], [-.4]], [[.8], [.3], [.1]], [[-.1], [.8], [2.]]])
        self.ids = np.array([0, 1, 2])
        self.runs = np.array([0, 0, 1])
        self.starts = np.array([0, 1, 0])

    def test_flattened_is_not_average_window_correlation(self):
        result = metrics.metrics_from_arrays(self.p, self.y, self.ids, self.runs, self.starts)
        expected = np.corrcoef(self.p.ravel(), self.y.ravel())[0, 1]
        self.assertAlmostEqual(result['mean_r'], expected)
        by_window = np.mean([np.corrcoef(a[:, 0], b[:, 0])[0, 1] for a, b in zip(self.p, self.y)])
        self.assertNotAlmostEqual(expected, by_window, places=3)
        self.assertEqual(result['n_unique_timepoints'], 7)

    def test_matches_original_scorer(self):
        from emofilm_cpm._scoring_definitions import metrics_from_arrays as original
        actual = metrics.metrics_from_arrays(self.p, self.y, self.ids, self.runs, self.starts)
        self.assertEqual(actual, original(self.p, self.y, self.ids, self.runs, self.starts))

    def test_no_cross_run_merging_and_order_invariant(self):
        keys, p, y = metrics.unique_timepoints(self.p, self.y, self.ids, self.runs, self.starts)
        self.assertEqual(len(keys), 7)
        order = [2, 0, 1]
        other = metrics.unique_timepoints(self.p[order], self.y[order], self.ids[order], self.runs, self.starts)
        for actual, expected in zip(other, (keys, p, y)):
            np.testing.assert_array_equal(actual, expected)

    def test_duplicate_ids_and_conflicting_targets_rejected(self):
        with self.assertRaises(ValueError):
            metrics.unique_timepoints(self.p, self.y, np.array([0, 0, 2]), self.runs, self.starts)
        wrong = self.y.copy()
        wrong[1, 0, 0] = 100
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            metrics.unique_timepoints(self.p, wrong, self.ids, self.runs, self.starts)

    def test_constant_and_nonfinite_predictions_are_not_zero_correlations(self):
        for p in [np.zeros_like(self.p), np.full_like(self.p, np.nan)]:
            result = metrics.metrics_from_arrays(p, self.y, self.ids, self.runs, self.starts)
            self.assertIsNone(result['mean_r'])
            self.assertEqual(result['per_dimension_r'], [None])


class ResidualTests(unittest.TestCase):
    def test_all_shifts_against_direct_residualization(self):
        rng = np.random.default_rng(725)
        for n in [80, 101]:
            x = rng.normal(size=(n, 5))
            y = np.cumsum(rng.normal(size=(n, 8)), axis=0)
            q, e = residual.project(x, y)
            np.testing.assert_allclose(q.T @ e, 0, atol=1e-12)
            ey, ep = e[:, :4], e[:, 4:]
            curves, ratio = residual.shifted_partial_curves(q, ey, ep)
            self.assertGreater(ratio, 0)
            for k in range(n):
                shifted = np.roll(ep, k, axis=0)
                shifted -= q @ (q.T @ shifted)
                np.testing.assert_allclose(curves[k], residual.pearson_columns(ey, shifted), atol=1e-12)

    def test_rank_deficient_and_constant_covariates(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(100, 2))
        x = np.column_stack([x, x[:, 0], np.ones(100)])
        y = rng.normal(size=(100, 3))
        q, e = residual.project(x, y)
        self.assertEqual(q.shape[1], 3)
        design = np.column_stack([np.ones(100), x])
        direct = y - design @ np.linalg.lstsq(design, y, rcond=1e-10)[0]
        np.testing.assert_allclose(e, direct, atol=1e-12)

    def test_holm_correct_order_and_integer_input(self):
        np.testing.assert_allclose(residual.holm([.0001, .0001]), [.0002, .0002])
        np.testing.assert_allclose(residual.holm([.04, .001]), [.04, .002])
        np.testing.assert_allclose(residual.holm([0, 1]), [0, 1])
        for values in ([np.nan], [-.1], [1.1]):
            with self.assertRaises(ValueError):
                residual.holm(values)

    def test_cutoff_must_preserve_intercept(self):
        rng = np.random.default_rng(1)
        x = np.repeat(rng.normal(size=(100, 1)), 30, axis=1)
        y = rng.normal(size=(100, 2)) + 10
        with self.assertRaisesRegex(ValueError, 'intercept'):
            residual.project(x, y, cutoff=.9)
        q, e = residual.project(x, y)
        np.testing.assert_allclose(e.mean(axis=0), 0, atol=1e-12)
        self.assertTrue(np.isfinite(residual.shifted_partial_curves(q, e[:, :1], e[:, 1:])[0]).all())

    def test_surrogate_design_must_include_intercept(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=100)
        x -= x.mean()
        q = (x / np.linalg.norm(x))[:, None]
        y = rng.normal(size=(100, 2)) + 10
        e = y - q @ (q.T @ y)
        with self.assertRaisesRegex(ValueError, 'intercept'):
            residual.shifted_partial_curves(q, e[:, :1], e[:, 1:])


if __name__ == '__main__':
    unittest.main()
