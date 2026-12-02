from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from emofilm_cpm.reconstruction import compare_frame


REFERENCE = Path(__file__).resolve().parents[1] / "reference/legacy399"
P_COLUMNS = ("p_raw", "p_holm", "p_signflip", "p_signflip_holm")


class ReconstructionStatisticsTests(unittest.TestCase):
    def test_p_values_must_be_finite_and_in_range_on_both_sides(self):
        for column in P_COLUMNS:
            for value in (-1e-12, 1 + 1e-12, np.nan, np.inf, -np.inf):
                for side in ("actual", "expected", "both"):
                    with self.subTest(column=column, value=value, side=side):
                        valid = 0.0 if value < 0 else 1.0
                        actual = pd.DataFrame({column: [value if side != "expected" else valid]})
                        expected = pd.DataFrame({column: [value if side != "actual" else valid]})
                        self.assertFalse(compare_frame(actual, expected)["passed"])

    def test_small_p_values_cannot_be_zeroed_or_rescaled(self):
        for column in P_COLUMNS:
            for value in (1e-250, 1e-20, 1.8023429001330466e-7):
                for replacement in (0.0, value * 2, value / 2):
                    with self.subTest(column=column, value=value, replacement=replacement):
                        actual = pd.DataFrame({column: [replacement]})
                        expected = pd.DataFrame({column: [value]})
                        self.assertFalse(compare_frame(actual, expected)["passed"])

    def test_zero_and_one_are_valid_but_zero_has_no_absolute_tolerance(self):
        for column in P_COLUMNS:
            with self.subTest(column=column):
                expected = pd.DataFrame({column: [0.0, 1.0]})
                self.assertTrue(compare_frame(expected.copy(), expected)["passed"])
                actual = expected.copy()
                actual.loc[0, column] = 1e-250
                self.assertFalse(compare_frame(actual, expected)["passed"])

    def test_p_relative_tolerance(self):
        for column in P_COLUMNS:
            for value in (1e-250, 1e-20, 1e-7, 0.5):
                for relative_error, passed in ((5e-9, True), (2e-8, False)):
                    with self.subTest(column=column, value=value, relative_error=relative_error):
                        actual = pd.DataFrame({column: [value * (1 + relative_error)]})
                        expected = pd.DataFrame({column: [value]})
                        result = compare_frame(actual, expected)
                        self.assertEqual(result["passed"], passed)
                        self.assertEqual(result["columns"][column]["atol"], 0.0)
                        self.assertEqual(result["columns"][column]["rtol"], 1e-8)

    def test_saved_all600_p_differences_remain_accepted(self):
        # Worst relative differences observed against the saved all600 tables.
        actual = pd.DataFrame({
            "p_raw": [3.978767316989521e-6, 0.2943555537402046],
            "p_holm": [1.5915069267958085e-5, 0.0118613887811454],
        })
        expected = pd.DataFrame({
            "p_raw": [3.978767316091303e-6, 0.2943555537402028],
            "p_holm": [1.591506926436521e-5, 0.0118613887811451],
        })
        self.assertTrue(compare_frame(actual, expected)["passed"])

    def test_p_significance_boundary_remains_strict(self):
        for column in P_COLUMNS:
            with self.subTest(column=column):
                actual = pd.DataFrame({column: [0.05 + 1e-12]})
                expected = pd.DataFrame({column: [0.05 - 1e-12]})
                self.assertFalse(compare_frame(actual, expected)["passed"])

    def test_metric_tolerances_are_unchanged(self):
        for column in ("r", "mse", "r2", "mean", "ci_low", "ci_high", "delta_r", "t"):
            for delta, passed in ((1.4e-6, True), (1.6e-6, False)):
                with self.subTest(column=column, delta=delta):
                    actual = pd.DataFrame({column: [0.5 + delta]})
                    expected = pd.DataFrame({column: [0.5]})
                    result = compare_frame(actual, expected)
                    self.assertEqual(result["passed"], passed)
                    self.assertEqual(result["columns"][column]["atol"], 1e-6)
                    self.assertEqual(result["columns"][column]["rtol"], 1e-6)

    def test_reference_tables_and_small_p_corruption(self):
        paths = ("reconstruction/planned_contrasts.csv",
                 "component_pool/neural/contrasts.csv",
                 "component_pool/annotation_matched/contrasts.csv")
        corrupted = 0
        for path in paths:
            expected = pd.read_csv(REFERENCE / path)
            with self.subTest(path=path):
                self.assertTrue(compare_frame(expected.copy(), expected)["passed"])
            for column in P_COLUMNS:
                if column not in expected:
                    continue
                mask = (expected[column] > 0) & (expected[column] < 1e-6)
                for index in expected.index[mask]:
                    with self.subTest(path=path, column=column, index=index):
                        actual = expected.copy()
                        actual.loc[index, column] = -1e-12
                        corrupted += 1
                        self.assertFalse(compare_frame(actual, expected)["passed"])
        self.assertEqual(corrupted, 10)


if __name__ == "__main__":
    unittest.main()
