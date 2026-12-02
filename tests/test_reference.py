"""Portable reference integration and corruption tests; no experiment execution."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats

from emofilm_cpm import reference as ref


REFERENCE = Path(__file__).resolve().parents[1] / "reference/legacy399"


class PairedStatisticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = pd.Series([.7, .6, .9, .8], index=["s1", "s2", "s3", "s4"])
        self.b = pd.Series([.5, .55, .6, .85], index=self.a.index)

    def test_alignment_t_interval_and_dz(self) -> None:
        actual = ref.paired_stats(self.a, self.b.iloc[::-1])
        delta = (self.a - self.b).to_numpy()
        test = stats.ttest_1samp(delta, 0, alternative="two-sided")
        half = stats.t.ppf(.975, 3) * stats.sem(delta)
        self.assertAlmostEqual(actual["t"], test.statistic)
        self.assertAlmostEqual(actual["p_raw"], test.pvalue)
        self.assertAlmostEqual(actual["ci_low"], delta.mean() - half)
        self.assertAlmostEqual(actual["ci_high"], delta.mean() + half)
        self.assertAlmostEqual(actual["dz"], delta.mean() / delta.std(ddof=1))
        self.assertEqual(actual["subjects_positive"], 3)
        self.assertEqual(actual["df"], 3)

    def test_reversing_contrast_reverses_sign_not_p(self) -> None:
        ab = ref.paired_stats(self.a, self.b)
        ba = ref.paired_stats(self.b, self.a)
        self.assertAlmostEqual(ab["t"], -ba["t"])
        self.assertAlmostEqual(ab["dz"], -ba["dz"])
        self.assertAlmostEqual(ab["ci_low"], -ba["ci_high"])
        self.assertAlmostEqual(ab["p_raw"], ba["p_raw"])

    def test_bad_pair_keys_nonfinite_and_degenerate(self) -> None:
        bad = [
            self.b.iloc[:-1], self.b.rename(index={"s4": "other"}),
            pd.Series([1., 2., 3., 4.], index=["s1", "s1", "s3", "s4"]),
            self.b.mask(self.b.index == "s1", np.nan),
            self.b.mask(self.b.index == "s1", np.inf), self.a.copy(),
        ]
        for other in bad:
            with self.subTest(other=other), self.assertRaises(ref.VerificationError):
                ref.paired_stats(self.a, other)

    def test_holm_known_family_and_order(self) -> None:
        np.testing.assert_allclose(ref.holm([.03, .01, .04, .002]), [.06, .03, .06, .008])
        np.testing.assert_allclose(ref.holm([.01, .01, .9]), [.03, .03, .9])
        for values in ([], [np.nan], [np.inf], [-.1], [1.1]):
            with self.subTest(values=values), self.assertRaises(ref.VerificationError):
                ref.holm(values)

    def test_tiny_p_tampering_is_not_hidden_by_absolute_tolerance(self) -> None:
        expected = pd.DataFrame({"key": ["x"], "p_raw": [1e-20]})
        actual = expected.assign(p_raw=0.)
        with self.assertRaisesRegex(ref.VerificationError, "p_raw"):
            ref._compare(actual, expected, ["key"], "tiny p")

    def test_comparison_is_keyed_and_requires_complete_schema(self) -> None:
        expected = pd.DataFrame({"key": ["a", "b"], "score": [.2, .4]})
        ref._compare(expected.iloc[::-1], expected, ["key"], "order")
        for actual in (expected.iloc[:1], pd.concat([expected, expected.iloc[:1]]),
                       expected.drop(columns="score"), expected.assign(score=[.4, .2])):
            with self.subTest(actual=actual), self.assertRaises(ref.VerificationError):
                ref._compare(actual, expected, ["key"], "bad")


class ReferenceIntegrationTests(unittest.TestCase):
    def changed_table(self, section: str, name: str, transform):
        """Change only in-memory copies; the checked-in reference is never edited."""
        original = ref._read

        def read(directory: Path, table: str, keys: list[str]) -> pd.DataFrame:
            frame = original(directory, table, keys)
            if Path(directory).name == section and table == name:
                return transform(frame.copy(deep=True))
            return frame

        return patch.object(ref, "_read", side_effect=read)

    @staticmethod
    def change_cell(frame: pd.DataFrame, column: str, value) -> pd.DataFrame:
        if isinstance(value, float) and pd.api.types.is_integer_dtype(frame[column]):
            frame[column] = frame[column].astype(float)
        frame.loc[frame.index[0], column] = value
        return frame

    def test_main_reference_integration(self) -> None:
        result = ref.verify_main(REFERENCE / "main")
        self.assertEqual(result["folds"], 6300)
        self.assertEqual(result["conditions"], 21)
        self.assertEqual(result["seeds"], 10)
        self.assertEqual(result["subjects"], 30)
        self.assertEqual(result["activation_counts"], ref.ACTIVATIONS)
        self.assertEqual(result["comparisons"], 44)
        comparator = result["control7_vs_feeling_only"]
        self.assertEqual(len(comparator), 2)
        self.assertEqual({r["a"] for r in comparator}, {"400:control7"})
        self.assertEqual({r["b"] for r in comparator}, {"400:feeling_only"})
        self.assertTrue(all(r["df"] == 29 for r in comparator))

    def test_full_portable_bundle(self) -> None:
        result = ref.verify_reference(REFERENCE)
        self.assertEqual(result["routes"]["folds"], 2880)
        self.assertEqual(result["routes"]["seeds"], [4, 5, 42, 456])
        self.assertEqual(result["matched_temporal"]["folds"], 720)
        self.assertEqual(result["residual"]["status"], "means_only")
        self.assertFalse(result["residual"]["inference_verified"])

    def test_all_input_row_orders_are_irrelevant(self) -> None:
        original = ref._read

        def shuffled(directory: Path, name: str, keys: list[str]) -> pd.DataFrame:
            return original(directory, name, keys).sample(frac=1, random_state=17).reset_index(drop=True)

        with patch.object(ref, "_read", side_effect=shuffled):
            self.assertEqual(ref.verify_reference(REFERENCE)["status"], "verified")

    def test_missing_duplicate_and_unexpected_main_keys(self) -> None:
        transforms = [
            lambda frame: frame.iloc[1:],
            lambda frame: pd.concat([frame, frame.iloc[:1]], ignore_index=True),
            lambda frame: self.change_cell(frame, "subject", "sub-S12"),
            lambda frame: self.change_cell(frame, "seed", 999),
            lambda frame: self.change_cell(frame, "condition", "unknown"),
        ]
        for transform in transforms:
            with self.subTest(transform=transform), self.changed_table("main", "fold_metrics", transform):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_main(REFERENCE / "main")

    def test_main_nonfinite_and_score_tampering(self) -> None:
        for value in (np.nan, np.inf, -np.inf, .123456):
            with self.subTest(value=value), self.changed_table(
                "main", "fold_metrics", lambda frame: self.change_cell(frame, "mean_r", value),
            ):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_main(REFERENCE / "main")

    def test_activation_and_window_counts(self) -> None:
        for column, value in (("revision", "unexpected_activation"), ("n_windows", 1),
                              ("n_unique_timepoints", 1.5)):
            with self.subTest(column=column), self.changed_table(
                "main", "fold_metrics", lambda frame: self.change_cell(frame, column, value),
            ):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_main(REFERENCE / "main")

    def test_main_derived_tables_and_pair_assignment_tampering(self) -> None:
        for table, column in (("seed_metrics", "mean_r"), ("subject_metrics", "unique_r"),
                              ("condition_summary", "sd_seeds"), ("paired_comparisons", "dz"),
                              ("paired_comparisons", "ci_low"), ("paired_comparisons", "p_uncorrected")):
            with self.subTest(table=table, column=column), self.changed_table(
                "main", table, lambda frame: self.change_cell(frame, column, .123456),
            ):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_main(REFERENCE / "main")

        def swap_scores(frame: pd.DataFrame) -> pd.DataFrame:
            frame.loc[[0, 1], "mean_r"] = frame.loc[[1, 0], "mean_r"].to_numpy()
            return frame

        with self.changed_table("main", "subject_metrics", swap_scores):
            with self.assertRaisesRegex(ref.VerificationError, "mean_r"):
                ref.verify_main(REFERENCE / "main")

    def test_control7_comparator_cannot_be_substituted(self) -> None:
        def substitute(frame: pd.DataFrame) -> pd.DataFrame:
            frame.loc[frame.comparison == "control7_vs_feeling7", "b"] = "400:feeling7_noskip"
            return frame

        with self.changed_table("main", "paired_comparisons", substitute):
            with self.assertRaisesRegex(ref.VerificationError, "mismatch in b"):
                ref.verify_main(REFERENCE / "main")

    def test_routes_reject_incomplete_seed123_and_wrong_holm(self) -> None:
        with self.changed_table("routes", "fold_metrics_complete4", lambda frame: frame.assign(seed=123)):
            with self.assertRaises(ref.VerificationError):
                ref.verify_routes(REFERENCE / "routes")
        for table in ("route_summary_complete4", "skip_gain_vs_feeling"):
            with self.subTest(table=table), self.changed_table(
                "routes", table, lambda frame: frame.assign(p_holm=frame.p_holm / 2),
            ):
                with self.assertRaisesRegex(ref.VerificationError, "p_holm"):
                    ref.verify_routes(REFERENCE / "routes")

    def test_matched_ci_holm_and_validity_counts(self) -> None:
        for table, column, value in (
            ("paired_contrasts", "ci95_low", 0.),
            ("paired_contrasts", "holm_p_two_contrasts", 0.),
            ("seed_subject_scores", "valid_correlations", 1),
            ("seed_subject_scores", "constant_prediction_cells", 1),
            ("participant_seed_averages", "r", .123456),
            ("seed_means", "delta_CS_minus_C", .123456),
        ):
            with self.subTest(column=column), self.changed_table(
                "matched_temporal", table, lambda frame: self.change_cell(frame, column, value),
            ):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_matched_temporal(REFERENCE / "matched_temporal")

    def test_residual_means_not_surrogate_inference(self) -> None:
        with self.changed_table("residual", "summary", lambda frame: frame.assign(temporal_p=.9)):
            result = ref.verify_residual(REFERENCE / "residual")
            self.assertFalse(result["inference_verified"])
            self.assertIn("not recomputed", result["scope"])
        for table in ("summary", "per_seed", "per_film"):
            with self.subTest(table=table), self.changed_table(
                "residual", table, lambda frame: self.change_cell(frame, "partial_r", .123456),
            ):
                with self.assertRaises(ref.VerificationError):
                    ref.verify_residual(REFERENCE / "residual")


class FileAndCLITests(unittest.TestCase):
    def test_missing_file_empty_duplicate_header_and_nonfinite(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ref.VerificationError, "Missing reference file"):
                ref._read(directory, "scores", ["key"])
            for data in ("", "key,r,r\na,1,2\n", "key,r\na,inf\n", "key,r\na,NaN\n",
                         "key,r\n,1\n", "key,r\na,1\na,2\n"):
                with self.subTest(data=data):
                    (directory / "scores.csv").write_text(data, encoding="utf-8")
                    with self.assertRaises(ref.VerificationError):
                        ref._read(directory, "scores", ["key"])

    def test_csv_size_and_row_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "scores.csv").write_text("key,r\na,1\nb,2\n", encoding="utf-8")
            with patch.object(ref, "MAX_CSV_BYTES", 1), self.assertRaisesRegex(ref.VerificationError, "byte limit"):
                ref._read(directory, "scores", ["key"])
            with patch.object(ref, "MAX_ROWS", 1), self.assertRaisesRegex(ref.VerificationError, "row limit"):
                ref._read(directory, "scores", ["key"])

    def test_cli_requires_explicit_reference_directory(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            ref.main([])
        self.assertEqual(error.exception.code, 2)

    def test_module_entry_point_from_unrelated_working_directory(self) -> None:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(REFERENCE.parent / "src")
        with tempfile.TemporaryDirectory() as temp:
            completed = subprocess.run(
                [sys.executable, "-B", "-m", "emofilm_cpm.reference", "--reference-dir", str(REFERENCE)],
                cwd=temp, env=env, capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["main"]["folds"], 6300)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_cli_read_only_without_output_directory(self) -> None:
        output = io.StringIO()
        with patch.object(Path, "mkdir", side_effect=AssertionError("unexpected write")):
            with contextlib.redirect_stdout(output):
                result = ref.main(["--reference-dir", str(REFERENCE)])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "verified")

    def test_cli_explicit_output_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "result"
            args = ["--reference-dir", str(REFERENCE), "--output-dir", str(directory)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ref.main(args), 0)
            path = directory / "verification.json"
            original = path.read_bytes()
            self.assertEqual(json.loads(original)["status"], "verified")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ref.main(args), 1)
            self.assertEqual(path.read_bytes(), original)
            empty = Path(temp) / "existing_empty"
            empty.mkdir()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ref.main(["--reference-dir", str(REFERENCE), "--output-dir", str(empty)]), 1)

    def test_failed_verification_does_not_create_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "output"
            with contextlib.redirect_stderr(io.StringIO()):
                result = ref.main(["--reference-dir", temp, "--output-dir", str(directory)])
            self.assertEqual(result, 1)
            self.assertFalse(directory.exists())

    def test_optional_directories_are_not_silently_reported_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(ref, "verify_main", return_value={"status": "verified"}):
                result = ref.verify_reference(Path(temp))
                self.assertEqual(result["routes"]["status"], "not_included")
                (Path(temp) / "routes").mkdir()
                with self.assertRaises(ref.VerificationError):
                    ref.verify_reference(Path(temp))


if __name__ == "__main__":
    unittest.main()
