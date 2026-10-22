"""Synthetic guards and frozen-kernel fingerprints; no neural training."""

import copy
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from emofilm_cpm import physiology_analysis as replay


class ArrayTests(unittest.TestCase):
    def test_scalar_float_exact(self):
        row = replay.array_comparison(np.array(1.3), np.array(1.3))
        self.assertTrue(row["passed"])
        self.assertTrue(row["bitwise_equal"])

    def test_scalar_float_difference_and_tolerance(self):
        a, b = np.array(1.0), np.array(np.nextafter(1.0, 2.0))
        row = replay.array_comparison(a, b)
        self.assertFalse(row["passed"])
        self.assertEqual(row["first_exact_mismatches"][0]["index"], [])
        row = replay.array_comparison(a, b, atol=1e-15)
        self.assertTrue(row["passed"])
        self.assertFalse(row["exact_values"])

    def test_scalar_nonfinite(self):
        for a, b, expected in [(np.nan, np.nan, True), (np.inf, np.inf, True),
                               (np.inf, -np.inf, False), (np.nan, 0.0, False)]:
            with self.subTest(a=a, b=b):
                row = replay.array_comparison(np.array(a), np.array(b), 100, 100)
                self.assertEqual(row["passed"], expected)
                json.dumps(row, allow_nan=False)

    def test_scalar_integer_boolean(self):
        for a, b in [(np.int64(3), np.int64(4)), (np.bool_(True), np.bool_(False))]:
            self.assertFalse(replay.array_comparison(a, b, 100, 100)["passed"])
        self.assertTrue(replay.array_comparison(np.int64(3), np.int64(3))["passed"])

    def test_large_integer_ids_never_relaxed(self):
        a = np.array([2**60], dtype=np.int64)
        self.assertFalse(replay.array_comparison(a, a + 1, 1e30, 1e30)["passed"])

    def test_masks_ids_shapes_and_dtypes(self):
        self.assertFalse(replay.array_comparison(np.array([True]), np.array([False]), 1, 1)["passed"])
        self.assertFalse(replay.array_comparison(np.array([1], dtype="int32"), np.array([1], dtype="int64"))["passed"])
        self.assertFalse(replay.array_comparison(np.array([1]), np.array([[1]]))["passed"])

    def test_signed_zero_exact_but_not_bitwise(self):
        row = replay.array_comparison(np.array([-0.0]), np.array([0.0]))
        self.assertTrue(row["passed"])
        self.assertFalse(row["bitwise_equal"])

    def test_float32_ulp_and_empty(self):
        a = np.array([0.1], dtype=np.float32)
        b = np.nextafter(a, np.float32(1))
        self.assertEqual(replay.array_comparison(a, b)["exact_mismatch_count"], 1)
        self.assertTrue(replay.array_comparison(np.array([]), np.array([]))["passed"])


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.subjects = [f"sub-S{i:02}" for i in range(30)]
        self.runs = [{"run_id": f"r{i}", "dataset_row": str(i),
                      "subject": self.subjects[i % 30], "film": f"film{i % 14}",
                      "data": f"data/runs/r{i}.npz", "tr": "1.3"} for i in range(399)]
        self.folds = []
        for subject in self.subjects:
            remaining = [s for s in self.subjects if s != subject]
            self.folds.append({"test": subject, "train": remaining[:-1], "validation": remaining[-1]})
        self.provenance = [{"run_id": f"r{i}", "physiology_status": replay.VERIFIED_STATUS if i < 381 else "excluded"}
                           for i in range(399)]

    def test_full_contract(self):
        subjects, verified = replay.validate_identity(self.runs, self.folds, self.provenance)
        self.assertEqual(subjects, self.subjects)
        self.assertEqual(len(verified), 381)
        self.assertEqual(len(replay.expected_outputs(verified)), 389)

    def test_duplicate_report_and_missing_verified(self):
        bad = copy.deepcopy(self.provenance)
        bad[-1] = bad[0]
        with self.assertRaises(ValueError):
            replay.validate_identity(self.runs, self.folds, bad)
        bad = copy.deepcopy(self.provenance)
        bad[0]["physiology_status"] = "excluded"
        with self.assertRaises(ValueError):
            replay.validate_identity(self.runs, self.folds, bad)

    def test_split_leakage_run_order_and_path(self):
        for mode in ("fold", "order", "path"):
            runs, folds = copy.deepcopy(self.runs), copy.deepcopy(self.folds)
            if mode == "fold":
                folds[0]["train"][0] = folds[0]["test"]
            elif mode == "order":
                runs[0], runs[1] = runs[1], runs[0]
            else:
                runs[0]["data"] = "../outside.npz"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                replay.validate_identity(runs, folds, self.provenance)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=".physiology_tests_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.bundle = self.base / "canonical"
        self.bundle.mkdir()
        self.audit = self.base / "audit"
        self.audit.mkdir()
        self.root = self.audit / "stage"
        for rel in ("data/physiology", "data/windows", "manifests", "results/physiology_cpu", "reports"):
            (self.root / rel).mkdir(parents=True, exist_ok=True)

    def test_output_must_be_new_local_and_disjoint(self):
        with self.subTest("new portable output"):
            self.assertEqual(replay.output_path(self.audit / "new", self.bundle, self.bundle), self.audit / "new")
            for path in (self.root, self.bundle / "new", self.audit / "nested/new"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    replay.output_path(path, self.bundle, self.bundle)
            (self.audit / "dangling").symlink_to(self.base / "missing")
            with self.assertRaises(ValueError):
                replay.output_path(self.audit / "dangling", self.bundle, self.bundle)

    def test_checked_file_rejects_escape(self):
        outside = self.base / "outside"
        outside.write_text("fixture")
        (self.bundle / "link").symlink_to(outside)
        for rel in ("../outside", "link", str(outside)):
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                replay.checked_file(self.bundle, rel)

    def test_integrity_detects_change_and_missing_file(self):
        path = self.bundle / "input"
        path.write_text("before")
        hashes = {str(path): replay.snapshot(path)}
        self.assertTrue(replay.integrity_check(hashes)[str(path)]["passed"])
        path.write_text("after")
        self.assertFalse(replay.integrity_check(hashes)[str(path)]["passed"])
        path.unlink()
        self.assertFalse(replay.integrity_check(hashes)[str(path)]["passed"])

    def test_write_guard_blocks_original_and_symlink_writes(self):
        source = self.bundle / "input"
        source.write_text("protected")
        link = self.root / "data/windows/run_index.npy"
        link.symlink_to(source)
        guard = replay.write_guard(self.root)
        for path in (source, link, self.root / "data/windows/unexpected.npy", self.base / "outside"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                guard("open", (str(path), "w", os.O_WRONLY | os.O_CREAT))
        guard("open", (str(link), "r", os.O_RDONLY))
        for path in (self.root / "data/windows/physiology.npy", self.root / "data/physiology/run.npz"):
            guard("open", (str(path), "w+", os.O_RDWR | os.O_CREAT))

    def test_write_guard_json_parent_and_rename(self):
        guard = replay.write_guard(self.root)
        guard("os.mkdir", (str(self.root / "manifests"), 511, -1))
        guard("os.rename", (str(self.root / "manifests/physiology_scalers.json.tmp"),
                            str(self.root / "manifests/physiology_scalers.json"), -1, -1))
        for event in ("os.remove", "os.chmod"):
            with self.assertRaises(PermissionError):
                guard(event, (str(self.root / "manifests"),))
        for event in ("subprocess.Popen", "socket.connect", "os.symlink", "os.chdir"):
            with self.assertRaises(PermissionError):
                guard(event, ())

    def test_real_child_guard_and_atomic_json(self):
        source = self.bundle / "input"
        source.write_text("protected")
        (self.root / "data/windows/run_index.npy").symlink_to(source)
        program = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from emofilm_cpm import physiology_analysis as r
root = Path(sys.argv[2])
sys.addaudithook(r.write_guard(root))
(root/'manifests').mkdir(exist_ok=True)
tmp = root/'manifests/physiology_scalers.json.tmp'
tmp.write_text('[]')
tmp.replace(root/'manifests/physiology_scalers.json')
try:
    (root/'data/windows/run_index.npy').write_text('bad')
except PermissionError:
    print('blocked')
else:
    raise AssertionError('input write escaped')
"""
        child = subprocess.run([sys.executable, "-I", "-B", "-c", program,
                                str(replay.HERE.parent), str(self.root)], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(child.stdout.strip(), "blocked")
        self.assertEqual(source.read_text(), "protected")

    def test_csv_order_count_and_float_policy(self):
        a, b = self.base / "actual.csv", self.base / "fixture.csv"
        header = ["subject", "input", "target_index", "r", "n_train", "n_test"]
        rows = [["s1", "net", "0", ".1", "10", "2"], ["s2", "net", "0", ".2", "11", "3"]]
        def write(path, data):
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(data)
        write(a, rows)
        write(b, rows)
        with mock.patch.dict(replay.TABLES, {"fixture.csv": 2}):
            self.assertTrue(all(r["passed"] for r in replay.compare_csv(a, b, 0, 0)))
            write(a, rows[::-1])
            self.assertFalse(all(r["passed"] for r in replay.compare_csv(a, b, 100, 100)))
            changed = copy.deepcopy(rows)
            changed[0][3] = ".10000000001"
            write(a, changed)
            self.assertFalse(all(r["passed"] for r in replay.compare_csv(a, b, 0, 0)))
            self.assertTrue(all(r["passed"] for r in replay.compare_csv(a, b, 1e-9, 0)))
            changed[0][4] = "12"
            write(a, changed)
            self.assertFalse(all(r["passed"] for r in replay.compare_csv(a, b, 100, 100)))

    def test_child_failure_still_checks_integrity(self):
        source = self.bundle / "input"
        source.write_text("protected")
        output = self.audit / "failed"
        plan = {"output": str(output), "bundle": str(self.bundle), "verified_root": str(self.bundle),
                "before_hashes": {str(source): replay.snapshot(source)}, "reference_files": [],
                "tolerance": {"atol": 0, "rtol": 0}, "scope": {}, "coverage": {}, "runtime": {}}
        with mock.patch.object(replay, "stage_inputs"), \
                mock.patch.object(replay.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)):
            result = replay.execute(plan)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertTrue(result["inputs_and_references_unchanged"])
        self.assertTrue((output / "integrity_after.json").is_file())


class ScalerTests(unittest.TestCase):
    def test_exact_subject_and_sample_count(self):
        reference = [{"test_subject": f"s{i}", "mean": [0.] * 4, "scale": [1.] * 4, "n_samples": 10}
                     for i in range(30)]
        self.assertTrue(all(r["passed"] for r in replay.compare_scalers(reference, reference, 0, 0)))
        for field, value in (("test_subject", "different"), ("n_samples", 11), ("n_samples", 10.0)):
            actual = copy.deepcopy(reference)
            actual[0][field] = value
            with self.subTest(field=field):
                self.assertFalse(all(r["passed"] for r in replay.compare_scalers(actual, reference, 100, 100)))

    def test_scale_requires_positive_finite(self):
        reference = [{"test_subject": f"s{i}", "mean": [0.] * 4, "scale": [1.] * 4, "n_samples": 10}
                     for i in range(30)]
        for value in (0., -1., float("nan")):
            actual = copy.deepcopy(reference)
            actual[0]["scale"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                replay.compare_scalers(actual, reference, 0, 0)


class PortabilityTests(unittest.TestCase):
    def test_explicit_roots_required(self):
        for option in ("--bundle", "--source", "--output"):
            args = [part for name in ("--bundle", "--source", "--output")
                    if name != option for part in (name, "fixture")]
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
                replay.main(args)
            self.assertEqual(caught.exception.code, 2)

    def test_canonical_kernel_fingerprints(self):
        provenance = json.loads((Path(__file__).resolve().parents[1] /
                                 "provenance/physiology_pipeline.json").read_text())
        functions = {}
        for name in ("_physiology_kernel.py", "_physiology_common.py"):
            functions.update({node.name: node for node in ast.parse((replay.HERE / name).read_text()).body
                              if isinstance(node, ast.FunctionDef)})
        for name, expected in provenance["function_ast_sha256"].items():
            digest = hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
            self.assertEqual(digest, expected, name)
        body = ast.Module(body=functions["prepare"].body, type_ignores=[])
        digest = hashlib.sha256(ast.dump(body, include_attributes=False).encode()).hexdigest()
        self.assertEqual(digest, provenance["prepare_body_ast_sha256"])

    def test_export_is_metadata_only_and_references_are_independent(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            bundle, source, output = base / "bundle", base / "source", base / "export"
            bundle.mkdir()
            source.mkdir()
            files = [(source / replay.REPORT, "[]"),
                     (source / "data/physiology_verified/r.npz", "stored feature fixture"),
                     (bundle / replay.ATLAS, "atlas fixture"),
                     (bundle / "config/protocol.json", "{}"),
                     (bundle / "results/physiology_cpu/frozen.csv", "independent reference")]
            for path, text in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            plan = {"output": str(output), "bundle": str(bundle), "verified_root": str(source),
                    "reference_root": str(bundle), "input_links": {replay.ATLAS: str(bundle / replay.ATLAS)},
                    "input_files": ["config/protocol.json"], "reference_files": ["results/physiology_cpu/frozen.csv"],
                    "verified_files": [replay.REPORT, "data/physiology_verified/r.npz"],
                    "before_hashes": {str(path): replay.snapshot(path) for path, _ in files},
                    "coverage": {}, "scope": {}}
            result = replay.export_inventory(plan)
            self.assertEqual(result["files"], 5)
            inventory = json.loads((output / "inventory.json").read_text())
            self.assertEqual(inventory["group"], "physiology")
            for row in inventory["files"]:
                self.assertEqual(set(row), {"path", "source", "bytes", "sha256"})
                self.assertFalse(Path(row["path"]).is_absolute())
                self.assertEqual(replay.snapshot(row["source"])["sha256"], row["sha256"])
            seal = json.loads((output / "metadata/physiology_release.json").read_text())
            self.assertNotIn(str(base), json.dumps(seal))
            self.assertIn("reference/results/physiology_cpu/frozen.csv", seal["files"])
            self.assertEqual(len([p for p in output.rglob("*") if p.is_file()]), 2)
            with self.assertRaises(ValueError):
                replay.export_inventory(plan)

    def test_exact_package_is_cpu_only(self):
        for name in replay.PACKAGED_SOURCES:
            tree = ast.parse((replay.HERE / name).read_text())
            imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            imported += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            self.assertFalse(any(name and name.split(".")[0] in {"torch", "tensorflow", "jax"}
                                 for name in imported))


if __name__ == "__main__":
    unittest.main()
