import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from emofilm_cpm.upstream_clocks import parse_markers, verify_recovered_clocks


TARGET_SOURCE = "official_raw_physiology_film_and_scanner_triggers"
EVENT_SOURCE = "official_func_events"
FILMS = ("BetweenViewings", "Chatter", "Spaceman", "ToClaireFromSonny")
CODES = (6, 10, 20, 28)


def raw_array(code=6):
    raw = np.zeros((9001, 12))
    raw[:, 0] = np.arange(len(raw)) / 1000. - 1.
    raw[1000 + np.arange(6) * 1300, 11] = 5.
    for index, value in ((2311, code), (4811, code + 32)):
        raw[index:index + 3, 4:11] = 5 * ((value >> np.arange(7)) & 1)
    return raw


def decode(raw, **kwargs):
    return parse_markers(raw, **dict(movie_code=6, n_volumes=5,
                                    scanner_trigger_count=6, **kwargs))


def raw_payload(raw):
    buffer = io.StringIO()
    np.savetxt(buffer, raw, fmt="%.9f", delimiter="\t")
    return gzip.compress(buffer.getvalue().encode(), mtime=0)


def store(root, path, payload):
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {"path": path, "sha256": hashlib.sha256(payload).hexdigest()}


def fixture(root):
    runs, physiology = [], []
    for film, code in zip(FILMS, CODES):
        payload = raw_payload(raw_array(code))
        for number in range(1, 5):
            subject, session = f"sub-S{number:02d}", "ses-3"
            rid = f"{subject}_{session}_{film}"
            role = "target" if number == 1 else "reference"
            run = dict(run_id=rid, subject=subject, session=session, film=film,
                       onset=1.311, duration=2.5, n_volumes=5,
                       clock_source=TARGET_SOURCE if role == "target" else EVENT_SOURCE)
            stem = f"{subject}/{session}/func/{subject}_{session}"
            source = store(root, f"{stem}_task-{film}_physio.tsv.gz", payload)
            physiology.append(dict(run, **source, role=role, movie_code=code,
                                   scanner_trigger_count=6))
            if role == "reference":
                run["events"] = store(root, f"{stem}_task-scan_acq-{film}_events.tsv",
                                      b"onset\tduration\ttrial_type\n0\t1\trest\n1.311\t2.5\tfilm\n")
            runs.append(run)
    for i in range(399 - len(runs)):
        runs.append(dict(run_id=f"unused-{i}", subject=f"sub-X{i}", session="ses-1", film="Unused",
                         onset=1., duration=1., clock_source=EVENT_SOURCE))
    return dict(official_commit="c" * 40, runs=runs, physiology=physiology)


class MarkerTests(unittest.TestCase):
    def test_valid_clock_and_translated_origin(self):
        for shift in (0., 12.345):
            with self.subTest(shift=shift):
                raw = raw_array()
                raw[:, 0] += shift
                actual = decode(raw)
                self.assertAlmostEqual(actual["onset"], 1.311)
                self.assertAlmostEqual(actual["duration"], 2.5)
                self.assertAlmostEqual(actual["first_scanner_trigger"], shift)
                self.assertEqual(actual["scanner_trigger_count"], 6)
                self.assertLess(actual["first_n_volume_grid_max_error_seconds"], 1e-12)

    def test_missing_duplicate_and_reversed_film_markers(self):
        for mode in ("missing_start", "missing_end", "duplicate", "reversed"):
            with self.subTest(mode=mode):
                raw = raw_array()
                if mode == "missing_start":
                    raw[2311:2314, 4:11] = 0
                elif mode == "missing_end":
                    raw[4811:4814, 4:11] = 0
                elif mode == "duplicate":
                    raw[6000:6003, 4:11] = raw[2311:2314, 4:11]
                else:
                    start = raw[2311:2314, 4:11].copy()
                    raw[2311:2314, 4:11] = raw[4811:4814, 4:11]
                    raw[4811:4814, 4:11] = start
                with self.assertRaises(ValueError):
                    decode(raw)

    def test_missing_extra_and_initially_high_scanner_pulses(self):
        for index, value in ((2300, 0), (8000, 5), (0, 5)):
            with self.subTest(index=index):
                raw = raw_array()
                raw[index, 11] = value
                with self.assertRaises(ValueError):
                    decode(raw)

    def test_grid_catches_bad_pulse_even_with_normal_median(self):
        raw = raw_array()
        raw[3600, 11] = 0
        raw[3700, 11] = 5
        self.assertAlmostEqual(np.median(np.diff(raw[np.flatnonzero(raw[:, 11]), 0])), 1.3)
        with self.assertRaisesRegex(ValueError, "grid"):
            decode(raw)

    def test_nonfinite_nonmonotonic_and_wrong_sample_clock(self):
        for mode in ("nan_time", "inf_marker", "duplicate_time", "reverse_time", "wrong_rate"):
            with self.subTest(mode=mode):
                raw = raw_array()
                if mode == "nan_time":
                    raw[1, 0] = np.nan
                elif mode == "inf_marker":
                    raw[2, 7] = np.inf
                elif mode == "duplicate_time":
                    raw[1, 0] = raw[0, 0]
                elif mode == "reverse_time":
                    raw[1, 0] = raw[0, 0] - 1
                else:
                    raw[:, 0] *= 2
                with self.assertRaises(ValueError):
                    decode(raw)

    def test_bad_shape_code_and_counts(self):
        with self.assertRaises(ValueError):
            decode(raw_array()[:, :11])
        base = dict(movie_code=6, n_volumes=5, scanner_trigger_count=6)
        for key, value in (("movie_code", 32), ("movie_code", True), ("n_volumes", 1),
                           ("scanner_trigger_count", 5), ("scanner_trigger_count", 6.0)):
            with self.subTest(key=key, value=value):
                kwargs = dict(base, **{key: value})
                with self.assertRaises(ValueError):
                    parse_markers(raw_array(), **kwargs)

    def test_recording_start_inside_film_marker_rejected(self):
        raw = raw_array()
        raw[0, 4:11] = raw[2311, 4:11]
        with self.assertRaisesRegex(ValueError, "inside"):
            decode(raw)


class ClockRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.original = fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.registry = copy.deepcopy(self.original)

    def run_spec(self, record):
        return next(r for r in self.registry["runs"] if r["run_id"] == record["run_id"])

    def test_valid_all_16_sources_return_four_targets_without_mutation(self):
        before = copy.deepcopy(self.registry)
        files = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())
        actual = verify_recovered_clocks(self.root, self.registry)
        self.assertEqual(len(actual), 4)
        self.assertEqual(self.registry, before)
        self.assertEqual(files, sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()))
        for rid, clock in actual.items():
            self.assertEqual(clock["run_id"], rid)
            self.assertAlmostEqual(clock["onset"], 1.311)
            self.assertEqual(clock["role"], "target")
            self.assertEqual(len({r["run_id"] for r in clock["reference_qc"]}), 3)
            self.assertTrue(all(r["film"] == clock["film"] for r in clock["reference_qc"]))
            self.assertTrue(all("events" in r for r in clock["reference_qc"]))

    def test_target_onset_and_duration_are_recomputed(self):
        for key in ("onset", "duration"):
            with self.subTest(key=key):
                registry = copy.deepcopy(self.registry)
                record = registry["physiology"][0]
                record[key] += 1e-5
                next(r for r in registry["runs"] if r["run_id"] == record["run_id"])[key] = record[key]
                with self.assertRaisesRegex(ValueError, "Marker onset/duration"):
                    verify_recovered_clocks(self.root, registry)

    def test_target_roundoff_tolerance_is_absolute(self):
        record = self.registry["physiology"][0]
        record["onset"] += 5e-9
        self.run_spec(record)["onset"] = record["onset"]
        self.assertEqual(len(verify_recovered_clocks(self.root, self.registry)), 4)

    def test_reference_tolerance_and_official_event_match(self):
        for delta in (.05, .101):
            with self.subTest(delta=delta), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                registry = fixture(root)
                reference = registry["physiology"][1]
                run = next(r for r in registry["runs"] if r["run_id"] == reference["run_id"])
                reference["duration"] += delta
                run["duration"] = reference["duration"]
                payload = f"onset\tduration\ttrial_type\n1.311\t{run['duration']}\tfilm\n".encode()
                run["events"] = store(root, run["events"]["path"], payload)
                if delta < .1:
                    self.assertEqual(len(verify_recovered_clocks(root, registry)), 4)
                else:
                    with self.assertRaisesRegex(ValueError, "Marker onset/duration"):
                        verify_recovered_clocks(root, registry)

    def test_missing_duplicate_or_wrong_reference_membership(self):
        for mode in ("missing", "duplicate", "wrong_film", "wrong_role", "extra_target"):
            with self.subTest(mode=mode):
                registry = copy.deepcopy(self.registry)
                if mode == "missing":
                    registry["physiology"].pop()
                elif mode == "duplicate":
                    registry["physiology"][2] = registry["physiology"][1]
                elif mode == "wrong_film":
                    registry["physiology"][1]["film"] = "Other"
                elif mode == "wrong_role":
                    registry["physiology"][1]["role"] = "target"
                else:
                    registry["runs"][-1]["clock_source"] = TARGET_SOURCE
                with self.assertRaises(ValueError):
                    verify_recovered_clocks(self.root, registry)

    def test_missing_reference_group_even_with_16_distinct_records(self):
        record = self.registry["physiology"][1]
        run = self.run_spec(record)
        for r in (record, run):
            r["film"] = "Other"
        with self.assertRaisesRegex(ValueError, "three distinct"):
            verify_recovered_clocks(self.root, self.registry)

    def test_registry_run_identity_and_count_checks(self):
        for mode in ("395", "duplicate", "unknown", "session", "count", "run_count", "commit"):
            with self.subTest(mode=mode):
                registry = copy.deepcopy(self.registry)
                if mode == "395":
                    registry["runs"] = registry["runs"][:395]
                elif mode == "duplicate":
                    registry["runs"][-1] = registry["runs"][0]
                elif mode == "unknown":
                    registry["physiology"][0]["run_id"] = "unknown"
                elif mode == "session":
                    registry["physiology"][0]["session"] = "ses-2"
                elif mode == "count":
                    registry["physiology"][0]["scanner_trigger_count"] = 0
                elif mode == "run_count":
                    registry["runs"][0]["n_volumes"] = 6
                else:
                    registry["official_commit"] = "latest"
                with self.assertRaises(ValueError):
                    verify_recovered_clocks(self.root, registry)

    def test_nonfinite_or_mismatching_registry_timings(self):
        for value in (float("nan"), float("inf"), -1., True, "1.311", 999.):
            with self.subTest(value=value):
                registry = copy.deepcopy(self.registry)
                registry["physiology"][0]["onset"] = value
                with self.assertRaises(ValueError):
                    verify_recovered_clocks(self.root, registry)

    def test_paths_cannot_change_identity_or_escape_lexically(self):
        original = self.registry["physiology"][0]["path"]
        for path in ("/" + original, "../" + original, "./" + original,
                     original.replace("/", "//", 1), original.replace("ses-3", "ses-2"),
                     original.replace("/", "\\"), "https://example.org/raw.gz"):
            with self.subTest(path=path):
                registry = copy.deepcopy(self.registry)
                registry["physiology"][0]["path"] = path
                with self.assertRaisesRegex(ValueError, "path"):
                    verify_recovered_clocks(self.root, registry)

    def test_raw_and_event_hashes_are_mandatory(self):
        for kind in ("raw", "event"):
            with self.subTest(kind=kind):
                registry = copy.deepcopy(self.registry)
                if kind == "raw":
                    registry["physiology"][0]["sha256"] = "0" * 64
                else:
                    registry["runs"][1]["events"]["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    verify_recovered_clocks(self.root, registry)

    def test_bad_events_fail_even_with_matching_hash(self):
        bad = [b"onset\tduration\ttrial_type\n1.311\t2.5\tfilm\n1.311\t2.5\tfilm\n",
               b"onset\tduration\ttrial_type\n1.311\t2.5\trest\n",
               b"onset\tduration\ttrial_type\n1.311\t3.5\tfilm\n",
               b"onset\tduration\ttrial_type\nNaN\t2.5\tfilm\n"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = fixture(root)
            for payload in bad:
                with self.subTest(payload=payload):
                    run = registry["runs"][1]
                    run["events"] = store(root, run["events"]["path"], payload)
                    with self.assertRaises(ValueError):
                        verify_recovered_clocks(root, registry)

    def test_git_annex_symlink_outside_root_is_hash_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "dataset"
            registry = fixture(root)
            spec = registry["physiology"][0]
            source = root / spec["path"]
            annex = base / "annex-object"
            source.rename(annex)
            source.symlink_to(os.path.relpath(annex, source.parent))
            self.assertEqual(len(verify_recovered_clocks(root, registry)), 4)
            annex.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_recovered_clocks(root, registry)
            annex.unlink()
            with self.assertRaisesRegex(ValueError, "Cannot read"):
                verify_recovered_clocks(root, registry)

    def test_optimized_python_keeps_validation_enabled(self):
        code = """
import json, sys
from emofilm_cpm.upstream_clocks import verify_recovered_clocks
registry = json.loads(sys.stdin.read())
try:
    verify_recovered_clocks(sys.argv[1], registry)
except ValueError:
    pass
else:
    raise RuntimeError('invalid source accepted under -O')
"""
        self.registry["physiology"][0]["sha256"] = "0" * 64
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-B", "-O", "-c", code, str(self.root)],
                                input=json.dumps(self.registry), text=True, capture_output=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
