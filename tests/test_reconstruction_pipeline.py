"""Synthetic contracts for the portable, no-training reconstruction pipeline."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from emofilm_cpm import _reconstruction_io as io
from emofilm_cpm import _reconstruction_kernels as kernels
from emofilm_cpm import component_pool as pool
from emofilm_cpm import reconstruction as reconstruction
from emofilm_cpm import reconstruction_encoders as encoders


def mapping(target, pool=False):
    rng = np.random.default_rng(14)
    ti = io.GROUPS[target]
    pi = [i for g in io.GROUPS if g != target for i in io.GROUPS[g]]
    methods = list(pool_variants(target)) if pool else list(io.METHODS)
    w = rng.normal(size=(14, len(methods), 37, len(ti)))
    if pool:
        for j, indices in enumerate(pool_variants(target).values()):
            w[:, j, [i for i in range(37) if i not in indices]] = 0
    else:
        w[:, :, ti] = 0
    result = dict(weights=w, intercepts=np.zeros((14, len(methods), len(ti))),
                  alphas=np.ones((14, len(methods))), films=np.array([f"film{i}" for i in range(14)]),
                  methods=np.array(methods), predictor_indices=np.array(pi), target_indices=np.array(ti))
    if pool:
        result["selected_single"] = np.ones(14, dtype=np.int64)
    return result


pool_variants = pool.variants


def fixture_registry(packs):
    """Seal synthetic packs with exactly one registered manifest per group."""
    registry = {}
    for group, root in packs.items():
        manifest = root / "artifacts.json"
        files = [dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=io.sha(path))
                 for path in sorted(root.rglob("*")) if path.is_file() and path != manifest]
        io.save_json(manifest, dict(version=1, group=group, files=files))
        registry[group] = dict(manifest_sha256=io.sha(manifest), files=len(files),
                               uncompressed_bytes=sum(entry["bytes"] for entry in files))
    return registry


def pilot_fixture(root):
    roots = dict(bundle=root / "prepared",
                 **{name: root / "reconstruction" / name for name in ("source", "pool", "weights")})
    for path in roots.values():
        path.mkdir(parents=True)
    pilot = root / "pilot"
    pilot.mkdir()
    inputs = []

    def source(name, rel):
        path = roots[name] / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "/" + rel).encode())
        inputs.append((name, rel))
        return io.sha(path)

    source("source", "preflight.json")
    cache = {name + ".npy": source("bundle", "data/windows/" + name + ".npy")
             for name in ("fmri421", "targets", "run_index", "start_tr")}
    rows = [dict(task=t, subject=s, relative=t["task_id"] + "/" + s)
            for t in io.task_rows() for s in io.SUBJECTS]
    results = []
    for row in io.select_rows(rows, "pilot"):
        rel = row["relative"]
        row["prediction_sha256"] = source("source", "scores/" + rel + "/predictions.npz")
        row["original"] = dict(checkpoint_sha256=source("weights", rel + "/best_model.pt"))
        source("weights", rel + "/predictions.npz")
        dest = pilot / "folds" / rel
        dest.mkdir(parents=True)
        for name in ("window_predictions.npz", "deduplicated.npz"):
            np.savez(dest / name, predictions=np.zeros((2, 1), dtype=np.float32))
        results.append(dict(task=row["task"], subject=row["subject"], relative=rel,
                            checkpoint_sha256=row["original"]["checkpoint_sha256"], passed=True,
                            execution="inferred", artifact_directory="folds/" + rel,
                            output_sha256={name: "0" * 64 for name in encoders.PILOT_OUTPUTS}))
    registry = fixture_registry(dict(prepared=roots["bundle"], reconstruction=root / "reconstruction"))
    with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
        sources = io.Sources(roots)
        for name, rel in inputs:
            sources.add(name, rel)
    fixture = SimpleNamespace(
        args=SimpleNamespace(pilot_report=pilot / "replay_status.json"), roots=roots, registry=registry,
        plan=SimpleNamespace(rows=rows, pre=dict(input_cache_sha256=cache),
                             input_cache_sha256=cache.copy()), inventory=sources.inventory(),
        report=dict(status="PILOT_PASS", mode="pilot", encoder_contract={"test": 1}, inventory_folds=600,
                    selected_folds=5, folds_processed=5, folds_inferred=5, folds_reused=0, changed_sources=[],
                    encoder_inference=True, neural_training=False, readout_refitting=False,
                    fmri_preprocessing=False, results=results))
    seal_pilot_fixture(fixture)
    return fixture


def seal_pilot_fixture(fixture):
    root = fixture.args.pilot_report.parent
    for result in fixture.report["results"]:
        dest = root / result["artifact_directory"]
        io.save_json(dest / "comparison.json", {k: v for k, v in result.items() if k != "output_sha256"})
        for name in result["output_sha256"]:
            result["output_sha256"][name] = io.sha(dest / name)
    io.save_json(root / "source_hashes.json", fixture.inventory)
    fixture.report["source_inventory_sha256"] = io.sha(root / "source_hashes.json")
    io.save_json(fixture.args.pilot_report, fixture.report)


def reuse_fixture(fixture):
    with patch("emofilm_cpm.artifacts.published_groups", return_value=fixture.registry), \
            patch.object(encoders, "contract", return_value={"test": 1}):
        sources = io.Sources(fixture.roots)
        sources.add("source", "preflight.json")
        return encoders.reuse_pilot(fixture.args, sources, fixture.plan)


class ReconstructionTests(unittest.TestCase):
    def test_exact_600_coverage_and_five_pilot(self):
        rows = [dict(task=t, subject=s) for t in io.task_rows() for s in io.SUBJECTS]
        io.validate_coverage(rows)
        self.assertEqual(len(io.select_rows(rows, "pilot")), 5)
        for wrong in (rows[:-1], rows[:-1] + [rows[0]], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                io.validate_coverage(wrong)

    def test_relative_paths_and_escaped_symlink(self):
        for name in ("../x", "/x", "a/../x", "a//b", "a\\b", "", ".", "x\ny"):
            with self.assertRaises(ValueError):
                io.relative(name)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "source"
            root.mkdir()
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                sources = io.Sources({"source": root})
            outside = Path(d) / "outside"
            outside.write_bytes(b"outside")
            (root / "link").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes its root"):
                sources.add("source", "link")

    def test_trusted_sha_and_change_detection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                sources = io.Sources({"source": root})
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                sources.add("source", "x", "0"*64)
            sources.add("source", "x", hashlib.sha256(b"x").hexdigest())
            self.assertEqual(sources.changed(), [])
            (root / "x").write_bytes(b"changed")
            self.assertEqual(sources.changed(), ["source/x"])
            with self.assertRaisesRegex(ValueError, "Artifact manifest mismatch"):
                sources.add("source", "x", io.sha(root / "x"))

    def test_parent_artifact_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            roots = {name: root / name for name in ("source", "pool", "weights")}
            for directory in roots.values():
                directory.mkdir()
                (directory / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            manifest = root / "artifacts.json"
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                for explicit in (False, True):
                    with self.subTest(explicit=explicit):
                        sources = io.Sources(roots, manifest if explicit else None,
                                             io.sha(manifest) if explicit else None)
                        self.assertEqual(sources.manifest_roots, set(roots))
                        for name in roots:
                            sources.add(name, "x")
            (root / "source/y").write_bytes(b"y")
            with self.assertRaisesRegex(ValueError, "Artifact manifest mismatch"):
                sources.add("source", "y")

    def test_initial_input_roles_require_published_manifest(self):
        for name in ("bundle", "source", "pool", "weights"):
            with self.subTest(role=name), tempfile.TemporaryDirectory() as d:
                root = Path(d) / name
                root.mkdir()
                (root / "x").write_bytes(b"x")
                explicit = Path(d) / "inputs.json"
                io.save_json(explicit, dict(schema="emofilm-reconstruction-inputs-v1", files=[
                    dict(root=name, path="x", bytes=1, sha256=io.sha(root / "x"))]))
                for supplied in (False, True):
                    with self.subTest(explicit=supplied):
                        with self.assertRaisesRegex(ValueError, "Missing published input manifest: " + name):
                            io.Sources({name: root}, explicit if supplied else None,
                                       io.sha(explicit) if supplied else None)

    def test_registered_manifest_group_must_match_input_role(self):
        for name in ("bundle", "source", "pool", "weights"):
            for parent in (False, True):
                with self.subTest(role=name, parent=parent), tempfile.TemporaryDirectory() as d:
                    packed = Path(d)
                    root = packed / name if parent else packed
                    root.mkdir(exist_ok=True)
                    (root / "x").write_bytes(b"x")
                    wrong_group = "reconstruction" if name == "bundle" else "prepared"
                    registry = fixture_registry({wrong_group: packed})
                    with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                        with self.assertRaisesRegex(ValueError, "Input group differs"):
                            io.Sources({name: root})

    def test_explicit_manifest_requires_published_byte_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "reconstruction"
            root.mkdir()
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            manifest = root / "artifacts.json"
            copied = Path(d) / "manifest-copy.json"
            copied.write_bytes(manifest.read_bytes())
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                for explicit in (None, manifest, copied):
                    with self.subTest(explicit=explicit):
                        sources = io.Sources({"source": root}, explicit, io.sha(explicit) if explicit else None)
                        sources.add("source", "x")
                        self.assertEqual(sources.manifest[("source", "x")]["sha256"], io.sha(root / "x"))
                copied.write_text(json.dumps(json.loads(manifest.read_text()), separators=(",", ":")))
                self.assertNotEqual(io.sha(copied), io.sha(manifest))
                with self.assertRaisesRegex(ValueError, "Explicit manifest must match a published input manifest"):
                    io.Sources({"source": root}, copied, io.sha(copied))

    def test_explicit_manifest_cannot_override_published_entries(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "reconstruction"
            root.mkdir()
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            override = Path(d) / "override.json"
            entry = dict(path="x", bytes=7, sha256=hashlib.sha256(b"changed").hexdigest())
            records = [dict(schema="emofilm-reconstruction-inputs-v1", files=[dict(entry, root="source")]),
                       dict(version=1, group="reconstruction", files=[entry])]
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                for record in records:
                    with self.subTest(format=record.get("schema", "published")):
                        io.save_json(override, record)
                        with self.assertRaisesRegex(ValueError, "Explicit manifest must match a published input manifest"):
                            io.Sources({"source": root}, override, io.sha(override))

    def test_new_path_cannot_reuse_an_existing_artifact_digest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            (root / "new").mkdir()
            copied = root / "new/x"
            copied.write_bytes((root / "x").read_bytes())
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                sources = io.Sources({"source": root})
            sources.add("source", "x", io.sha(root / "x"))
            self.assertEqual(io.sha(copied), io.sha(root / "x"))
            with self.assertRaisesRegex(ValueError, "Artifact manifest mismatch: source/new/x"):
                sources.add("source", "new/x", io.sha(root / "x"))

    def test_explicit_digest_cannot_override_known_release(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            manifest = root / "artifacts.json"
            record = json.loads(manifest.read_text())
            record["unpublished"] = True
            io.save_json(manifest, record)
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                with self.assertRaisesRegex(ValueError, "Conflicting published artifact digest"):
                    io.Sources({"source": root}, manifest, io.sha(manifest))
                with self.assertRaisesRegex(ValueError, "Artifact manifest differs from the published release"):
                    io.Sources({"source": root})

    def test_manifest_changes_are_reported(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "reconstruction"
            root.mkdir()
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            manifest = root / "artifacts.json"
            copied = Path(d) / "manifest-copy.json"
            copied.write_bytes(manifest.read_bytes())
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                sources = io.Sources({"source": root}, copied, io.sha(copied))
            sources.add("source", "x")
            self.assertEqual(sources.changed(), [])
            copied.write_bytes(copied.read_bytes() + b"\n")
            self.assertEqual(sources.changed(), ["artifact_manifest"])
            manifest.write_bytes(manifest.read_bytes() + b"\n")
            self.assertEqual(sources.changed(), ["artifact_manifest", "packed_artifact_manifest"])

    def test_manifest_sha_before_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "reconstruction"
            root.mkdir()
            (root / "x").write_bytes(b"x")
            registry = fixture_registry(dict(reconstruction=root))
            path = Path(d) / "manifest.json"
            path.write_text("not json")
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                with self.assertRaisesRegex(ValueError, "Manifest SHA mismatch"):
                    io.Sources({"source": root}, path, "0"*64)

    def test_fresh_output_no_overlap_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "inputs").mkdir()
            with self.assertRaises(ValueError):
                io.output_path(root / "inputs/out", [root / "inputs"])
            out = io.output_path(root / "out", [root / "inputs"])
            guard = io.output_guard(out)
            guard("open", (str(out / "ok"), "w", 0))
            with self.assertRaises(PermissionError):
                guard("open", (str(root / "bad"), "w", 0))
            with self.assertRaises(PermissionError):
                guard("subprocess.Popen", ())

    def test_numpy_scalar_differences(self):
        self.assertTrue(io.difference(np.float64(1), np.float64(1))["passed"])
        self.assertFalse(io.difference(np.float64(2), np.float64(1))["passed"])
        self.assertFalse(io.difference(np.nan, np.nan)["passed"])
        self.assertTrue(io.difference(np.float64(1+1e-7), np.float64(1))["passed"])

    def test_labels_and_ids_are_strict(self):
        for b in (np.array([1, 0]), np.array([0, 1], dtype=np.int32)):
            with self.assertRaises(ValueError):
                io.exact(np.array([0, 1], dtype=np.int64), b, "ids")

    def test_readout_exclusion_and_pool_omission(self):
        for target in io.GROUPS:
            for is_pool in (False, True):
                m = mapping(target, is_pool)
                io.validate_maps(m, target, m["films"].tolist(), is_pool)
                m["weights"][0, 0, io.GROUPS[target][0], 0] = 1
                with self.assertRaises(ValueError):
                    io.validate_maps(m, target, m["films"].tolist(), is_pool)
        m = mapping("feeling", True)
        m["weights"][0, 1, 10, 0] = 1
        with self.assertRaises(ValueError):
            io.validate_maps(m, "feeling", m["films"].tolist(), True)

    def test_historical_float64_before_float32(self):
        p = np.array([[[1.0000001], [1.0000001]], [[1.0000002], [1.0000002]]], dtype=np.float32)
        y = np.array([[[1.], [2.]], [[2.], [3.]]], dtype=np.float32)
        keys, pu, truth = kernels.deduplicate(p, y, np.array([0, 1]), np.array([0, 0]), np.array([0, 1]))
        self.assertEqual(pu.dtype, np.dtype("float64"))
        self.assertEqual(pu[1, 0], (float(p[0, 1, 0]) + float(p[1, 0, 0])) / 2)
        self.assertNotEqual(pu[1, 0], float(pu.astype(np.float32)[1, 0]))
        self.assertEqual(keys.tolist(), [[0, 0], [0, 1], [0, 2]])

    def test_saved_readout_arithmetic(self):
        rng = np.random.default_rng(3)
        m = mapping("feeling")
        truth = rng.normal(size=(40, 37))
        pi, ti = m["predictor_indices"].tolist(), m["target_indices"].tolist()
        p = rng.normal(size=(40, len(pi)))
        keys = np.stack([np.zeros(40, dtype=np.int64), np.arange(40)], axis=1)
        runs = pd.DataFrame([dict(subject="sub-S01", film="film0", run_id="r0")])
        frame, predictions = kernels.score_saved(keys, p, truth, m, runs, "sub-S01", dict(seed=4),
            [str(i) for i in range(50)], "feeling", ti, pi, m["films"].tolist())
        self.assertEqual(len(frame), 3 * 2 * len(ti))
        for j in range(3):
            expected = (p @ m["weights"][0, j, pi] + m["intercepts"][0, j]).astype(np.float32)
            np.testing.assert_allclose(predictions[:, j], expected, atol=2e-6)

    def test_holm_keeps_hidden_pc2_but_output_does_not(self):
        rng = np.random.default_rng(17)
        rows = []
        for target in io.GROUPS:
            for method in io.METHODS:
                for source in ("neural", "annotation"):
                    for film in range(14):
                        rows.append(dict(target=target, method=method, source=source, film=f"f{film}",
                            seed=4, subject="sub-S01", target_index=io.GROUPS[target][0],
                            r=rng.uniform(.2, .8), mse=rng.uniform(.1, .9), r2=rng.uniform(-.1, .5)))
        raw = pd.DataFrame(rows)
        tables = reconstruction.summarize_frames(raw)
        films = raw.groupby(["target", "film", "method", "source"])[["r", "mse", "r2"]].mean().reset_index()
        expected = kernels.comparisons(films)
        expected = expected[expected.comparison != "feeling_full_minus_pca2"].reset_index(drop=True)
        pd.testing.assert_frame_equal(tables["planned_contrasts.csv"], expected)
        self.assertEqual(len(expected), 16)
        for frame in tables.values():
            if "method" in frame:
                self.assertNotIn("pca2", frame.method.tolist())

    def test_selected_single_uses_saved_choice(self):
        maps = {t: mapping(t, True) for t in io.GROUPS}
        rows = [dict(target=t, film=f, method=m, r=float(i)) for t, d in maps.items()
                for f in d["films"] for i, m in enumerate(d["methods"])]
        frame = pool.append_selected(pd.DataFrame(rows), maps)
        selected = frame[frame.method == "selected_single"]
        self.assertEqual(len(selected), 70)
        self.assertTrue((selected.r == 1).all())

    def test_reused_pilot_is_required_for_all_mode(self):
        with self.assertRaisesRegex(ValueError, "pilot-report"):
            encoders.reuse_pilot(SimpleNamespace(pilot_report=None), None, None)

    def test_all_readout_modes_require_reference_before_io(self):
        args = SimpleNamespace(mode="all", reference=None)
        for module in (reconstruction, pool):
            with self.subTest(module=module.__name__):
                with self.assertRaisesRegex(ValueError, "requires --reference"):
                    module.run(args, None, None, None, {})
                with patch.object(module, "dispatch") as dispatch:
                    with self.assertRaisesRegex(ValueError, "requires --reference"):
                        module.main(["--bundle", "absent", "--source", "absent", "--pool", "absent",
                                     "--stage", "run", "--mode", "all"])
                    dispatch.assert_not_called()
        with self.assertRaisesRegex(ValueError, "requires --reference"):
            reconstruction.compare_references(None, None, None, None)
        io.require_readout_reference(SimpleNamespace(mode="pilot", reference=None))
        io.require_readout_reference(SimpleNamespace(mode="all", reference=Path("reference")))

    def test_pilot_reuse_seals_and_no_duplicate_folds(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            reused = reuse_fixture(fixture)
            self.assertEqual(len(reused), 5)
            self.assertTrue(all(r["execution"] == "reused_pilot" for r in reused))
            self.assertEqual(len([r for r in fixture.plan.rows if r["relative"] not in {x["relative"] for x in reused}]), 595)
            (fixture.args.pilot_report.parent / reused[0]["artifact_directory"] / "comparison.json").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "hash"):
                reuse_fixture(fixture)

    def test_pilot_reuse_requires_all_three_output_hashes(self):
        for missing in (set(encoders.PILOT_OUTPUTS), {"window_predictions.npz"}, {"deduplicated.npz"}, {"comparison.json"}):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as d:
                fixture = pilot_fixture(Path(d))
                for name in missing:
                    fixture.report["results"][0]["output_sha256"].pop(name)
                seal_pilot_fixture(fixture)
                with self.assertRaisesRegex(ValueError, "pilot output hashes"):
                    reuse_fixture(fixture)

    def test_pilot_inventory_binds_current_not_historical_input_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            fixture.plan.pre['input_cache_sha256']['fmri421.npy'] = 'a' * 64
            rows = io.select_rows(fixture.plan.rows, 'pilot')
            with patch('emofilm_cpm.artifacts.published_groups', return_value=fixture.registry):
                sources = io.Sources(fixture.roots)
            encoders.validate_pilot_inventory(fixture.inventory, sources, fixture.plan, rows)
            entry = next(e for e in fixture.inventory['files']
                         if e['root'] == 'bundle' and e['path'] == 'data/windows/fmri421.npy')
            entry['sha256'] = fixture.plan.pre['input_cache_sha256']['fmri421.npy']
            with self.assertRaisesRegex(ValueError, 'Pilot source hash differs'):
                encoders.validate_pilot_inventory(fixture.inventory, sources, fixture.plan, rows)

    def test_pilot_reuse_requires_source_coverage(self):
        for missing in ("all", "preflight.json", "fmri421.npy", "best_model.pt", "predictions.npz"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as d:
                fixture = pilot_fixture(Path(d))
                fixture.inventory["files"] = [e for e in fixture.inventory["files"]
                                              if missing != "all" and not e["path"].endswith(missing)]
                seal_pilot_fixture(fixture)
                with self.assertRaisesRegex(ValueError, "source inventory coverage"):
                    reuse_fixture(fixture)

    def test_pilot_reuse_rejects_duplicate_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            fixture.inventory["files"].append(fixture.inventory["files"][0])
            seal_pilot_fixture(fixture)
            with self.assertRaisesRegex(ValueError, "duplicate pilot source"):
                reuse_fixture(fixture)

    def test_pilot_reuse_matches_canonical_task_subject_checkpoint(self):
        for field, value in (("task", {"seed": 42}), ("subject", "sub-S02"), ("checkpoint_sha256", "0" * 64)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as d:
                fixture = pilot_fixture(Path(d))
                fixture.report["results"][0][field] = value
                seal_pilot_fixture(fixture)
                with self.assertRaisesRegex(ValueError, "task/subject/checkpoint mismatch"):
                    reuse_fixture(fixture)

    def test_pilot_reuse_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            row = io.select_rows(fixture.plan.rows, "pilot")[0]
            (fixture.roots["weights"] / row["relative"] / "predictions.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Artifact checksum mismatch"):
                reuse_fixture(fixture)

    def test_pilot_reuse_rejects_source_changed_after_validation(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            with patch("emofilm_cpm.artifacts.published_groups", return_value=fixture.registry), \
                    patch.object(encoders, "contract", return_value={"test": 1}):
                sources = io.Sources(fixture.roots)
                sources.add("source", "preflight.json")
                row = io.select_rows(fixture.plan.rows, "pilot")[0]
                (fixture.roots["weights"] / row["relative"] / "predictions.npz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    encoders.reuse_pilot(fixture.args, sources, fixture.plan)

    def test_contract_includes_shared_runtime_modules(self):
        args = SimpleNamespace(threads=2, manifest_sha256=None)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(__version__="test")}):
            baseline = encoders.contract(args)
            self.assertEqual(set(baseline["code_sha256"]), set(io.RUNTIME_MODULES))
            original_sha = io.sha
            for name in ("_model_definitions.py", "_scoring_definitions.py", "_reconstruction_io.py", "artifacts.py",
                         "prepared_bundle.py", "upstream.py", "upstream_inputs.json", "upstream_prepare.py"):
                with self.subTest(name=name), patch.object(io, "sha", side_effect=lambda p: "0" * 64 if Path(p).name == name else original_sha(p)):
                    self.assertNotEqual(encoders.contract(args), baseline)
        root = Path(io.__file__).parent
        for name in io.RUNTIME_MODULES:
            tree = ast.parse((root / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    imports = [node.module] if node.module else [alias.name for alias in node.names]
                    for imported in imports:
                        self.assertIn(imported + ".py", io.RUNTIME_MODULES)

    def test_pilot_contract_is_portable_and_requires_packaged_registry(self):
        with tempfile.TemporaryDirectory() as d, \
                patch.dict("sys.modules", {"torch": SimpleNamespace(__version__="test")}):
            fixture = pilot_fixture(Path(d) / "inputs")
            fixture.args.threads = 2
            fixture.args.manifest_sha256 = None
            fixture.report["encoder_contract"] = encoders.contract(fixture.args)
            seal_pilot_fixture(fixture)
            package = Path(d) / "site-packages/emofilm_cpm"
            shutil.copytree(Path(encoders.__file__).parent, package,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            with patch.object(encoders, "__file__", str(package / "reconstruction_encoders.py")), \
                    patch.object(io, "__file__", str(package / "_reconstruction_io.py")), \
                    patch("emofilm_cpm.artifacts.published_groups", return_value=fixture.registry):
                installed = encoders.contract(fixture.args)
                self.assertEqual(installed, fixture.report["encoder_contract"])
                self.assertEqual(installed["artifact_policy_sha256"], io.sha(package / "input_packs.json"))
                sources = io.Sources(fixture.roots)
                sources.add("source", "preflight.json")
                reused = encoders.reuse_pilot(fixture.args, sources, fixture.plan)
                self.assertEqual(len(reused), 5)
                self.assertTrue(all(row["execution"] == "reused_pilot" for row in reused))
                (package / "input_packs.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    encoders.contract(fixture.args)
                with self.assertRaises(FileNotFoundError):
                    encoders.reuse_pilot(fixture.args, sources, fixture.plan)

    def test_pilot_reuse_rejects_old_contract(self):
        with tempfile.TemporaryDirectory() as d:
            fixture = pilot_fixture(Path(d))
            with patch("emofilm_cpm.artifacts.published_groups", return_value=fixture.registry), \
                    patch.object(encoders, "contract", return_value={"new_contract": 2}):
                sources = io.Sources(fixture.roots)
                with self.assertRaisesRegex(ValueError, "Incompatible/unverified pilot"):
                    encoders.reuse_pilot(fixture.args, sources, fixture.plan)

    def test_no_private_imports_or_fit_entrypoints(self):
        root = Path(io.__file__).parent
        for path in list(root.glob("*reconstruction*.py")) + list(root.glob("*pool*.py")):
            source = path.read_text()
            self.assertNotIn("/Volumes/", source)
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ("fit", "backward", "step", "exec_module"))

    def test_extracted_kernel_ast_fingerprints(self):
        def stable(node):
            if isinstance(node, ast.AST):
                return dict(type=type(node).__name__, fields={k: stable(v) for k, v in ast.iter_fields(node)
                                                             if v is not None and v != []})
            if isinstance(node, list):
                return [stable(n) for n in node]
            return node
        root = Path(__file__).resolve().parents[1]
        record = json.loads((root / "provenance/reconstruction_pipeline.json").read_text())
        for name, expected in record["extractions"].items():
            tree = ast.parse((root / name).read_text())
            nodes = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            for name, digest in expected.items():
                dumped = json.dumps(stable(nodes[name]), sort_keys=True, separators=(",", ":"))
                self.assertEqual(hashlib.sha256(dumped.encode()).hexdigest(), digest)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch optional")
    def test_checkpoint_sha_precedes_torch_load(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "task/sub-S01"
            folder.mkdir(parents=True)
            (folder / "best_model.pt").write_bytes(b"invalid checkpoint")
            row = dict(relative="task/sub-S01", original=dict(checkpoint_sha256="0"*64))
            registry = fixture_registry(dict(reconstruction=root))
            with patch("emofilm_cpm.artifacts.published_groups", return_value=registry):
                sources = io.Sources({"weights": root})
            with patch("torch.load") as load:
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    encoders.load_frozen(sources, row, {})
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
