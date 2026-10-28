"""Explicit artifact inventories and fail-closed replay I/O; no archive code."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .artifacts import checked_path, verify_tree

GROUPS = {"appraisal": list(range(10)), "expression": list(range(10, 15)),
          "action": list(range(15, 25)), "feeling": list(range(25, 32)),
          "physiology": list(range(32, 37))}
SEEDS = (4, 5, 42, 123)
SUBJECTS = tuple(f"sub-S{i:02d}" for i in range(1, 33) if i not in (12, 18))
METHODS = ("full", "pca2", "block_pca1")
ACTIVE = ("full", "block_pca1")
POLICY_SHA = "4e225ba042b000a5957f4d9b183d46e257ec755aa22f38e2f4ea01257107b767"
TASKS_SHA = "7137f55bcdb312453070a774933d0eed280f00546ddde8255c0b2e3e59ce7266"
PREFLIGHT_SHA = "a32a9b0e519e2bf0035c02f25bfb676219947e6d572139030ac82acdafff0818"
READOUT_SHA = "f898735a58a237d2b4a6abd4bd633a486e2c46f8247c630091eb9f95faa0dc10"
SEAL_SHA = "c110bb0f7461202ad9f91010a304defe6e7266c447e05cbbda26931631d7449a"
POOL_READOUT_SHA = "34adae2fb607999e1043b27b76a5546931aaf73ba63afa7a6a85e6423801d3c4"
POOL_ANNOTATION_SHA = "59e07a5a3dd2ff42c3ee6469b07408eb3c20d26fc7547ccade54c2552edd317d"
POOL_CODE_SHA = "de4eeecb8f44b2c6c80a923f99eb15aa29711b44681154525fd72b1e5a7b9e29"
PROTOCOL_SHA = "80326eb2e6abc85ddb1d8912c3a3531d821ce2f880cddfe74c912f9ccd69c263"
MODEL_SHA = "86a82930447040d021631672464a58889e698c82f2b13c8f0a33fb50d2e0a219"
ENGINE_SHA = "f732fbd20aa60f10986d6c27594a07345157a0feed75360c65aeec1e56be0398"
RUNTIME_MODULES = (
    "__init__.py", "artifacts.py", "input_packs.json", "_model_definitions.py", "_scoring_definitions.py",
    "_reconstruction_io.py", "_reconstruction_kernels.py", "_reconstruction_models.py",
    "_pool_kernels.py", "reconstruction.py", "reconstruction_encoders.py", "component_pool.py",
    "prepared_bundle.py", "upstream.py", "upstream_inputs.json", "upstream_prepare.py",
    "upstream_clocks.py", "upstream_roi.py", "alignment.py", "_alignment_definitions.py", "_analysis_common.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def relative(value):
    require(isinstance(value, str), "Artifact path must be a string")
    path = PurePosixPath(value)
    require(value and value != "." and str(path) == value and not path.is_absolute()
            and all(p not in (".", "..") for p in path.parts)
            and not any(c in value for c in ("\\", "\n", "\r", "\x00")), "Unsafe artifact path")
    return path


def digest_string(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def implementation_hashes():
    return {name: sha(Path(__file__).parent / name) for name in RUNTIME_MODULES}


def require_readout_reference(args):
    require(args.mode != "all" or args.reference is not None,
            "Validated all-mode saved-readout replay requires --reference")


class Sources:
    def __init__(self, roots, manifest=None, manifest_sha256=None):
        self.roots = {k: Path(v).resolve(strict=True) for k, v in roots.items() if v is not None}
        self.files, self.manifest, self.manifest_roots = {}, {}, set()
        self.auto_manifests = {}
        self.verified_manifests = {}
        self.manifest_path, self.manifest_sha256 = manifest, manifest_sha256
        require(bool(manifest) == bool(manifest_sha256), "Manifest and trusted SHA must be supplied together")
        if manifest:
            require(digest_string(manifest_sha256) and sha(manifest) == manifest_sha256, "Manifest SHA mismatch")
        checked_roots = set()
        for alias, root in self.roots.items():
            require(alias in {"bundle", "source", "pool", "weights"}, "Unknown analysis input role")
            expected_group = "prepared" if alias == "bundle" else "reconstruction"
            packed = next((p for p in (root, root.parent) if (p / "artifacts.json").is_file()), None)
            require(packed is not None, "Missing published input manifest: " + alias)
            if packed not in checked_roots:
                self.auto_manifests[packed / "artifacts.json"] = sha(packed / "artifacts.json")
                trusted = manifest_sha256 if manifest and Path(manifest).resolve() == packed / "artifacts.json" else None
                record = verify_tree(packed, manifest_sha256=trusted, group=expected_group)
                checked_roots.add(packed)
                for name, directory in self.roots.items():
                    if directory == packed or packed in directory.parents:
                        require(("prepared" if name == "bundle" else "reconstruction") == record["group"],
                                "Input group differs from analysis role")
                        self.manifest_roots.add(name)
                        self.verified_manifests[name] = (packed, record)
                        for entry in record["files"]:
                            path = checked_path(packed, entry["path"])
                            if directory in path.parents:
                                rel = str(path.relative_to(directory))
                                self.manifest[(name, rel)] = dict(entry, path=rel)
        if manifest:
            require(manifest_sha256 in self.auto_manifests.values(),
                    "Explicit manifest must match a published input manifest")

    def path(self, root, rel):
        path = checked_path(self.roots[root], str(relative(rel)))
        require(path.is_file() and self.roots[root] in path.resolve().parents,
                f"Missing/escaping artifact: {root}/{rel}")
        return path

    def add(self, root, rel, expected=None):
        path = self.path(root, rel)
        digest = sha(path)
        key = (root, rel)
        previous = self.files.get(key)
        require(expected is None or (digest_string(expected) and digest == expected), f"SHA mismatch: {root}/{rel}")
        if root in self.manifest_roots:
            entry = self.manifest.get(key)
            require(entry is not None and digest == entry["sha256"] and path.stat().st_size == entry["bytes"],
                    f"Artifact manifest mismatch: {root}/{rel}")
        require(previous is None or previous["sha256"] == digest, f"Input changed: {root}/{rel}")
        self.files[key] = dict(root=root, path=rel, bytes=path.stat().st_size, sha256=digest)
        return path

    def read(self, root, rel, expected=None):
        return json.loads(self.add(root, rel, expected).read_text())

    def archive(self, root, rel, expected=None):
        with np.load(self.add(root, rel, expected), allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate NPZ members")
            return {name: archive[name] for name in archive.files}

    def changed(self):
        changed = []
        for (root, rel), record in self.files.items():
            try:
                same = sha(self.path(root, rel)) == record["sha256"]
            except (OSError, ValueError):
                same = False
            if not same:
                changed.append(root + "/" + rel)
        if self.manifest_path and sha(self.manifest_path) != self.manifest_sha256:
            changed.append("artifact_manifest")
        for path, expected in self.auto_manifests.items():
            if sha(path) != expected:
                changed.append("packed_artifact_manifest")
        return changed

    def inventory(self):
        return {"schema": "emofilm-reconstruction-inputs-v1",
                "files": [self.files[key] for key in sorted(self.files)]}


def exact(a, b, name):
    require(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b), f"Exact mismatch: {name}")


def difference(a, b, atol=5e-6, rtol=0.):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"passed": False, "reason": "shape_or_nonfinite"}
    delta = np.abs(a.astype(float) - b)
    close = np.isclose(a, b, atol=atol, rtol=rtol)
    return dict(passed=bool(close.all()), exact_differences=int(np.count_nonzero(a != b)),
                outside_tolerance=int(np.count_nonzero(~close)),
                max_abs_difference=float(delta.max(initial=0)), atol=atol, rtol=rtol)


def task_rows():
    return [dict(task_id=f"exclude_{target}_seed{seed}", target_component=target, n_rois=400, seed=seed)
            for seed in SEEDS for target in GROUPS]


def validate_coverage(rows):
    ids = [(r["task"]["target_component"], r["task"]["seed"], r["subject"]) for r in rows]
    expected = {(t, s, u) for t in GROUPS for s in SEEDS for u in SUBJECTS}
    require(len(ids) == 600 and len(set(ids)) == 600 and set(ids) == expected,
            "Require exactly 600 unique target/seed/canonical-subject folds")


def select_rows(rows, mode):
    validate_coverage(rows)
    return rows if mode == "all" else [r for r in rows if r["task"]["seed"] == 4 and r["subject"] == "sub-S01"]


def validate_maps(mapping, target, films, pool=False):
    from ._pool_kernels import variants
    ti = GROUPS[target]
    pi = [i for g in GROUPS if g != target for i in GROUPS[g]]
    names = list(variants(target)) if pool else list(METHODS)
    keys = {"weights", "intercepts", "alphas", "films", "methods", "predictor_indices", "target_indices"}
    require(set(mapping) == keys | ({"selected_single"} if pool else set()), "Readout schema mismatch")
    require(mapping["films"].tolist() == films and mapping["methods"].tolist() == names
            and mapping["predictor_indices"].tolist() == pi and mapping["target_indices"].tolist() == ti,
            "Readout identity/order mismatch")
    for name, shape in (("weights", (14, len(names), 37, len(ti))),
                        ("intercepts", (14, len(names), len(ti))), ("alphas", (14, len(names)))):
        a = mapping[name]
        require(a.shape == shape and a.dtype == np.dtype("float64") and np.isfinite(a).all(), "Invalid readout array")
    require(np.count_nonzero(mapping["weights"][:, :, ti]) == 0, "Readout leaks target inputs")
    if pool:
        selected = mapping["selected_single"]
        require(selected.shape == (14,) and selected.dtype.kind in "iu"
                and ((selected >= 1) & (selected <= 4)).all(), "Invalid selected single-component indices")
        for j, indices in enumerate(variants(target).values()):
            excluded = [i for i in range(37) if i not in indices]
            require(np.count_nonzero(mapping["weights"][:, j, excluded]) == 0, "Pool weights leak excluded component")


def preflight(sources):
    policy = sources.read("source", "policy.json", POLICY_SHA)
    tasks = sources.read("source", "tasks.json", TASKS_SHA)
    pre = sources.read("source", "preflight.json", PREFLIGHT_SHA)
    require(tasks == task_rows() and policy["readout_methods"] == list(METHODS)
            and policy["seeds"] == list(SEEDS) and policy["targets"] == list(GROUPS), "Protocol identity mismatch")
    release = sources.read("bundle", "manifests/release_sha256.json")
    from .prepared_bundle import training_release
    canonical_release = training_release(*sources.verified_manifests['bundle'])
    expected_cache = {name: canonical_release['data/windows/' + name]['sha256']
                      for name in ('fmri421.npy', 'targets.npy', 'run_index.npy', 'start_tr.npy')}
    require(pre['input_cache_sha256'] == expected_cache, 'Historical input cache differs from training release')
    input_cache = {name: release['data/windows/' + name]['sha256'] for name in expected_cache}
    if sources.verified_manifests['bundle'][1]['version'] == 2:
        sources.add('bundle', 'reference/artifacts.json')
        sources.add('bundle', 'reference/manifests/release_sha256.json')
    for rel in ("manifests/runs.csv", "manifests/columns.json", "manifests/fold_window_hashes.json"):
        sources.add("bundle", rel, release[rel]["sha256"])
    runs = pd.read_csv(sources.path("bundle", "manifests/runs.csv"))
    columns = json.loads(sources.path("bundle", "manifests/columns.json").read_text())
    require(len(runs) == runs.run_id.nunique() == 399 and sorted(runs.subject.unique()) == list(SUBJECTS)
            and runs.film.nunique() == 14 and len(columns) == 50, "Require canonical 399 runs/30 subjects/14 films/50 columns")
    films = sorted(runs.film.unique())
    folds_list = sources.read("bundle", "manifests/fold_window_hashes.json")
    require(len(folds_list) == 30 and {f["test_subject"] for f in folds_list} == set(SUBJECTS), "Wrong canonical folds")
    folds = {f["test_subject"]: f for f in folds_list}
    ids = {}
    for subject, fold in folds.items():
        split_ids = {}
        for split in ("train", "validation", "test"):
            entry = fold[split]
            path = sources.add("bundle", str(relative(entry["path"])), entry["sha256"])
            a = np.load(path, allow_pickle=False)
            require(a.dtype == np.dtype("int64") and a.shape == (entry["n_windows"],)
                    and len(a) > 0 and a.min() >= 0 and a.max() < 40253 and np.array_equal(a, np.unique(a)), "Invalid fold IDs")
            split_ids[split] = a
        combined = np.concatenate(list(split_ids.values()))
        require(len(combined) == len(np.unique(combined)) == 40253, "Fold leakage or incomplete split")
        ids[subject] = split_ids["test"]
    maps_record = sources.read("source", "readouts/complete.json", READOUT_SHA)
    require(maps_record["policy_sha256"] == POLICY_SHA and maps_record["code_sha256"] == pre["code_sha256"]["readouts.py"], "Readout provenance mismatch")
    require(len(maps_record["splits"]) == 70, "Wrong LOFO split count")
    seen = set()
    for split in maps_record["splits"]:
        key = (split["target"], split["held_out"])
        training = [f for f in films if f != split["held_out"]]
        require(key not in seen and key[0] in GROUPS and key[1] in films
                and split["training"] == training and split["inner"] == [
                    {"validation": v, "training": [f for f in training if f != v]} for v in training], "Invalid nested LOFO splits")
        seen.add(key)
    fit = pd.read_csv(sources.add("source", "readouts/fit_manifest.csv"))
    require(len(fit) == 210 and set(zip(fit.target, fit.film, fit.method)) ==
            {(t, f, m) for t in GROUPS for f in films for m in METHODS}, "Saved fit inventory mismatch")
    for record in fit.itertuples(index=False):
        dimension = 37 - len(GROUPS[record.target])
        require(record.n_predictor_items == dimension and record.readout_dimension ==
                (dimension if record.method == "full" else 2 if record.method == "pca2" else 4),
                "Saved four-input/full readout dimension mismatch")
    maps = {}
    require(set(maps_record["maps_sha256"]) == {t + ".npz" for t in GROUPS}, "Wrong saved map inventory")
    for target in GROUPS:
        maps[target] = sources.archive("source", f"readouts/{target}.npz", maps_record["maps_sha256"][target + ".npz"])
        validate_maps(maps[target], target, films)
    seal = sources.read("pool", "neural/complete.json", SEAL_SHA)
    require(seal["status"] == "COMPLETE" and seal["n_prediction_files"] == 600 and seal["code_sha256"] == POOL_CODE_SHA,
            "Unverified historical prediction seal")
    audits = {}
    for item in seal["prediction_audits"]:
        task_id = f"exclude_{item['target']}_seed{item['seed']}"
        key = (task_id, item["subject"])
        require(key not in audits and digest_string(item["sha256"]), "Duplicate/invalid prediction seal")
        # Historical absolute paths are opaque provenance, never filesystem inputs.
        old = PurePosixPath(item["path"])
        require(old.parts[-3:] == (task_id, item["subject"], "predictions.npz"), "Prediction seal identity mismatch")
        audits[key] = item["sha256"]
    rows = []
    for task in tasks:
        target = task["target_component"]
        pi = [i for g in GROUPS if g != target for i in GROUPS[g]]
        for subject in SUBJECTS:
            rel = task["task_id"] + "/" + subject
            marker = sources.read("source", "scores/" + rel + "/complete.json")
            original = sources.read("source", "training/" + rel + "/complete.json", marker["source_sha256"])
            require(marker["task"] == original["task"] == task and marker["subject"] == original["test_subject"] == subject,
                    "Fold identity mismatch")
            require(marker["code_sha256"] == pre["code_sha256"]["score.py"]
                    and marker["maps_sha256"] == maps_record["maps_sha256"][target + ".npz"]
                    and original["code_sha256"] == pre["code_sha256"] and original["policy_sha256"] == POLICY_SHA
                    and original["input_cache_sha256"] == pre["input_cache_sha256"]
                    and original["fold_hashes"] == folds[subject], "Historical fold provenance mismatch")
            require(original["predictor_indices"] == pi and original["excluded_target_indices"] == GROUPS[target], "Target exclusion mismatch")
            require(original["config_sha256"] == PROTOCOL_SHA and original["engine_sha256"] == ENGINE_SHA
                    and original["code_sha256"]["component_model.py"] == MODEL_SHA, "Unknown encoder source")
            require((task["task_id"], subject) in audits, "Missing prediction seal")
            rows.append(dict(task=task, subject=subject, relative=rel, marker=marker, original=original,
                             prediction_sha256=audits[(task["task_id"], subject)]))
    validate_coverage(rows)
    require(set(audits) == {(r["task"]["task_id"], r["subject"]) for r in rows}, "Extra prediction seal IDs")
    for folder, name in (("scores", "predictions.npz"), ("scores", "complete.json"), ("training", "complete.json")):
        actual = {str(p.relative_to(sources.roots["source"] / folder)) for p in (sources.roots["source"] / folder).glob("*/sub-*/" + name)}
        require(actual == {r["relative"] + "/" + name for r in rows}, "Incomplete/unexpected source fold files")
    cfg = sources.read("bundle", "config/protocol.json", PROTOCOL_SHA)["training"]
    require(cfg["batch_size"] == 128 and policy["activation"] == "LeakyReLU" and policy["negative_slope"] == .01, "Wrong frozen execution policy")
    return SimpleNamespace(rows=rows, maps=maps, maps_record=maps_record, films=films, runs=runs,
                           columns=columns, pre=pre, ids=ids, cfg=cfg, policy=policy,
                           input_cache_sha256=input_cache)


def input_arrays(sources, plan, stack, fmri=False):
    result = {}
    for name in ("targets", "run_index", "start_tr") + (("fmri421",) if fmri else ()):
        filename = name + ".npy"
        path = sources.add("bundle", "data/windows/" + filename, plan.input_cache_sha256[filename])
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        stack.callback(a._mmap.close)
        shape = (40253, 20, 50 if name == "targets" else 421) if name in ("targets", "fmri421") else (40253,)
        require(a.shape == shape and (a.dtype == np.dtype("float32") if a.ndim == 3 else a.dtype.kind in "iu"), "Canonical input shape/dtype mismatch")
        result[name] = a
    for subject, ids in plan.ids.items():
        expected = set(np.flatnonzero(plan.runs.subject.to_numpy() == subject))
        require(set(result["run_index"][ids]) == expected, "Test split subject/run mismatch")
    return result


def canonical(arrays, ids):
    from ._reconstruction_kernels import deduplicate
    labels = np.array(arrays["targets"][ids, :, :37])
    return deduplicate(np.zeros((*labels.shape[:2], 1)), labels, ids, arrays["run_index"], arrays["start_tr"])[::2]


def saved_fold(sources, row, keys, truth):
    saved = sources.archive("source", "scores/" + row["relative"] + "/predictions.npz", row["prediction_sha256"])
    target = row["task"]["target_component"]
    ti = GROUPS[target]
    require(set(saved) == {"keys", "targets", "component_predictions", "predictions"}, "Saved prediction schema mismatch")
    exact(saved["keys"], keys, "deduplicated IDs")
    exact(saved["targets"], truth[:, ti].astype(np.float32), "canonical targets")
    for key, shape in (("component_predictions", (len(keys), 37-len(ti))), ("predictions", (len(keys), 3, len(ti)))):
        require(saved[key].shape == shape and saved[key].dtype == np.dtype("float32") and np.isfinite(saved[key]).all(), "Invalid saved prediction array")
    require(row["marker"]["n_unique_timepoints"] == len(keys), "Unique timepoint count mismatch")
    return saved


def save_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def output_path(path, roots):
    require(path is not None, "--output is required for execution")
    path = Path(path).absolute()
    require(not path.exists() and not path.is_symlink() and path.parent.is_dir(), "Use a fresh output with an existing parent")
    resolved = path.resolve()
    for root in roots:
        root = Path(root).resolve()
        require(resolved != root and root not in resolved.parents and resolved not in root.parents, "Output overlaps inputs")
    return resolved


def output_guard(root):
    def check(path):
        if isinstance(path, int):
            raise PermissionError("Pathless write forbidden")
        path = Path(os.fsdecode(path)).resolve()
        if path != root and root not in path.parents:
            raise PermissionError("Write outside fresh output")
    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            if (mode and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                check(path)
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.truncate", "os.utime"}:
            check(args[0])
        elif event in {"os.rename", "os.link"}:
            check(args[0]); check(args[1])
        elif event in {"os.symlink", "os.chdir", "os.fchdir", "os.system", "os.fork", "os.forkpty", "os.exec", "os.posix_spawn", "subprocess.Popen", "socket.connect", "socket.bind", "socket.getaddrinfo"}:
            raise PermissionError("Forbidden replay side effect: " + event)
    return audit


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("bundle", "source", "pool"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--mode", choices=("pilot", "all"), default="pilot")
    p.add_argument("--stage", choices=("preflight", "export-list", "run"), default="preflight")
    p.add_argument("--reference", type=Path, help="Current-method reference tables; required for all-mode saved-readout replay")
    return p


def make_sources(args):
    return Sources({name: getattr(args, name, None) for name in ("bundle", "source", "pool", "weights")},
                   args.manifest, args.manifest_sha256)


def export_inventory(sources, plan):
    """Return minimal logical-root paths; never export code or rewrite metadata."""
    for row in plan.rows:
        sources.add("source", "scores/" + row["relative"] + "/predictions.npz", row["prediction_sha256"])
        if "weights" in sources.roots:
            sources.add("weights", row["relative"] + "/best_model.pt", row["original"]["checkpoint_sha256"])
            sources.add("weights", row["relative"] + "/predictions.npz")
    pool = sources.read("pool", "readouts/complete.json", POOL_READOUT_SHA)
    sources.read("pool", "annotation_matched/complete.json", POOL_ANNOTATION_SHA)
    sources.add("pool", "readouts/fit_manifest.csv")
    for target in GROUPS:
        sources.add("pool", "readouts/" + target + ".npz", pool["models_sha256"][target + ".npz"])
    for name, expected in plan.input_cache_sha256.items():
        sources.add("bundle", "data/windows/" + name, expected)
    require(not sources.changed(), "Input changed during inventory")
    return {"files": [dict(source=str(sources.path(root, rel)), path=root + "/" + rel,
                           bytes=entry["bytes"], sha256=entry["sha256"])
                      for (root, rel), entry in sorted(sources.files.items()) if root != "bundle"]}


def finish(output, report, sources):
    changed = sources.changed()
    report["changed_sources"] = changed
    if changed:
        report["status"] = "SOURCE_CHANGED"
    save_json(output / "source_hashes.json", sources.inventory())
    save_json(output / "replay_status.json", report)
    return 0 if report["status"] in {"PILOT_PASS", "ALL600_PASS"} else 1
