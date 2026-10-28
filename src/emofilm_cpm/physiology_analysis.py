"""Portable preparation and CPU Ridge analysis of 381 stored physiology runs.

Required roots: --bundle PREPARED --source PHYSIOLOGY --output NEW_DIRECTORY.
Default is read-only preflight; --execute runs 570 Ridge fits and 30 scalers.
No raw extraction, neural fitting, GPU work, or figures. --export-inventory
records author-side archive inputs without copying feature/data files.

Use --atol 2.74e-5 for the explicitly accepted numerical tolerance, or leave
zero for exact-value comparisons. IDs, masks, counts and order stay exact.
The child audit hook is a trusted-code guard, not a hostile-code OS sandbox.
Exit: 0 preflight/agreement/export, 1 completed differences, 2 invalid/incomplete.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from .artifacts import verify_tree

HERE = Path(__file__).resolve().parent
SOURCE_HASHES = {
    "src/prepare_physiology.py": "4b46f623fe5f0f040ecc6bb84119868e02a81527090fa3a7d2a01cdc64e4e000",
    "src/common.py": "bd5b8f84fdd264261dda0f5f01b5dbdcdeb92abeddd2386c1a0856baa0bca7aa",
}
PACKAGES = {"numpy": "2.2.6", "scipy": "1.15.3", "pandas": "2.3.3",
            "scikit-learn": "1.7.2"}
REPORT = "reports/physio_trigger_validation_all399.json"
VERIFIED_STATUS = "SYNCHRONIZED_FROM_RAW_TIMESTAMPS_AND_TRIGGERS"
FEATURES = ("hr", "hrv_rmssd", "hrv_sdnn", "breathing_rate")
ATLAS = "sources/Schaefer2018_400Parcels_17Networks_order.txt"
TABLES = {
    "measured_to_perceived.csv": 150,
    "measured_to_perceived_summary.csv": 5,
    "cortical_to_hr_4tr.csv": 540,
    "cortical_to_hr_4tr_summary.csv": 18,
}
PORTABLE_MANIFEST = "manifests/physiology_release.json"
PACKAGED_SOURCES = ("physiology_analysis.py", "_physiology_kernel.py", "_physiology_common.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(path, root):
    return path == root or root in path.parents


def checked_file(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, "Nonlocal input path")
    path = root / rel
    require(path.is_file() and inside(path.resolve(), root), "Missing/escaping input: " + str(path))
    return path


def snapshot(path):
    path = Path(path)
    before = path.stat()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            sha.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "File changed during hashing: " + str(path))
    return {"sha256": sha.hexdigest(), "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns}


def integrity_check(before):
    results = {}
    for name, expected in before.items():
        try:
            actual = snapshot(name)
            results[name] = {"before": expected, "after": actual,
                             "passed": actual == expected}
        except (OSError, ValueError) as error:
            results[name] = {"before": expected, "passed": False, "error": str(error)}
    return results


def json_save(path, value):
    # Every audit artifact is written once, never over an earlier receipt.
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def output_path(value, bundle, verified_root):
    raw = Path(value).absolute()
    require(not raw.exists() and not raw.is_symlink(), "Output already exists or is a symlink")
    output = raw.resolve()
    require(output.parent.is_dir(), "Output parent must already exist")
    require(not inside(output, HERE.parent.parent), "Output must be outside the package/repository")
    for source in (bundle, verified_root):
        require(not inside(output, source) and not inside(source, output),
                "Output overlaps a canonical root")
    return output


def validate_identity(runs, folds, provenance):
    ids = [r["run_id"] for r in runs]
    subjects = sorted({r["subject"] for r in runs})
    require(len(runs) == len(set(ids)) == 399 and len(subjects) == 30
            and len({r["film"] for r in runs}) == 14, "Expected full399 / 30 subjects / 14 films")
    require([int(r["dataset_row"]) for r in runs] == list(range(399)), "Run order changed")
    for row in runs:
        require(row["data"] == "data/runs/" + row["run_id"] + ".npz", "Unexpected run data path")
        require(float(row["tr"]) == 1.3, "Unexpected run TR")
    require(len(folds) == 30 and [f["test"] for f in folds] == subjects, "Incorrect fold order/coverage")
    for fold in folds:
        remaining = sorted(set(subjects) - {fold["test"]})
        require(fold["train"] == remaining[:-1] and fold["validation"] == remaining[-1],
                "Expected disjoint train28/validation1/test1 folds")
    pids = [r["run_id"] for r in provenance]
    require(len(pids) == len(set(pids)) == 399 and set(pids) == set(ids), "Trigger report ID mismatch")
    verified = {r["run_id"] for r in provenance if r.get("physiology_status") == VERIFIED_STATUS}
    require(len(verified) == 381, "Expected exactly 381 verified physiology runs")
    require({r["subject"] for r in runs if r["run_id"] in verified} == set(subjects),
            "Verified physiology does not cover every subject")
    return subjects, [rid for rid in ids if rid in verified]


def expected_outputs(verified_ids):
    return ([f"data/physiology/{rid}.npz" for rid in verified_ids]
            + ["data/windows/physiology.npy", "manifests/physiology_matched_windows.npy",
               "manifests/physiology_scalers.json", "reports/physiology_preparation.json"]
            + ["results/physiology_cpu/" + name for name in TABLES])


def preflight(bundle, verified_root, output, atol=0.0, rtol=0.0):
    require(all(math.isfinite(v) and v >= 0 for v in (atol, rtol)), "Invalid numerical tolerance")
    require(bundle.is_dir() and verified_root.is_dir(), "Missing canonical root")
    verified = verify_tree(bundle, group='prepared')
    verify_tree(verified_root, group='physiology')
    from .prepared_bundle import training_release
    canonical = training_release(bundle, verified)
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    require(versions == PACKAGES, "Use the pinned CPU environment; package versions differ")
    hashes = {}

    def record(path):
        key = str(path)
        if key not in hashes:
            hashes[key] = snapshot(path)
        return hashes[key]

    record(checked_file(bundle, 'artifacts.json'))
    release_path = checked_file(bundle, 'manifests/release_sha256.json')
    release_entry = next(r for r in verified['files'] if r['path'] == 'manifests/release_sha256.json')
    require(all(record(release_path)[k] == release_entry[k] for k in ('bytes', 'sha256')),
            'Prepared release changed after verification')
    release = json.loads(release_path.read_text())
    if verified['version'] == 2:
        for name in ('reference/artifacts.json', 'reference/manifests/release_sha256.json'):
            record(checked_file(bundle, name))

    portable = None
    if (verified_root / PORTABLE_MANIFEST).exists():
        seal_path = checked_file(verified_root, PORTABLE_MANIFEST)
        record(seal_path)
        portable = json.loads(seal_path.read_text())
        require(portable["schema_version"] == 1 and portable["source_hashes"] == SOURCE_HASHES,
                "Unrecognized physiology release")
        seal = portable["bundle_files"]
        require(all(canonical.get(name) == entry for name, entry in seal.items()),
                "Physiology training-input release mismatch")
        reference_root = verified_root / "reference"
    else:
        seal_path = checked_file(bundle, "manifests/release_sha256.json")
        record(seal_path)
        seal = json.loads(seal_path.read_text())
        reference_root = bundle

    def released(relative):
        path = checked_file(bundle, relative)
        actual = record(path)
        expected = release.get(relative)
        require(relative in seal and expected is not None
                and all(actual[k] == expected[k] for k in ("bytes", "sha256")),
                "Release mismatch/missing entry: " + relative)
        return path

    def source_file(relative):
        path = checked_file(verified_root, relative)
        actual = record(path)
        if portable is not None:
            expected = portable["files"].get(relative)
            require(expected is not None and all(actual[k] == expected[k] for k in ("bytes", "sha256")),
                    "Physiology release mismatch/missing entry: " + relative)
        return path

    if portable is None:
        # Author-side originals are fingerprinted, never executed or imported.
        for rel, expected in SOURCE_HASHES.items():
            require(record(released(rel))["sha256"] == expected, "Unreviewed source: " + rel)
    with released("manifests/runs.csv").open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    folds = json.loads(released("manifests/folds.json").read_text())
    cfg = json.loads(released("config/protocol.json").read_text())
    require(cfg["tr_seconds"] == 1.3 and cfg["decoding"]["bold_delay_trs"] == 4
            and cfg["decoding"]["sequence_length"] == 20, "Unexpected physiology alignment protocol")
    report_path = source_file(REPORT)
    expected_report = portable["trigger_report_sha256"] if portable else record(released(REPORT))["sha256"]
    require(record(report_path)["sha256"] == expected_report, "Trigger report differs from released report")
    provenance = json.loads(report_path.read_text())
    subjects, verified_ids = validate_identity(runs, folds, provenance)
    actual_verified = {p.name for p in (verified_root / "data/physiology_verified").iterdir()}
    require(actual_verified == {rid + ".npz" for rid in verified_ids}, "Verified NPZ coverage differs")
    inputs = ["config/protocol.json", "manifests/runs.csv", "manifests/folds.json",
              "manifests/columns.json", "manifests/window_index.json",
              "data/windows/run_index.npy", "data/windows/start_tr.npy"]
    inputs += [r["data"] for r in runs]
    for rel in inputs:
        released(rel)
    atlas_path = source_file(ATLAS) if portable else released(ATLAS)
    input_links = {rel: str(bundle / rel) for rel in inputs}
    input_links[ATLAS] = str(atlas_path)
    columns = json.loads((bundle / "manifests/columns.json").read_text())
    require(len(columns) == len(set(columns)) == 50, "Expected 50 unique annotation columns")
    index = json.loads((bundle / "manifests/window_index.json").read_text())
    require(index["run_ids"] == [r["run_id"] for r in runs] and index["subjects"] == subjects
            and index["n_windows"] == 40253 and index["window_length"] == 20,
            "Canonical window index differs")
    with atlas_path.open(newline="") as stream:
        labels = list(csv.reader(stream, delimiter="\t"))
    require(len(labels) == 400 and all(len(row) >= 2 and len(row[1].split("_")) >= 3 for row in labels),
            "Invalid 400-parcel atlas")
    require(len({row[1].split("_")[2] for row in labels}) == 17, "Expected 17 networks")

    import numpy as np

    window_runs = np.load(bundle / "data/windows/run_index.npy", allow_pickle=False)
    starts = np.load(bundle / "data/windows/start_tr.npy", allow_pickle=False)
    require(window_runs.shape == starts.shape == (40253,) and window_runs.dtype.kind in "iu"
            and starts.dtype.kind in "iu", "Invalid window IDs/start indices")
    require(np.all((window_runs >= 0) & (window_runs < 399)) and np.all(starts >= 0),
            "Out-of-range window coordinates")
    verified_files = [REPORT]
    for ri, row in enumerate(runs):
        rid, n = row["run_id"], int(row["n_volumes"])
        ids = np.flatnonzero(window_runs == ri)
        require(len(ids) == int(row["n_windows"]) and np.all(starts[ids] + 20 <= n),
                "Window bounds/count mismatch: " + rid)
        with np.load(bundle / row["data"], allow_pickle=False) as run:
            require(run["scan_time_s"].shape == (n,) and run["annotation"].shape == (n, 50),
                    "Run shape mismatch: " + rid)
            require(np.array_equal(run["window_starts"], starts[ids]), "Window ordering mismatch: " + rid)
        if rid not in verified_ids:
            continue
        rel = f"data/physiology_verified/{rid}.npz"
        path = source_file(rel)
        verified_files.append(rel)
        with np.load(path, allow_pickle=False) as features:
            for name in FEATURES:
                a = features[name]
                require(a.shape == (n,) and a.dtype.kind == "f", "Invalid extracted feature: " + rel)
    references = expected_outputs(verified_ids)
    for rel in references:
        source_file("reference/" + rel) if portable else released(rel)
    require({p.name for p in (reference_root / "data/physiology").iterdir()}
            == {rid + ".npz" for rid in verified_ids}, "Reference physiology coverage differs")
    require({p.name for p in (reference_root / "results/physiology_cpu").iterdir()} == set(TABLES),
            "Unexpected canonical CPU result inventory")
    prep = json.loads((reference_root / "reports/physiology_preparation.json").read_text())
    require(prep["n_clock_and_signal_verified_runs"] == 381 and prep["n_subjects"] == 30
            and prep["n_matched_windows"] == 37489
            and prep["excluded_runs"] == [r["run_id"] for r in runs if r["run_id"] not in verified_ids],
            "Reference preparation coverage differs")
    for name in PACKAGED_SOURCES:
        record(HERE / name)
    # Catch changes during preflight itself, before a child can be launched.
    require(all(row["passed"] for row in integrity_check(hashes).values()), "Input changed during preflight")
    return {"status": "PREFLIGHT_READY", "bundle": str(bundle), "verified_root": str(verified_root),
            "output": str(output), "input_files": inputs, "input_links": input_links,
            "verified_files": verified_files, "reference_root": str(reference_root),
            "verified_ids": verified_ids, "reference_files": references, "before_hashes": hashes,
            "source_hashes": SOURCE_HASHES, "runtime": {"packages": versions,
                "python": platform.python_version(), "platform": platform.platform(),
                "executable": sys.executable}, "tolerance": {"atol": atol, "rtol": rtol},
            "coverage": {"runs": 399, "verified_runs": 381, "subjects": 30,
                         "windows": 40253, "reference_matched_windows": 37489, "output_files": 389},
            "scope": {"stored_extraction_boundary": True, "raw_feature_extraction_replayed": False,
                      "raw_trigger_validation_replayed": False, "neural_training": False,
                      "cpu_ridge_fits": 570, "fusion_scalers_train28": 30,
                      "ridge_split": "train29/test1",
                      "verified_npz_hashes": "release-export seal; not a historical extraction seal" if portable
                      else "observed at preflight, not historically sealed"}}


def stage_inputs(plan):
    output = Path(plan["output"])
    root = output / "root"
    root.mkdir()
    for rel, source in plan["input_links"].items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source)
    for rel in ("data/physiology", "results/physiology_cpu", "reports"):
        (root / rel).mkdir(parents=True)
    return root


def write_guard(root):
    root = root.resolve()
    directories = [root / p for p in ("data/physiology", "results/physiology_cpu", "reports")]
    files = [root / p for p in ("data/windows/physiology.npy", "manifests/physiology_matched_windows.npy",
                               "manifests/physiology_scalers.json", "manifests/physiology_scalers.json.tmp")]

    def check(path):
        if isinstance(path, int):
            raise PermissionError("Pathless write forbidden")
        resolved = Path(os.fsdecode(path)).resolve()
        if resolved not in files and not any(inside(resolved, folder) for folder in directories):
            raise PermissionError("Write outside enumerated replay outputs: " + str(resolved))

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            writing = bool(mode and any(c in mode for c in "wax+"))
            writing |= bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing:
                check(path)
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.truncate", "os.utime"}:
            # common.write_json calls mkdir(exist_ok=True) on this input/output parent.
            if event == "os.mkdir" and Path(os.fsdecode(args[0])).resolve() == root / "manifests":
                if (root / "manifests").is_dir() and not (root / "manifests").is_symlink():
                    return
            check(args[0])
        elif event in {"os.rename", "os.link"}:
            check(args[0])
            check(args[1])
        elif event in {"os.symlink", "os.chdir", "os.fchdir", "os.system", "os.fork", "os.forkpty",
                       "os.exec", "os.posix_spawn", "subprocess.Popen", "socket.connect", "socket.bind",
                       "socket.getaddrinfo"}:
            raise PermissionError("Forbidden replay side effect: " + event)
    return audit


def worker(output):
    require(output.is_dir() and not output.is_symlink(), "Invalid worker output")
    plan = json.loads((output / "preflight.json").read_text())
    require(plan["output"] == str(output) and plan["status"] == "PREFLIGHT_READY", "Invalid worker receipt")
    bundle, verified_root, root = Path(plan["bundle"]), Path(plan["verified_root"]), output / "root"
    for source in (bundle, verified_root):
        require(not inside(output, source) and not inside(source, output), "Worker overlaps canonical root")
    for path in (root, root / "data", root / "data/windows", root / "data/physiology",
                 root / "manifests", root / "results", root / "results/physiology_cpu", root / "reports"):
        require(path.is_dir() and not path.is_symlink() and inside(path.resolve(), root), "Invalid staged directory")
    for rel, source in plan["input_links"].items():
        dest = root / rel
        require(dest.is_symlink() and dest.resolve() == Path(source).resolve(), "Staged link changed")
        require(source in plan["before_hashes"], "Unrecorded staged input")
    for rel in plan["reference_files"]:
        require(not (root / rel).exists() and not (root / rel).is_symlink(), "Output is not empty")
    require(all(v["passed"] for v in integrity_check(plan["before_hashes"]).values()), "Pre-child integrity failure")
    sys.dont_write_bytecode = True
    from ._physiology_kernel import prepare
    sys.addaudithook(write_guard(root))
    prepare(root, verified_root)


def array_comparison(actual, reference, atol=0.0, rtol=0.0):
    import numpy as np

    a, b = np.asarray(actual), np.asarray(reference)
    row = {"passed": False, "actual_shape": list(a.shape), "reference_shape": list(b.shape),
           "actual_dtype": str(a.dtype), "reference_dtype": str(b.dtype)}
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(row, reason="shape_or_dtype_mismatch")
    same = a == b
    floating = a.dtype.kind == "f"
    if floating:
        same |= np.isnan(a) & np.isnan(b)
    close = np.array(same, dtype=bool, copy=True)
    row.update(exact_values=bool(same.all()), bitwise_equal=a.tobytes() == b.tobytes(),
               exact_mismatch_count=int((~same).sum()))
    if a.dtype.kind in "biuf":
        finite = np.isfinite(a) & np.isfinite(b)
        delta = np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))
        if floating:
            close[finite] = delta <= atol + rtol * np.abs(b[finite].astype(np.float64))
        row.update(max_abs_diff=float(delta.max()) if delta.size else 0.0,
                   rmse=float(np.sqrt(np.mean(delta**2))) if delta.size else 0.0,
                   nonfinite_pattern_mismatch=int(((~finite) & (~same)).sum()),
                   atol=atol if floating else 0.0, rtol=rtol if floating else 0.0)
    row.update(passed=bool(close.all()), numerical_mismatch_count=int((~close).sum()),
               first_exact_mismatches=[{"index": list(map(int, np.unravel_index(int(i), a.shape))),
                    "actual": repr(a.flat[i].item()), "reference": repr(b.flat[i].item())}
                   for i in np.flatnonzero(~same)[:5]])
    return row


def compare_csv(actual, reference, atol, rtol):
    import numpy as np

    def read(path):
        with path.open(newline="") as stream:
            return list(csv.reader(stream))

    a, b = read(actual), read(reference)
    if not a or not b or a[0] != b[0] or len(a) != len(b):
        return [{"passed": False, "reason": "CSV_header_or_row_count_mismatch"}]
    require(all(len(row) == len(a[0]) for row in a + b), "Ragged CSV")
    require(len(a) - 1 == TABLES[reference.name], "Unexpected reference table coverage")
    rows = []
    for j, column in enumerate(a[0]):
        aa, bb = [r[j] for r in a[1:]], [r[j] for r in b[1:]]
        if column in {"r", "mean", "std"}:
            result = array_comparison(np.array(aa, dtype=np.float64), np.array(bb, dtype=np.float64), atol, rtol)
        else:
            result = {"passed": aa == bb, "exact_values": aa == bb,
                      "reason": "exact_row_identity_or_count", "rows": len(aa)}
        rows.append(dict(column=column, **result))
    return rows


def compare_scalers(actual, reference, atol, rtol):
    import numpy as np

    if len(actual) != len(reference) or len(actual) != 30:
        return [{"passed": False, "reason": "scaler_count_mismatch"}]
    rows = []
    for i, (a, b) in enumerate(zip(actual, reference)):
        keys = {"test_subject", "mean", "scale", "n_samples"}
        identity = (set(a) == set(b) == keys and a["test_subject"] == b["test_subject"]
                    and type(a["n_samples"]) is int and type(b["n_samples"]) is int
                    and a["n_samples"] == b["n_samples"])
        rows.append({"fold": i, "field": "identity_and_count", "passed": identity})
        if not identity:
            continue
        for field in ("mean", "scale"):
            aa, bb = np.asarray(a[field], dtype=np.float64), np.asarray(b[field], dtype=np.float64)
            require(aa.shape == bb.shape == (4,) and np.isfinite(aa).all() and np.isfinite(bb).all(),
                    "Invalid physiology scaler")
            require(field != "scale" or (np.all(aa > 0) and np.all(bb > 0)), "Nonpositive scaler")
            rows.append(dict(fold=i, field=field, **array_comparison(aa, bb, atol, rtol)))
    return rows


def compare_outputs(plan):
    import numpy as np

    output, bundle = Path(plan["output"]), Path(plan["reference_root"])
    root, counts = output / "root", {"checks": 0, "passed": 0, "failed": 0, "files": 0}
    atol, rtol = plan["tolerance"]["atol"], plan["tolerance"]["rtol"]
    with (output / "comparisons.jsonl").open("x", encoding="utf-8") as stream:
        def emit(name, row):
            counts["checks"] += 1
            counts["passed" if row["passed"] else "failed"] += 1
            stream.write(json.dumps(dict(name=name, **row), allow_nan=False) + "\n")

        expected = set(plan["reference_files"])
        actual = {p.relative_to(root).as_posix() for folder in ("data/physiology", "results/physiology_cpu", "reports")
                  for p in (root / folder).rglob("*") if p.is_file() or p.is_symlink()}
        actual |= {rel for rel in expected if (root / rel).is_file()}
        emit("output_inventory", {"passed": actual == expected,
                                  "missing": sorted(expected - actual), "extra": sorted(actual - expected)})
        for rel in plan["reference_files"]:
            a, b = root / rel, bundle / rel
            if not a.is_file() or a.is_symlink() or not inside(a.resolve(), root):
                emit(rel, {"passed": False, "reason": "missing_or_unsafe_output"})
                continue
            counts["files"] += 1
            emit(rel + "/file_hash", {"passed": True, "diagnostic_only": True,
                 "actual_sha256": snapshot(a)["sha256"], "reference_sha256": plan["before_hashes"][str(b)]["sha256"]})
            if a.suffix == ".npz":
                with np.load(a, allow_pickle=False) as az, np.load(b, allow_pickle=False) as bz:
                    emit(rel + "/keys", {"passed": sorted(az.files) == sorted(bz.files)})
                    for key in sorted(set(az.files) & set(bz.files)):
                        emit(rel + "/" + key, array_comparison(az[key], bz[key], atol, rtol))
            elif a.suffix == ".npy":
                emit(rel, array_comparison(np.load(a, allow_pickle=False), np.load(b, allow_pickle=False), atol, rtol))
            elif a.suffix == ".csv":
                for row in compare_csv(a, b, atol, rtol):
                    emit(rel, row)
            else:
                aa, bb = json.loads(a.read_text()), json.loads(b.read_text())
                if a.name == "physiology_scalers.json":
                    for row in compare_scalers(aa, bb, atol, rtol):
                        emit(rel, row)
                else:
                    emit(rel, {"passed": aa == bb, "exact_values": aa == bb})
    return counts


def execute(plan):
    output = Path(plan["output"])
    output_path(output, Path(plan["bundle"]), Path(plan["verified_root"]))
    output.mkdir()
    json_save(output / "preflight.json", plan)
    started, returncode, error, counts = time.monotonic(), None, None, None
    try:
        stage_inputs(plan)
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        bootstrap = ("import sys; sys.path.insert(0, sys.argv[1]); "
                     "from emofilm_cpm.physiology_analysis import worker; "
                     "from pathlib import Path; worker(Path(sys.argv[2]))")
        command = [sys.executable, "-I", "-B", "-c", bootstrap, str(HERE.parent), str(output)]
        with (output / "worker.log").open("x", encoding="utf-8") as log:
            returncode = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        check=False).returncode
        if returncode == 0:
            counts = compare_outputs(plan)
        else:
            error = "CPU worker failed; inspect worker.log"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        integrity = integrity_check(plan["before_hashes"])
        json_save(output / "integrity_after.json", integrity)
    unchanged = all(row["passed"] for row in integrity.values())
    complete = returncode == 0 and counts is not None and counts["files"] == len(plan["reference_files"])
    status = "INCOMPLETE" if error or not complete else "PASS" if counts["failed"] == 0 else "DIFFERENCES"
    if not unchanged:
        status = "INTEGRITY_FAILURE"
    summary = {"status": status, "passed": status == "PASS", "analysis_executed": True,
               "child_returncode": returncode, "complete": complete, "error": error,
               "inputs_and_references_unchanged": unchanged, "comparison_counts": counts,
               "elapsed_seconds": time.monotonic() - started, "tolerance": plan["tolerance"],
               "scope": plan["scope"], "coverage": plan["coverage"],
               "runtime": plan["runtime"], "threads": 1,
               "exact_claim": "Consult per-array exact_values/bitwise_equal, not tolerance PASS"}
    json_save(output / "summary.json", summary)
    return summary


def export_inventory(plan):
    """Seal existing inputs and independent references; copy no data arrays."""
    output = output_path(plan["output"], Path(plan["bundle"]), Path(plan["verified_root"]))
    bundle, source = Path(plan["bundle"]), Path(plan["verified_root"])
    reference = Path(plan["reference_root"])
    rows = []

    def add(path, name):
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Nonlocal export name")
        observed = snapshot(path)
        require(observed == plan["before_hashes"][str(path)], "Input changed before export")
        rows.append({"path": name, "source": str(path),
                     "bytes": observed["bytes"], "sha256": observed["sha256"]})

    for relative in plan["verified_files"]:
        add(source / relative, relative)
    add(Path(plan["input_links"][ATLAS]), ATLAS)
    for relative in plan["reference_files"]:
        add(reference / relative, "reference/" + relative)
    seal = {
        "schema_version": 1, "source_hashes": SOURCE_HASHES,
        "trigger_report_sha256": plan["before_hashes"][str(source / REPORT)]["sha256"],
        "bundle_files": {rel: {k: plan["before_hashes"][str(bundle / rel)][k]
                               for k in ("bytes", "sha256")} for rel in plan["input_files"]},
        "files": {row["path"]: {k: row[k] for k in ("bytes", "sha256")} for row in rows},
        "coverage": plan["coverage"],
        "scope": {**plan["scope"], "verified_npz_hashes": "sealed at release export, not at original extraction"},
        "reference_origin": "frozen cloud bundle outputs, not newly computed replay outputs",
    }
    require(all(r["passed"] for r in integrity_check(plan["before_hashes"]).values()),
            "Inputs changed during inventory export")
    output.mkdir()
    metadata = output / "metadata"
    metadata.mkdir()
    manifest = metadata / "physiology_release.json"
    json_save(manifest, seal)
    digest = snapshot(manifest)
    rows.append({"path": PORTABLE_MANIFEST, "source": str(manifest),
                 "bytes": digest["bytes"], "sha256": digest["sha256"]})
    inventory = {"group": "physiology", "files": sorted(rows, key=lambda row: row["path"])}
    json_save(output / "inventory.json", inventory)
    return {"status": "EXPORTED", "inventory": str(output / "inventory.json"),
            "files": len(rows), "bytes": sum(row["bytes"] for row in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run CPU Ridge/scaler replay after preflight")
    mode.add_argument("--export-inventory", action="store_true", help="Export private pack file inventory only")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        bundle, verified = args.bundle.resolve(strict=True), args.source.resolve(strict=True)
        output = output_path(args.output, bundle, verified)
        plan = preflight(bundle, verified, output, args.atol, args.rtol)
        result = export_inventory(plan) if args.export_inventory else execute(plan) if args.execute else plan
        print(json.dumps(result, indent=2, allow_nan=False))
        return {"PREFLIGHT_READY": 0, "PASS": 0, "EXPORTED": 0, "DIFFERENCES": 1}.get(result["status"], 2)
    except (OSError, ValueError, KeyError, importlib.metadata.PackageNotFoundError) as error:
        print(json.dumps({"status": "INVALID", "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
