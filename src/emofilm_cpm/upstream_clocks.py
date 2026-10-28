"""Read-only verification of the current 399-run release's four recovered clocks."""
import csv
import gzip
import hashlib
import io
from pathlib import Path, PurePosixPath
import re

import numpy as np

__all__ = ["parse_markers", "verify_recovered_clocks"]

_TARGET_SOURCE = "official_raw_physiology_film_and_scanner_triggers"
_EVENT_SOURCE = "official_func_events"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=1):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
             and value >= minimum, f"Invalid {name}")
    return int(value)


def _number(value, name):
    _require(isinstance(value, (int, float, np.integer, np.floating))
             and not isinstance(value, (bool, np.bool_)) and np.isfinite(value),
             f"Invalid {name}")
    return float(value)


def _timing(record):
    onset = _number(record.get("onset"), "onset")
    duration = _number(record.get("duration"), "duration")
    _require(onset >= 0 and duration > 0, "Invalid movie interval")
    return onset, duration


def _identity(record):
    _require(isinstance(record, dict), "Expected a run record")
    for field, pattern in (("subject", r"sub-[A-Za-z0-9]+"),
                           ("session", r"ses-[A-Za-z0-9]+"),
                           ("film", r"[A-Za-z0-9]+")):
        value = record.get(field)
        _require(isinstance(value, str) and re.fullmatch(pattern, value) is not None,
                 f"Invalid {field}")
    _require(isinstance(record.get("run_id"), str) and bool(record["run_id"]),
             "Invalid run_id")
    return record["subject"], record["session"], record["film"]


def _source_path(record, kind):
    subject, session, film = _identity(record)
    stem = f"{subject}_{session}"
    name = (f"{stem}_task-{film}_physio.tsv.gz" if kind == "physio"
            else f"{stem}_task-scan_acq-{film}_events.tsv")
    return f"{subject}/{session}/func/{name}"


def _read_source(root, spec, expected_path):
    _require(isinstance(spec, dict), "Missing source specification")
    value = spec.get("path")
    _require(isinstance(value, str) and bool(value), "Invalid source path")
    relative = PurePosixPath(value)
    _require(str(relative) == value and not relative.is_absolute()
             and all(part not in (".", "..") for part in relative.parts)
             and not any(c in value for c in ("\\", "\n", "\r", "\x00"))
             and value == expected_path, "Source path does not match BIDS run identity")
    digest = spec.get("sha256")
    _require(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest) is not None,
             "Invalid source SHA-256")
    # BIDS git-annex symlinks may resolve outside root; the frozen digest binds the bytes.
    try:
        payload = root.joinpath(*relative.parts).read_bytes()
    except OSError as error:
        raise ValueError(f"Cannot read source: {value}") from error
    _require(hashlib.sha256(payload).hexdigest() == digest, f"Source SHA-256 mismatch: {value}")
    return payload


def parse_markers(raw, *, movie_code, n_volumes, scanner_trigger_count):
    """Decode complete film/scanner markers from a numeric 12-column raw array.

    The current release has exactly one terminal scanner pulse beyond the NIfTI
    volumes. No event-anchored or missing-marker fallback is permitted here.
    """
    movie_code = _integer(movie_code, "movie_code")
    n_volumes = _integer(n_volumes, "n_volumes", minimum=2)
    count = _integer(scanner_trigger_count, "scanner_trigger_count")
    _require(movie_code < 32, "Movie code must leave bit 5 for the end marker")
    _require(count == n_volumes + 1, "Expected n_volumes + 1 scanner pulses")
    raw = np.asarray(raw, dtype=float)
    _require(raw.ndim == 2 and raw.shape[1] == 12 and len(raw) >= 3,
             "Expected a 12-column raw physiology array")
    _require(np.isfinite(raw[:, 0]).all() and np.isfinite(raw[:, 4:12]).all(),
             "Nonfinite hardware clock or marker")
    time = raw[:, 0]
    dt = np.diff(time)
    _require((dt > 0).all(), "Raw clock must be strictly increasing")
    _require(abs(float(np.median(dt)) - .001) < 1e-6, "Expected 1000 Hz raw clock")
    codes = ((raw[:, 4:11] > 2.5) * (2 ** np.arange(7))).sum(axis=1)
    high = raw[:, 11] > 2.5
    _require(not high[0] and codes[0] not in (movie_code, movie_code + 32),
             "Recording begins inside a required marker")
    starts = np.flatnonzero((codes[1:] == movie_code) & (codes[:-1] != movie_code)) + 1
    ends = np.flatnonzero((codes[1:] == movie_code + 32)
                         & (codes[:-1] != movie_code + 32)) + 1
    pulses = np.flatnonzero(high[1:] & ~high[:-1]) + 1
    _require(len(starts) == len(ends) == 1, "Expected unique film start and end markers")
    _require(starts[0] < ends[0], "Film end must follow film start")
    _require(len(pulses) == count, "Scanner pulse count differs from registry")
    origin = float(time[pulses[0]])
    interval = float(np.median(np.diff(time[pulses])))
    _require(abs(interval - 1.3) < .005, "Scanner pulse interval mismatch")
    grid_error = float(np.max(np.abs(time[pulses[:n_volumes]] - origin
                                     - np.arange(n_volumes) * 1.3)))
    _require(grid_error < .05, "Scanner pulse grid differs from NIfTI clock")
    onset = float(time[starts[0]] - origin)
    duration = float(time[ends[0]] - time[starts[0]])
    _require(onset >= 0 and duration > 0, "Invalid marker-derived movie interval")
    return {"onset": onset, "duration": duration, "movie_code": movie_code,
            "n_volumes": n_volumes, "scanner_trigger_count": len(pulses),
            "first_scanner_trigger": origin, "scanner_time_origin_on_raw_clock": origin,
            "raw_first_time": float(time[0]), "sample_zero_relative_to_scan": float(time[0] - origin),
            "median_trigger_interval": interval,
            "first_n_volume_grid_max_error_seconds": grid_error,
            "clock_basis": "scanner_trigger", "status": "MARKERS_VERIFIED"}


def _event_timing(payload, expected):
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8")), delimiter="\t")
        fields = reader.fieldnames or []
        _require(len(fields) == len(set(fields))
                 and {"onset", "duration", "trial_type"}.issubset(fields),
                 "Invalid event columns")
        films = [row for row in reader if row.get("trial_type") == "film"]
        _require(len(films) == 1, "Expected exactly one official film event")
        actual = _timing({key: float(films[0][key]) for key in ("onset", "duration")})
    except (UnicodeError, TypeError, csv.Error) as error:
        raise ValueError("Invalid official events file") from error
    _require(all(abs(a - b) <= 1e-8 for a, b in zip(actual, expected)),
             "Official film event differs from frozen run timing")
    return actual


def _registry_records(registry):
    _require(isinstance(registry, dict), "Expected a registry dictionary")
    commit = registry.get("official_commit")
    _require(isinstance(commit, str) and re.fullmatch(r"[a-f0-9]{40}", commit) is not None,
             "Invalid official_commit")
    runs = registry.get("runs")
    _require(isinstance(runs, list) and len(runs) == 399, "Expected the complete 399-run registry")
    run_map, identities = {}, set()
    for run in runs:
        identity = _identity(run)
        _require(run["run_id"] not in run_map and identity not in identities,
                 "Duplicate run identity")
        _timing(run)
        _require(run.get("clock_source") in (_TARGET_SOURCE, _EVENT_SOURCE),
                 "Unknown run clock_source")
        run_map[run["run_id"]] = run
        identities.add(identity)
    records = registry.get("physiology")
    _require(isinstance(records, list) and len(records) == 16, "Expected 16 physiology records")
    seen, targets, references, codes = set(), {}, {}, {}
    for record in records:
        identity = _identity(record)
        rid = record["run_id"]
        _require(rid not in seen and rid in run_map, "Duplicate or unknown physiology run")
        seen.add(rid)
        run = run_map[rid]
        _require(identity == _identity(run), "Physiology/run identity mismatch")
        _require(all(abs(a - b) <= 1e-8 for a, b in zip(_timing(record), _timing(run))),
                 "Physiology/run timing mismatch")
        role = record.get("role")
        _require(role in ("target", "reference"), "Invalid physiology role")
        _require(run["clock_source"] == (_TARGET_SOURCE if role == "target" else _EVENT_SOURCE),
                 "Physiology role differs from run clock_source")
        n_volumes = _integer(record.get("n_volumes"), "n_volumes", minimum=2)
        count = _integer(record.get("scanner_trigger_count"), "scanner_trigger_count")
        _require(count == n_volumes + 1, "Expected n_volumes + 1 scanner pulses")
        if "n_volumes" in run:
            _require(_integer(run["n_volumes"], "run n_volumes") == n_volumes,
                     "Physiology/run volume count mismatch")
        code = _integer(record.get("movie_code"), "movie_code")
        _require(code < 32, "Invalid movie code")
        film = record["film"]
        _require(film not in codes or codes[film] == code, "Inconsistent film marker code")
        codes[film] = code
        if role == "target":
            _require(film not in targets, "Expected four distinct target films")
            targets[film] = rid
        else:
            references.setdefault(film, []).append(rid)
    expected_targets = {rid for rid, run in run_map.items() if run["clock_source"] == _TARGET_SOURCE}
    _require(len(targets) == len(expected_targets) == 4
             and set(targets.values()) == expected_targets, "Missing or unexpected recovered target")
    _require(set(references) == set(targets) and all(len(refs) == 3 for refs in references.values()),
             "Each target film requires three distinct reference runs")
    _require(len(set(codes.values())) == 4, "Different films share a marker code")
    return run_map, records, targets, references


def verify_recovered_clocks(source_root, registry):
    """Verify all 16 frozen BIDS sources, returning only the four target run IDs.

    ``source_root`` is the local ds004892 dataset root. The caller authenticates
    the registry itself; this function checks its structure and every consumed
    source hash. No downloaded files, persisted reports or prior status are used.
    """
    runs, records, targets, references = _registry_records(registry)
    root = Path(source_root)
    _require(root.is_dir(), "Missing ds004892 source root")
    verified = {}
    for record in records:
        rid = record["run_id"]
        try:
            payload = _read_source(root, record, _source_path(record, "physio"))
            try:
                raw = np.loadtxt(io.BytesIO(gzip.decompress(payload)), ndmin=2)
            except (OSError, EOFError) as error:
                raise ValueError("Invalid compressed physiology file") from error
            actual = parse_markers(raw, movie_code=record["movie_code"],
                                   n_volumes=record["n_volumes"],
                                   scanner_trigger_count=record["scanner_trigger_count"])
            expected = _timing(record)
            event_source = None
            if record["role"] == "reference":
                event_source = runs[rid].get("events")
                event_bytes = _read_source(root, event_source, _source_path(record, "events"))
                expected = _event_timing(event_bytes, expected)
            tolerance = 1e-8 if record["role"] == "target" else .1
            deltas = [actual[key] - value for key, value in zip(("onset", "duration"), expected)]
            _require(all(abs(delta) <= tolerance for delta in deltas),
                     "Marker onset/duration differs from expected timing")
            verified[rid] = dict(actual, run_id=rid, subject=record["subject"],
                                 session=record["session"], film=record["film"], role=record["role"],
                                 official_commit=registry["official_commit"],
                                 raw_path=record["path"], raw_sha256=record["sha256"],
                                 onset_delta_seconds=deltas[0], duration_delta_seconds=deltas[1])
            if event_source is not None:
                verified[rid]["events"] = {key: event_source[key] for key in ("path", "sha256")}
        except ValueError as error:
            raise ValueError(f"{rid}: {error}") from error
    return {rid: dict(verified[rid], reference_qc=[verified[ref] for ref in references[film]])
            for film, rid in targets.items()}
