"""Explicit time coordinates and portable, hashed outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np

GROUPS = {"Appraisal": list(range(10)), "Expression": list(range(10, 15)),
          "Action": list(range(15, 25)), "Feeling": list(range(25, 32)),
          "Physiology": list(range(32, 37))}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def supported_interp(times, values, query):
    times, values, query = np.asarray(times), np.asarray(values), np.asarray(query)
    if len(times) != len(values) or not np.all(np.diff(times) > 0):
        raise ValueError("Invalid annotation clock")
    return np.column_stack([np.interp(query, times, values[:, j], left=np.nan, right=np.nan)
                            for j in range(values.shape[1])])


def window_starts(valid, length=20, stride=5):
    """Never join separated valid segments into a synthetic continuous window."""
    indices = np.flatnonzero(valid)
    pieces = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return np.array([s for p in pieces if len(p) >= length
                     for s in range(int(p[0]), int(p[-1]) - length + 2, stride)], dtype=np.int64)


def correlation(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    den = np.sqrt(np.sum(x*x, axis=0)[:, None] * np.sum(y*y, axis=0)[None, :])
    if np.any(den <= 0):
        raise ValueError("Constant feature in correlation")
    return np.clip((x.T @ y) / den, -1, 1)


def folds(subjects):
    subjects = sorted(set(subjects))
    output = []
    for subject in subjects:
        remaining = [s for s in subjects if s != subject]
        output.append({"test": subject, "validation": remaining[-1], "train": remaining[:-1]})
    return output


def spatial_design(values, times, film_times, tr, config):
    from scipy.signal import fftconvolve
    from nilearn.glm.first_level import spm_hrf
    from nilearn.signal import clean
    dt = config["dt_seconds"]
    grid = np.arange(times[0], times[-1] + dt/2, dt)
    signal = supported_interp(times, values, np.minimum(grid, times[-1]))
    kernel = spm_hrf(dt, oversampling=1, time_length=config["hrf_duration_seconds"])
    convolved = fftconvolve(signal, kernel[:, None], mode="full", axes=0)
    ct = times[0] + np.arange(len(convolved))*dt
    # Zeros are baseline outside the convolution support, never observed ratings.
    sampled = np.column_stack([np.interp(film_times, ct, convolved[:, j], left=0, right=0)
                               for j in range(values.shape[1])])
    filtered = clean(sampled, t_r=tr, **config["filter"])
    return sampled, filtered
