"""Exact common kernels used by the audited physiology preparation."""
import json
from pathlib import Path

import numpy as np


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


def correlation(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    den = np.sqrt(np.sum(x*x, axis=0)[:, None] * np.sum(y*y, axis=0)[None, :])
    if np.any(den <= 0):
        raise ValueError("Constant feature in correlation")
    return np.clip((x.T @ y) / den, -1, 1)
