"""Primary window-flattened and secondary unique-timepoint Pearson scores."""
import numpy as np


def score_columns(prediction, target):
    p, y = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    if p.ndim != 2 or p.shape != y.shape or len(p) < 2 or p.shape[1] < 1:
        raise ValueError("Expected matching [observation, output] matrices")
    good = (np.isfinite(p).all(0) & np.isfinite(y).all(0)
            & (np.ptp(p, axis=0) > 0) & (np.ptp(y, axis=0) > 0))
    values = [None] * p.shape[1]
    if good.any():
        pc, yc = p[:, good] - p[:, good].mean(0), y[:, good] - y[:, good].mean(0)
        correlations = np.clip((pc * yc).sum(0) /
                               np.sqrt((pc * pc).sum(0) * (yc * yc).sum(0)), -1, 1)
        for index, value in zip(np.flatnonzero(good), correlations):
            values[int(index)] = float(value)
    return values, float(np.mean(values)) if good.all() else None


def unique_timepoints(predictions, targets, window_ids, run_index, start_tr):
    """Average repeated predictions, keyed by (run, TR); verify duplicate labels."""
    p, y = np.asarray(predictions), np.asarray(targets)
    ids, runs, starts = np.asarray(window_ids), np.asarray(run_index), np.asarray(start_tr)
    if (p.ndim != 3 or p.shape != y.shape or min(p.shape) < 1 or ids.shape != (len(p),)
            or runs.ndim != 1 or starts.shape != runs.shape
            or not all(np.issubdtype(a.dtype, np.integer) for a in (ids, runs, starts))
            or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(runs))
            or np.any(runs < 0) or np.any(starts < 0) or not np.isfinite(y).all()):
        raise ValueError("Invalid prediction windows, identifiers, coordinates or targets")
    keys = np.stack([np.repeat(runs[ids], p.shape[1]),
                     (starts[ids, None] + np.arange(p.shape[1])).ravel()], axis=1)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    pu = np.zeros((len(unique), p.shape[-1]), dtype=float)
    yu = np.zeros_like(pu)
    np.add.at(pu, inverse, p.reshape(-1, p.shape[-1]))
    np.add.at(yu, inverse, y.reshape(-1, y.shape[-1]))
    pu /= counts[:, None]
    yu /= counts[:, None]
    if not np.allclose(yu[inverse], y.reshape(-1, y.shape[-1]), atol=1e-6, rtol=1e-5):
        raise ValueError("Conflicting targets for the same run and TR")
    return unique, pu, yu


def metrics_from_arrays(predictions, targets, window_ids, run_index, start_tr):
    keys, pu, yu = unique_timepoints(predictions, targets, window_ids, run_index, start_tr)
    p, y = np.asarray(predictions), np.asarray(targets)
    r, mean = score_columns(p.reshape(-1, p.shape[-1]), y.reshape(-1, y.shape[-1]))
    ru, unique_mean = score_columns(pu, yu)
    return dict(mean_r=mean, per_dimension_r=r, n_windows=len(window_ids),
                unique_timepoint_mean_r=unique_mean, unique_timepoint_per_dimension_r=ru,
                n_unique_timepoints=len(keys))
