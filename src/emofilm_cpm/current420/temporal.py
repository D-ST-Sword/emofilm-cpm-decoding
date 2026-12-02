"""Accepted overlap reconstruction and temporal correlation kernels."""
import numpy as np
from .verify import require
RATES=(1,5,10,20,40)

def reconstruct(prediction, truth, ids, run, starts):
    require(prediction.shape == truth.shape and prediction.ndim == 3 and prediction.shape[1] == 20,
            'Wrong saved prediction/target shape')
    require(ids.ndim == 1 and len(ids) == len(prediction) and ids.dtype.kind in 'iu'
            and len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < len(run),
            'Invalid/duplicate window IDs')
    require(np.isfinite(prediction).all() and np.isfinite(truth).all(), 'Nonfinite saved arrays')
    keys = np.stack([np.repeat(run[ids], 20), (starts[ids, None]+np.arange(20)).ravel()], axis=1)
    unique, first, inverse, counts = np.unique(keys, axis=0, return_index=True, return_inverse=True, return_counts=True)
    pf, yf = prediction.reshape(-1, prediction.shape[-1]), truth.reshape(-1, truth.shape[-1])
    require(np.array_equal(yf[first][inverse], yf), 'Overlapping targets differ')
    pu = np.zeros((len(unique), prediction.shape[-1]), dtype=np.float64)
    yu = np.zeros_like(pu)
    np.add.at(pu, inverse, pf)
    np.add.at(yu, inverse, yf)
    pu /= counts[:, None]
    yu /= counts[:, None]
    per_run = [np.flatnonzero(unique[:, 0] == r) for r in np.unique(unique[:, 0])]
    require(all(np.all(np.diff(unique[idx, 1]) == 1) for idx in per_run), 'Discontiguous run support')
    return unique, pu, yu, per_run

def correlations(p, y):
    p, y = p.astype(np.float64), y.astype(np.float64)
    p -= p.mean(axis=0)
    y -= y.mean(axis=0)
    return np.einsum('ij,ij->j', p, y) / np.sqrt(
        np.einsum('ij,ij->j', p, p) * np.einsum('ij,ij->j', y, y))

