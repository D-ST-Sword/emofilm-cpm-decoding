"""Scientific definitions from src/analysis420/vendor/independent/core.py; see provenance/submission420.json."""
import numpy as np

def metrics(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    assert p.shape == y.shape and p.ndim == 2
    assert np.isfinite(p).all() and np.isfinite(y).all()
    pc, yc = p - p.mean(0), y - y.mean(0)
    denom = np.sqrt((pc * pc).sum(0) * (yc * yc).sum(0))
    mse = ((p - y) ** 2).mean(0)
    variance = (yc ** 2).mean(0)
    r = np.divide((pc * yc).sum(0), denom, out=np.full(y.shape[1], np.nan), where=denom > 1e-12)
    r2 = 1 - np.divide(mse, variance, out=np.full(y.shape[1], np.nan), where=variance > 1e-12)
    return {'r': r, 'mse': mse, 'r2': r2}

def deduplicate(pred, targets, ids, run_index, start_tr):
    length = pred.shape[1]
    keys = np.stack([np.repeat(run_index[ids], length),
                     (start_tr[ids, None] + np.arange(length)).ravel()], axis=1)
    unique, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    p = np.zeros((len(unique), pred.shape[-1]))
    y = np.zeros((len(unique), targets.shape[-1]))
    np.add.at(p, inv, pred.reshape(-1, pred.shape[-1]))
    np.add.at(y, inv, targets.reshape(-1, targets.shape[-1]))
    p /= counts[:, None]
    y /= counts[:, None]
    assert np.allclose(y[inv], targets.reshape(-1, targets.shape[-1]), atol=1e-6)
    return unique, p, y
