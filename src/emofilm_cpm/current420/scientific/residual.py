"""Scientific definitions from src/analysis420/vendor/residual_inference/run.py; see provenance/submission420.json."""
import numpy as np

def project(x, y, cutoff):
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - x.mean(axis=0)) / scale))
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    q = u[:, s > s[0] * cutoff]
    residual = y - q @ (q.T @ y)
    return q, residual

def pearson_columns(y, p):
    y, p = y - y.mean(axis=0), p - p.mean(axis=0)
    den = np.linalg.norm(y, axis=0) * np.linalg.norm(p, axis=0)
    assert np.all(den > 1e-12)
    return (y * p).sum(axis=0) / den

def shifted_partial_curves(q, ey, ep):
    """All integer shifts, with nuisance reprojection in the denominator."""
    n = len(ey)
    fy, fp = np.fft.rfft(ey, axis=0), np.fft.rfft(ep, axis=0)
    numerators = np.fft.irfft(fy * np.conj(fp), n=n, axis=0)
    removed_energy = np.zeros_like(numerators)
    fq = np.fft.rfft(q, axis=0)
    for j in range(q.shape[1]):
        q_dot_shift = np.fft.irfft(fq[:, j, None] * np.conj(fp), n=n, axis=0)
        removed_energy += q_dot_shift**2
    energy = (ep**2).sum(axis=0)
    remaining = energy[None, :] - removed_energy
    assert np.isfinite(remaining).all() and np.all(remaining > 1e-12)
    curves = numerators / np.sqrt((ey**2).sum(axis=0)[None, :] * remaining)
    assert np.isfinite(curves).all() and np.max(np.abs(curves)) <= 1 + 1e-10
    return curves, float(np.min(remaining / energy[None, :]))

def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    ordered = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    result = np.empty_like(values)
    result[order] = np.minimum(ordered, 1)
    return result

def aggregate_items(items):
    runs = items.groupby(
        ["subject", "seed", "film", "run_id", "definition"], as_index=False
    ).partial_r.mean()
    spf = runs.groupby(["subject", "seed", "film", "definition"], as_index=False).partial_r.mean()
    pf = spf.groupby(["subject", "film", "definition"], as_index=False).partial_r.mean()
    films = pf.groupby(["film", "definition"], as_index=False).partial_r.mean()
    seed_films = spf.groupby(["seed", "film", "definition"], as_index=False).partial_r.mean()
    seeds = seed_films.groupby(["seed", "definition"], as_index=False).partial_r.mean()
    return films, seeds, pf
