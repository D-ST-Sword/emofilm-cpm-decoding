"""Within-run linear residual association and reprojected temporal surrogates.

These helpers do not fit an out-of-sample residual decoder. See docs/ANALYSES.md.
"""
import numpy as np


def project(covariates, values, cutoff=1e-10):
    x, y = np.asarray(covariates, dtype=float), np.asarray(values, dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2
            or y.shape[1] == 0 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not 0 < cutoff < 1):
        raise ValueError("Expected finite, row-matched matrices and an SVD cutoff in (0,1)")
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - x.mean(axis=0)) / scale))
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    q = u[:, s > s[0] * cutoff]
    if not np.allclose(q @ (q.T @ np.ones(len(x))), 1, atol=1e-10, rtol=0):
        raise ValueError("SVD cutoff removed the intercept; use a smaller cutoff")
    return q, y - q @ (q.T @ y)


def pearson_columns(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if (y.ndim != 2 or y.shape != p.shape or len(y) < 2 or y.shape[1] == 0
            or not np.isfinite(y).all() or not np.isfinite(p).all()):
        raise ValueError("Expected finite, matching matrices")
    y, p = y - y.mean(axis=0), p - p.mean(axis=0)
    den = np.linalg.norm(y, axis=0) * np.linalg.norm(p, axis=0)
    if np.any(den <= 1e-12):
        raise ValueError("Undefined correlation for a constant residual")
    return (y * p).sum(axis=0) / den


def shifted_partial_curves(q, ey, ep):
    """Circularly shift predicted residuals and reproject at every shift."""
    q, ey, ep = [np.asarray(a, dtype=float) for a in (q, ey, ep)]
    if (q.ndim != 2 or ey.ndim != 2 or ey.shape != ep.shape or len(q) != len(ey)
            or len(ey) < 2 or ey.shape[1] == 0 or q.shape[1] == 0
            or not all(np.isfinite(a).all() for a in (q, ey, ep))
            or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-8)
            or not np.allclose(q @ (q.T @ np.ones(len(q))), 1, atol=1e-8, rtol=0)
            or not np.allclose(q.T @ ey, 0, atol=1e-8)
            or not np.allclose(q.T @ ep, 0, atol=1e-8)):
        raise ValueError("Inputs must be residuals orthogonal to an orthonormal design including an intercept")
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
    if (not np.isfinite(remaining).all() or np.any(remaining <= 1e-12)
            or np.any((ey**2).sum(0) <= 1e-12)):
        raise ValueError("Undefined correlation at one or more circular shifts")
    curves = numerators / np.sqrt((ey**2).sum(axis=0)[None, :] * remaining)
    if not np.isfinite(curves).all() or np.max(np.abs(curves)) > 1 + 1e-10:
        raise ValueError("Invalid temporal-surrogate correlation")
    return curves, float(np.min(remaining / energy[None, :]))


def holm(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Expected a vector of p values in [0,1]")
    order = np.argsort(values)
    ordered = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    result = np.empty_like(values)
    result[order] = np.minimum(ordered, 1)
    return result
