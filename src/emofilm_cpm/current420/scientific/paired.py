"""Scientific definitions from src/analysis420/vendor/public/reference.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
from typing import Sequence
VerificationError=ValueError

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)

def paired_stats(a: pd.Series, b: pd.Series) -> dict[str, float | int]:
    """Two-sided paired t test, 95% t interval, and dz, aligned by participant."""
    _require(a.index.is_unique and b.index.is_unique, "paired statistics: duplicate participants")
    _require(not a.index.hasnans and not b.index.hasnans, "paired statistics: missing participants")
    _require(len(a) >= 2 and set(a.index) == set(b.index), "paired statistics: participant mismatch")
    av = a.sort_index().to_numpy(dtype=float)
    bv = b.reindex(a.sort_index().index).to_numpy(dtype=float)
    _require(np.isfinite(av).all() and np.isfinite(bv).all(), "paired statistics: nonfinite scores")
    delta = av - bv
    sd = float(delta.std(ddof=1))
    _require(sd > 0 and np.isfinite(sd), "paired statistics: degenerate differences")
    test = stats.ttest_rel(av, bv, alternative="two-sided")
    half = float(stats.t.ppf(.975, len(delta) - 1) * stats.sem(delta))
    result = dict(
        mean_a=float(av.mean()), mean_b=float(bv.mean()), delta=float(delta.mean()),
        ci_low=float(delta.mean() - half), ci_high=float(delta.mean() + half),
        t=float(test.statistic), p_raw=float(test.pvalue), df=len(delta) - 1,
        dz=float(delta.mean() / sd), subjects_positive=int((delta > 0).sum()),
    )
    _require(np.isfinite(list(result.values())).all(), "paired statistics: nonfinite result")
    return result

def holm(p_values: Sequence[float]) -> np.ndarray:
    """Adjust one explicitly supplied family using the source step-down rule."""
    p = np.asarray(p_values, dtype=float)
    _require(p.ndim == 1 and len(p) > 0 and np.isfinite(p).all()
             and ((p >= 0) & (p <= 1)).all(), "Holm: invalid p values")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result
