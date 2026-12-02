"""Accepted complete-grid model aggregation and paired contrasts."""
from . import kernels
from .verify import require

def model_summary(frame, *, conditions, seeds, subjects):
    """NEW420 complete-grid summary; callers must admit input receipts first.

    Returns new tables in memory. Does not read old reference tables or impose
    the historical mixture of activation revisions on a newly trained cohort.
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    require(len(subjects) == len(set(subjects)) == 30, "Expected 30 NEW420 participants")
    require(seeds and len(seeds) == len(set(seeds)), "Explicit unique seed policy required")
    keys = ["n_rois", "condition", "seed", "subject"]
    expected = {(r, c, s, p) for r, c in conditions for s in seeds for p in subjects}
    require(not frame.duplicated(keys).any() and set(frame[keys].itertuples(index=False, name=None)) == expected,
            "Incomplete/duplicate model grid; never silently drop seeds or participants")
    metrics = ["mean_r", "unique_r"]
    require(np.isfinite(frame[metrics].to_numpy()).all(), "Nonfinite model score")
    participant = frame.groupby(["n_rois", "condition", "subject"], as_index=False)[metrics].mean()
    seed_means = frame.groupby(["n_rois", "condition", "seed"], as_index=False)[metrics].mean()
    rows = []
    for roi, condition in conditions:
        p = participant[(participant.n_rois == roi) & (participant.condition == condition)]
        s = seed_means[(seed_means.n_rois == roi) & (seed_means.condition == condition)]
        for metric in metrics:
            values = p[metric].to_numpy()
            half = stats.t.ppf(.975, len(values) - 1) * stats.sem(values)
            rows.append(dict(n_rois=roi, condition=condition, metric=metric, mean=float(values.mean()),
                             sd_subjects=float(values.std(ddof=1)), sd_seeds=float(s[metric].std()),
                             ci_low=float(values.mean()-half), ci_high=float(values.mean()+half),
                             n_subjects=len(values), n_seeds=len(seeds)))
    return {"subject_metrics": participant, "seed_metrics": seed_means, "condition_summary": pd.DataFrame(rows)}

def paired_contrasts(participants, contrasts, *, family_sizes=None):
    """Explicit contrasts/families, paired by participant after seed averaging.

    Contrast keys: label, a=[roi,condition], b=[roi,condition], metric, family.
    family=None reports only uncorrected p. No obsolete two-PC family padding.
    """
    import pandas as pd
    fns = kernels.paired_statistics()
    require(not participants.duplicated(["n_rois", "condition", "subject"]).any(), "Duplicate participant cells")
    rows = []
    for c in contrasts:
        a, b = c["a"], c["b"]
        av = participants[(participants.n_rois == a[0]) & (participants.condition == a[1])].set_index("subject")[c["metric"]]
        bv = participants[(participants.n_rois == b[0]) & (participants.condition == b[1])].set_index("subject")[c["metric"]]
        require(len(av) == len(bv) == 30, "Missing participant contrast cells")
        rows.append({**c, **fns.paired_stats(av, bv)})
    for family in {r["family"] for r in rows if r["family"] is not None}:
        selected = [r for r in rows if r["family"] == family]
        require(family_sizes and family_sizes.get(family) == len(selected), "Incomplete/unregistered Holm family")
        for row, p in zip(selected, fns.holm([r["p_raw"] for r in selected])):
            row["p_holm"] = float(p)
    return pd.DataFrame(rows)
