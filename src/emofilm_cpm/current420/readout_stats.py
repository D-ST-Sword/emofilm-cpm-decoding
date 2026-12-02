"""Scientific definitions from src/analysis420/readout_stats.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
from itertools import product
from . import kernels, readout_protocol as policy
from .verify import require

def validate_features(raw, methods, sources, kind):
    require(kind in ("neural", "annotation_1hz", "annotation_matched"), "Unknown score hierarchy")
    keys = ["source", "target", "film", "method", "target_index"]
    if kind != "annotation_1hz":
        keys += ["subject"]
    if kind == "neural":
        keys += ["seed"]
    require(set(raw.source) == set(sources) and not raw.duplicated(keys).any(), "Duplicate/unexpected feature cells")
    require(np.isfinite(raw[policy.METRICS].to_numpy(dtype=float)).all()
            and (raw.r.abs() <= 1 + 1e-12).all() and (raw.mse >= 0).all(), "Nonfinite/invalid feature score")
    expected = []
    for source, target, film in product(sources, policy.TARGETS, policy.FILMS):
        for method, index in product(methods[target], policy.GROUPS[target]):
            base = (source, target, film, method, index)
            if kind == "annotation_1hz":
                expected.append(base)
            elif kind == "annotation_matched":
                expected.extend(base + (subject,) for subject in policy.SUBJECTS)
            else:
                expected.extend(base + (subject, seed) for subject in policy.SUBJECTS for seed in policy.SEEDS)
    require(set(raw[keys].itertuples(index=False, name=None)) == set(expected), "Incomplete/extra NEW420 feature grid")
    if kind != "annotation_1hz":
        counts = raw.n_points.to_numpy(dtype=float)
        require(np.isfinite(counts).all() and ((counts > 1) & (counts == np.floor(counts))).all(), "Invalid matched point counts")
        require((raw.groupby(["subject", "film"]).n_points.nunique() == 1).all(), "Unmatched run/TR support")
        expected_ids = raw.subject + "_" + raw.film
        require((raw.run_id == expected_ids).all(), "Score run identity differs")

def condition_summary(films):
    rows = []
    for (source, target, method), group in films.groupby(["source", "target", "method"]):
        require(len(group) == 14 and set(group.film) == set(policy.FILMS), "Incomplete film summary")
        for metric in policy.METRICS:
            values = group[metric].to_numpy()
            half = stats.sem(values) * stats.t.ppf(.975, 13)
            rows.append(dict(source=source, target=target, method=method, metric=metric,
                             mean=float(values.mean()), ci_low=float(values.mean()-half),
                             ci_high=float(values.mean()+half), n_films=14))
    return pd.DataFrame(rows)

def aggregate(raw, methods, sources, kind, *, select=None):
    validate_features(raw, methods, sources, kind)
    keys = ["source", "target", "film", "method"]
    if kind != "annotation_1hz":
        keys.append("subject")
    if kind == "neural":
        keys.append("seed")
    runs = raw.groupby(keys, as_index=False)[policy.METRICS].mean()
    if select is not None:
        runs = select(runs)
    tables = {"feature_scores": raw, "run_metrics": runs}
    if kind == "neural":
        subject_film = runs.groupby(["source", "target", "subject", "film", "method"], as_index=False)[policy.METRICS].mean()
        films = subject_film.groupby(["source", "target", "film", "method"], as_index=False)[policy.METRICS].mean()
        tables["participant_metrics"] = subject_film.groupby(["source", "target", "subject", "method"], as_index=False)[policy.METRICS].mean()
        seed_film = runs.groupby(["source", "target", "seed", "film", "method"], as_index=False)[policy.METRICS].mean()
        tables["seed_metrics"] = seed_film.groupby(["source", "target", "seed", "method"], as_index=False)[policy.METRICS].mean()
    elif kind == "annotation_matched":
        films = runs.groupby(["source", "target", "film", "method"], as_index=False)[policy.METRICS].mean()
    else:
        films = runs
    tables["film_metrics"] = films
    tables["condition_summary"] = condition_summary(films)
    return tables

def asymmetry_contrasts(films, approval):
    policy.family_approval({"readout_family_approval": approval})
    rows = []
    for source, frame in films.groupby("source"):
        require(set(frame.method) == set(policy.METHODS), "Only full/four-input families are admissible")
        for method, suffix in (("full", "primary"), ("block_pca1", "equal_dimensions")):
            selected = frame[frame.method == method]
            require(not selected.duplicated(["target", "film"]).any(), "Duplicate asymmetry cells")
            wide = selected.pivot(index="film", columns="target", values="r").reindex(policy.FILMS)
            require(set(wide.columns) == set(policy.TARGETS) and np.isfinite(wide.to_numpy()).all(), "Incomplete asymmetry grid")
            for target in ("appraisal", "expression", "action", "physiology"):
                delta = (wide.feeling - wide[target]).to_numpy()
                result = stats.ttest_1samp(delta, 0.)
                half = stats.sem(delta) * stats.t.ppf(.975, 13)
                require(np.isfinite([result.statistic, result.pvalue, half]).all(), "Degenerate asymmetry contrast")
                rows.append(dict(family=source + "_" + suffix, comparison="feeling_minus_" + target,
                                 delta_r=float(delta.mean()), ci_low=float(delta.mean()-half), ci_high=float(delta.mean()+half),
                                 t=float(result.statistic), p_raw=float(result.pvalue), n_films=14,
                                 positive_films=int((delta > 0).sum())))
    table = pd.DataFrame(rows)
    for _, group in table.groupby("family"):
        require(len(group) == 4, "Incomplete approved four-contrast family")
        table.loc[group.index, "p_holm"] = kernels.paired_statistics().holm(group.p_raw)
    return table

def independent_tables(raw, kind, approval=None):
    sources = ("neural", "annotation") if kind == "neural" else ("annotation_1hz",)
    tables = aggregate(raw, {t: policy.METHODS for t in policy.TARGETS}, sources, kind)
    feeling = raw[(raw.target == "feeling") & raw.target_index.isin([25, 26, 29, 30])]
    keys = ["film", "method", "source"] + (["seed", "subject"] if kind == "neural" else [])
    tables["feeling4_secondary"] = feeling.groupby(keys, as_index=False)[policy.METRICS].mean()
    if approval is not None:
        tables["planned_contrasts"] = asymmetry_contrasts(tables["film_metrics"], approval)
    if kind == "neural":
        summary = tables["condition_summary"]
        ratios = summary[summary.metric == "r"].pivot(index=["target", "method"], columns="source", values="mean")
        require((ratios.annotation != 0).all(), "Undefined descriptive transfer ratio")
        ratios["neural_annotation_r_ratio"] = ratios.neural / ratios.annotation
        tables["transfer_efficiency_descriptive"] = ratios.reset_index()
    return tables
