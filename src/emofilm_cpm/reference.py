"""Bounded, read-only consistency checks of portable, vetted score tables.

This verifies stored-score aggregation, not prediction arrays, training, hashes,
or provenance. Coordinated edits to scores and all derived tables require an
independent integrity check. No original experiment module is imported.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


ATOL = 1e-12
RTOL = 1e-9
# Tiny p values must not pass merely because they are below the score tolerance.
P_ATOL = 0.0
MAX_CSV_BYTES = 8 * 1024 * 1024
MAX_ROWS = 10_000
SUBJECTS = tuple(f"sub-S{i:02d}" for i in range(1, 33) if i not in (12, 18))
MAIN_SEEDS = (0, 1, 2, 3, 4, 5, 42, 123, 456, 789)
ROUTE_SEEDS = (4, 5, 42, 456)
MATCHED_SEEDS = (0, 1, 2, 3)
METRICS = ["mean_r", "unique_r"]
FEELING_ROUTES = ("feeling4_skip", "feeling4_noskip", "feeling7_skip", "feeling7_noskip")
MAIN_CONDITIONS = tuple(
    (400, name) for name in (
        "full_cpm", "without_feeling", "appraisal_only", "action_only",
        "expression_only", "physiology_only", "feeling_only", "control7",
        "flat_skip", "flat_noskip", "emotion_only", "hierarchical_noskip",
        *FEELING_ROUTES,
    )
) + tuple((421, name) for name in ("full_cpm", *FEELING_ROUTES))
ACTIVATIONS = {"original_relu": 2163, "leaky_relu_v2_20261015": 4137}
TARGETS = ("appraisal", "expression", "action", "physiology", "feeling4", "feeling7")
ARMS = ("C", "S", "CS")
DEFINITIONS = ("Feeling7", "Feeling4")
MATCHED_METRICS = ["r", "mse", "pooled_unique_r", "flattened_window_r"]
RESIDUAL_METRICS = [
    "original_r", "annotation_baseline_r", "residual_r",
    "residual_variance_ratio", "zero_baseline_residual_R2",
]
FILMS = (
    "AfterTheRain", "BetweenViewings", "BigBuckBunny", "Chatter", "FirstBite",
    "LessonLearned", "Payload", "Sintel", "Spaceman", "Superhero",
    "TearsOfSteel", "TheSecretNumber", "ToClaireFromSonny", "YouAgain",
)


class VerificationError(ValueError):
    """A reference table violates its schema, inventory, or numerical contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _unique(frame: pd.DataFrame, keys: Sequence[str], label: str) -> None:
    _require(set(keys) <= set(frame.columns), f"{label}: missing key columns")
    _require(not frame[list(keys)].isna().any().any(), f"{label}: missing keys")
    _require(not frame.duplicated(list(keys)).any(), f"{label}: duplicate keys")


def _read(directory: Path, name: str, keys: Sequence[str]) -> pd.DataFrame:
    path = directory / f"{name}.csv"
    _require(path.is_file(), f"Missing reference file: {path}")
    _require(path.stat().st_size <= MAX_CSV_BYTES, f"{path.name}: CSV exceeds byte limit")
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream), [])
        _require(0 < len(header) <= 64 and len(set(header)) == len(header),
                 f"{path.name}: empty, duplicate, or excessive columns")
        frame = pd.read_csv(path, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise VerificationError(f"{path.name}: invalid CSV: {exc}") from exc
    _require(0 < len(frame) <= MAX_ROWS, f"{path.name}: empty CSV or row limit exceeded")
    _require(not frame.isna().any().any(), f"{path.name}: missing/nonfinite values")
    numeric = frame.select_dtypes(include="number")
    _require(np.isfinite(numeric.to_numpy()).all(), f"{path.name}: nonfinite values")
    _unique(frame, keys, path.name)
    return frame


def _numbers(frame: pd.DataFrame, columns: Sequence[str], label: str) -> np.ndarray:
    _require(set(columns) <= set(frame.columns), f"{label}: missing numeric columns")
    try:
        values = frame[list(columns)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise VerificationError(f"{label}: invalid numeric values") from exc
    _require(np.isfinite(values).all(), f"{label}: nonfinite values")
    return values


def _keys(frame: pd.DataFrame, keys: Sequence[str], expected: Iterable[tuple], label: str) -> None:
    _unique(frame, keys, label)
    actual = set(frame[list(keys)].itertuples(index=False, name=None))
    expected = set(expected)
    _require(actual == expected,
             f"{label}: key inventory mismatch ({len(expected - actual)} missing, "
             f"{len(actual - expected)} unexpected)")


def _compare(actual: pd.DataFrame, expected: pd.DataFrame, keys: Sequence[str], label: str) -> None:
    """Compare every column after key alignment, never by incidental row order."""
    _require(set(actual.columns) == set(expected.columns), f"{label}: column mismatch")
    _keys(actual, keys, expected[list(keys)].itertuples(index=False, name=None), label)
    left = actual.set_index(list(keys)).sort_index()
    right = expected.set_index(list(keys)).sort_index()
    for column in right:
        if pd.api.types.is_numeric_dtype(right[column]):
            av = _numbers(left, [column], label).ravel()
            bv = _numbers(right, [column], label).ravel()
            is_p = column.startswith("p_") or column in {
                "paired_p_two_sided", "holm_p_two_contrasts",
            }
            is_count = pd.api.types.is_integer_dtype(right[column])
            equal = np.isclose(av, bv, atol=0.0 if is_count or is_p else ATOL,
                               rtol=0.0 if is_count else RTOL)
            _require(equal.all(), f"{label}: numerical mismatch in {column}")
        else:
            _require(left[column].equals(right[column]), f"{label}: mismatch in {column}")


def _check_table(directory: Path, name: str, expected: pd.DataFrame, keys: Sequence[str]) -> None:
    _compare(_read(directory, name, keys), expected, keys, name)


def _mean(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    return frame.groupby(keys, as_index=False, sort=True)[metrics].mean()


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


def _main_comparisons() -> list[tuple[str, tuple[int, str], tuple[int, str]]]:
    comparisons = [
        (f"{c}_vs_full", (400, c), (400, "full_cpm")) for c in (
            "without_feeling", "appraisal_only", "action_only", "expression_only",
            "physiology_only", "feeling_only", "control7",
        )
    ]
    # Historical label says feeling7, but the actual comparator is feeling_only.
    comparisons.append(("control7_vs_feeling7", (400, "control7"), (400, "feeling_only")))
    comparisons.extend((f"full_vs_{c}", (400, "full_cpm"), (400, c)) for c in (
        "flat_skip", "flat_noskip", "emotion_only", "hierarchical_noskip",
    ))
    comparisons.append(("flat_noskip_vs_emotion_only", (400, "flat_noskip"), (400, "emotion_only")))
    comparisons.extend(
        (f"{roi}_feeling{d}_skip_vs_noskip", (roi, f"feeling{d}_skip"), (roi, f"feeling{d}_noskip"))
        for roi in (400, 421) for d in (4, 7)
    )
    comparisons.extend((f"421_vs_400_{c}", (421, c), (400, c)) for c in ("full_cpm", *FEELING_ROUTES))
    return comparisons


def verify_main(directory: Path) -> dict:
    """Recompute the 21-condition, 10-seed, 30-participant main report."""
    directory = Path(directory)
    fold_keys = ["n_rois", "condition", "seed", "subject"]
    folds = _read(directory, "fold_metrics", fold_keys)
    _keys(folds, fold_keys,
          ((r, c, s, p) for (r, c), s, p in product(MAIN_CONDITIONS, MAIN_SEEDS, SUBJECTS)),
          "main folds")
    _numbers(folds, METRICS + ["n_windows", "n_unique_timepoints"], "main folds")
    _require((folds[METRICS].abs() <= 1).all().all(), "main folds: correlation outside [-1, 1]")
    for count in ("n_windows", "n_unique_timepoints"):
        values = folds[count].to_numpy(dtype=float)
        _require(((values > 0) & (values == np.floor(values))).all(), f"main folds: invalid {count}")
        _require((folds.groupby("subject")[count].nunique() == 1).all(),
                 f"main folds: inconsistent {count} within participant")
    _require("revision" in folds, "main folds: missing activation revision")
    _require(folds.revision.value_counts().to_dict() == ACTIVATIONS, "main folds: activation counts mismatch")
    seeds = _mean(folds, ["n_rois", "condition", "seed"], METRICS)
    subjects = _mean(folds, ["n_rois", "condition", "subject"], METRICS)
    _check_table(directory, "seed_metrics", seeds, ["n_rois", "condition", "seed"])
    _check_table(directory, "subject_metrics", subjects, ["n_rois", "condition", "subject"])
    summary = []
    for roi, condition in MAIN_CONDITIONS:
        sm = seeds[(seeds.n_rois == roi) & (seeds.condition == condition)]
        pm = subjects[(subjects.n_rois == roi) & (subjects.condition == condition)]
        for metric in METRICS:
            values = pm[metric].to_numpy()
            half = stats.t.ppf(.975, len(values) - 1) * stats.sem(values)
            summary.append(dict(
                n_rois=roi, condition=condition, metric=metric, mean=float(sm[metric].mean()),
                sd_seeds=float(sm[metric].std()), sd_subjects=float(values.std(ddof=1)),
                ci_low=float(values.mean() - half), ci_high=float(values.mean() + half),
                n_subjects=30, n_seeds=10,
            ))
    _check_table(directory, "condition_summary", pd.DataFrame(summary), ["n_rois", "condition", "metric"])
    indexed = subjects.set_index(["n_rois", "condition", "subject"]).sort_index()
    comparisons = []
    for label, a, b in _main_comparisons():
        for metric in METRICS:
            result = paired_stats(indexed.loc[a][metric], indexed.loc[b][metric])
            result["p_uncorrected"] = result.pop("p_raw")
            result["subjects_a_greater"] = result.pop("subjects_positive")
            comparisons.append(dict(comparison=label, metric=metric,
                                    a=f"{a[0]}:{a[1]}", b=f"{b[0]}:{b[1]}", **result))
    _check_table(directory, "paired_comparisons", pd.DataFrame(comparisons), ["comparison", "metric"])
    return dict(
        status="verified", folds=len(folds), conditions=len(MAIN_CONDITIONS), seeds=10, subjects=30,
        activation_counts=ACTIVATIONS.copy(), comparisons=len(comparisons),
        inference="Two-sided paired participant t tests after seed averaging; uncorrected p values.",
        control7_vs_feeling_only=[r for r in comparisons if r["comparison"] == "control7_vs_feeling7"],
    )


def verify_routes(directory: Path) -> dict:
    """Reproduce summarize_available_routes.py and its per-metric Holm families."""
    directory = Path(directory)
    keys = ["n_rois", "target", "route", "seed", "subject"]
    folds = _read(directory, "fold_metrics_complete4", keys)
    _keys(folds, keys, product((400, 421), TARGETS, ("skip", "noskip"), ROUTE_SEEDS, SUBJECTS), "route folds")
    _numbers(folds, METRICS, "route folds")
    _require((folds[METRICS].abs() <= 1).all().all(), "route folds: invalid correlations")
    subjects = _mean(folds, ["n_rois", "target", "route", "subject"], METRICS)
    seeds = _mean(folds, ["n_rois", "target", "route", "seed"], METRICS)
    _check_table(directory, "participant_metrics", subjects, ["n_rois", "target", "route", "subject"])
    _check_table(directory, "seed_metrics", seeds, ["n_rois", "target", "route", "seed"])
    rows = []
    for metric in METRICS:
        for (roi, target), group in subjects.groupby(["n_rois", "target"]):
            paired = group.pivot(index="subject", columns="route", values=metric).reindex(SUBJECTS)
            skip, noskip = paired["skip"], paired["noskip"]
            result = paired_stats(skip, noskip)
            result.pop("mean_a")
            result.pop("mean_b")
            _require(skip.mean() != 0, "route summary: zero skip mean")
            rows.append(dict(
                n_rois=roi, target=target, metric=metric, n_subjects=30, n_seeds=4,
                skip_r=float(skip.mean()), noskip_r=float(noskip.mean()),
                skip_sd_subject=float(skip.std()), noskip_sd_subject=float(noskip.std()),
                squared_r_retention=float((noskip.mean() / skip.mean()) ** 2), **result,
            ))
    summary = pd.DataFrame(rows)
    for _, group in summary.groupby("metric"):
        summary.loc[group.index, "p_holm"] = holm(group.p_raw)
    _check_table(directory, "route_summary_complete4", summary, ["n_rois", "target", "metric"])
    gains_checked = False
    if (directory / "skip_gain_vs_feeling.csv").exists():
        gains = []
        for metric, roi in product(METRICS, (400, 421)):
            wide = subjects[subjects.n_rois == roi].pivot(
                index="subject", columns=["target", "route"], values=metric,
            ).reindex(SUBJECTS)
            for target, feeling in product(TARGETS[:4], ("feeling4", "feeling7")):
                result = paired_stats(wide[(target, "skip")] - wide[(target, "noskip")],
                                      wide[(feeling, "skip")] - wide[(feeling, "noskip")])
                result.pop("mean_a")
                result.pop("mean_b")
                gains.append(dict(metric=metric, n_rois=roi, target=target, reference=feeling, **result))
        gain_frame = pd.DataFrame(gains)
        for _, group in gain_frame.groupby("metric"):
            gain_frame.loc[group.index, "p_holm"] = holm(group.p_raw)
        _check_table(directory, "skip_gain_vs_feeling", gain_frame, ["metric", "n_rois", "target", "reference"])
        gains_checked = True
    return dict(status="verified", folds=len(folds), seeds=list(ROUTE_SEEDS), excluded_seed=123,
                subjects=30, holm_family="12 skip-minus-noskip contrasts per metric", contrasts=len(rows),
                gain_contrasts_checked=gains_checked, gain_holm_family="16 gain contrasts per metric")


def verify_matched_temporal(directory: Path) -> dict:
    """Reproduce analyse.py, including its shared 20,000-draw bootstrap matrix."""
    directory = Path(directory)
    keys = ["seed", "subject", "arm", "definition"]
    folds = _read(directory, "seed_subject_scores", keys)
    _keys(folds, keys, product(MATCHED_SEEDS, SUBJECTS, ARMS, DEFINITIONS), "matched folds")
    counts = ["valid_correlations", "total_correlations", "constant_prediction_cells"]
    _numbers(folds, MATCHED_METRICS + counts, "matched folds")
    _require((folds[["r", "pooled_unique_r", "flattened_window_r"]].abs() <= 1).all().all()
             and (folds.mse >= 0).all(), "matched folds: invalid scores")
    _require((folds.valid_correlations == folds.total_correlations).all()
             and (folds.constant_prediction_cells == 0).all(), "matched folds: validity counts mismatch")
    # These counts describe the original scoring cells, not a new exclusion rule.
    film_counts = {p: 14 for p in SUBJECTS}
    film_counts.update({"sub-S02": 9, "sub-S07": 11, "sub-S21": 12, "sub-S26": 4, "sub-S28": 13})
    expected_total = folds.subject.map(film_counts) * folds.definition.map({"Feeling7": 7, "Feeling4": 4})
    _require((folds.total_correlations == expected_total).all(), "matched folds: total correlation counts mismatch")
    subjects = _mean(folds, ["subject", "arm", "definition"], MATCHED_METRICS)
    _check_table(directory, "participant_seed_averages", subjects, ["subject", "arm", "definition"])
    summary, contrasts, seed_rows = [], [], []
    bootstrap = np.random.default_rng(20261020).integers(0, 30, size=(20000, 30))
    for definition in DEFINITIONS:
        part = subjects[subjects.definition == definition]
        for arm in ARMS:
            group = part[part.arm == arm]
            row = dict(definition=definition, arm=arm, n_subjects=30, n_seeds=4)
            for metric in MATCHED_METRICS:
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sd"] = float(group[metric].std())
            summary.append(row)
        paired = part.pivot(index="subject", columns="arm", values="r").reindex(SUBJECTS)
        result = paired_stats(paired.CS, paired.C)
        delta = (paired.CS - paired.C).to_numpy()
        interval = np.quantile(delta[bootstrap].mean(1), [.025, .975])
        contrasts.append(dict(
            definition=definition, contrast="CS-C", delta_r=result["delta"],
            ci95_low=float(interval[0]), ci95_high=float(interval[1]), paired_t=result["t"],
            paired_p_two_sided=result["p_raw"], subjects_positive=result["subjects_positive"], n_subjects=30,
        ))
    for seed, definition in product(MATCHED_SEEDS, DEFINITIONS):
        part = folds[(folds.seed == seed) & (folds.definition == definition)]
        means = {arm: float(part[part.arm == arm].r.mean()) for arm in ARMS}
        seed_rows.append(dict(seed=seed, definition=definition, **means, delta_CS_minus_C=means["CS"] - means["C"]))
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame["holm_p_two_contrasts"] = holm(contrast_frame.paired_p_two_sided)
    _check_table(directory, "summary", pd.DataFrame(summary), ["definition", "arm"])
    _check_table(directory, "seed_means", pd.DataFrame(seed_rows), ["seed", "definition"])
    _check_table(directory, "paired_contrasts", contrast_frame, ["definition", "contrast"])
    return dict(status="verified", folds=len(folds), seeds=list(MATCHED_SEEDS), subjects=30,
                holm_family="Two CS-C contrasts, Feeling7 and Feeling4",
                ci_method="Participant percentile bootstrap, 20000 draws, default_rng(20261020)",
                contrasts=contrast_frame.to_dict(orient="records"))


def verify_residual(directory: Path) -> dict:
    """Check score means only; never infer surrogate or inferential verification."""
    directory = Path(directory)
    films = _read(directory, "per_film", ["film", "definition"])
    seeds = _read(directory, "per_seed", ["seed", "definition"])
    summary = _read(directory, "summary", ["definition"])
    _keys(films, ["film", "definition"], product(FILMS, DEFINITIONS), "residual films")
    _keys(seeds, ["seed", "definition"], product(MAIN_SEEDS, DEFINITIONS), "residual seeds")
    _keys(summary, ["definition"], ((d,) for d in DEFINITIONS), "residual summary")
    # Support the original cross-fitted report and the later within-run report,
    # without mixing their distinct residual estimands or inference columns.
    metrics = ["partial_r"] if "partial_r" in summary else RESIDUAL_METRICS
    _require(not ("partial_r" in summary and "residual_r" in summary), "residual summary: ambiguous score schema")
    for frame in (films, seeds, summary):
        _numbers(frame, metrics, "residual scores")
    _numbers(summary, ["n_films", "n_subjects", "n_seeds"], "residual summary")
    for count, expected in (("n_films", 14), ("n_subjects", 30), ("n_seeds", 10)):
        _require((summary[count] == expected).all(), f"residual summary: invalid {count}")
    columns = ["definition", *metrics]
    for name, frame in (("per_film", films), ("per_seed", seeds)):
        _compare(summary[columns], _mean(frame, ["definition"], metrics),
                 ["definition"], f"residual summary vs {name}")
    seed_film_checked = False
    if (directory / "per_seed_film.csv").exists():
        seed_film = _read(directory, "per_seed_film", ["seed", "film", "definition"])
        _keys(seed_film, ["seed", "film", "definition"], product(MAIN_SEEDS, FILMS, DEFINITIONS), "residual seed-film")
        _numbers(seed_film, metrics, "residual seed-film")
        _compare(films, _mean(seed_film, ["film", "definition"], metrics),
                 ["film", "definition"], "residual per_film")
        _compare(seeds, _mean(seed_film, ["seed", "definition"], metrics),
                 ["seed", "definition"], "residual per_seed")
        seed_film_checked = True
    return dict(status="means_only", films=14, seeds=10, score_columns=metrics, per_seed_film_checked=seed_film_checked,
                inference_verified=False,
                scope="Summary score means only; p values, CIs, tests, and temporal surrogates are not recomputed.")


def verify_reference(reference_dir: Path) -> dict:
    """Verify main plus each optional report directory present in the bundle."""
    root = Path(reference_dir)
    report = dict(
        status="verified", scope="Stored-score consistency only; not provenance or prediction-array verification.",
        tolerances=dict(atol=ATOL, rtol=RTOL, p_atol=P_ATOL), main=verify_main(root / "main"),
    )
    for name, verify in (("routes", verify_routes), ("matched_temporal", verify_matched_temporal),
                         ("residual", verify_residual)):
        directory = root / name
        report[name] = verify(directory) if directory.exists() else dict(status="not_included")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Create a new directory for verification.json; never overwrite")
    args = parser.parse_args(argv)
    try:
        if args.output_dir is not None and args.output_dir.exists():
            raise VerificationError(f"Refusing overwrite of output directory: {args.output_dir}")
        report = verify_reference(args.reference_dir)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            with (args.output_dir / "verification.json").open("x", encoding="utf-8") as stream:
                stream.write(payload)
        print(payload, end="")
    except (VerificationError, OSError) as exc:
        print(f"Reference verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
