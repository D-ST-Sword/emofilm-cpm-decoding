"""Scientific definitions from src/analysis420/pool_stats.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
import itertools
import sys
from pathlib import Path
from . import kernels, readout_protocol as policy, readout_stats
from .verify import require

def append_selected(frame, mappings):
    extra = []
    for target in policy.TARGETS:
        mapping = mappings[target]
        policy.validate_map(mapping, target, pool=True)
        for fi, film in enumerate(policy.FILMS):
            method = str(mapping["methods"][mapping["selected_single"][fi]])
            rows = frame[(frame.target == target) & (frame.film == film) & (frame.method == method)].copy()
            require(len(rows) > 0, "Missing annotation-selected single cells")
            rows["selected_component"] = method.removeprefix("only_")
            rows["method"] = "selected_single"
            extra.append(rows)
    return pd.concat([frame] + extra, ignore_index=True)

def tables(raw, mappings, kind):
    source = {"neural": "neural", "annotation_1hz": "annotation_1hz", "annotation_matched": "annotation_matched"}[kind]
    methods = {t: tuple(kernels.component_pool().variants(t)) for t in policy.TARGETS}
    return readout_stats.aggregate(raw, methods, (source,), kind, select=lambda frame: append_selected(frame, mappings))

def write_source_statistics(films, directory):
    """Run only the intact summarize/holm definitions in a new private output stage."""
    require(not sys.flags.optimize, "Source assertions must not be disabled with -O")
    directory = Path(directory)
    require(directory.is_dir(), "Pool statistics destination must already exist")
    for name in ("condition_summary.csv", "contrasts.csv", "RESULTS.txt"):
        require(not (directory / name).exists(), "Refusing to overwrite pool summary")
    for source, frame in films.groupby("source"):
        expected = {(target, film, method) for target in policy.TARGETS for film in policy.FILMS
                    for method in (*kernels.component_pool().variants(target), "selected_single")}
        require(not frame.duplicated(["target", "film", "method"]).any()
                and set(frame[["target", "film", "method"]].itertuples(index=False, name=None)) == expected,
                "Incomplete pool film grid")
    require(np.isfinite(films[policy.METRICS].to_numpy()).all(), "Nonfinite pool film scores")
    fns = kernels.definitions("vendor/pool/analyze.py", ["summarize", "holm"],
                             dict(np=np, pd=pd, stats=stats, Path=Path, itertools=itertools,
                                  GROUPS=policy.GROUPS, METRICS=policy.METRICS))
    fns.summarize(films, directory)
    contrasts = pd.read_csv(directory / "contrasts.csv")
    expected = {source + "_" + family: size for source in films.source.unique()
                for family, size in (("selected_single", 5), ("fixed_singles", 20),
                                     ("refitted_omissions", 20), ("gain_specificity", 4))}
    require(contrasts.groupby("family").size().to_dict() == expected, "Pool family coverage differs")
    require(np.isfinite(contrasts.select_dtypes(include="number").to_numpy()).all(), "Degenerate pool statistics")
    return contrasts
