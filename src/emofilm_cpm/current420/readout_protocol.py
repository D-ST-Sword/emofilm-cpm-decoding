"""Scientific definitions from src/analysis420/readout_protocol.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
import sys
from . import kernels, SEEDS, SUBJECTS
from .verify import require
from .cohort import FILMS

GROUPS = kernels.groups()

TARGETS = tuple(GROUPS)

METHODS = ("full", "block_pca1")

METRICS = ["r", "mse", "r2"]

ALPHAS = (0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)

FAMILY_POLICY = "NEW420_no_twoPC_four_asymmetries_per_method_per_source"

def source_functions():
    require(not sys.flags.optimize, "Source assertions must not be disabled with -O")
    return kernels.definitions("vendor/independent/core.py", ["metrics", "deduplicate"], {"np": np})

def predictor_indices(target):
    require(target in GROUPS, "Unknown excluded target")
    return [i for group, indices in GROUPS.items() if group != target for i in indices]

def family_approval(binding):
    approval = binding.get("readout_family_approval", {})
    require(approval.get("policy_id") == FAMILY_POLICY
            and approval.get("family_sizes") == {"full": 4, "block_pca1": 4}
            and isinstance(approval.get("approved_by"), str) and bool(approval["approved_by"].strip())
            and isinstance(approval.get("approval_reference"), str) and bool(approval["approval_reference"].strip()),
            "BLOCKED: parent approval of no-twoPC full/four-input contrast families required")
    return approval

def validate_annotations(annotations):
    require(set(annotations) == set(FILMS), "Expected all 14 annotation films")
    for film, a in annotations.items():
        require(a.ndim == 2 and a.shape[1] == 37 and len(a) > 1 and np.isfinite(a).all(),
                "Invalid annotation matrix: " + film)

def validate_map(mapping, target, *, pool=False):
    names = list(kernels.component_pool().variants(target)) if pool else list(METHODS)
    needed = {"weights", "intercepts", "alphas", "films", "methods", "predictor_indices", "target_indices", "inner_mse"}
    if pool:
        needed.add("selected_single")
    require(set(mapping) == needed, "Unexpected readout map schema")
    require(mapping["films"].tolist() == list(FILMS) and mapping["methods"].tolist() == names,
            "Readout film/method order differs; no pooled two-PC")
    require(mapping["predictor_indices"].tolist() == predictor_indices(target)
            and mapping["target_indices"].tolist() == GROUPS[target], "Map label ordering differs")
    shape = (14, len(names), len(GROUPS[target]))
    require(mapping["weights"].shape == (14, len(names), 37, shape[-1])
            and mapping["intercepts"].shape == shape and mapping["alphas"].shape == shape[:2]
            and mapping["inner_mse"].shape == shape[:2], "Invalid map dimensions")
    for name in ("weights", "intercepts", "alphas", "inner_mse"):
        require(mapping[name].dtype == np.float64 and np.isfinite(mapping[name]).all(), "Invalid map numbers: " + name)
    require(np.isin(mapping["alphas"], ALPHAS).all(), "Unapproved alpha")
    paths = kernels.component_pool().variants(target) if pool else {m: predictor_indices(target) for m in METHODS}
    for mi, indices in enumerate(paths.values()):
        excluded = sorted(set(range(37)) - set(indices))
        require(np.count_nonzero(mapping["weights"][:, mi, excluded]) == 0, "Map leaks excluded component")
    if pool:
        selected = mapping["selected_single"]
        require(selected.dtype.kind in "iu" and selected.shape == (14,)
                and np.array_equal(selected, 1 + mapping["inner_mse"][:, 1:5].argmin(1)),
                "Selected single must come from inner annotation validation")

def blank_map(target, methods, *, pool=False):
    shape = (14, len(methods), len(GROUPS[target]))
    result = dict(weights=np.zeros((14, len(methods), 37, shape[-1])), intercepts=np.zeros(shape),
                  alphas=np.zeros(shape[:2]), inner_mse=np.zeros(shape[:2]), films=np.array(FILMS),
                  methods=np.array(methods), predictor_indices=np.array(predictor_indices(target)),
                  target_indices=np.array(GROUPS[target]))
    if pool:
        result["selected_single"] = np.zeros(14, dtype=np.int64)
    return result
