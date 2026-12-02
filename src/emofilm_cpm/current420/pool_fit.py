"""Scientific definitions from src/analysis420/pool_fit.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
import json
from . import kernels, readout_protocol as policy
from .readout_fit import feature_rows
from .verify import require

def fit_pools(annotations, independent_maps):
    policy.validate_annotations(annotations)
    require(set(independent_maps) == set(policy.TARGETS), "Fresh independent full maps required for pool audit")
    fns = kernels.component_pool()
    moments = {film: fns.moments(a) for film, a in annotations.items()}
    inner = {(held, valid): fns.combine_moments(moments, [f for f in policy.FILMS if f not in (held, valid)])
             for held in policy.FILMS for valid in policy.FILMS if valid != held}
    outer = {held: fns.combine_moments(moments, [f for f in policy.FILMS if f != held]) for held in policy.FILMS}
    maps, records, scores, audits = {}, [], [], []
    for target, target_ix in policy.GROUPS.items():
        policy.validate_map(independent_maps[target], target)
        paths = fns.variants(target)
        mapping = policy.blank_map(target, list(paths), pool=True)
        for fi, held in enumerate(policy.FILMS):
            training = [f for f in policy.FILMS if f != held]
            for vi, (name, indices) in enumerate(paths.items()):
                losses = []
                for valid in training:
                    w, b = fns.ridge_path(inner[(held, valid)], indices, target_ix, policy.ALPHAS)
                    losses.append(fns.validation_mse(moments[valid], indices, target_ix, w, b))
                mean_loss = np.mean(losses, axis=0)
                ai = int(np.argmin(mean_loss))
                w, b = fns.ridge_path(outer[held], indices, target_ix, policy.ALPHAS)
                mapping["weights"][fi, vi, indices, :] = w[ai]
                mapping["intercepts"][fi, vi] = b[ai]
                mapping["alphas"][fi, vi] = policy.ALPHAS[ai]
                mapping["inner_mse"][fi, vi] = mean_loss[ai]
                prediction = annotations[held][:, indices] @ w[ai] + b[ai]
                scores.extend(feature_rows(target, held, name, prediction, annotations[held][:, target_ix], metric_fn=fns.metrics))
                records.append(dict(target=target, held_out=held, method=name, alpha=policy.ALPHAS[ai],
                                    inner_mse=float(mean_loss[ai]), n_predictors=len(indices),
                                    predictors=json.dumps(indices), training_films=json.dumps(training)))
            mapping["selected_single"][fi] = 1 + int(mapping["inner_mse"][fi, 1:5].argmin())
        full = independent_maps[target]
        weight_error = float(np.abs(mapping["weights"][:, 0] - full["weights"][:, 0]).max())
        bias_error = float(np.abs(mapping["intercepts"][:, 0] - full["intercepts"][:, 0]).max())
        require(weight_error < 1e-8 and bias_error < 1e-8
                and np.array_equal(mapping["alphas"][:, 0], full["alphas"][:, 0]),
                "Fresh pool/full fit equivalence failed")
        policy.validate_map(mapping, target, pool=True)
        maps[target] = mapping
        audits.append(dict(target=target, fresh_full_weight_max_error=weight_error, fresh_full_bias_max_error=bias_error,
                           full_alphas_match=True, selected_single_rule="lowest inner annotation validation MSE"))
    return maps, pd.DataFrame(records), pd.DataFrame(scores), audits
