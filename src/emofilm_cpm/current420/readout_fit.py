"""Scientific definitions from src/analysis420/readout_fit.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
import json
from . import kernels, readout_protocol as policy
from .verify import require

def feature_rows(target, film, method, prediction, truth, *, source="annotation_1hz", metric_fn=None, **metadata):
    fn = metric_fn or policy.source_functions().metrics
    scores = fn(prediction, truth)
    require(all(np.isfinite(a).all() for a in scores.values()), "Undefined item scores; inspect constant dimensions")
    return [dict(target=target, film=film, method=method, source=source, target_index=index,
                 **metadata, **{k: float(v[j]) for k, v in scores.items()})
            for j, index in enumerate(policy.GROUPS[target])]

def fit_independent(annotations):
    policy.validate_annotations(annotations)
    maps, records, scores, splits = {}, [], [], []
    metric_fn = policy.source_functions().metrics
    for target, target_ix in policy.GROUPS.items():
        predictor_ix = policy.predictor_indices(target)
        blocks = [[predictor_ix.index(i) for i in indices] for group, indices in policy.GROUPS.items() if group != target]
        mapping = policy.blank_map(target, policy.METHODS)
        for fi, held in enumerate(policy.FILMS):
            training = [f for f in policy.FILMS if f != held]
            splits.append(dict(target=target, held_out=held, training=training,
                               inner=[dict(validation=v, training=[f for f in training if f != v]) for v in training]))
            outer = np.concatenate([annotations[f] for f in training])
            for mi, method in enumerate(policy.METHODS):
                losses = []
                for validation in training:
                    inner = np.concatenate([annotations[f] for f in training if f != validation])
                    w, b = kernels.annotation_readout_path(inner[:, predictor_ix], inner[:, target_ix], policy.ALPHAS, method, blocks)
                    valid = annotations[validation]
                    predicted = np.einsum("nj,ajk->ank", valid[:, predictor_ix], w) + b[:, None, :]
                    losses.append(np.mean((predicted - valid[:, target_ix][None, :, :])**2, axis=(1, 2)))
                mean_loss = np.mean(losses, axis=0)
                ai = int(np.argmin(mean_loss))
                w, b = kernels.annotation_readout_path(outer[:, predictor_ix], outer[:, target_ix], policy.ALPHAS, method, blocks)
                mapping["weights"][fi, mi, predictor_ix, :] = w[ai]
                mapping["intercepts"][fi, mi] = b[ai]
                mapping["alphas"][fi, mi] = policy.ALPHAS[ai]
                mapping["inner_mse"][fi, mi] = mean_loss[ai]
                prediction = annotations[held][:, predictor_ix] @ w[ai] + b[ai]
                scores.extend(feature_rows(target, held, method, prediction, annotations[held][:, target_ix], metric_fn=metric_fn))
                records.append(dict(target=target, held_out=held, method=method, alpha=policy.ALPHAS[ai],
                                    inner_mse=float(mean_loss[ai]), n_predictor_items=len(predictor_ix),
                                    readout_dimension=len(predictor_ix) if method == "full" else 4,
                                    training_films=json.dumps(training)))
        policy.validate_map(mapping, target)
        maps[target] = mapping
    return maps, pd.DataFrame(records), pd.DataFrame(scores), splits
