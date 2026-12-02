"""Held-out outputs, including components required for independent readouts."""
import numpy as np
import torch
from .atomic import atomic_write, write_json
from .engine import autocast, metrics_from_arrays


def quality_from_arrays(p, y, metrics):
    finite = bool(np.isfinite(p).all() and np.isfinite(y).all())
    quality = dict(finite=finite, constant_prediction_dimensions=[], near_constant_prediction_dimensions=[])
    if finite:
        pf, yf = p.reshape(-1, p.shape[-1]).astype(float), y.reshape(-1, y.shape[-1]).astype(float)
        quality.update(constant_prediction_dimensions=np.flatnonzero(np.ptp(pf, axis=0) == 0).tolist(),
                       near_constant_prediction_dimensions=np.flatnonzero(pf.std(0) / np.maximum(yf.std(0), 1e-30) < 1e-5).tolist(),
                       prediction_std=pf.std(0).tolist(), target_std=yf.std(0).tolist())
    quality['valid'] = bool(finite and not quality['constant_prediction_dimensions']
                            and metrics['mean_r'] is not None and metrics['unique_timepoint_mean_r'] is not None)
    return quality


def evaluate(model, dl, key, indices, device, folder, run_index, start_tr):
    predictions, targets, ids, full_targets, auxiliary = [], [], [], [], {}
    with torch.no_grad():
        model.eval()
        for x, y, index in dl:
            with autocast(device):
                output = model(x.to(device, non_blocking=True))
            predictions.append(output[key].float().cpu().numpy())
            targets.append(y[..., indices].numpy())
            full_targets.append(y.numpy())
            ids.append(index.numpy())
            for name, value in output.items():
                if name != key and isinstance(value, torch.Tensor):
                    auxiliary.setdefault(name, []).append(value.float().cpu().numpy())
    p, y, ix = np.concatenate(predictions), np.concatenate(targets), np.concatenate(ids)
    arrays = dict(predictions=p, targets=y, window_ids=ix, target_indices=np.array(indices),
                  full_targets=np.concatenate(full_targets))
    arrays.update({'output_' + name: np.concatenate(values) for name, values in auxiliary.items()})
    atomic_write(folder / 'predictions.npz', lambda stream: np.savez_compressed(stream, **arrays))
    metrics = metrics_from_arrays(p, y, ix, run_index, start_tr)
    quality = quality_from_arrays(p, y, metrics)
    quality['all_saved_outputs_finite'] = bool(all(np.isfinite(a).all() for a in arrays.values()))
    quality['valid'] = quality['valid'] and quality['all_saved_outputs_finite']
    write_json(folder / 'evaluation.json', dict(metrics=metrics, quality=quality))
    return metrics, quality
