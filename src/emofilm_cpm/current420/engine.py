"""Latest approved numerical training engine; I/O bound to the new run."""
import contextlib
import json
import time
import numpy as np
import torch
from torch import nn
from .atomic import write_json, atomic_weights

def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()

def replace_activations(model, slope):
    names = []

    def visit(parent, prefix=''):
        for name, child in list(parent.named_children()):
            key = prefix + name
            if type(child) is nn.ReLU:
                setattr(parent, name, nn.LeakyReLU(negative_slope=slope, inplace=child.inplace))
                names.append(key)
            else:
                visit(child, key + '.')
    visit(model)
    return names

def fit(model, criterion, train_dl, val_dl, cfg, device, key, folder):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    best, best_state, waiting, steps = (float('inf'), None, 0, 0)
    history = []
    started = time.monotonic()
    hooks = []
    activation = {}

    def capture(name):

        def hook(module, inputs, output):
            if model.training:
                return
            a = inputs[0].detach()
            row = activation.setdefault(name, {'pre_min': float('inf'), 'pre_max': -float('inf'), 'negative': 0, 'count': 0})
            row['pre_min'] = min(row['pre_min'], float(a.min()))
            row['pre_max'] = max(row['pre_max'], float(a.max()))
            row['negative'] += int((a < 0).sum())
            row['count'] += a.numel()
        return hook
    for name, module in model.named_modules():
        if isinstance(module, nn.LeakyReLU):
            hooks.append(module.register_forward_hook(capture(name)))
    try:
        for epoch in range(cfg['epochs']):
            model.train()
            scale_drops = 0
            epoch_started = time.monotonic()
            for x, y, _ in train_dl:
                x, y = (x.to(device, non_blocking=True), y.to(device, non_blocking=True))
                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    loss = criterion(model(x), y)['total']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prior_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_drops += int(scaler.get_scale() < prior_scale)
                steps += 1
            model.eval()
            total, n = (0.0, 0)
            predictions = []
            activation.clear()
            with torch.no_grad():
                for x, y, _ in val_dl:
                    x, y = (x.to(device, non_blocking=True), y.to(device, non_blocking=True))
                    with autocast(device):
                        output = model(x)
                        loss = criterion(output, y)['total']
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite validation loss')
                    total += float(loss) * len(x)
                    n += len(x)
                    predictions.append(output[key].float().cpu().numpy())
            pv = np.concatenate(predictions).reshape(-1, predictions[0].shape[-1]).astype(float)
            value = total / n
            row = {'epoch': epoch + 1, 'val_loss': value, 'lr': optimizer.param_groups[0]['lr'], 'validation_prediction_std': pv.std(0).tolist(), 'validation_constant_dimensions': np.flatnonzero(np.ptp(pv, axis=0) == 0).tolist(), 'activation': {name: {'pre_min': v['pre_min'], 'pre_max': v['pre_max'], 'negative_fraction': v['negative'] / v['count']} for name, v in activation.items()}, 'amp_scale_drops': scale_drops, 'seconds': time.monotonic() - epoch_started}
            history.append(row)
            scheduler.step(value)
            if value < best:
                best, waiting = (value, 0)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_weights(best_state, folder / 'best_model.pt')
            else:
                waiting += 1
            write_json(folder / 'history.json', {'epochs': history, 'training_steps': steps, 'seconds': time.monotonic() - started, 'best_val_loss': best})
            print(json.dumps({'event': 'epoch', 'fold': folder.name, **row}), flush=True)
            if waiting >= cfg['patience']:
                break
        if best_state is None:
            raise RuntimeError('No validation-selected state')
        model.load_state_dict(best_state)
        return (best_state, {'training_steps': steps, 'seconds': time.monotonic() - started, 'history': history})
    finally:
        for hook in hooks:
            hook.remove()

def metrics_from_arrays(p, y, ids, run_index, start_tr):
    pf, yf = (p.reshape(-1, p.shape[-1]).astype(float), y.reshape(-1, y.shape[-1]).astype(float))

    def score(a, b):
        finite = np.isfinite(a).all(0) & np.isfinite(b).all(0)
        constant = (np.ptp(a, axis=0) == 0) | (np.ptp(b, axis=0) == 0)
        good = finite & ~constant
        r = [None] * a.shape[1]
        if good.any():
            ac = a[:, good] - a[:, good].mean(0)
            bc = b[:, good] - b[:, good].mean(0)
            values = np.clip((ac * bc).sum(0) / np.sqrt((ac * ac).sum(0) * (bc * bc).sum(0)), -1, 1)
            for j, v in zip(np.flatnonzero(good), values):
                r[int(j)] = float(v)
        return (r, float(np.mean(r)) if good.all() else None)
    r, mean = score(pf, yf)
    keys = np.stack([np.repeat(run_index[ids], p.shape[1]), (start_tr[ids, None] + np.arange(p.shape[1])).ravel()], axis=1)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    pu = np.zeros((len(unique), p.shape[-1]), dtype=float)
    yu = np.zeros_like(pu)
    np.add.at(pu, inverse, pf)
    np.add.at(yu, inverse, yf)
    pu /= counts[:, None]
    yu /= counts[:, None]
    if np.isfinite(yf).all() and not np.allclose(yu[inverse], yf, atol=1e-06):
        raise ValueError('Overlapping windows disagree on target timepoint values')
    ru, umean = score(pu, yu)
    return {'mean_r': mean, 'per_dimension_r': r, 'n_windows': len(ids), 'unique_timepoint_mean_r': umean, 'unique_timepoint_per_dimension_r': ru, 'n_unique_timepoints': len(unique)}

