"""Scientific definitions from src/analysis420/vendor/matched/common.py; see provenance/submission420.json."""
import numpy as np
import torch
from torch import nn
import random
import os
from pathlib import Path

def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def standardize_fit(x):
    flat = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    mean, scale = flat.mean(0), flat.std(0)
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)

class TemporalReadout(nn.Module):
    def __init__(self, n_inputs, cfg, seed, arm):
        super().__init__()
        h = cfg['hidden_dim']
        self.projection = nn.Linear(n_inputs, h)
        self.lstm = nn.LSTM(h, h // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(h, cfg['attention_heads'], dropout=cfg['dropout'], batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(cfg['dropout'])
        self.output = nn.Linear(h, 7)
        # Identical shared temporal weights and C projection initialization in C/CS.
        with torch.no_grad():
            g = torch.Generator().manual_seed(10000 + seed)
            width = 30 if arm in ['C', 'CS'] else 21
            w = torch.empty(h, width).uniform_(-1 / np.sqrt(width), 1 / np.sqrt(width), generator=g)
            self.projection.weight.zero_()
            self.projection.weight[:, :width].copy_(w)
            self.projection.bias.copy_(torch.empty(h).uniform_(-1 / np.sqrt(width), 1 / np.sqrt(width), generator=g))
        for name, module in [('lstm',self.lstm), ('attention',self.attention), ('norm',self.norm), ('output',self.output)]:
            torch.manual_seed(20000 + seed)
            if name == 'attention':
                module._reset_parameters()
                module.out_proj.reset_parameters()
            else:
                module.reset_parameters()

    def forward(self, x):
        x = self.dropout(self.projection(x))
        z, _ = self.lstm(x)
        attended, _ = self.attention(z, z, z, need_weights=False)
        return self.output(self.dropout(self.norm(z + attended)))

def deduplicate(pred, truth, ids, run_index, start_tr):
    length = pred.shape[1]
    keys = np.stack([np.repeat(run_index[ids], length),
                    (start_tr[ids, None] + np.arange(length)).ravel()], axis=1)
    unique, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    p, y = np.zeros((len(unique), pred.shape[-1])), np.zeros((len(unique), truth.shape[-1]))
    np.add.at(p, inv, pred.reshape(-1, pred.shape[-1]))
    np.add.at(y, inv, truth.reshape(-1, truth.shape[-1]))
    p /= counts[:, None]
    y /= counts[:, None]
    assert np.allclose(y[inv], truth.reshape(-1, truth.shape[-1]), atol=1e-6)
    return unique, p, y

def metrics(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    assert np.isfinite(p).all() and np.isfinite(y).all()
    pc, yc = p - p.mean(0), y - y.mean(0)
    ps, ys = (pc * pc).sum(0), (yc * yc).sum(0)
    d = np.sqrt(ps * ys)
    r = np.full(p.shape[-1], np.nan)
    r[(ys > 1e-12) & (ps <= 1e-12)] = 0.0
    np.divide((pc * yc).sum(0), d, out=r, where=(ps > 1e-12) & (ys > 1e-12))
    return r, np.mean((p-y)**2, 0)

def score(pred, truth, ids, run_index, start_tr, run_films):
    keys, p, y = deduplicate(pred, truth, ids, run_index, start_tr)
    rows = []
    for rid in np.unique(keys[:, 0]):
        mask = keys[:, 0] == rid
        r, mse = metrics(p[mask], y[mask])
        rows.append({'run_index':int(rid), 'film':str(run_films[int(rid)]),
                     'n_points':int(mask.sum()), 'r':r.tolist(), 'mse':mse.tolist(),
                     'constant_prediction':(((p[mask]-p[mask].mean(0))**2).sum(0) <= 1e-12).tolist()})
    result = {}
    for name, indices in [('Feeling7',list(range(7))), ('Feeling4',[0,1,4,5])]:
        rr = np.asarray([q['r'] for q in rows])[:, indices]
        mm = np.asarray([q['mse'] for q in rows])[:, indices]
        pr, _ = metrics(p[:, indices], y[:, indices])
        wr, _ = metrics(pred[..., indices].reshape(-1,len(indices)), truth[..., indices].reshape(-1,len(indices)))
        result[name] = {'r':float(np.nanmean(np.nanmean(rr, axis=1))), 'mse':float(mm.mean()),
                        'pooled_unique_r':float(np.nanmean(pr)), 'flattened_window_r':float(np.nanmean(wr)),
                        'valid_correlations':int(np.isfinite(rr).sum()), 'total_correlations':int(rr.size),
                        'constant_prediction_cells':int(np.asarray([q['constant_prediction'] for q in rows])[:,indices].sum())}
    return result, rows, keys, p, y
