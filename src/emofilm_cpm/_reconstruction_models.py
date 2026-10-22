"""Frozen target-excluded architecture and original window selection."""
import numpy as np
import torch
from torch import nn
from ._model_definitions import (FEATURE_GROUPS, FEATURE_INDICES,
                                 FEATURE_HEAD_HIDDEN, NeuralEncoder, FeatureHead)

class TargetExcludedModel(nn.Module):

    def __init__(self, target, cfg, n_rois=400):
        super().__init__()
        self.target = target
        self.target_indices = list(FEATURE_INDICES[target])
        self.categories = [c for c in FEATURE_GROUPS if c != target]
        self.predictor_indices = [i for c in self.categories for i in FEATURE_INDICES[c]]
        self.encoder = NeuralEncoder(n_rois, cfg['hidden_dim'], cfg['n_layers'], cfg['n_heads'], cfg['dropout'])
        self.heads = nn.ModuleDict({c: FeatureHead(cfg['hidden_dim'], FEATURE_GROUPS[c], FEATURE_HEAD_HIDDEN[c], cfg['dropout']) for c in self.categories})

    def forward(self, fmri):
        representation, _ = self.encoder(fmri)
        return {'components': torch.cat([self.heads[c](representation) for c in self.categories], dim=-1)}

def window_item(self, i):
    j = self.indices[i]
    x = torch.from_numpy(np.array(self.x[j], copy=True))
    if self.augment and torch.rand(()).item() < 0.3:
        x = x + torch.randn_like(x) * 0.05
    return (x[:, :self.n_rois], torch.from_numpy(np.array(self.y[j], copy=True)), int(j))

def quality_from_arrays(p, y, metrics):
    finite = bool(np.isfinite(p).all() and np.isfinite(y).all())
    quality = {'finite': finite, 'constant_prediction_dimensions': [], 'near_constant_prediction_dimensions': []}
    if finite:
        pf, yf = (p.reshape(-1, p.shape[-1]).astype(float), y.reshape(-1, y.shape[-1]).astype(float))
        quality.update(constant_prediction_dimensions=np.flatnonzero(np.ptp(pf, axis=0) == 0).tolist(), near_constant_prediction_dimensions=np.flatnonzero(pf.std(0) / np.maximum(yf.std(0), 1e-30) < 1e-05).tolist(), prediction_std=pf.std(0).tolist(), target_std=yf.std(0).tolist())
    quality['valid'] = finite and metrics['mean_r'] is not None and (metrics['unique_timepoint_mean_r'] is not None)
    return quality
