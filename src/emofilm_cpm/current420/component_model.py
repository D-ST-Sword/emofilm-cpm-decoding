"""Target-excluded, component-only learning; no emotion or target readout head."""
import torch
from torch import nn
from torch.nn import functional as F
from .legacy_models import NeuralEncoder, FeatureHead, FEATURE_INDICES, FEATURE_GROUPS, FEATURE_HEAD_HIDDEN


class TargetExcludedModel(nn.Module):
    def __init__(self, target, cfg, n_rois=400):
        super().__init__()
        self.target = target
        self.target_indices = list(FEATURE_INDICES[target])
        self.categories = [c for c in FEATURE_GROUPS if c != target]
        self.predictor_indices = [i for c in self.categories for i in FEATURE_INDICES[c]]
        self.encoder = NeuralEncoder(n_rois, cfg['hidden_dim'], cfg['n_layers'], cfg['n_heads'], cfg['dropout'])
        self.heads = nn.ModuleDict({c: FeatureHead(cfg['hidden_dim'], FEATURE_GROUPS[c],
            FEATURE_HEAD_HIDDEN[c], cfg['dropout']) for c in self.categories})

    def forward(self, fmri):
        representation, _ = self.encoder(fmri)
        return {'components': torch.cat([self.heads[c](representation) for c in self.categories], dim=-1)}


class ExcludedLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.indices = list(model.predictor_indices)

    def forward(self, output, labels):
        return {'total': F.mse_loss(output['components'], labels[..., self.indices])}
