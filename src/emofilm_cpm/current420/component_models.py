"""Symmetric target-component route controls using the sealed Feeling architecture."""
import torch
from torch import nn
from torch.nn import functional as F
from .legacy_models import NeuralEncoder, FeatureHead, FEATURE_GROUPS, FEATURE_INDICES, FEATURE_HEAD_HIDDEN


class ComponentRouteModel(nn.Module):
    def __init__(self, target_component, n_rois=400, hidden_size=256,
                 n_layers=2, n_heads=8, dropout=.3, use_skip=True):
        super().__init__()
        self.target_component = target_component
        self.target_indices = list(FEATURE_INDICES[target_component])
        self.auxiliary_components = [c for c in FEATURE_GROUPS if c != target_component]
        self.auxiliary_indices = [i for c in self.auxiliary_components for i in FEATURE_INDICES[c]]
        self.use_skip = use_skip
        self.encoder = NeuralEncoder(n_rois, hidden_size, n_layers, n_heads, dropout)
        self.heads = nn.ModuleDict({c: FeatureHead(hidden_size, FEATURE_GROUPS[c],
            FEATURE_HEAD_HIDDEN[c], dropout) for c in self.auxiliary_components})
        # Keep the original module name and width for exact Feeling-model equivalence.
        self.feeling_head = nn.Sequential(nn.Linear(len(self.auxiliary_indices), 48),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(48, len(self.target_indices)))
        if use_skip:
            self.skip_proj = nn.Linear(hidden_size, len(self.target_indices))
            self.skip_weight = nn.Parameter(torch.tensor(.1))

    def forward(self, fmri):
        representation, _ = self.encoder(fmri)
        auxiliary = torch.cat([self.heads[c](representation) for c in self.auxiliary_components], dim=-1)
        target = self.feeling_head(auxiliary)
        if self.use_skip:
            target = target + self.skip_weight * self.skip_proj(representation)
        return {"target": target, "auxiliary": auxiliary}


class ComponentRouteLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.target_indices = model.target_indices
        self.auxiliary_indices = model.auxiliary_indices

    def forward(self, output, labels):
        target = F.mse_loss(output['target'], labels[..., self.target_indices])
        auxiliary = F.mse_loss(output['auxiliary'], labels[..., self.auxiliary_indices])
        return {'total': target + auxiliary, 'target': target, 'auxiliary': auxiliary}


def make_component_model(task, cfg):
    model = ComponentRouteModel(task['target_component'], n_rois=task['n_rois'],
        hidden_size=cfg['hidden_dim'], n_layers=cfg['n_layers'], n_heads=cfg['n_heads'],
        dropout=cfg['dropout'], use_skip=task['use_skip'])
    return model, ComponentRouteLoss(model)
