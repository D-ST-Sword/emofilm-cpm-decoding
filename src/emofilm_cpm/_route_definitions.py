"""Exact inference-only class from the reviewed component model source."""
import torch
from torch import nn
from ._model_definitions import NeuralEncoder, FeatureHead, FEATURE_GROUPS, FEATURE_INDICES, FEATURE_HEAD_HIDDEN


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

