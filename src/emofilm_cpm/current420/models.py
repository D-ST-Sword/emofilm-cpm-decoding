"""One encoder implementation for all corrected-input comparisons.

The encoder and established heads are imported without edits from the archived
421-ROI runner. This defines a new consistent rerun, not a claim that every
historical 400-ROI job used this exact implementation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import legacy_models as old


class EmotionOnly(nn.Module):
    def __init__(self, n_rois, cfg):
        super().__init__()
        self.encoder = old.NeuralEncoder(n_rois, cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["dropout"])
        self.head = old.EmotionHead(cfg["hidden_dim"], 13, cfg["dropout"])

    def forward(self, x):
        z, _ = self.encoder(x)
        return {"emotions": self.head(z)}


class EmotionLoss(nn.Module):
    def forward(self, output, y):
        return {"total": F.mse_loss(output["emotions"], y[..., 37:])}


def make_model(condition, n_rois, cfg, columns, control_names):
    kwargs = dict(n_rois=n_rois, hidden_size=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                  n_heads=cfg["n_heads"], dropout=cfg["dropout"])
    groups = list(old.FEATURE_GROUPS)
    if condition.startswith("feeling4_") or condition.startswith("feeling7_"):
        indices = old.FEELING_4_INDICES if condition.startswith("feeling4_") else old.FEELING_7_INDICES
        return (old.FeelingEmergenceModel(n_feeling=len(indices), feeling_indices=indices,
                                         use_skip=condition.endswith("_skip"), **kwargs),
                old.FeelingEmergenceLoss(indices), "feeling", indices)
    if condition == "emotion_only":
        return EmotionOnly(n_rois, cfg), EmotionLoss(), "emotions", list(range(37, 50))
    if condition in ["flat_skip", "flat_noskip", "control7"]:
        indices = [columns.index(n) for n in control_names] if condition == "control7" else list(range(37))
        return (old.FlatDecoder(feature_indices=indices, use_skip=condition != "flat_noskip", **kwargs),
                old.FlatLoss(indices), "emotions", list(range(37, 50)))
    selected = groups
    if condition == "without_feeling":
        selected = [c for c in groups if c != "feeling"]
    elif condition.endswith("_only"):
        selected = [condition.removesuffix("_only")]
    elif condition not in ["full_cpm", "hierarchical_noskip"]:
        raise ValueError(condition)
    return (old.AblationDecoder(selected, use_skip=condition != "hierarchical_noskip", **kwargs),
            old.AblationLoss(selected), "emotions", list(range(37, 50)))

