"""Definitions extracted without changing their bodies; see provenance/sources.json."""
import torch
from torch import nn
from torch.nn import functional as F

FEATURE_GROUPS = {
    "appraisal": 10, "expression": 5, "action": 10,
    "feeling": 7, "physiology": 5,
}


FEATURE_INDICES = {
    "appraisal":  list(range(0, 10)),
    "expression": list(range(10, 15)),
    "action":     list(range(15, 25)),
    "feeling":    list(range(25, 32)),
    "physiology": list(range(32, 37)),
}


FEATURE_HEAD_HIDDEN = {
    "appraisal": 64, "expression": 32, "action": 64,
    "feeling": 48, "physiology": 32,
}


N_FEATURES = 37


N_EMOTIONS = 13


FEELING_4_INDICES = [25, 26, 29, 30]


FEELING_7_INDICES = list(range(25, 32))


NON_FEELING_INDICES = list(range(0, 25)) + list(range(32, 37))


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.q = nn.Linear(hidden_size, hidden_size)
        self.k = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out(out), attn


class NeuralEncoder(nn.Module):
    def __init__(self, n_rois=400, hidden_size=256, n_layers=2, n_heads=8, dropout=0.3):
        super().__init__()
        self.input_norm = nn.LayerNorm(n_rois)
        self.input_proj = nn.Linear(n_rois, hidden_size)
        self.lstm = nn.LSTM(
            hidden_size, hidden_size // 2, num_layers=n_layers,
            batch_first=True, bidirectional=True, dropout=dropout if n_layers > 1 else 0,
        )
        self.attention = MultiHeadAttention(hidden_size, n_heads, dropout)
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.input_norm(x)
        x = self.input_proj(x)
        x = self.dropout(x)
        lstm_out, _ = self.lstm(x)
        attn_out, attn_weights = self.attention(lstm_out)
        neural_repr = self.attn_norm(lstm_out + attn_out)
        return neural_repr, attn_weights


class FeatureHead(nn.Module):
    def __init__(self, hidden_size, output_dim, head_hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class EmotionHead(nn.Module):
    def __init__(self, input_dim, n_emotions=13, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_emotions),
        )

    def forward(self, x):
        return self.net(x)


class AblationDecoder(nn.Module):
    """Hierarchical emotion decoder with selectable components."""

    def __init__(self, categories, n_rois=400, hidden_size=256, n_layers=2,
                 n_heads=8, dropout=0.3, use_skip=True):
        super().__init__()
        self.categories = categories
        self.use_skip = use_skip
        self.encoder = NeuralEncoder(n_rois, hidden_size, n_layers, n_heads, dropout)

        # Feature heads for selected categories
        self.heads = nn.ModuleDict()
        total_feat = 0
        for cat in categories:
            dim = FEATURE_GROUPS[cat]
            hdim = FEATURE_HEAD_HIDDEN[cat]
            self.heads[cat] = FeatureHead(hidden_size, dim, hdim, dropout)
            total_feat += dim

        self.emotion_head = EmotionHead(total_feat, N_EMOTIONS, dropout)

        if use_skip:
            self.skip_proj = nn.Linear(hidden_size, N_EMOTIONS)
            self.skip_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, fmri):
        neural_repr, attn = self.encoder(fmri)
        feats = []
        feat_dict = {}
        for cat in self.categories:
            f = self.heads[cat](neural_repr)
            feats.append(f)
            feat_dict[cat] = f
        all_feats = torch.cat(feats, dim=-1)
        emotions = self.emotion_head(all_feats)

        if self.use_skip:
            emotions = emotions + self.skip_weight * self.skip_proj(neural_repr)

        return {"emotions": emotions, "features": all_feats, "feat_dict": feat_dict}


class AblationLoss(nn.Module):
    """MSE on features + MSE on emotions."""

    def __init__(self, categories):
        super().__init__()
        self.categories = categories
        self.feat_indices = []
        for cat in categories:
            self.feat_indices.extend(FEATURE_INDICES[cat])

    def forward(self, output, target):
        feat_target = target[..., self.feat_indices]
        emo_target = target[..., N_FEATURES:]
        feat_loss = F.mse_loss(output["features"], feat_target)
        emo_loss = F.mse_loss(output["emotions"], emo_target)
        return {"total": feat_loss + emo_loss, "feat": feat_loss, "emo": emo_loss}


class FlatDecoder(nn.Module):
    """Flat model: encode fMRI, predict selected features, then emotions."""

    def __init__(self, feature_indices, n_rois=400, hidden_size=256, n_layers=2,
                 n_heads=8, dropout=0.3, use_skip=True):
        super().__init__()
        self.feature_indices = feature_indices
        n_feat = len(feature_indices)
        self.use_skip = use_skip
        self.encoder = NeuralEncoder(n_rois, hidden_size, n_layers, n_heads, dropout)
        self.feature_head = FeatureHead(hidden_size, n_feat, 64, dropout)
        self.emotion_head = EmotionHead(n_feat, N_EMOTIONS, dropout)

        if use_skip:
            self.skip_proj = nn.Linear(hidden_size, N_EMOTIONS)
            self.skip_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, fmri):
        neural_repr, attn = self.encoder(fmri)
        features = self.feature_head(neural_repr)
        emotions = self.emotion_head(features)
        if self.use_skip:
            emotions = emotions + self.skip_weight * self.skip_proj(neural_repr)
        return {"emotions": emotions, "features": features}


class FlatLoss(nn.Module):
    def __init__(self, feature_indices):
        super().__init__()
        self.feature_indices = feature_indices

    def forward(self, output, target):
        feat_target = target[..., self.feature_indices]
        emo_target = target[..., N_FEATURES:]
        feat_loss = F.mse_loss(output["features"], feat_target)
        emo_loss = F.mse_loss(output["emotions"], emo_target)
        return {"total": feat_loss + emo_loss, "feat": feat_loss, "emo": emo_loss}


class FeelingEmergenceModel(nn.Module):
    """Predicts feeling from other 4 CPM components, optionally with skip."""

    def __init__(self, n_feeling=4, feeling_indices=None, n_rois=400,
                 hidden_size=256, n_layers=2, n_heads=8, dropout=0.3, use_skip=True):
        super().__init__()
        self.n_feeling = n_feeling
        self.feeling_indices = feeling_indices or FEELING_4_INDICES[:n_feeling]
        self.use_skip = use_skip
        self.encoder = NeuralEncoder(n_rois, hidden_size, n_layers, n_heads, dropout)

        # 4 non-feeling heads
        self.heads = nn.ModuleDict()
        for cat in ["appraisal", "expression", "action", "physiology"]:
            dim = FEATURE_GROUPS[cat]
            hdim = FEATURE_HEAD_HIDDEN[cat]
            self.heads[cat] = FeatureHead(hidden_size, dim, hdim, dropout)

        # Feeling head: predicted from 30 non-feeling features
        self.feeling_head = nn.Sequential(
            nn.Linear(30, 48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, n_feeling),
        )

        if use_skip:
            self.skip_proj = nn.Linear(hidden_size, n_feeling)
            self.skip_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, fmri):
        neural_repr, attn = self.encoder(fmri)

        # Predict non-feeling features
        non_feeling_parts = []
        for cat in ["appraisal", "expression", "action", "physiology"]:
            non_feeling_parts.append(self.heads[cat](neural_repr))
        non_feeling = torch.cat(non_feeling_parts, dim=-1)  # (B, T, 30)

        # Predict feeling from non-feeling
        feeling = self.feeling_head(non_feeling)

        if self.use_skip:
            feeling = feeling + self.skip_weight * self.skip_proj(neural_repr)

        return {"feeling": feeling, "non_feeling": non_feeling}


class FeelingEmergenceLoss(nn.Module):
    def __init__(self, feeling_indices):
        super().__init__()
        self.feeling_indices = feeling_indices

    def forward(self, output, target):
        nf_target = target[..., NON_FEELING_INDICES]
        f_target = target[..., self.feeling_indices]
        nf_loss = F.mse_loss(output["non_feeling"], nf_target)
        f_loss = F.mse_loss(output["feeling"], f_target)
        return {"total": nf_loss + f_loss, "nf": nf_loss, "feeling": f_loss}
