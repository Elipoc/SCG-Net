import torch
from torch import nn
import torch.nn.functional as F

from model.model import SPM


class ConfidenceSPM(nn.Module):
    """SPM wrapper that predicts a spatial confidence map.

    The base SPM remains responsible for text structure prediction and
    multi-scale features. The confidence head estimates how reliable the
    predicted structure is at each spatial position.
    """

    def __init__(self, in_channels, cum, get_feature_map=False):
        super().__init__()
        self.get_feature_map = get_feature_map
        self.base = SPM(in_channels=in_channels, cum=cum, get_feature_map=True)
        hidden_channels = max(cum // 2, 8)
        self.confidence_head = nn.Sequential(
            nn.Conv2d(cum + 1, cum, kernel_size=3, padding=1),
            nn.ELU(alpha=1.0, inplace=True),
            nn.Conv2d(cum, hidden_channels, kernel_size=3, padding=1),
            nn.ELU(alpha=1.0, inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        structure, features = self.base(x)
        high_res_feature = features[0]
        if high_res_feature.shape[-2:] != structure.shape[-2:]:
            high_res_feature = F.interpolate(
                high_res_feature,
                size=structure.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        confidence = self.confidence_head(torch.cat([structure, high_res_feature], dim=1))
        if self.get_feature_map:
            return structure, features, confidence
        return structure, confidence

    def load_base_state_dict(self, state_dict, strict=True):
        return self.base.load_state_dict(state_dict, strict=strict)

    def load_network(self, opt):
        resume_state = opt["SPM"].get("resume_state")
        if resume_state is not None:
            map_location = next(self.parameters()).device
            state_dict = torch.load(
                resume_state,
                map_location=map_location,
                weights_only=False,
            )
            if any(key.startswith("base.") for key in state_dict):
                self.load_state_dict(state_dict, strict=False)
            else:
                self.load_base_state_dict(state_dict, strict=False)
