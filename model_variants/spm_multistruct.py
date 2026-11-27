import torch
from torch import nn

from model.model import SPM


class MultiStructureSPM(nn.Module):
    """SPM extension point for multi-structure text priors.

    This placeholder keeps the current baseline behavior by returning a
    single mask. Add extra heads here later, for example skeleton, affinity,
    or uncertainty maps, then update the RM condition channels in YAML.
    """

    def __init__(self, in_channels, cum, out_channels=1, get_feature_map=False):
        super().__init__()
        self.out_channels = out_channels
        self.base = SPM(in_channels=in_channels, cum=cum, get_feature_map=get_feature_map)
        if out_channels != 1:
            self.extra_head = nn.Conv2d(1, out_channels, kernel_size=1)
        else:
            self.extra_head = nn.Identity()

    def forward(self, x):
        pred = self.base(x)
        if isinstance(pred, tuple):
            mask, features = pred
            return self.extra_head(mask), features
        return self.extra_head(pred)

    def load_network(self, opt):
        self.base.load_network(opt)
