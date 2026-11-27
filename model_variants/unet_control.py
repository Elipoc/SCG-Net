import torch
from torch import nn
import torch.nn.functional as F


def zero_module(module):
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


class ControlProjection(nn.Module):
    def __init__(self, source_channels, target_channels):
        super().__init__()
        self.proj = zero_module(nn.Conv2d(source_channels, target_channels, kernel_size=1))

    def forward(self, control_feat, target):
        if control_feat.shape[-2:] != target.shape[-2:]:
            control_feat = F.interpolate(control_feat, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(control_feat)


class ControlUNet(nn.Module):
    """UNet with zero-initialized multi-scale SPM feature injection.

    The input tensor keeps the original GSDM layout:
    [corrupted RGB, structure mask, noisy image].
    Additional SPM features are passed through ``control_feats`` and injected
    into the denoising UNet through zero-initialized 1x1 convolutions.
    """

    def __init__(
        self,
        base_unet_module,
        in_channel=9,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(8),
        res_blocks=3,
        dropout=0,
        with_noise_level_emb=True,
        image_size=(64, 256),
        control_channels=(32, 64, 128, 256),
        control_scales=(1.0, 1.0, 1.0, 1.0),
        inject_mid=True,
        inject_up=True,
    ):
        super().__init__()
        self.base = base_unet_module
        self.inner_channel = inner_channel
        self.channel_mults = tuple(channel_mults)
        self.res_blocks = res_blocks
        self.control_scales = tuple(control_scales)
        self.inject_mid = inject_mid
        self.inject_up = inject_up

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                base_unet_module.PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                base_unet_module.Swish(),
                nn.Linear(inner_channel * 4, inner_channel),
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        self.control_adapters = nn.ModuleList(
            [
                ControlProjection(source_channels, inner_channel * channel_mult)
                for source_channels, channel_mult in zip(control_channels, self.channel_mults[:4])
            ]
        )
        self.mid_adapter = ControlProjection(control_channels[-1], inner_channel * self.channel_mults[-1])

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = list(image_size)
        downs = [nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)]
        down_out_channels = [inner_channel]
        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks):
                downs.append(
                    base_unet_module.ResnetBlocWithAttn(
                        pre_channel,
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                feat_channels.append(channel_mult)
                down_out_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(base_unet_module.Downsample(pre_channel))
                feat_channels.append(pre_channel)
                down_out_channels.append(pre_channel)
                now_res[0] = now_res[0] // 2
                now_res[1] = now_res[1] // 2
        self.downs = nn.ModuleList(downs)
        self.down_out_channels = down_out_channels

        self.mid = nn.ModuleList(
            [
                base_unet_module.ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=True,
                ),
                base_unet_module.ResnetBlocWithAttn(
                    pre_channel,
                    pre_channel,
                    noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    with_attn=False,
                ),
            ]
        )

        ups = []
        up_in_channels = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            use_attn = now_res in attn_res
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks + 1):
                skip_channels = feat_channels.pop()
                up_in_channels.append(pre_channel + skip_channels)
                ups.append(
                    base_unet_module.ResnetBlocWithAttn(
                        pre_channel + skip_channels,
                        channel_mult,
                        noise_level_emb_dim=noise_level_channel,
                        norm_groups=norm_groups,
                        dropout=dropout,
                        with_attn=use_attn,
                    )
                )
                pre_channel = channel_mult
            if not is_last:
                ups.append(base_unet_module.Upsample(pre_channel))
                now_res[0] = now_res[0] * 2
                now_res[1] = now_res[1] * 2

        self.ups = nn.ModuleList(ups)
        self.final_conv = base_unet_module.Block(pre_channel, out_channel or in_channel, groups=norm_groups)

    def _control_for(self, control_feats, target, prefer_high_to_low=True):
        if not control_feats:
            return None
        indexed_items = list(enumerate(control_feats))
        if not prefer_high_to_low:
            indexed_items = list(reversed(indexed_items))
        target_h, target_w = target.shape[-2:]
        best_index = min(
            range(len(indexed_items)),
            key=lambda index: abs(indexed_items[index][1].shape[-2] - target_h)
            + abs(indexed_items[index][1].shape[-1] - target_w),
        )
        source_index, feat = indexed_items[best_index]
        scale = self.control_scales[min(source_index, len(self.control_scales) - 1)]
        return feat, source_index, scale

    def _add_control(self, x, control_feats, prefer_high_to_low=True):
        match = self._control_for(control_feats, x, prefer_high_to_low=prefer_high_to_low)
        if match is None:
            return x
        feat, source_index, scale = match
        adapter_index = min(source_index, len(self.control_adapters) - 1)
        return x + self.control_adapters[adapter_index](feat, x) * scale

    def _add_mid_control(self, x, control_feats):
        if not self.inject_mid or not control_feats:
            return x
        feat = control_feats[-1]
        scale = self.control_scales[min(len(control_feats) - 1, len(self.control_scales) - 1)]
        return x + self.mid_adapter(feat, x) * scale

    def reset_zero_adapters(self):
        for module in self.control_adapters:
            zero_module(module.proj)
        zero_module(self.mid_adapter.proj)

    def forward(self, x, time, control_feats=None):
        t = self.noise_level_mlp(time) if self.noise_level_mlp is not None else None
        control_feats = list(control_feats or [])

        feats = []
        for layer in self.downs:
            if isinstance(layer, self.base.ResnetBlocWithAttn):
                x = layer(x, t)
                x = self._add_control(x, control_feats)
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            x = layer(x, t)
        x = self._add_mid_control(x, control_feats)

        for layer in self.ups:
            if isinstance(layer, self.base.ResnetBlocWithAttn):
                x = torch.cat((x, feats.pop()), dim=1)
                x = layer(x, t)
                if self.inject_up:
                    x = self._add_control(x, control_feats, prefer_high_to_low=False)
            else:
                x = layer(x)

        return self.final_conv(x)


def build_unet(base_unet_module, unet_kwargs):
    return ControlUNet(base_unet_module, **unet_kwargs)
