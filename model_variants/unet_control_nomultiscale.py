from .unet_control import ControlUNet


class NoMultiScaleControlUNet(ControlUNet):
    """ControlNet ablation that does not consume SPM multi-scale features.

    The RM input layout stays unchanged: [corrupted image, structure map,
    noisy image]. This variant keeps the zero-initialized ControlNet adapters,
    but derives a single control tensor from the structure-map channels already
    present in the RM condition.
    """

    def __init__(
        self,
        base_unet_module,
        *args,
        structure_channels=None,
        corrupted_channels=3,
        **kwargs,
    ):
        in_channel = int(kwargs.get("in_channel", 9))
        out_channel = int(kwargs.get("out_channel", 3))
        corrupted_channels = int(corrupted_channels)
        if structure_channels is None:
            structure_channels = in_channel - out_channel - corrupted_channels
        structure_channels = int(structure_channels)
        if structure_channels <= 0:
            raise ValueError(
                "NoMultiScaleControlUNet requires positive structure_channels. "
                "Check in_channel, out_channel, and corrupted_channels."
            )

        channel_mults = tuple(kwargs.get("channel_mults", (1, 2, 4, 8, 8)))
        kwargs["control_channels"] = (structure_channels,) * min(4, len(channel_mults))
        super().__init__(base_unet_module, *args, **kwargs)
        self.corrupted_channels = corrupted_channels
        self.structure_channels = structure_channels
        self.structure_start = corrupted_channels
        self.structure_end = corrupted_channels + structure_channels

    def _extract_structure_control(self, x):
        if x.shape[1] < self.structure_end:
            raise ValueError(
                "RM input has too few channels for no-multiscale control: "
                f"got {x.shape[1]}, need at least {self.structure_end}."
            )
        return x[:, self.structure_start:self.structure_end, :, :]

    def _control_adapter_index(self, target):
        target_channels = target.shape[1]
        return min(
            range(len(self.control_adapters)),
            key=lambda index: abs(self.control_adapters[index].proj.out_channels - target_channels),
        )

    def _add_control(self, x, control_feats, prefer_high_to_low=True):
        if not control_feats:
            return x
        adapter_index = self._control_adapter_index(x)
        scale = self.control_scales[min(adapter_index, len(self.control_scales) - 1)]
        return x + self.control_adapters[adapter_index](control_feats[0], x) * scale

    def _add_mid_control(self, x, control_feats):
        if not self.inject_mid or not control_feats:
            return x
        scale = self.control_scales[-1] if self.control_scales else 1.0
        return x + self.mid_adapter(control_feats[0], x) * scale

    def forward(self, x, time, control_feats=None):
        structure_control = self._extract_structure_control(x)
        return super().forward(x, time, control_feats=[structure_control])


def build_unet(base_unet_module, unet_kwargs):
    return NoMultiScaleControlUNet(base_unet_module, **unet_kwargs)
