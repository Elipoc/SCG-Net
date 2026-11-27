import torch
import torch.nn.functional as F

from .unet_control import ControlUNet


class ConfidenceControlUNet(ControlUNet):
    """ControlUNet variant with confidence-gated structure feature injection."""

    uses_control_confidence = True

    def __init__(
        self,
        *args,
        min_confidence=0.0,
        confidence_power=1.0,
        gate_mid=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.min_confidence = float(min_confidence)
        self.confidence_power = float(confidence_power)
        self.gate_mid = gate_mid

    def _resize_confidence(self, confidence, target):
        if confidence is None:
            return None
        if confidence.shape[1] != 1:
            confidence = confidence.mean(dim=1, keepdim=True)
        confidence = confidence.clamp(0.0, 1.0)
        if confidence.shape[-2:] != target.shape[-2:]:
            confidence = F.interpolate(
                confidence,
                size=target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if self.confidence_power != 1.0:
            confidence = confidence.pow(self.confidence_power)
        if self.min_confidence > 0.0:
            confidence = self.min_confidence + (1.0 - self.min_confidence) * confidence
        return confidence

    def _add_control(self, x, control_feats, control_confidence=None, prefer_high_to_low=True):
        match = self._control_for(control_feats, x, prefer_high_to_low=prefer_high_to_low)
        if match is None:
            return x
        feat, source_index, scale = match
        adapter_index = min(source_index, len(self.control_adapters) - 1)
        control = self.control_adapters[adapter_index](feat, x)
        gate = self._resize_confidence(control_confidence, control)
        if gate is not None:
            control = control * gate
        return x + control * scale

    def _add_mid_control(self, x, control_feats, control_confidence=None):
        if not self.inject_mid or not control_feats:
            return x
        feat = control_feats[-1]
        scale = self.control_scales[min(len(control_feats) - 1, len(self.control_scales) - 1)]
        control = self.mid_adapter(feat, x)
        if self.gate_mid:
            gate = self._resize_confidence(control_confidence, control)
            if gate is not None:
                control = control * gate
        return x + control * scale

    def forward(self, x, time, control_feats=None, control_confidence=None):
        t = self.noise_level_mlp(time) if self.noise_level_mlp is not None else None
        control_feats = list(control_feats or [])

        feats = []
        for layer in self.downs:
            if isinstance(layer, self.base.ResnetBlocWithAttn):
                x = layer(x, t)
                x = self._add_control(
                    x,
                    control_feats,
                    control_confidence=control_confidence,
                )
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            x = layer(x, t)
        x = self._add_mid_control(
            x,
            control_feats,
            control_confidence=control_confidence,
        )

        for layer in self.ups:
            if isinstance(layer, self.base.ResnetBlocWithAttn):
                x = torch.cat((x, feats.pop()), dim=1)
                x = layer(x, t)
                if self.inject_up:
                    x = self._add_control(
                        x,
                        control_feats,
                        control_confidence=control_confidence,
                        prefer_high_to_low=False,
                    )
            else:
                x = layer(x)

        return self.final_conv(x)


def build_unet(base_unet_module, unet_kwargs):
    return ConfidenceControlUNet(base_unet_module, **unet_kwargs)
