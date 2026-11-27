import math

import torch
from torch import nn

from .unet_control_confidence import ConfidenceControlUNet


class LearnableConfidenceGate(nn.Module):
    """Bounded global calibration strength for a spatial confidence map."""

    def __init__(
        self,
        strength_init=0.95,
        strength_min=0.8,
        strength_max=1.0,
    ):
        super().__init__()
        strength_init = float(strength_init)
        strength_min = float(strength_min)
        strength_max = float(strength_max)
        if not 0.0 <= strength_min < strength_max <= 1.0:
            raise ValueError(
                "confidence strength bounds must satisfy "
                "0 <= min < max <= 1."
            )
        if not strength_min < strength_init < strength_max:
            raise ValueError(
                "confidence_strength_init must lie strictly inside "
                "(confidence_strength_min, confidence_strength_max)."
            )

        relative_init = (
            (strength_init - strength_min) / (strength_max - strength_min)
        )
        logit_init = math.log(relative_init / (1.0 - relative_init))
        self.strength_logit = nn.Parameter(
            torch.tensor(logit_init, dtype=torch.float32)
        )
        # Persistent buffers make a learned checkpoint self-describing.  The
        # evaluation-side constructor defaults are overwritten when it loads.
        self.register_buffer(
            "strength_min",
            torch.tensor(strength_min, dtype=torch.float32),
        )
        self.register_buffer(
            "strength_max",
            torch.tensor(strength_max, dtype=torch.float32),
        )

    def strength(self):
        unit_strength = torch.sigmoid(self.strength_logit)
        return self.strength_min + (
            self.strength_max - self.strength_min
        ) * unit_strength

    def forward(self, confidence):
        strength = self.strength().to(
            device=confidence.device,
            dtype=confidence.dtype,
        )
        return 1.0 - strength * (1.0 - confidence)


class LearnableConfidenceControlUNet(ConfidenceControlUNet):
    """Confidence ControlNet with an independently learnable global strength.

    The fixed variant uses ``gate = m + (1-m) * C**p``.  This isolated
    variant rewrites the same relationship as
    ``gate = 1 - s * (1-C**p)`` and learns ``s`` inside configured bounds.
    """

    uses_learnable_confidence_strength = True

    def __init__(
        self,
        *args,
        confidence_strength_init=0.95,
        confidence_strength_min=0.8,
        confidence_strength_max=1.0,
        min_confidence=None,
        **kwargs,
    ):
        if min_confidence not in (None, 0, 0.0):
            raise ValueError(
                "controlnet_confidence_learnable does not use "
                "min_confidence; configure confidence_strength_* instead."
            )
        # The parent performs resize and confidence_power.  Its fixed floor is
        # disabled so the new bounded gate is the only calibration applied.
        super().__init__(*args, min_confidence=0.0, **kwargs)
        self.confidence_gate = LearnableConfidenceGate(
            strength_init=confidence_strength_init,
            strength_min=confidence_strength_min,
            strength_max=confidence_strength_max,
        )

    def _resize_confidence(self, confidence, target):
        confidence = super()._resize_confidence(confidence, target)
        if confidence is None:
            return None
        return self.confidence_gate(confidence)

    def get_confidence_strength(self):
        return float(self.confidence_gate.strength().detach().cpu().item())


def build_unet(base_unet_module, unet_kwargs):
    return LearnableConfidenceControlUNet(base_unet_module, **unet_kwargs)
