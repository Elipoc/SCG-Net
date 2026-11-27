import torch
import torch.nn.functional as F


def apply_structure_confidence(structure, confidence, confidence_opt=None):
    """Gate an input-level structure condition with spatial confidence.

    A confidence of one preserves the predicted structure. A confidence of
    zero replaces it with ``structure_neutral`` (0.5 by default), representing
    unknown evidence rather than forcing the pixel to background.
    """
    confidence_opt = confidence_opt or {}
    if not confidence_opt.get("gate_structure", False) or confidence is None:
        return structure

    neutral = float(confidence_opt.get("structure_neutral", 0.5))
    if not 0.0 <= neutral <= 1.0:
        raise ValueError("confidence.structure_neutral must be in [0, 1].")

    if confidence.shape[1] != 1:
        confidence = confidence.mean(dim=1, keepdim=True)
    if confidence.shape[-2:] != structure.shape[-2:]:
        confidence = F.interpolate(
            confidence,
            size=structure.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    confidence = confidence.to(device=structure.device, dtype=structure.dtype)
    confidence = confidence.clamp(0.0, 1.0)
    return structure * confidence + torch.as_tensor(
        neutral,
        device=structure.device,
        dtype=structure.dtype,
    ) * (1.0 - confidence)
