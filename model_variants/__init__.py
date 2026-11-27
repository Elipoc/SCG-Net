"""Multi-scale ControlNet and confidence variants used by the paper model."""


def build_unet_variant(variant_type, base_unet_module, unet_kwargs):
    if variant_type == "controlnet":
        from .unet_control import build_unet

        return build_unet(base_unet_module, unet_kwargs)
    if variant_type == "controlnet_confidence":
        from .unet_control_confidence import build_unet

        return build_unet(base_unet_module, unet_kwargs)
    if variant_type == "controlnet_confidence_learnable":
        from .unet_control_confidence_learnable import build_unet

        return build_unet(base_unet_module, unet_kwargs)
    if variant_type == "controlnet_nomultiscale":
        from .unet_control_nomultiscale import build_unet

        return build_unet(base_unet_module, unet_kwargs)

    raise ValueError(
        f"Unknown RM unet.type '{variant_type}'. "
        "Use 'default', 'controlnet', 'controlnet_confidence', "
        "'controlnet_confidence_learnable', 'controlnet_nomultiscale', "
        "or register the variant in model_variants/__init__.py."
    )
