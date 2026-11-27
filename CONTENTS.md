# SCG-Net Code Release Contents

This directory is the compact code release for **SCG-Net: Structure-Confidence
Guided Network for Text Image Inpainting**.

## Included

- The GSDM-based Structure Prediction Module (SPM) and diffusion
  Reconstruction Module (RM).
- Four-scale SPM feature extraction and zero-initialized lightweight adapters.
- Confidence prediction and confidence-gated multi-scale residual injection.
- Training entry points for the base modules, confidence head, ungated adapter
  ablation, and full SCG-Net.
- Inference configurations for GSDM, the ungated adapter ablation, and SCG-Net.
- Eight YAML templates covering the released training and inference paths.
- Vendored CRNN code used by the SPM perceptual loss and PSNR/SSIM utilities.

## Not Included

- Datasets, sample images, or ground-truth files.
- Model checkpoints or optimizer states.
- Logs, TensorBoard data, and generated results.
- Dataset-specific duplicate YAML files and additional experimental ablations.

See `README.md` for environment setup, data layout, training, inference, and
attribution details.
