# Paper Release Contents

This directory contains the reproducible code paths for the GSDM baseline and
the paper model extensions that predate the later structure-correction work.

## Included

- Original GSDM SPM/RM training and inference code.
- Multi-scale SPM feature extraction and zero-initialized Adapter modules.
- Confidence-map prediction, confidence projection onto Adapter injections,
  and optional input-structure confidence gating.
- Eight YAML templates covering baseline, multi-scale Adapter, and confidence
  training/inference. Dataset-specific copies and ablation YAMLs are omitted.
- The vendored CRNN encoder used by the SPM perceptual loss (`crnn/`), the
  PSNR/SSIM metrics (`metrics/`), and the original `ddpm` UNet modules.

## Deliberately excluded

- All datasets, sample images, and ground-truth files.
- Model checkpoints, optimizer states, logs, TensorBoard files, and generated
  results.
- Dataset-specific and ablation configuration copies.
- Structure repair, three-stage correction, feature repair, gate-intervention,
  and other post-paper experiments.

The exact method-to-file mapping is documented in `README.md`.
