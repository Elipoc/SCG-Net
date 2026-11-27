# SCG-Net: Structure-Confidence Guided Network for Text Image Inpainting

Official PyTorch implementation of **SCG-Net**, by Zhiyong Wu, Jiayi Lin,
Aimin Yang, and Peijian Zeng.

SCG-Net addresses blind text image inpainting, where the model restores damaged
text without a corruption mask or target-text annotation. It extends the
two-stage GSDM framework with hierarchical structural control and spatial
confidence gating. Multi-scale features from the Structure Prediction Module
(SPM) are injected into the diffusion Reconstruction Module (RM) through
zero-initialized lightweight adapters. A confidence head estimates where the
predicted structure is reliable and gates the adapter residuals at every scale.

This repository contains the code release associated with the SCG-Net
manuscript. Paper and checkpoint links will be added when they are publicly
available.

## Method

SCG-Net has three main components:

1. **Structure Prediction Module:** predicts the text structure and exposes a
   four-scale feature hierarchy.
2. **Hierarchical structure adapters:** project the SPM features into matched
   stages of the diffusion U-Net without duplicating the RM encoder.
3. **Confidence-gated residual control:** predicts a dense structural
   confidence map and attenuates unreliable adapter residuals while retaining
   the original input-level structure condition.

The implementation uses staged optimization: train the base SPM and RM, train
the confidence head with the SPM backbone frozen, and then train the adapters
with the confidence-SPM and pretrained RM backbone fixed.

## Environment

The reference environment uses Python 3.10, PyTorch 1.13.1, torchvision 0.14.1,
and CUDA 11.6.

```bash
conda create -n scgnet python=3.10
conda activate scgnet
conda install pytorch==1.13.1 torchvision==0.14.1 \
  pytorch-cuda=11.6 -c pytorch -c nvidia
pip install -r requirements.txt
```

The SPM perceptual loss also requires a pretrained CRNN checkpoint at
`crnn/data/crnn.pth`. The vendored CRNN implementation and its upstream usage
notes are in `crnn/`.

## Data

The training configurations expect one of the following directory layouts:

```text
data/
  train_ST/
    corrupted/
    intact/
    mask/
  train_HT/
    corrupted/
    intact/
    mask/
```

The included templates use TII-ST. To train on TII-HT or another dataset,
change `dataset_name`, `corrupted_dir`, and `gt_dir` in the selected YAML file.
Datasets, checkpoints, and generated outputs are not included in this
repository.

## Configuration

Eight configuration templates cover the released training and inference paths:

| Purpose | Configuration |
| --- | --- |
| Base SPM training | `config/train_spm.yaml` |
| Base RM training | `config/train_rm.yaml` |
| Base GSDM inference | `config/inference.yaml` |
| Multi-scale adapter training (ungated ablation) | `config/adapter/train_rm_adapter.yaml` |
| Multi-scale adapter inference (ungated ablation) | `config/adapter/inference_adapter.yaml` |
| Confidence-head training | `config/adapter_confidence/train_spm_confidence.yaml` |
| SCG-Net RM training | `config/adapter_confidence/train_rm_confidence.yaml` |
| SCG-Net inference | `config/adapter_confidence/inference_adapter_confidence.yaml` |

`inference_adapter.yaml` is the ungated multi-scale ablation. The full SCG-Net
uses `inference_adapter_confidence.yaml`.

## Training

First train the base SPM and RM:

```bash
python train_spm.py --config config/train_spm.yaml
python train_rm.py --config config/train_rm.yaml
```

Place the selected base checkpoints at:

```text
checkpoints/spm.pt
checkpoints/rm_gen.pth
```

Then train the SCG-Net confidence head and confidence-gated adapters:

```bash
python train_spm_confidence.py \
  --config config/adapter_confidence/train_spm_confidence.yaml

python train_rm_confidence.py \
  --config config/adapter_confidence/train_rm_confidence.yaml
```

After confidence-head training, set `path.SPM_pretrain` in the RM configuration
to the produced confidence-SPM checkpoint, or place it at the template path
`checkpoints/spm_confidence.pt`. Dataset, checkpoint, logging, and optimization
settings should be reviewed before launching a full training run.

For the ungated multi-scale ablation, run:

```bash
python train_rm.py --config config/adapter/train_rm_adapter.yaml
```

## Inference

For full SCG-Net inference, create a checkpoint directory containing the
confidence-SPM checkpoint renamed to `spm.pt` and the trained RM checkpoint
renamed to `rm_gen.pth`:

```text
checkpoint_scgnet/
  spm.pt
  rm_gen.pth
```

Run inference with:

```bash
python inference.py \
  --config config/adapter_confidence/inference_adapter_confidence.yaml \
  --ckpt_dir checkpoint_scgnet \
  --input_dir input \
  --output_dir output
```

Use `--save_sp True` to save the predicted structure beside each restored
image. Use `config/inference.yaml` for the GSDM baseline and
`config/adapter/inference_adapter.yaml` for the ungated adapter ablation; their
checkpoints must match the selected model architecture.

## Evaluation

PSNR and SSIM utilities are provided in `metrics/`:

```python
from metrics.eval import get_psnr_ssim

get_psnr_ssim(gt_path="path/to/ground_truth", output_path="path/to/output")
```

## Repository Structure

```text
config/                  Training and inference templates
crnn/                    Vendored CRNN used by the SPM perceptual loss
metrics/                 PSNR and SSIM evaluation
model/                   Base SPM, diffusion RM, and U-Net implementation
model_variants/          Multi-scale adapters and confidence-gated variants
inference.py             Shared inference entry point
train_spm.py             Base SPM training
train_rm.py              Base or ungated-adapter RM training
train_spm_confidence.py  Confidence-head training
train_rm_confidence.py   Full SCG-Net RM training
```

## Acknowledgements

SCG-Net is built on the official implementation of
[GSDM](https://github.com/blackprotoss/GSDM): **Text Image Inpainting via
Global Structure-Guided Diffusion Models**. The repository also vendors a
PyTorch CRNN implementation derived from
[bgshih/crnn](https://github.com/bgshih/crnn). Please follow the corresponding
licenses and cite the upstream works when using those components.

## Citation

The SCG-Net citation will be added after the paper record is publicly
available. Please do not use the GSDM citation as the citation for SCG-Net.

## License

See `LICENSE` and `crnn/LICENSE.md` for the licenses and attribution notices
that apply to the included code.
