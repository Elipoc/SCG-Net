# SCG-Net: Structure-Confidence Guided Network for Text Image Inpainting

Official PyTorch implementation of **SCG-Net**.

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

The reference environment is Python 3.10, PyTorch 1.13.1, torchvision 0.14.1,
and CUDA 11.6. Install PyTorch with the matching CUDA build, then install the
remaining dependencies from `requirements.txt`:

```bash
conda create -n scgnet python=3.10
conda activate scgnet
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 \
  pytorch-cuda=11.6 -c pytorch -c nvidia
pip install -r requirements.txt
```

The SPM perceptual loss also requires a pretrained CRNN checkpoint at
`crnn/data/crnn.pth`. The CRNN source is included in `crnn/`; download its
pretrained weights separately and place them at the path above.

## Data

Download TII-ST and TII-HT from the links provided by the [official GSDM
repository](https://github.com/blackprotoss/GSDM):
[Baidu Cloud](https://pan.baidu.com/s/1ENLY0pn3amnlOvi4GzNdzg) (password:
`h5i0`) or [Google Drive](https://drive.google.com/drive/folders/1eN8Mn1wruhhu98wWJmaQOmYvQfbR0Z20?usp=sharing).

After extraction, arrange the training data as follows. The filenames in
`corrupted/` must match the corresponding files in `intact/` or `mask/`.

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

The included training templates use TII-ST paths. For TII-HT, update
`dataset_name`, `corrupted_dir`, and `gt_dir` in the training YAML files to point
to `train_HT`. Datasets are not included in this repository.

Pretrained GSDM checkpoints are available from the [official GSDM
repository](https://github.com/blackprotoss/GSDM):
[Baidu Cloud](https://pan.baidu.com/s/1MiyY50A2dGy0wyndYonHUA) (password:
`dlr6`) or [Google Drive](https://drive.google.com/drive/folders/1ykYNzv-aYltC5I36T6SqvGWwg8no6uhY?usp=sharing).
These are base-model checkpoints for initialization; they are not trained
SCG-Net checkpoints. SCG-Net model weights are not included in this release.

## Training

SCG-Net is trained in three stages. Review the dataset and checkpoint paths in
the corresponding YAML file before starting each stage.

### Stage 1: Pretrain the SPM and RM

Train the structure prediction module, followed by the diffusion reconstruction
module:

```bash
python train_spm.py --config config/train_spm.yaml
python train_rm.py --config config/train_rm.yaml
```

For the following stages, place the pretrained weights at:

```text
checkpoints/spm.pt
checkpoints/rm_gen.pth
```

### Stage 2: Train the confidence head

Keep the pretrained SPM backbone frozen and train the confidence head:

```bash
python train_spm_confidence.py \
  --config config/adapter_confidence/train_spm_confidence.yaml
```

Set `base_resume_state` in the YAML file to the pretrained SPM checkpoint. The
trained confidence-SPM checkpoint contains both the frozen SPM backbone and the
confidence head.

### Stage 3: Train SCG-Net

Place the confidence-SPM checkpoint at `checkpoints/spm_confidence.pt`, or
update `path.SPM_pretrain` in the training YAML. Then train the confidence-gated
multi-scale adapters while keeping the confidence-SPM and pretrained RM
backbone frozen:

```bash
python train_rm_confidence.py \
  --config config/adapter_confidence/train_rm_confidence.yaml
```

The resulting `rm_gen.pth`, together with the confidence-SPM checkpoint, forms
the final SCG-Net model used for inference.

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
image.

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
train_rm.py              Base RM training
train_spm_confidence.py  Confidence-head training
train_rm_confidence.py   Full SCG-Net RM training
```

## Citation

The SCG-Net citation will be added after the paper record is publicly
available. Please do not use the GSDM citation as the citation for SCG-Net.

## License

See `LICENSE` and `crnn/LICENSE.md` for the licenses and attribution notices
that apply to the included code.
