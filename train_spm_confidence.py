import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils import data
import yaml
from tqdm import tqdm

from model.loss import WeightedBCELoss, build_l1_loss
from model_variants.spm_confidence import ConfidenceSPM
from util import spm_train_dataset


def load_yaml(args):
    with open(args.config, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def load_spm_weights(model, cfg):
    resume_state = cfg.get("resume_state")
    base_resume_state = cfg.get("base_resume_state")
    if resume_state:
        state_dict = torch.load(resume_state, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=False)
        return "full", resume_state
    if base_resume_state:
        state_dict = torch.load(base_resume_state, map_location="cpu", weights_only=False)
        model.load_base_state_dict(state_dict, strict=False)
        return "base", base_resume_state
    return "none", None


def set_base_trainable(model, trainable):
    for param in model.base.parameters():
        param.requires_grad = trainable


def build_confidence_target(structure, target, alpha):
    structure_01 = ((structure + 1.0) / 2.0).clamp(0.0, 1.0)
    error = torch.abs(structure_01.detach() - target)
    return torch.exp(-float(alpha) * error).clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="train confidence head for SPM")
    parser.add_argument(
        "--config",
        type=str,
        default="config/adapter_confidence/train_spm_confidence.yaml",
        help="yaml file for configuration",
    )
    args = parser.parse_args()
    cfg = load_yaml(args)

    gpu_ids = cfg.get("gpu_ids")
    if gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in gpu_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spm_data = spm_train_dataset(
        input_dir=cfg["train_dataset"]["corrupted_dir"],
        gt_dir=cfg["train_dataset"]["gt_dir"],
        data_shape=cfg["train_dataset"]["resolution"],
        color_mode="RGB",
        exclude_list=cfg["train_dataset"].get("exclude_list"),
    )
    data_loader = data.DataLoader(
        dataset=spm_data,
        pin_memory=torch.cuda.is_available(),
        batch_size=cfg["train_dataset"]["batch_size"],
        num_workers=cfg["train_dataset"]["num_workers"],
        shuffle=cfg["train_dataset"]["use_shuffle"],
    )

    model = ConfidenceSPM(in_channels=3, cum=cfg["cum"], get_feature_map=False)
    loaded_kind, loaded_path = load_spm_weights(model, cfg)
    print(f"Loaded {loaded_kind} SPM weights: {loaded_path}")

    freeze_base = cfg.get("freeze_base", True)
    set_base_trainable(model, trainable=not freeze_base)
    model = model.to(device)
    model.train()
    if freeze_base:
        model.base.eval()

    optim_params = [param for param in model.parameters() if param.requires_grad]
    if not optim_params:
        raise RuntimeError("No trainable parameters. Check freeze_base and confidence head setup.")
    optimizer = torch.optim.Adam(
        optim_params,
        lr=cfg["spm_learning_rate"],
        betas=(cfg["beta1"], cfg["beta2"]),
    )
    bce = WeightedBCELoss().to(device)

    experiment_name = cfg.get("experiment_name") or "spm_confidence"
    log_root = os.path.join(cfg["log"], cfg["train_dataset"]["dataset_name"], experiment_name)
    checkpoint_savedir = os.path.join(log_root, "spm_confidence_checkpoints")
    os.makedirs(checkpoint_savedir, exist_ok=True)

    confidence_alpha = cfg.get("confidence_alpha", 4.0)
    confidence_loss_weight = cfg.get("confidence_loss_weight", 1.0)
    structure_loss_weight = cfg.get("structure_loss_weight", 0.0)

    for epoch in range(cfg["epoch"]):
        loss_values = []
        print(f"\nEpoch: {epoch + 1}")
        for step, data_batch in enumerate(tqdm(data_loader, desc=f"epoch{epoch + 1}_confidence")):
            corrupted_batch, gt_batch = data_batch
            corrupted_batch = corrupted_batch.to(device)
            gt_batch = gt_batch.to(device)

            optimizer.zero_grad()
            structure, confidence = model(corrupted_batch)
            confidence_target = build_confidence_target(
                structure=structure,
                target=gt_batch,
                alpha=confidence_alpha,
            )
            loss_confidence = F.l1_loss(confidence, confidence_target)
            loss = confidence_loss_weight * loss_confidence

            loss_structure = torch.zeros((), device=device)
            if structure_loss_weight > 0:
                structure_01 = ((structure + 1.0) / 2.0).clamp(0.0, 1.0)
                loss_structure = build_l1_loss(x_t=gt_batch, x_o=structure_01)
                loss_structure = loss_structure + bce(out=structure_01, target=gt_batch)
                loss = loss + structure_loss_weight * loss_structure

            loss.backward()
            optimizer.step()

            loss_values.append(loss.detach().cpu().item())
            if step % cfg["print_freq"] == 0:
                print(
                    "loss_confidence:{:.5f} loss_structure:{:.5f} loss:{:.5f}".format(
                        loss_confidence.detach().cpu().item(),
                        loss_structure.detach().cpu().item(),
                        loss.detach().cpu().item(),
                    )
                )

        checkpoint_path = os.path.join(
            checkpoint_savedir,
            f"spm_confidence_{epoch}.pt",
        )
        torch.save(model.state_dict(), checkpoint_path)
        mean_loss = sum(loss_values) / max(len(loss_values), 1)
        print(f"Saved {checkpoint_path}; mean_loss={mean_loss:.6f}")


if __name__ == "__main__":
    main()
