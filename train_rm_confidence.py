import argparse
import os

import torch
from tqdm import tqdm

import util
from model.model import DDPM
from model_variants.confidence_gating import apply_structure_confidence
from model_variants.spm_confidence import ConfidenceSPM
from train_rm import (
    adapt_structure_channels,
    load_yaml,
    resolve_rm_dir_suffix,
    set_seed,
)

CONFIDENCE_CONTROL_UNET_TYPES = {
    "controlnet_confidence",
    "controlnet_confidence_learnable",
}


def split_confidence_spm_output(spm_output):
    if not isinstance(spm_output, tuple):
        return spm_output, None, None
    if len(spm_output) == 3:
        structure, control_feats, confidence = spm_output
        return structure, control_feats, confidence
    if len(spm_output) == 2:
        structure, confidence = spm_output
        return structure, None, confidence
    raise ValueError(f"Unsupported ConfidenceSPM output length: {len(spm_output)}")


def get_learnable_confidence_strength(my_model):
    network = my_model.netG
    if isinstance(network, torch.nn.DataParallel):
        network = network.module
    denoise_fn = getattr(network, "denoise_fn", None)
    getter = getattr(denoise_fn, "get_confidence_strength", None)
    return getter() if getter is not None else None


def load_confidence_spm_checkpoint(spm, checkpoint_path, logger):
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if any(key.startswith("base.") or key.startswith("confidence_head.") for key in state_dict):
        load_result = spm.load_state_dict(state_dict, strict=False)
        logger.info(
            "Loaded confidence SPM checkpoint %s: missing=%d unexpected=%d",
            checkpoint_path,
            len(load_result.missing_keys),
            len(load_result.unexpected_keys),
        )
        return
    load_result = spm.load_base_state_dict(state_dict, strict=False)
    logger.warning(
        "Loaded a base SPM checkpoint into ConfidenceSPM; confidence head is random. "
        "Checkpoint=%s missing=%d unexpected=%d",
        checkpoint_path,
        len(load_result.missing_keys),
        len(load_result.unexpected_keys),
    )


def main():
    parser = argparse.ArgumentParser(description="train confidence-gated RM")
    parser.add_argument(
        "--config",
        type=str,
        default="config/adapter_confidence/train_rm_confidence.yaml",
        help="yaml file for configuration",
    )
    parser.add_argument(
        "--phase",
        type=str,
        choices=["train", "val"],
        help="Run either train(training) or val(generation)",
        default="train",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the YAML random seed (default: 1234).",
    )
    parser.add_argument(
        "--gpu_ids",
        type=int,
        nargs="+",
        default=None,
        help="Override YAML gpu_ids.",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Override YAML experiment_name to isolate outputs.",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=None,
        help="Override train.n_iter.",
    )
    parser.add_argument(
        "--save_checkpoint_freq",
        type=int,
        default=None,
        help="Override train.save_checkpoint_freq.",
    )
    args = parser.parse_args()
    opt = load_yaml(args)
    seed = int(opt.get("seed", 1234))
    set_seed(seed)

    import logging

    logger = logging.getLogger("RM_CONFIDENCE")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s %(name)s %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.info("Random seed: %d", seed)

    train_set = util.rm_train_dataset(
        corrupted_dir=opt["train_dataset"]["corrupted_dir"],
        gt_dir=opt["train_dataset"]["gt_dir"],
        data_shape=opt["train_dataset"]["resolution"],
    )
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=opt["train_dataset"]["batch_size"],
        shuffle=opt["train_dataset"]["use_shuffle"],
        num_workers=opt["train_dataset"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    experiment_name = opt.get("experiment_name")
    log_root = os.path.join(opt["path"]["log"], opt["train_dataset"]["dataset_name"])
    if experiment_name:
        log_root = os.path.join(log_root, experiment_name)
    rm_dir_suffix = resolve_rm_dir_suffix(opt)
    ckpt_path = os.path.join(log_root, f"rm_checkpoints{rm_dir_suffix}")
    os.makedirs(ckpt_path, exist_ok=True)
    logger.info("Initial Dataset Finished")

    my_model = DDPM(opt)
    my_model.load_network(logger=logger)
    logger.info("Loading RM_model Finished")

    unet_type = opt["model"]["unet"].get("type", "default")
    if unet_type not in {"default", *CONFIDENCE_CONTROL_UNET_TYPES}:
        raise ValueError(
            "train_rm_confidence.py supports model.unet.type 'default', "
            "'controlnet_confidence', or "
            "'controlnet_confidence_learnable'."
        )
    use_control_features = unet_type in CONFIDENCE_CONTROL_UNET_TYPES
    if not use_control_features and not opt.get("confidence", {}).get(
        "gate_structure", False
    ):
        raise ValueError(
            "The no-ControlNet confidence ablation requires "
            "confidence.gate_structure: true."
        )

    spm = ConfidenceSPM(
        in_channels=3,
        cum=opt["SPM_cum"],
        get_feature_map=use_control_features,
    )
    load_confidence_spm_checkpoint(spm, opt["path"]["SPM_pretrain"], logger)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spm = spm.to(device)
    spm.eval()
    for param in spm.parameters():
        param.requires_grad = False
    logger.info("Loading confidence SPM_model Finished")
    learned_strength = get_learnable_confidence_strength(my_model)
    if learned_strength is not None:
        logger.info(
            "Initial learnable confidence strength: %.6f",
            learned_strength,
        )

    current_step = getattr(my_model, "begin_step", 0)
    current_epoch = getattr(my_model, "begin_epoch", 0)
    n_iter = opt["train"]["n_iter"]

    while current_step < n_iter:
        for train_data in tqdm(train_loader, desc=f"epoch:{current_epoch}, starting_step: {current_step}"):
            current_step += 1
            if current_step > n_iter:
                break

            with torch.no_grad():
                pre_structure, control_feats, confidence = split_confidence_spm_output(
                    spm(((train_data["corrupted"] + 1) / 2).to(device))
                )
                pre_structure = apply_structure_confidence(
                    pre_structure, confidence, opt.get("confidence")
                )

            train_data["structure"] = adapt_structure_channels(pre_structure, train_data["corrupted"], opt)
            if use_control_features:
                train_data["control_feats"] = control_feats
                train_data["control_confidence"] = confidence

            my_model.feed_data(train_data)
            my_model.optimize_parameters()

            if current_step % opt["train"]["print_freq"] == 0:
                logs = my_model.get_current_log()
                message = "<epoch:{:3d}, iter:{:8,d}> ".format(current_epoch, current_step)
                for k, v in logs.items():
                    message += "{:s}: {:.4e} ".format(k, v)
                learned_strength = get_learnable_confidence_strength(my_model)
                if learned_strength is not None:
                    message += "confidence_strength: {:.6f} ".format(
                        learned_strength
                    )
                logger.info(message)

            if current_step % opt["train"]["save_checkpoint_freq"] == 0:
                logger.info("Saving checkpoint.")
                my_model.save_network(save_dir=ckpt_path, epoch=current_epoch, iter_step=current_step)
                learned_strength = get_learnable_confidence_strength(my_model)
                if learned_strength is not None:
                    logger.info(
                        "Checkpoint confidence strength: %.6f",
                        learned_strength,
                    )
        current_epoch += 1


if __name__ == "__main__":
    main()
