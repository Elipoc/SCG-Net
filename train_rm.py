import os
import torch
import random
from model.model import DDPM, SPM
import argparse
import logging
import numpy as np
from tqdm import tqdm
import util
import warnings
import yaml
warnings.filterwarnings("ignore")

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Load yaml file
def load_yaml(args):
    with open(args.config, 'r') as f:
        opt = yaml.load(f, Loader=yaml.FullLoader)  # 读取yaml文件
    opt["phase"] = args.phase
    if args.seed is not None:
        opt["seed"] = args.seed
    if args.gpu_ids is not None:
        opt["gpu_ids"] = args.gpu_ids
    if args.experiment_name is not None:
        opt["experiment_name"] = args.experiment_name
    if args.n_iter is not None:
        opt["train"]["n_iter"] = args.n_iter
    if args.save_checkpoint_freq is not None:
        opt["train"]["save_checkpoint_freq"] = args.save_checkpoint_freq
    gpu_list = ','.join(str(x) for x in opt['gpu_ids'])
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
    if len(opt['gpu_ids']) > 1:
        opt['distributed'] = True
    else:
        opt['distributed'] = False
    return opt


def adapt_structure_channels(structure, corrupted, opt):
    expected_condition_channels = opt["model"]["unet"]["in_channel"] - 3
    expected_structure_channels = expected_condition_channels - corrupted.shape[1]
    if expected_structure_channels <= 0:
        raise ValueError(
            "model.unet.in_channel must leave room for corrupted image "
            "channels and noisy image channels."
        )
    if structure.shape[1] == 1 and expected_structure_channels > 1:
        return structure.repeat_interleave(expected_structure_channels, dim=1)
    if structure.shape[1] < expected_structure_channels:
        repeat_count = (expected_structure_channels + structure.shape[1] - 1) // structure.shape[1]
        return structure.repeat(1, repeat_count, 1, 1)[:, :expected_structure_channels]
    if structure.shape[1] > expected_structure_channels:
        return structure[:, :expected_structure_channels]
    return structure


def split_spm_output(spm_output):
    if isinstance(spm_output, tuple):
        structure, control_feats = spm_output
        return structure, control_feats
    return spm_output, None


def resolve_rm_dir_suffix(opt):
    if "rm_dir_suffix" in opt and opt["rm_dir_suffix"] is not None:
        return str(opt["rm_dir_suffix"])
    unet_type = opt["model"]["unet"].get("type", "default")
    if unet_type == "controlnet":
        return "_controlnet"
    if unet_type == "controlnet_nomultiscale":
        return "_controlnet_nomultiscale"
    return ""


def main():
    parser = argparse.ArgumentParser(description='train')
    parser.add_argument('--config', type=str, default='config/train_rm.yaml',
                        help='yaml file for configuration')
    parser.add_argument( '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override the YAML random seed (default: 1234).')
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=None,
                        help='Override YAML gpu_ids.')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='Override YAML experiment_name to isolate outputs.')
    parser.add_argument('--n_iter', type=int, default=None,
                        help='Override train.n_iter.')
    parser.add_argument('--save_checkpoint_freq', type=int, default=None,
                        help='Override train.save_checkpoint_freq.')
    # parse configs
    args = parser.parse_args()
    opt = load_yaml(args)
    seed = int(opt.get("seed", 1234))
    set_seed(seed)

    # Set log output
    logger = logging.getLogger('RM')
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(name)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.info('Random seed: %d', seed)

    # construct train_dataloader
    train_set = util.rm_train_dataset(corrupted_dir=opt["train_dataset"]["corrupted_dir"],
                                gt_dir=opt["train_dataset"]["gt_dir"],
                          data_shape=opt["train_dataset"]["resolution"])
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=opt["train_dataset"]["batch_size"],
                                             shuffle=opt["train_dataset"]["use_shuffle"],
                                             num_workers=opt["train_dataset"]["num_workers"], pin_memory=True)

    experiment_name = opt.get("experiment_name")
    log_root = os.path.join(opt["path"]["log"], opt["train_dataset"]["dataset_name"])
    if experiment_name:
        log_root = os.path.join(log_root, experiment_name)
    rm_dir_suffix = resolve_rm_dir_suffix(opt)
    ckpt_path = os.path.join(log_root, f"rm_checkpoints{rm_dir_suffix}")
    os.makedirs(ckpt_path, exist_ok=True)
    logger.info('Initial Dataset Finished')

    # model

    my_model = DDPM(opt)
    my_model.load_network(logger=logger)
    logger.info('Loading RM_model Finished')

    use_control_feats = opt["model"]["unet"].get("type", "default") == "controlnet"
    spm = SPM(in_channels=3, cum=opt["SPM_cum"], get_feature_map=use_control_feats)
    state_dict = torch.load(opt["path"]["SPM_pretrain"], weights_only=False)
    spm.load_state_dict(state_dict)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spm = spm.to(device)
    spm.eval()
    logger.info('Loading pretrain SPM_model Finished')

    current_step = getattr(my_model,"begin_step",0)
    current_epoch = getattr(my_model,"begin_epoch",0)
    n_iter = opt['train']['n_iter']

    # start training
    while current_step < n_iter:
        for train_data in tqdm(train_loader, desc=f"epoch:{current_epoch}, starting_step: {current_step}"):
            current_step += 1
            if current_step > n_iter:
                break
            # get predict_structure_map
            pre_structure, control_feats = split_spm_output(
                spm(((train_data["corrupted"]+1)/2).to(device))
            )  # scale to [0,1] for spm
            train_data["structure"] = adapt_structure_channels(pre_structure, train_data["corrupted"], opt)
            if control_feats is not None:
                train_data["control_feats"] = control_feats
            my_model.feed_data(train_data)
            my_model.optimize_parameters()
            # log
            if current_step % opt['train']['print_freq'] == 0:
                logs = my_model.get_current_log()
                message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                    current_epoch, current_step)
                for k, v in logs.items():
                    message += '{:s}: {:.4e} '.format(k, v)
                logger.info(message)
            if current_step % opt['train']['save_checkpoint_freq'] == 0:
                logger.info('Saving checkpoint.')
                my_model.save_network(save_dir=ckpt_path,epoch=current_epoch,iter_step= current_step)
        current_epoch += 1


if __name__ == '__main__':
    main()
