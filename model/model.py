import logging
from collections import OrderedDict
import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
from .networks import Conv_bn_block, Res_block
from model_variants.confidence_gating import apply_structure_confidence
logger = logging.getLogger('base')
CONTROL_ADAPTER_UNET_TYPES = {
    'controlnet',
    'controlnet_confidence',
    'controlnet_confidence_learnable',
    'controlnet_nomultiscale',
}
LEARNABLE_CONFIDENCE_UNET_TYPE = 'controlnet_confidence_learnable'


def resolve_rm_resume_paths(load_path):
    """Return generator and optimizer checkpoint paths for an RM resume value."""
    load_path = os.fspath(load_path)
    if load_path.endswith("_gen.pth"):
        prefix = load_path[:-len("_gen.pth")]
        return load_path, f"{prefix}_opt.pth"
    if load_path.endswith("_gen"):
        prefix = load_path[:-len("_gen")]
        return f"{load_path}.pth", f"{prefix}_opt.pth"
    if load_path.endswith(".pth"):
        return load_path, None
    return f"{load_path}_gen.pth", f"{load_path}_opt.pth"


def build_spm(opt):
    spm_type = opt["SPM"].get("type", "default")
    if spm_type == "default":
        return SPM(
            in_channels=opt["SPM"]["in_channels"],
            cum=opt["SPM"]["cum"],
            get_feature_map=opt["SPM"]["feature_map"]
        )
    if spm_type == "multistruct":
        from model_variants.spm_multistruct import MultiStructureSPM

        return MultiStructureSPM(
            in_channels=opt["SPM"]["in_channels"],
            cum=opt["SPM"]["cum"],
            out_channels=opt["SPM"].get("out_channels", 1),
            get_feature_map=opt["SPM"]["feature_map"]
        )
    if spm_type == "confidence":
        from model_variants.spm_confidence import ConfidenceSPM

        return ConfidenceSPM(
            in_channels=opt["SPM"]["in_channels"],
            cum=opt["SPM"]["cum"],
            get_feature_map=opt["SPM"]["feature_map"]
        )
    raise ValueError(f"Unknown SPM.type '{spm_type}'")

# define structure prediction module
class SPM(torch.nn.Module):
    def __init__(self, in_channels, cum, get_feature_map=False):
        super().__init__()
        self.cnum = cum
        self.get_feature_map = get_feature_map
        self.res_block = Res_block(in_channels, self.cnum)  # low-level visual features are extracted
        self._conv1_1 = Conv_bn_block(in_channels=in_channels, out_channels=self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv1_2 = Conv_bn_block(in_channels=self.cnum, out_channels=self.cnum, kernel_size=3, stride=1,  padding=2, dilation=2)
        self._pool1 = torch.nn.Conv2d(in_channels = self.cnum, out_channels = 2 * self.cnum, kernel_size = 3, stride = 2, padding = 1)
        # ---------------------------
        self._conv2_1 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)

        self._conv2_2 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)
        self._pool2 = torch.nn.Conv2d(in_channels=2 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=2,
                                      padding=1)
        # ---------------------------
        self._conv3_1 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)

        self._conv3_2 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)
        self._pool3 = torch.nn.Conv2d(in_channels=4 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=2,
                                      padding=1)
        # ---------------------------
        # Upsampling decoding phase
        self._conv4_1 = Conv_bn_block(in_channels=8 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)

        self._conv4_2 = Conv_bn_block(in_channels=8 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)
        self._deconv1 = torch.nn.ConvTranspose2d(8 * self.cnum, 4 * self.cnum, kernel_size=2, stride=2)
        self._bn1 = torch.nn.BatchNorm2d(4 * self.cnum)
        # ---------------------------
        self._conv5_1 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)

        self._conv5_2 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)
        self._deconv2 = torch.nn.ConvTranspose2d(4 * self.cnum, 2 * self.cnum, kernel_size=2, stride=2)
        self._bn2 = torch.nn.BatchNorm2d(2 * self.cnum)

        # ---------------------------
        self._conv6_1 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3,
                                      stride=1,  padding=2, dilation=2)

        self._conv6_2 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1,
                                      padding=2, dilation=2)

        self._deconv3 = torch.nn.ConvTranspose2d(2 * self.cnum, self.cnum, kernel_size=2, stride=2)
        self._bn3 = torch.nn.BatchNorm2d(self.cnum)
        # ----------------
        self._conv7 = torch.nn.Conv2d(in_channels=self.cnum,out_channels=1,  kernel_size=3, stride=1,
                                      padding=1)

    def forward(self, x, return_decoder=False):
        x = self.res_block(x)
        x = self._conv1_1(x)  # [16,32,64,256]
        x = self._conv1_2(x)  # [16,32,64,256]
        f1 = x

        x = torch.nn.functional.elu(self._pool1(x), alpha=1.0)  # [16,64,32,128]
        x = self._conv2_1(x)  # [16,64,32,128]
        x = self._conv2_2(x)
        f2 = x  # [16,64,32,128]

        x = torch.nn.functional.elu(self._pool2(x), alpha=1.0)
        x = self._conv3_1(x)  # [16,128,16,64]
        x = self._conv3_2(x)

        f3 = x  # [16,128,16,64]
        x = torch.nn.functional.elu(self._pool3(x), alpha=1.0)
        x = self._conv4_1(x)
        x = self._conv4_2(x)
        f4 = x # [16,256,8,32]

        x = self._deconv1(x)
        x = torch.add(x, f3)  # skip connection
        x = torch.nn.functional.elu(self._bn1(x), alpha=1.0)
        x = self._conv5_1(x)
        x = self._conv5_2(x)
        x = self._deconv2(x)
        x = torch.add(x, f2)  # skip connection
        x = torch.nn.functional.elu(self._bn2(x), alpha=1.0)  # [16,32,64,256]
        x = self._conv6_1(x)
        x = self._conv6_2(x)
        x = self._deconv3(x)
        x = torch.add(x, f1)  #
        x = torch.nn.functional.elu(self._bn3(x), alpha=1.0)

        decoder = x
        x = torch.tanh(self._conv7(x)) # [batch,1,64,256]

        if return_decoder:
            return x, [f1, f2, f3, f4], decoder

        if self.get_feature_map:
            return x, [f1, f2, f3, f4]
        else:
            return x

    def load_network(self, opt):
        if opt["SPM"]["resume_state"] is not None:
            map_location = next(self.parameters()).device
            state_dict = torch.load(
                opt["SPM"]["resume_state"],
                map_location=map_location,
                weights_only=False,
            )
            self.load_state_dict(state_dict, strict=False)

# using DDPM as Reconstruction module
class DDPM(BaseModel):
    def __init__(self, opt):
        # opt['gpu_ids'] = gpu_ids
        # opt["distributed"] = distributed
        super(DDPM, self).__init__(opt)
        # define network and load pretrained models
        self.netG = self.set_device(networks.define_G(opt))#通过opt配置输入生成器并放到device上去
        self.schedule_phase = None
        self.set_T(opt['model']['diffusion']['sampling_timesteps'])
        # set loss and load resume state
        self.set_loss()
        self.set_new_noise_schedule(
            opt['model']['beta_schedule']['train'], schedule_phase='train')
        if self.opt['phase'] == 'train':#训练阶段
            self.netG.train()#在networks.py中netG是一个Gaussian diffusion模型，该模型是nn.Module的子类
            # find the parameters to optimize
            unet_opt = opt['model'].get('unet', {})
            if unet_opt.get('type', 'default') in CONTROL_ADAPTER_UNET_TYPES and unet_opt.get('trainable') == 'adapters':
                unet_type = unet_opt.get('type', 'default')
                adapter_params = []
                confidence_strength_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False
                    if 'control_adapters' in k or 'mid_adapter' in k:
                        v.requires_grad = True
                        adapter_params.append(v)
                    elif (
                        unet_type == LEARNABLE_CONFIDENCE_UNET_TYPE
                        and 'confidence_gate.strength_logit' in k
                    ):
                        v.requires_grad = True
                        confidence_strength_params.append(v)
                if not adapter_params:
                    raise RuntimeError("No ControlNet adapter parameters were found to optimize.")
                if (
                    unet_type == LEARNABLE_CONFIDENCE_UNET_TYPE
                    and not confidence_strength_params
                ):
                    raise RuntimeError(
                        "No learnable confidence strength parameter was found "
                        "to optimize."
                    )
                optim_params = adapter_params
                if confidence_strength_params:
                    strength_lr = opt['train']['optimizer'].get(
                        'confidence_strength_lr',
                        opt['train']['optimizer']['lr'],
                    )
                    optim_params = [
                        {'params': adapter_params},
                        {
                            'params': confidence_strength_params,
                            'lr': strength_lr,
                            'weight_decay': 0.0,
                        },
                    ]
                    logger.info(
                        'Training %d ControlNet adapter tensors and %d '
                        'confidence-strength tensors (strength_lr=%g).',
                        len(adapter_params),
                        len(confidence_strength_params),
                        strength_lr,
                    )
                else:
                    logger.info(
                        'Training ControlNet zero adapters only: %d tensors.',
                        len(adapter_params),
                    )
            elif (
                unet_opt.get('type', 'default') in CONTROL_ADAPTER_UNET_TYPES
                and unet_opt.get('trainable') == 'full'
                and (
                    'adapter_lr' in opt['train']['optimizer']
                    or 'backbone_lr' in opt['train']['optimizer']
                )
            ):
                optimizer_opt = opt['train']['optimizer']
                default_lr = optimizer_opt['lr']
                adapter_lr = optimizer_opt.get('adapter_lr', default_lr)
                backbone_lr = optimizer_opt.get('backbone_lr', default_lr)
                adapter_params = []
                backbone_params = []
                for name, param in self.netG.named_parameters():
                    param.requires_grad = True
                    if (
                        'control_adapters' in name
                        or 'mid_adapter' in name
                        or 'confidence_gate.strength_logit' in name
                    ):
                        adapter_params.append(param)
                    else:
                        backbone_params.append(param)
                if not adapter_params:
                    raise RuntimeError(
                        "No ControlNet adapter parameters were found for "
                        "two-tier full-parameter training."
                    )
                if not backbone_params:
                    raise RuntimeError(
                        "No RM backbone parameters were found for "
                        "two-tier full-parameter training."
                    )
                optim_params = [
                    {'params': adapter_params, 'lr': adapter_lr},
                    {'params': backbone_params, 'lr': backbone_lr},
                ]
                logger.info(
                    'Training full RM with two-tier learning rates: '
                    '%d adapter tensors (lr=%g), %d backbone tensors (lr=%g).',
                    len(adapter_params),
                    adapter_lr,
                    len(backbone_params),
                    backbone_lr,
                )
            elif opt['model']['finetune_norm']:#如果finetune_norm为true则优化transformer的参数
                optim_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False
                    if k.find('transformer') >= 0:
                        v.requires_grad = True
                        v.data.zero_()
                        optim_params.append(v)
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(k))
            else:
                optim_params = list(self.netG.parameters())#优化所有参数

            self.optG = torch.optim.Adam(#使用Adam优化器
                optim_params, lr=opt['train']["optimizer"]["lr"])
            self.log_dict = OrderedDict()#用来记录训练日志
        self.print_network()

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self):
        self.optG.zero_grad()  #
        l_pix = self.netG(self.data)  # 扩散模型
        # need to average in multi-gpu
        b, c, h, w = self.data['gt'].shape  # 优化参数 应该是output(HR)的shape
        l_pix = l_pix.sum() / int(b * c * h * w)
        l_pix.backward()  # 反向传播
        self.optG.step()  # 参数更新

        # set log
        self.log_dict['l_pix'] = l_pix.item()  # 更新日志

    # 逆扩散过程
    def set_T(self,step):
        self.netG.sampling_timesteps=step

   #逆扩散过程
    def test(self, continous=False):
        self.netG.eval()
        if isinstance(self.netG, nn.DataParallel):
            self.Output = self.Reconstruction_Parallel()
        else:
            self.Output = self.Reconstruction()
        return self.Output

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.Output = self.netG.module.sample(batch_size, continous)
            else:
                self.Output = self.netG.sample(batch_size, continous)
        self.netG.train()
        return self.Output


    def Reconstruction(self):
        if isinstance(self.data, dict) and "condition" in self.data:
            return self.netG.super_resolution(
                self.data["condition"],
                control_feats=self.data.get("control_feats"),
                control_confidence=self.data.get("control_confidence"),
            )
        return self.netG.super_resolution(self.data)

    # Use.module for multiple Gpus to access the actual model
    def Reconstruction_Parallel(self):
        if isinstance(self.data, dict) and "condition" in self.data:
            return self.netG.module.super_resolution(
                self.data["condition"],
                control_feats=self.data.get("control_feats"),
                control_confidence=self.data.get("control_confidence"),
            )
        return self.netG.module.super_resolution(self.data)

    def set_loss(self):
        if isinstance(self.netG, nn.DataParallel):
            self.netG.module.set_loss(self.device)
        else:
            self.netG.set_loss(self.device)

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase#更改阶段
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(
                    schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        return self.log_dict


    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)

        logger.info(
            'Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
        logger.info(s)

    def save_network(self, save_dir,epoch, iter_step):
        save_optimizer = self.opt.get('train', {}).get('save_optimizer', True)
        if not isinstance(save_optimizer, bool):
            raise TypeError(
                'train.save_optimizer must be a boolean (true or false), '
                f'got {save_optimizer!r}.'
            )

        gen_path = os.path.join(
            save_dir, 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        opt_path = os.path.join(
            save_dir, 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        # gen
        network = self.netG
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        state_dict = network.state_dict()
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, gen_path)
        if save_optimizer:
            opt_state = {
                'epoch': epoch,
                'iter': iter_step,
                'scheduler': None,
                'optimizer': self.optG.state_dict(),
            }
            torch.save(opt_state, opt_path)
            logger.info(
                'Saved model in [%s] and optimizer in [%s].',
                gen_path,
                opt_path,
            )
        else:
            if os.path.exists(opt_path):
                logger.warning(
                    'Skipped optimizer checkpoint because '
                    'train.save_optimizer=false; an existing file was left '
                    'unchanged at [%s].',
                    opt_path,
                )
            else:
                logger.info(
                    'Saved model in [%s]; skipped optimizer checkpoint '
                    'because train.save_optimizer=false.',
                    gen_path,
                )

    def load_network(self, logger=None):
        load_path = self.opt['path']['resume_state']
        if load_path is not None:
            gen_path, opt_path = resolve_rm_resume_paths(load_path)
            if logger is not None:
                logger.info(
                    'Loading pretrained model for G [{:s}] ...'.format(gen_path))
            # gen
            network = self.netG
            if isinstance(self.netG, nn.DataParallel):
                network = network.module
            strict_load = (
                not self.opt['model']['finetune_norm']
                and self.opt['model']['unet'].get('type', 'default') == 'default'
            )
            load_result = network.load_state_dict(torch.load(
                gen_path, map_location=self.device, weights_only=False), strict=strict_load)
            if logger is not None and not strict_load:
                logger.info(
                    'Loaded G with non-strict state_dict: missing=%d, unexpected=%d',
                    len(load_result.missing_keys),
                    len(load_result.unexpected_keys),
                )
            load_optimizer = self.opt['path'].get('resume_optimizer', strict_load)
            if self.opt['phase'] == 'train' and load_optimizer:
                if opt_path is None:
                    if logger is not None:
                        logger.info(
                            'Skipped optimizer state because resume_state points '
                            'to an exact .pth file without a matching _opt.pth convention.'
                        )
                    return
                # optimizer
                opt = torch.load(opt_path, map_location=self.device, weights_only=False)
                self.optG.load_state_dict(opt['optimizer'])
                self.begin_step = opt['iter']
                self.begin_epoch = opt['epoch']
            elif logger is not None and self.opt['phase'] == 'train' and not strict_load:
                logger.info(
                    'Skipped optimizer state because this is a non-strict model load. '
                    'Set path.resume_optimizer: true only when resuming a matching variant checkpoint.'
                )


# define build model framework of GSDM
class GSDM(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()

        # Configuring SPM
        self.opt = opt
        self.device = torch.device(
            'cuda' if opt['gpu_ids'] is not None else 'cpu')
        self.SPM = build_spm(opt).to(self.device)


        # Configuring RM
        opt["RM"]["gpu_ids"] = opt["gpu_ids"]
        opt["RM"]['distributed'] = opt['distributed']
        self.RM = DDPM(opt["RM"])
        if opt["phase"] == 'val':
            self.RM.set_new_noise_schedule(opt["RM"]['model']['beta_schedule']['val'], schedule_phase='val')

    # prepare data for RM
    def split_spm_output(self, spm_output):
        if isinstance(spm_output, tuple):
            if len(spm_output) == 3:
                sp, control_feats, confidence = spm_output
                return sp, control_feats, confidence
            sp, auxiliary = spm_output
            if self.opt["SPM"].get("type", "default") == "confidence":
                return sp, None, auxiliary
            return sp, auxiliary, None
        return spm_output, None, None

    def prepare_data(self, input, sp, control_feats=None, control_confidence=None):
        # input : [0,1] scaled to [-1,1]
        ret_x = input*2-1
        sp = apply_structure_confidence(
            sp,
            control_confidence,
            self.opt["RM"].get("confidence"),
        )
        expected_condition_channels = self.opt["RM"]["model"]["unet"]["in_channel"] - 3
        expected_structure_channels = expected_condition_channels - ret_x.shape[1]
        if expected_structure_channels <= 0:
            raise ValueError(
                "RM.model.unet.in_channel must leave room for corrupted image "
                "channels and noisy image channels."
            )
        if sp.shape[1] == 1 and expected_structure_channels > 1:
            sp = sp.repeat_interleave(expected_structure_channels, dim=1)
        elif sp.shape[1] < expected_structure_channels:
            repeat_count = (expected_structure_channels + sp.shape[1] - 1) // sp.shape[1]
            sp = sp.repeat(1, repeat_count, 1, 1)[:, :expected_structure_channels]
        elif sp.shape[1] > expected_structure_channels:
            sp = sp[:, :expected_structure_channels]
        rm_input = torch.cat((ret_x, sp), dim=1)
        if control_feats is not None:
            return {
                "condition": rm_input,
                "control_feats": control_feats,
                "control_confidence": control_confidence,
            }
        return rm_input

    def feed_data(self,my_data):
        return my_data.to(self.device)

    def inference(self, x):
        """Restore a batch with the configured structure/confidence path."""
        x = self.feed_data(x)
        with torch.no_grad():
            self.SPM.eval()
            sp, control_feats, confidence = self.split_spm_output(self.SPM(x))
            rm_input = self.prepare_data(
                input=x,
                sp=sp,
                control_feats=control_feats,
                control_confidence=confidence,
            )
            self.RM.feed_data(rm_input)
            return {"SPM": sp, "RM":self.RM.test()}

    def load_network(self, logger=None):
        # load checkpoint
        if logger is None:
            import logging
            logger = logging.getLogger('GSDM')
        self.SPM.load_network(self.opt)
        self.RM.load_network(logger=logger)
