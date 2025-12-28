import numpy as np

import torch
import torch.nn as nn
import copy
import pytorch_lightning as pl

from einops import repeat

from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddpm import DDPM
from ldm.modules.diffusionmodules.util import conv_nd
from ldm.modules.diffusionmodules.openaimodel import TimestepEmbedSequential


def manual_init(module, init_policy: dict):
    for n, p in module.named_parameters():
        for k, v in init_policy.items():
            if k in n: p.detach().fill_(v)
    return module



class RewordModel(DDPM):
    def __init__(self, control_stage_config=None, control_ckpt_path=None, *args, **kwargs):
        # 这里已经加载了 ckpt
        # 注意 self.model 是 DiffusionWrapper 类, 这个类把 Unet 包裹了一层，重写了一个多态的 forward，我们用不上，纯烦
        # 我们直接调用 Unet，用 self.model.diffusion_model
        super(RewordModel, self).__init__(*args, **kwargs)
        if control_stage_config is not None:
            self.control_model = instantiate_from_config(control_stage_config)
            self.load_control_model(control_ckpt_path) # 验证过，可以顺利加载
        else:
            self.control_model = None

        self.eta = 0.0  # 这个参数控制多步采样时的噪声强度，我们已经有了 x_t 的采样噪声，就不要 eta 了
        sigmas = self.eta * torch.sqrt(
            (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod) * (
                        1 - self.alphas_cumprod / self.alphas_cumprod_prev))
        self.register_buffer('sigmas', sigmas)

    def load_control_model(self, path):
        sd = torch.load(path, map_location="cpu")
        if "state_dict" in list(sd.keys()):
            sd = sd["state_dict"]
        keys = list(sd.keys())
        from collections import OrderedDict
        new_state_dict= OrderedDict({})
        for k in keys:
            if k.startswith("control_model."):
                new_state_dict[k.replace("control_model.", "")] = sd[k]
        missing, unexpected = self.control_model.load_state_dict(new_state_dict, strict=True)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys:\n {missing}")
        if len(unexpected) > 0:
            print(f"\nUnexpected Keys:\n {unexpected}")


    def forward(self, z_t, t, pmt, ctrl):
        if ctrl is None:
            pred_noise = self.model.diffusion_model(x=z_t, timesteps=t, context=pmt)
        else:
            ctrl_signal = self.control_model(x=z_t, hint=ctrl, timesteps=t, context=pmt)  # 验证通过
            pred_noise = self.model.diffusion_model(x=z_t, timesteps=t, context=pmt, control=ctrl_signal)  # 验证通过
        return pred_noise


    def apply_model(self, z_t, t, pmt, ctrl):
        return self.forward(z_t, t, pmt, ctrl)


class UNet_policy(pl.LightningModule):
    # 仿照 SD-Inpainting, 通过 concat 新加四个输入通道
    def __init__(self, unet_config, ckpt_path=None):
        super(UNet_policy, self).__init__()
        self.ckpt_path = ckpt_path
        self.model = instantiate_from_config(unet_config)

        if self.ckpt_path is not None:
            if "SD_ckpt" in ckpt_path:
                self.init_from_ckpt(ckpt_path)

        self.modify_model_input_layer()

        if self.ckpt_path is not None:
            if "IPM_ckpt" in ckpt_path:
                self.init_from_ckpt(ckpt_path)

        self.make_schedule()
        torch.manual_seed(2025)
        self.register_buffer('noise', torch.randn([4, 64, 64], dtype=torch.float32))

    def make_schedule(self):
        betas = make_beta_schedule("linear", 1000, linear_start=0.00085, linear_end=0.0120, cosine_s=8e-3)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.tensor(np.sqrt(1. / alphas_cumprod), dtype=torch.float32))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.tensor(np.sqrt(1. / alphas_cumprod - 1), dtype=torch.float32))

    def init_from_ckpt(self, path):
        sd = torch.load(path, map_location="cpu")
        if "state_dict" in list(sd.keys()):
            sd = sd["state_dict"]
        keys = list(sd.keys())
        from collections import OrderedDict
        new_state_dict= OrderedDict({})

        if "SD_ckpt" in path:
            for k in keys:
                if k.startswith("model.diffusion_model."):
                    new_state_dict[k.replace("model.diffusion_model.", "model.")] = sd[k]

        elif "IPM_ckpt" in path:
            for k in keys:
                if k.startswith("policy_model.model."):
                    new_state_dict[k.replace("policy_model.model.", "model.")] = sd[k]

        missing, unexpected = self.load_state_dict(new_state_dict, strict=True)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys:\n {missing}")
        if len(unexpected) > 0:
            print(f"\nUnexpected Keys:\n {unexpected}")

    def modify_model_input_layer(self):
        old_input_layer = self.model.input_blocks[0]
        old_weight = copy.copy(old_input_layer[0].weight)
        old_bias =copy.copy(old_input_layer[0].bias)

        new_input_layer = TimestepEmbedSequential(
            conv_nd(2, self.model.in_channels * 2, self.model.model_channels, 3, padding=1)
        )
        new_input_layer[0].weight = nn.Parameter(torch.cat([old_weight, torch.zeros_like(old_weight)], dim=1))
        new_input_layer[0].bias = nn.Parameter(old_bias)

        self.model.input_blocks[0] = new_input_layer

    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def forward(self, ctrl, pmt):
        noise = repeat(self.noise, 'c h w -> b c h w', b=ctrl.shape[0])
        t = torch.ones(ctrl.shape[0], dtype=torch.long).to(ctrl.device)
        t *= 999
        eps = self.model(torch.concat([noise, ctrl], dim=1), timesteps=t, context=pmt)
        return self.predict_start_from_noise(noise, t, eps)

