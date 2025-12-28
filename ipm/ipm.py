import os
import cv2
import numpy as np
from tqdm import tqdm
from random import randint

import torch
import torch.optim as optim
import pytorch_lightning as pl

from einops import rearrange

from ldm.util import instantiate_from_config
from ldm.models.autoencoder import AutoencoderKL
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.modules.encoders.modules import FrozenOpenCLIPEmbedder
from ipm.ddim_hacked import ddim_sample_step


class IPM(pl.LightningModule):
    def __init__(self, lr, start_t, save_root, vae_ckpt_path, policy_model_config,
                 reward_model_config=None, sample_model_config=None):
        super(IPM, self).__init__()

        self.lr = lr
        self.start_t = start_t
        self.save_root = save_root
        self.scale_factor = 0.18215

        self.policy_model = instantiate_from_config(policy_model_config)

        if reward_model_config is not None:
            self.reward_model = instantiate_from_config(reward_model_config)

        if sample_model_config is not None:
            self.sample_model = instantiate_from_config(sample_model_config)
            self.sampler = DDIMSampler(self.sample_model)
            self.sampler.make_schedule(ddim_num_steps=100)

        self.vae = AutoencoderKL({"double_z": True, "z_channels": 4, "resolution": 256, "in_channels": 3,
                                  "out_ch": 3, "ch": 128, "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2,
                                  "attn_resolutions": [], "dropout": 0.0}, {"target": "torch.nn.Identity"}, embed_dim=4)
        self.vae.init_from_cldm_ckpt(path=vae_ckpt_path)

        self.clip = FrozenOpenCLIPEmbedder()

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.policy_model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=40, eta_min=0.00001)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1}}

    def get_input(self, batch):
        z_start = batch.pop("z_start").float()
        ctrl = batch.pop("ctrl").float()
        pmt = batch.pop("pmt").float()
        inverse_x0_pred = batch.pop("inverse_x0_pred").float()
        inverse_noise = batch.pop("inverse_noise").float()

        ctrl = ctrl[:,:4,:,:]
        inverse_x0_pred = inverse_x0_pred[:, :4, :, :]
        inverse_noise = inverse_noise[:, :4, :, :]

        return z_start, ctrl, pmt, inverse_x0_pred, inverse_noise, batch

    def get_input_sampling(self, batch):
        ctrl = batch.pop("ctrl")
        pmt = batch.pop("pmt")
        with torch.no_grad():
            ctrl = self.encode_first_stage(ctrl).mean
            pmt = self.clip(pmt)
        return ctrl, pmt, batch

    def training_step(self, batch, batch_idx):
        z_start, ctrl, pmt, inverse_x0_pred, inverse_noise, _ = self.get_input(batch)

        policy_pred = self.policy_model(ctrl, pmt)

        loss_dict = {}

        loss_label = torch.nn.functional.mse_loss(inverse_x0_pred, policy_pred)
        loss_dict["loss_label"] = loss_label

        t = torch.full((policy_pred.shape[0],), self.start_t, device=policy_pred.device, dtype=torch.long)
        z_t = self.reward_model.q_sample(policy_pred, t, noise=inverse_noise)

        _t = randint(1, 100)
        timestep_seq = [_t + 100 * x for x in range(9)]
        timestep_seq.reverse()
        m = randint(0, 300)
        timestep_seq = [x for x in timestep_seq if x > m]  # 留下大于 m 的时间步
        timestep_seq = [x for x in timestep_seq if x < self.start_t]  # 留下小于 start_t 的时间步
        timestep_seq = [self.start_t] + timestep_seq
        prev_timestep_seq = timestep_seq[1:] + [0]

        for timestep, prev_timestep in zip(timestep_seq, prev_timestep_seq):
            t = torch.full((z_t.shape[0],), timestep, device=z_t.device, dtype=torch.long)
            with torch.no_grad():
                pred_noise = self.reward_model(z_t, t, pmt, ctrl=ctrl if self.cldm_reward else None)
            pred_z_start = self.reward_model.predict_start_from_noise(z_t, t=t, noise=pred_noise)
            if prev_timestep > 0:
                alpha_cumprod_prev = torch.full((z_t.shape[0], 1, 1, 1),
                                                self.reward_model.alphas_cumprod[prev_timestep],
                                                device=z_t.device)
                sigma = torch.full((z_t.shape[0], 1, 1, 1), self.reward_model.sigmas[timestep],
                                   device=z_t.device)
                dir_z_t = (1. - alpha_cumprod_prev - sigma ** 2).sqrt() * pred_noise
                noise = sigma * torch.randn_like(z_t)
                z_t = alpha_cumprod_prev.sqrt() * pred_z_start + dir_z_t + sigma * noise

        loss_reward = torch.nn.functional.mse_loss(z_start, pred_z_start * self.scale_factor)
        loss_dict["loss_reward"] = loss_reward

        loss = loss_label + loss_reward

        loss_dict["loss"] = loss
        self.log_dict(loss_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        z_start, ctrl, pmt, inverse_x0_pred, _, data_info = self.get_input(batch)  # batch size should be 1 when validating / testing (sampling)
        pred = self.policy_model(ctrl, pmt)

        pred = pred / self.scale_factor
        pred = self.vae.decode(pred)
        pred = torch.clamp((pred + 1.0) / 2.0, min=0.0, max=1.0)

        target = inverse_x0_pred / self.scale_factor
        target = self.vae.decode(target)
        target = torch.clamp((target + 1.0) / 2.0, min=0.0, max=1.0)

        _save_root = os.path.join(self.save_root, "val_results")
        if not os.path.exists(_save_root): os.mkdir(_save_root)

        for idx, (sp, tgt) in enumerate(zip(pred, target)):
            sp = 255. * rearrange(sp.to(torch.float).cpu().numpy(), 'c h w -> h w c')
            sp = sp.astype(np.uint8)
            sp = sp[:,:,[2,1,0]]
            cv2.imwrite(os.path.join(_save_root, "{}_sample.png".format(data_info["case"][0].split(".")[0])), sp)

            tgt = 255. * rearrange(tgt.to(torch.float).cpu().numpy(), 'c h w -> h w c')
            tgt = tgt.astype(np.uint8)
            tgt = tgt[:,:,[2,1,0]]
            cv2.imwrite(os.path.join(_save_root, "{}_target.png".format(data_info["case"][0].split(".")[0])), tgt)

    def test_step(self, batch):
        ctrl, pmt, batch = self.get_input_sampling(batch)  # batch size should be 1 when validating / testing (sampling)

        mean = self.policy_model(ctrl, pmt)
        xigma = torch.randn_like(mean).detach_()
        t = torch.full((mean.shape[0],), self.start_t, device=mean.device, dtype=torch.long)
        z_t = self.sample_model.q_sample(mean, t, noise=xigma)

        steps = list(self.sampler.ddim_timesteps)
        steps.reverse()
        steps = [x for x in steps if x < self.start_t]
        steps = [self.start_t] + steps
        steps_prev = steps[1:] + [0]

        for idx, (step, step_prev) in tqdm(enumerate(zip(steps, steps_prev)), desc="DDIM Sampling"):
            pred_z_start, prev_z_t = ddim_sample_step(z_t, self.sampler, step, step_prev, 7.5,
                                                      pmt, batch["pmt_blank"], ctrl.device, ctrl=ctrl)
            z_t = prev_z_t

        _save_root = os.path.join(self.save_root, "test_results")
        if not os.path.exists(_save_root): os.mkdir(_save_root)

        pred_x_start = self.vae.decode(pred_z_start / self.scale_factor)
        pred_x_start = torch.clamp((pred_x_start + 1.0) / 2.0, min=0.0, max=1.0)

        for sample_idx, sample in enumerate(pred_x_start):
            sample = 255. * rearrange(sample.to(torch.float).cpu().numpy(), 'c h w -> h w c')
            sample = sample[:, :, [2, 1, 0]].astype(np.uint8)
            cv2.imwrite(batch["save_path"][sample_idx], sample)
