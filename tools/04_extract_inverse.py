import os
import copy
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

from diffusers import DDIMInverseScheduler, UNet2DConditionModel


class OpenImage_dataset_ipm(Dataset):
    def __init__(self, data_root):
        self.data_root = data_root
        self.case = []
        self.c_vae, self.y_clip, self.z_start_vae, self.mask = [], [], [], []
        for f in os.listdir(os.path.join(data_root, "vae")):
            if not f.endswith(".npy"): continue
            self.case.append(f.split(".")[0])

            z_start_vae_file = os.path.join(os.path.join(data_root, "vae"), f.split(".")[0]+".npy")
            assert os.path.exists(z_start_vae_file)
            self.z_start_vae.append(z_start_vae_file)

            y_clip_file = os.path.join(os.path.join(data_root, "clip"), f.split(".")[0]+".npy")
            assert os.path.exists(y_clip_file)
            self.y_clip.append(y_clip_file)

    def __len__(self):
        return len(self.z_start_vae)

    def __getitem__(self, index):
        return {
            "sample": self.case[index],
            "prompt": torch.tensor(np.load(self.y_clip[index], allow_pickle=True), dtype=torch.float16),
            "latent": torch.tensor(np.load(self.z_start_vae[index], allow_pickle=True), dtype=torch.float16)
        }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=str, default="get-start")
    args = parser.parse_args()

    device = 'cuda'
    dtype = torch.float16

    unet = UNet2DConditionModel.from_pretrained('stabilityai/stable-diffusion-2-1-base', subfolder="unet", use_safetensors=True, torch_dtype=torch.float16)
    unet.to(device)
    scheduler = DDIMInverseScheduler.from_pretrained('stabilityai/stable-diffusion-2-1-base', subfolder='scheduler')
    scheduler.set_timesteps(100)


    data_root = os.path.join("../data/", args.subset)
    save_root = os.path.join(data_root, "inverse")
    os.makedirs(save_root, exist_ok=True)

    dataset = OpenImage_dataset_ipm(data_root)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    for batch in tqdm(dataloader):
        prompt = batch["prompt"].to(device)
        latent = batch["latent"].to(device)[:, :4, :, :] * 0.18215
        bs = latent.shape[0]
        inverse_result = {}
        for t in scheduler.timesteps:
            with torch.no_grad():
                noise_pred = unet(latent, t, encoder_hidden_states=prompt).sample
            latent = scheduler.step(noise_pred, t, latent)

            if t == 791:
                inverse_result["x0_pred"] = copy.deepcopy(latent.pred_original_sample).cpu().numpy()
                alpha_prod_t_prev = scheduler.alphas_cumprod[800]
                pred_noise = (latent.prev_sample - alpha_prod_t_prev.sqrt() * latent.pred_original_sample) / (1 - alpha_prod_t_prev).sqrt()
                inverse_result["noise"] = copy.deepcopy(pred_noise).cpu().numpy()
                break

            latent = latent.prev_sample

        for i in range(latent.shape[0]):
            save_path = os.path.join(save_root, batch["sample"][i]+"_x0-pred.npy")
            np.save(save_path, inverse_result["x0_pred"][i])
            save_path = os.path.join(save_root, batch["sample"][i]+"_noise.npy")
            np.save(save_path, inverse_result["noise"][i])


