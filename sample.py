import os
import cv2
import numpy as np

from omegaconf import OmegaConf

import pytorch_lightning as pl

import torch
from torch.utils.data import Dataset, DataLoader

from ldm.util import instantiate_from_config

from ipm.datasets import load_and_pad


class Single_Image_Dataset(Dataset):
    def __init__(self, img_path, mask_path, prompt, sample_num=1, save_path="./sample_log"):
        self.controls = [img_path] * sample_num
        self.masks = [mask_path] * sample_num
        self.prompts = ["8k, photorealistic, "+ prompt] * sample_num
        self.neg_prompts = ["semi-realistic, cgi, 3d, render, sketch, cartoon, drawing, anime, text, close up, cropped, out of frame, worst quality, low quality, jpeg artifacts"] * sample_num
        self.pmt_blank = torch.tensor(np.load("./asset/pmt_blank.npy", allow_pickle=True))
        self.sample_num = sample_num
        self.save_path = save_path

    def __len__(self):
        return self.sample_num

    def __getitem__(self, idx):
        batch = {"pmt": self.prompts[idx], "pmt_blank": self.pmt_blank}

        img_file = self.controls[idx]
        mask_file = self.masks[idx]
        mask = load_and_pad(mask_file)

        latent_mask = cv2.resize(mask, (64, 64))
        latent_mask = latent_mask[:, :, 0][np.newaxis, ...]
        latent_mask = np.repeat(latent_mask, 4, axis=0)

        mask = np.transpose(mask, (2, 0, 1))
        img = load_and_pad(img_file)
        img = np.transpose(img, (2, 0, 1))

        ctrl_img = torch.tensor((img * mask) * 2 - 1)
        batch.update({"ctrl": ctrl_img, "mask": mask, "latent_mask": latent_mask,
                      "save_path": os.path.join(self.save_path, f"sample_{idx}.png")})

        return batch


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, default="./examples/image/car.jpg")
    parser.add_argument("--mask_path", type=str, default="./examples/mask/car.png")
    parser.add_argument("--prompt", type=str, default="A car is parked on a quiet road, with the rising sun illuminating the distant mountain range in the background.")
    parser.add_argument("--sample_num", type=int, default=4)
    parser.add_argument("--save_path", type=str, default="./sample_log")
    args = parser.parse_args()

    dataset = Single_Image_Dataset(img_path=args.image_path, mask_path=args.mask_path,
                                   prompt=args.prompt, sample_num=args.sample_num, save_path=args.save_path)
    dataloader = DataLoader(dataset, pin_memory=True, num_workers=1, batch_size=1, persistent_workers=True, shuffle=False)

    config = OmegaConf.load("configs/ipm_sampling.yaml")
    model = instantiate_from_config(config.model)

    trainer = pl.Trainer(gpus=1, precision=32, max_epochs=1)

    trainer.test(model, dataloader)
