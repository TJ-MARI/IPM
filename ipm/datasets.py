import os
import cv2
import numpy as np

import pytorch_lightning as pl

import torch
from torch.utils.data import Dataset, DataLoader


def load_and_crop(file_name):
    img = cv2.imread(file_name)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    width, height = img.shape[1], img.shape[0]
    crop_width = min(width, height)
    crop_height = crop_width
    mid_x, mid_y = int(width / 2), int(height / 2)
    cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
    crop_img = img[mid_y - ch2:mid_y + ch2, mid_x - cw2:mid_x + cw2]

    resize_img = cv2.resize(crop_img, (512, 512))

    return resize_img.astype(np.float32) / 255.0


def load_and_pad(file_name):
    img = cv2.imread(file_name)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    width, height = img.shape[1], img.shape[0]

    t, b, l, r = 0, 0, 0, 0
    if width > height:
        t = int((width - height) / 2)
        b = t
    else:
        l = int((height - width) / 2)
        r = l

    pad_img = cv2.copyMakeBorder(img, t, b, l, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))  #tblr

    resize_img = cv2.resize(pad_img, (512, 512))

    return resize_img.astype(np.float32) / 255.0


def load_mask(file_name):
    img = cv2.imread(file_name)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # center crop
    width, height = img.shape[1], img.shape[0]
    crop_width = min(width, height)
    crop_height = crop_width
    mid_x, mid_y = int(width / 2), int(height / 2)
    cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
    crop_img = img[mid_y - ch2:mid_y + ch2, mid_x - cw2:mid_x + cw2]

    # resize & scale
    resize_img = cv2.resize(crop_img, (64, 64))
    resize_img = resize_img.astype(np.float32) / 255.0
    resize_img = resize_img[:,:,0][np.newaxis,...]
    resize_img = np.repeat(resize_img, 4, axis=0)

    return resize_img


def load_img(file_name):
    img = cv2.imread(file_name)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # center crop
    width, height = img.shape[1], img.shape[0]
    crop_width = min(width, height)
    crop_height = crop_width
    mid_x, mid_y = int(width / 2), int(height / 2)
    cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
    crop_img = img[mid_y - ch2:mid_y + ch2, mid_x - cw2:mid_x + cw2]

    # resize & scale
    resize_img = cv2.resize(crop_img, (512, 512))
    resize_img = resize_img.astype(np.float32) / 255.0
    resize_img = np.transpose(resize_img, (2,0,1))

    return resize_img


class OpenImage_dataset_IPM(Dataset):
    def __init__(self, data_root, subsets=["get_start"], mode="train"):
        assert mode in ["train", "val"]
        self.data_root = data_root
        self.mode = mode
        self.case = []
        self.c_vae, self.z_start_vae, self.y_clip, self.inverse_x0_pred, self.inverse_noise = [], [], [], [], []
        for sub in subsets:
            for f in os.listdir(os.path.join(data_root, sub, "ctrl-vae")):
                if not f.endswith(".npy"): continue
                self.case.append(f.split(".")[0])

                c_vae_file = os.path.join(os.path.join(data_root, sub, "ctrl-vae"), f)
                assert os.path.exists(c_vae_file)
                self.c_vae.append(c_vae_file)

                z_start_vae_file = os.path.join(os.path.join(data_root, sub, "vae"), f.split("_")[0] + ".npy")
                assert os.path.exists(z_start_vae_file)
                self.z_start_vae.append(z_start_vae_file)

                y_clip_file = os.path.join(os.path.join(data_root, sub, "clip"), f.split("_")[0]+".npy")
                assert os.path.exists(y_clip_file)
                self.y_clip.append(y_clip_file)

                inverse_x0_pred_file = os.path.join(os.path.join(data_root, sub, "inverse"), f.split("_")[0]+"_x0-pred.npy")
                assert os.path.exists(inverse_x0_pred_file)
                self.inverse_x0_pred.append(inverse_x0_pred_file)

                inverse_noise_file = os.path.join(os.path.join(data_root, sub, "inverse"), f.split("_")[0]+"_noise.npy")
                assert os.path.exists(inverse_noise_file)
                self.inverse_noise.append(inverse_noise_file)

        if self.mode == "train":
            self.keep = int(0.98 * len(self.c_vae))
            self.case = self.case[:self.keep]
            self.c_vae = self.c_vae[:self.keep]
            self.y_clip = self.y_clip[:self.keep]
            self.inverse_x0_pred = self.inverse_x0_pred[:self.keep]
            self.inverse_noise = self.inverse_noise[:self.keep]

        elif self.mode in ["val"]:
            self.keep = 16
            self.case = self.case[-self.keep:]
            self.c_vae = self.c_vae[-self.keep:]
            self.z_start_vae = self.z_start_vae[-self.keep:]
            self.y_clip = self.y_clip[-self.keep:]
            self.inverse_x0_pred = self.inverse_x0_pred[-self.keep:]
            self.inverse_noise = self.inverse_noise[-self.keep:]

    def __len__(self):
        return len(self.c_vae)

    def __getitem__(self, index):
        data_info = {
            "z_start": torch.tensor(np.load(self.z_start_vae[index], allow_pickle=True)),
            "ctrl": torch.tensor(np.load(self.c_vae[index], allow_pickle=True)),
            "pmt": torch.tensor(np.load(self.y_clip[index], allow_pickle=True)),
            "inverse_x0_pred": torch.tensor(np.load(self.inverse_x0_pred[index], allow_pickle=True)),
            "inverse_noise": torch.tensor(np.load(self.inverse_noise[index], allow_pickle=True)),
        }

        if self.mode in ["val"]:
            data_info.update({
                "case": self.case[index],
            })

        return data_info
