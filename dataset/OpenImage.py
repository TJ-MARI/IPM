import os
import cv2

import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader

from dataset.augment import Augment_pipeline


class OpenImage_FCO_train_val(Dataset):
    def __init__(self, data_root, split="train"):
        self.data_root = data_root

        assert split in ["train", "val"]
        self.is_train = (split == "train")
        self.case, self.c_vae, self.y_clip, self.inverse = [], [], [], []
        for f in os.listdir(os.path.join(self.data_root, "ctrl-vae")):
            if not f.endswith(".npy"): continue

            self.case.append(f.split(".")[0])
            self.c_vae.append(os.path.join(os.path.join(self.data_root, "ctrl-vae"), f))
            self.y_clip.append(os.path.join(os.path.join(self.data_root, "clip"), f.split("_")[0]+".npy"))
            self.inverse.append(os.path.join(os.path.join(self.data_root, "inverse"), f.split("_")[0]+".npy"))

        if self.mode == "train":
            self.keep = int(0.98 * len(self.c_vae))
            self.case = self.case[:self.keep]
            self.c_vae = self.c_vae[:self.keep]
            self.y_clip = self.y_clip[:self.keep]
            self.inverse = self.inverse[:self.keep]

        elif self.mode == "val":
            self.keep = 16
            self.case = ["train_" + x for x in self.case[:8]] + ["val_" + x for x in self.case[-8:]]
            self.c_vae = self.c_vae[:8] + self.c_vae[-8:]
            self.y_clip = self.y_clip[:8] + self.y_clip[-8:]
            self.inverse = self.inverse[:8] + self.inverse[-8:]

    def __len__(self):
        return len(self.c_vae)

    def __getitem__(self, index):
        data_info = {"ctrl": torch.tensor(np.load(self.c_vae[index], allow_pickle=True)),
                     "pmt": torch.tensor(np.load(self.y_clip[index], allow_pickle=True)),
                     "inverse": torch.tensor(np.load(self.inverse[index], allow_pickle=True))}

        if self.mode == "val":
            data_info.update({"case": self.case[index], "sample_idx": 0,})

        return data_info


class OpenImage_FCO_test(Dataset):
    def __init__(self, data_root):
        self.is_train = False

        self.mask_root = os.path.join(data_root, "mask")
        self.tgt_root = os.path.join(data_root, "img")
        self.pmt_root = os.path.join(data_root, "pmt")

        self.data = []
        for f in os.listdir(self.mask_root):
            if f.endswith(".jpg") or f.endswith(".png"):
                self.data.append(f)


    def __len__(self):
        return len(self.data)

    def _load_and_crop(self, file_name):
        img = cv2.imread(file_name)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        width, height = img.shape[1], img.shape[0]
        crop_width = min(width, height)
        crop_height = crop_width
        mid_x, mid_y = int(width / 2), int(height / 2)
        cw2, ch2 = int(crop_width / 2), int(crop_height / 2)
        crop_img = img[mid_y - ch2:mid_y + ch2, mid_x - cw2:mid_x + cw2]

        resize_img = cv2.resize(crop_img, (512,512))

        return resize_img.astype(np.float32) / 255.0

    def _scale_and_channel_alignment(self, imgs):
        for k in imgs.keys():
            imgs[k] = np.transpose(imgs[k], (2, 0, 1))
        return imgs

    def __getitem__(self, idx):
        mask_file = self.data[idx]
        tgt_file = mask_file.split("_")[0] + ".jpg"
        pmt_file = mask_file.split("_")[0] + ".txt"

        with open(os.path.join(self.pmt_root, pmt_file), 'r') as f:
            pmt = f.readline().rstrip()

        _imgs ={"mask": self._load_and_crop(os.path.join(self.mask_root, mask_file)),
                "target": self._load_and_crop(os.path.join(self.tgt_root, tgt_file))}
        _imgs = self.augment(_imgs)

        mask, target = _imgs["mask"], _imgs["target"]  # scale 都是 [0, 1]

        source = target * mask
        source = np.concatenate([source, mask[:,:,0][:,:,None]], axis=2)
        source = source.transpose((2, 0, 1))

        # Normalize source (hint) images to [0, 1].
        # Normalize target images to [-1, 1].
        source = np.clip(source, 0, 1)

        target = np.clip((target * 2) - 1.0, -1, 1)

        return dict(jpg=target, txt=pmt, hint=source)


def get_dataloader(dataset, batch_size):
    if dataset.is_train:
        return DataLoader(dataset, pin_memory=True, num_workers=8, batch_size=batch_size, persistent_workers=True, shuffle=True)
    else:
        return DataLoader(dataset, pin_memory=True, num_workers=8, batch_size=batch_size, persistent_workers=True, shuffle=False)