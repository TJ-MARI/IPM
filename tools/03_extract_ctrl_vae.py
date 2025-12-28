import os
import cv2
import tqdm
import math
import numpy as np

import torch

from ldm.models.autoencoder import AutoencoderKL


# cropping为方形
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


def load_and_pad_rect(file_name):
    img = cv2.imread(file_name)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ori_width, ori_height = img.shape[1], img.shape[0]
    if ori_width > ori_height:  # 横图
        resize_height = 512
        _resize_width = int(ori_width * resize_height / ori_height)
        img = cv2.resize(img, (_resize_width, resize_height))

        resize_width = int(math.floor(_resize_width / 64) * 64)
        if resize_width < _resize_width:
            crop_size = int((_resize_width - resize_width) / 2.0)
            img = img[:, crop_size:resize_width+crop_size]
    else:
        resize_width = 512
        _resize_height = int(ori_height * resize_width / ori_width)
        img = cv2.resize(img, (resize_width, _resize_height))

        resize_height = int(math.floor(_resize_height / 64) * 64)
        if resize_height < _resize_height: # 需要 crop
            crop_size = int((_resize_height - resize_height) / 2.0)
            img = img[crop_size:resize_height+crop_size, :]

    return img.astype(np.float32) / 255.0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=str, default="get-start")
    args = parser.parse_args()

    ddconfig = {"double_z": True, "z_channels":4, "resolution": 256, "in_channels": 3,
                "out_ch": 3, "ch": 128, "ch_mult": [1,2,4,4], "num_res_blocks": 2,
                "attn_resolutions": [], "dropout": 0.0}
    lossconfig = {"target": "torch.nn.Identity"}
    embed_dim = 4
    vae_ckpt = "./ckpt/ControlNet-FCO.ckpt"

    vae = AutoencoderKL(ddconfig, lossconfig, embed_dim=embed_dim)
    vae.init_from_cldm_ckpt(path=vae_ckpt)
    vae.cuda()


    img_root = os.path.join("../data/", args.subset, "img")
    mask_root = os.path.join("../data/", args.subset, "mask")
    save_root = os.path.join("../data/", args.subset, "ctrl-vae")
    os.makedirs(save_root, exist_ok=True)

    for f in tqdm.tqdm(os.listdir(mask_root)):
        if not f.endswith(".png"): continue
        mask_file = os.path.join(mask_root, f)
        img_file = os.path.join(img_root, f[:-4].split("_")[0] + ".jpg")
        if not os.path.exists(img_file): continue
        save_file = os.path.join(save_root, f[:-4] + ".npy")

        img = load_and_crop(img_file)
        img = np.transpose(img, (2,0,1))[np.newaxis, ...]
        img = torch.FloatTensor(img).cuda()

        mask = load_and_crop(mask_file)
        mask = np.transpose(mask, (2,0,1))[np.newaxis, ...]
        mask = torch.FloatTensor(mask).cuda()

        ctrl = img * mask
        ctrl = ctrl * 2 - 1

        with torch.no_grad():
            posterior = vae.encode(ctrl)
            z = torch.cat([posterior.mean, posterior.std], dim=1).detach().cpu().numpy().squeeze()
        np.save(save_file, z)
