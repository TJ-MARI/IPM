import os
import cv2
import tqdm
import numpy as np

import torch

from ldm.models.autoencoder import AutoencoderKL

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

    data_root = os.path.join("../data/", args.subset, "img")
    save_root = os.path.join("../data/", args.subset, "vae")
    os.makedirs(save_root, exist_ok=True)

    for f in tqdm.tqdm(os.listdir(data_root)):
        if not f.endswith(".jpg"): continue

        save_path = os.path.join(save_root, f.split(".")[0] + ".npy")
        if os.path.exists(save_path): continue

        img = load_and_crop(os.path.join(data_root, f))
        img = np.transpose(img, (2,0,1))[np.newaxis, ...]
        img = img * 2 - 1
        img = torch.FloatTensor(img).cuda()

        with torch.no_grad():
            posterior = vae.encode(img)
            z = torch.cat([posterior.mean, posterior.std], dim=1).detach().cpu().numpy().squeeze()
        np.save(save_path, z)
