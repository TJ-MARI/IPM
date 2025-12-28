import os
import tqdm
import numpy as np

import torch

from ldm.modules.encoders.modules import FrozenOpenCLIPEmbedder

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=str, default="get-start")
    args = parser.parse_args()

    clip = FrozenOpenCLIPEmbedder(freeze=True, layer="penultimate", version="./ckpt/open_clip_pytorch_model.bin")
    clip.cuda()

    data_root = os.path.join("../data/", args.subset, "pmt")
    save_root = os.path.join("../data/", args.subset, "clip")
    os.makedirs(save_root, exist_ok=True)

    for file in tqdm.tqdm(os.listdir(data_root)):
        if not file.endswith(".txt"): continue

        with open(os.path.join(data_root, file), "r") as f:
            lines = f.readlines()

        txt = lines[0].strip()
        if len(txt) < 10: continue
        if not txt.endswith("."):
            txt += "."

        save_path = os.path.join(save_root, file[:-4] + ".npy")
        if os.path.exists(save_path): continue

        with torch.no_grad():
            embed = clip.forward(txt)
            embed = embed.detach().cpu().numpy().squeeze()

        np.save(save_path, embed)