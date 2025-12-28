import os
import cv2

import numpy as np

from torch.utils.data import Dataset, DataLoader


class Inpainting_eval_dataset(Dataset):
    def __init__(self, data_root="/home/hanx/git/CtrlNet-Inpainting/data/processed_inpainting_test", sample_num=1):
        self.is_train = False
        self.data_root = data_root
        data = []
        for f in os.listdir(self.data_root):
            if f.endswith("rgb.jpg") or f.endswith("rgb.png"):
                data.append(f)
        self._check_absent(data)

        self.sample_num = sample_num
        self.data = data * sample_num

    def __len__(self):
        return len(self.data)

    def _check_absent(self, data_list):
        for f in data_list:
            assert os.path.exists(os.path.join(self.data_root, f[:-7] + "mask.png")), 'No target image for:' + f
            assert os.path.exists(os.path.join(self.data_root, f[:-7] + "pmt.txt")), 'No target image for:' + f

    # 所有图片数据统一的通道顺序是：CHW, 范围是[0, 1]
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

        ctrl_file = self.data[idx]
        mask_file = ctrl_file[:-7] + "mask.png"  # useless
        pmt_file = ctrl_file[:-7] + "pmt.txt"

        mask = self._load_and_crop(os.path.join(self.data_root, mask_file))
        ctrl = self._load_and_crop(os.path.join(self.data_root, ctrl_file))  # scale 都是 [0, 1]

        source = ctrl * mask
        source = np.concatenate([source, mask[:,:,0][:,:,None]], axis=2)

        # 最后输出的时候，要保证和原生 ControlNet 里面标准的 scale 对齐
        # Normalize source (hint) images to [0, 1].
        # Normalize target images to [-1, 1].
        source = np.clip(source, 0, 1)
        target = np.clip(ctrl, 0, 1)    # useless

        source = np.transpose(source, (2, 0, 1))

        with open(os.path.join(self.data_root, pmt_file), 'r') as f:
            prompt = f.readline().rstrip()

        item = self.data[idx]
        sample_idx = idx // int(len(self.data) // self.sample_num)

        return dict(jpg=target, txt=prompt, hint=source, sample_idx=sample_idx, item=item)
