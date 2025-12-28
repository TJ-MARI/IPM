This is official implementation of ICCV2025 paper *Toward Better Out-painting: Improving the Image Composition with Initialization Policy Model*.
Our method is mainly designed for the Foreground-Conditioned Outpainting (FCO) task, aiming to enhance the image composition quality of synthesized images from the perspective of improving low-frequency signals of images.

![method](./asset/method.png)
This repository provides the following open-source content:

- [x] Complete training and testing datasets
- [x] Training code and required preprocessing scripts
- [x] Sampling code and pretrained models


### Environment

1. Clone the repository

```bash
git clone https://github.com/TJ-MARI/IPM.git
cd IPM
```

2. Install dependencies

We provide a complete environment.yaml configuration file, and you can directly create a conda environment with it. A quick tip: this project is mainly built on the codebase of Stable Diffusion v2.1 and ControlNet.
If you already have an environment that can run them, you can execute all scripts except `tools/04_extract_inverse.py`. To run this specific script, you need to additionally install the diffusers library.

```bash
conda env create -f environment.yaml
conda activate IPM
```

### Sampling

1. Download the checkpoints
We provide our pretrained models on Hugging Face. You need to download `IPM.ckpt` and `ControlNet-FCO.ckpt` from the repository and place them in the `./ckpt` folder.

2. Generate scene images

```bash
python sample.py --img_path ./examples/image/car.jpg --mask_path ./examples/mask/car.png \
--prompt "A car is parked on a quiet road, with the rising sun illuminating the distant mountain range in the background." \
--sample_num 4 --save_path ./sample_log
```

### Training

1. Download Dataset 

We have uploaded the complete training and testing datasets to [Hugging Face](https://huggingface.co/datasets/hikkilover/OpenImage-FCO). Please download and unzip them into the ./data folder. Due to the large size of the dataset, all data is split into 16 compressed packages.
The names of the packages only correspond to the names of the image files inside and are irrelevant to object categories. If you want to quickly debug your code, you can download get-start.zip. The directory structure of the ./data folder is shown below:

```
./data/
├── get-start/                     # subset 01
│   ├── img/                # complete images
│   │   ├── (1).jpg/
│   │   └── .../
│   ├── mask/               # Mask image
│   │   ├── (1).png/
│   │   └── .../
│   └── pmt/                # Text prompt of scene images
│       ├── (1).txt/
│       └── .../
└── 01/
    └── .../                

```

2. Data Preprocessing 

Since the entire framework contains numerous component networks, we strongly recommend extracting CLIP embeddings of text prompts, as well as VAE embeddings of condition images and target images in advance to accelerate training and reduce GPU memory usage before model training.
Additionally, DDIM inversion should be executed beforehand to obtain the ground truth of low-frequency signals and corresponding noise. We provide scripts for all the above operations. After downloading all datasets, you can run the following scripts in sequence:

```bash
# You need to manually download the OpenCLIP model from `openai/clip-vit-large-patch14` and place `open_clip_pytorch_model.bin` in the ./ckpt directory
python tools/01_extract_clip.py --subset get-start
python tools/02_extract_vae.py --subset get-start
python tools/03_extract_ctrl_vae.py --subset get-start
python tools/04_extract_inverse.py --subset get-start
```

3. Train the model

```bash
python train.py --config_path configs/ipm.yaml --data_root ./data --subset get-start --log_dir ./logs
```


## Citation

If you use this project for research, please cite the relevant paper.

```
@inproceedings{han2025toward,
  title={Toward Better Out-painting: Improving the Image Composition with Initialization Policy Model},
  author={Han, Xuan and Zhao, Yihao and Ge, Yanhao and You, Mingyu},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={16938--16947},
  year={2025}
}

```
