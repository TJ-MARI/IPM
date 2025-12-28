from omegaconf import OmegaConf

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from ipm.datasets import OpenImage_dataset_IPM

from ldm.util import instantiate_from_config

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="configs/ipm.yaml")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--subset", nargs='+',type=str, default=["get-start"])
    parser.add_argument("--log_dir", type=str, default="./logs")
    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    config.model.params.save_root = args.log_dir
    model = instantiate_from_config(config.model)

    train_dataset = OpenImage_dataset_IPM(args.data_root, subsets=args.subset, mode="train")
    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)

    val_dataset = OpenImage_dataset_IPM(args.data_root, subsets=args.subset, mode="val")
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=1)

    trainer = pl.Trainer(accelerator='gpu', devices=1, strategy="ddp",
                         precision=32, max_epochs=80,
                         check_val_every_n_epoch=2, accumulate_grad_batches=1,
                         default_root_dir=args.log_dir,
                         callbacks=[pl.callbacks.ModelCheckpoint(every_n_train_steps=100000, save_top_k=-1)])

    trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)