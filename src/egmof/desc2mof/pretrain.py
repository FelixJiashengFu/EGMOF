from __future__ import annotations

import argparse
import os
from glob import glob

import torch
from lightning.pytorch import Trainer, seed_everything

from ..constants import (
    DEFAULT_DESC2MOF_CONFIG,
    DEFAULT_DESC2MOF_FEATURE_NAME,
    DEFAULT_DESC2MOF_MEAN,
    DEFAULT_DESC2MOF_STD,
)
from ..train import create_desc2mof_dataloaders, train_desc2mof
from ..utils import create_scaler, load_config, load_feature_names
from .model import Desc2MOF


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=DEFAULT_DESC2MOF_CONFIG)
    parser.add_argument(
        "--is_test", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument(
        "--scaled", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--log_dir", type=str, default="./logs_desc2mof")
    parser.add_argument("--ckpt_dir", type=str, default="./ckpt_desc2mof")
    return parser


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    feature_name_dir = config.get("feature_name_dir", DEFAULT_DESC2MOF_FEATURE_NAME)
    feature_names = load_feature_names(feature_name_dir)
    scaler = create_scaler(
        config.get("mean_dir", DEFAULT_DESC2MOF_MEAN),
        config.get("std_dir", DEFAULT_DESC2MOF_STD),
        feature_names,
    )

    if args.is_test:
        seed_everything(config.get("seed", 42), workers=True)
        _, _, test_loader = create_desc2mof_dataloaders(
            config,
            scaler,
            config["train_data_dir"],
            config["val_data_dir"],
            config["test_data_dir"],
        )
        best_ckpt_list = glob(os.path.join(args.ckpt_dir, "*.ckpt"))
        best_ckpt = next(
            ckpt
            for ckpt in best_ckpt_list
            if os.path.basename(ckpt).startswith("epoch")
        )
        print("best_ckpt: ", best_ckpt)
        model = Desc2MOF.load_from_checkpoint(best_ckpt, config=config, strict=False)
        num_nodes = config.get("num_nodes", 1)
        strategy = (
            "ddp_find_unused_parameters_true"
            if args.devices > 1 or num_nodes > 1
            else "auto"
        )
        trainer = Trainer(
            accelerator=args.accelerator,
            devices=args.devices,
            num_nodes=num_nodes,
            logger=False,
            benchmark=True,
            strategy=strategy,
            callbacks=[],
        )
        return trainer.test(model, test_loader)

    return train_desc2mof(
        config=config,
        scaler=scaler,
        train_dir=config["train_data_dir"],
        val_dir=config["val_data_dir"],
        test_dir=config["test_data_dir"],
        accelerator=args.accelerator,
        devices=args.devices,
        max_epochs=config.get("max_epochs", 200),
        log_dir=args.log_dir,
        ckpt_dir=args.ckpt_dir,
    )


if __name__ == "__main__":
    torch.multiprocessing.set_sharing_strategy("file_system")
    main()
