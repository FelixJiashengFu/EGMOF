from __future__ import annotations

import argparse

import pandas as pd
import torch
from lightning.pytorch import seed_everything

from ..constants import (
    DEFAULT_DESC2MOF_FEATURE_NAME,
    DEFAULT_DESC2MOF_MEAN,
    DEFAULT_DESC2MOF_STD,
)
from ..generate import run_desc2mof
from ..utils import create_scaler, load_config, load_feature_names
from .model import Desc2MOF


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML with target_data_dir and desc2mof_ckpt_dir.",
    )
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    return parser


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    seed_everything(config.get("seed", 42), workers=True)

    feature_name_dir = config.get("feature_name_dir", DEFAULT_DESC2MOF_FEATURE_NAME)
    feature_names = load_feature_names(feature_name_dir)
    scaler = create_scaler(
        config.get("mean_dir", DEFAULT_DESC2MOF_MEAN),
        config.get("std_dir", DEFAULT_DESC2MOF_STD),
        feature_names,
    )

    target_df = pd.read_csv(config["target_data_dir"])
    target_desc = torch.tensor(
        target_df[feature_names].to_numpy(), dtype=torch.float32
    )

    model = Desc2MOF.load_from_checkpoint(
        config["desc2mof_ckpt_dir"], config=config, strict=False
    )
    device = "cuda" if args.accelerator == "gpu" else args.accelerator

    return run_desc2mof(
        model=model,
        target_desc=target_desc,
        scaler=scaler,
        feature_names=feature_names,
        feature_name_dir=feature_name_dir,
        topk=config.get("topk", 5),
        temperature=config.get("temperature", 1.0),
        batch_size=config.get("batch_size", 256),
        num_workers=config.get("num_workers", 0),
        device=device,
    )


if __name__ == "__main__":
    torch.multiprocessing.set_sharing_strategy("file_system")
    main()
