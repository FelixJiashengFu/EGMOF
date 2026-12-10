import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import yaml
from tqdm.auto import tqdm

from . import __root_dir__
from .constants import DEFAULT_DESC2MOF_CKPT, DEFAULT_DESC2MOF_FEATURE_NAME, DEFAULT_MOF2DESC_CKPT
from .desc2mof import Scaler

ZENODO_RECORD = "https://zenodo.org/records/19362907"
ZENODO_BASE = f"{ZENODO_RECORD}/files"
ZENODO_FILES = {
    "desc2mof_best.ckpt": {
        "url": f"{ZENODO_BASE}/desc2mof_best.ckpt",
        "md5": "afcf6e3610e50ca48f18dd11a5146bef",
    },
    "mof2desc_best.ckpt": {
        "url": f"{ZENODO_BASE}/mof2desc_best.ckpt",
        "md5": "a711a747a12cd8e3c1d3bc8100fa3cba",
    },
    "prop2desc_ckpt.zip": {
        "url": f"{ZENODO_BASE}/prop2desc_ckpt.zip",
        "md5": "42eee2ea274fe86a2c476bae61b98fe2",
    },
    "rf_ckpt.zip": {
        "url": f"{ZENODO_BASE}/rf_ckpt.zip",
        "md5": "d058aa691e640af4f1e193f379bdfac3",
    },
}


def _download_with_progress(url: str, dest: Path, md5: str | None = None) -> None:
    """Stream to a temporary file and publish only after the checksum matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if md5 is not None and dest.is_file():
        with dest.open("rb") as existing_file:
            if hashlib.file_digest(existing_file, "md5").hexdigest() == md5:
                return
    digest = hashlib.md5() if md5 is not None else None
    temporary_path = None
    try:
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0)) or None
            with (
                NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", delete=False) as file,
                tqdm(total=total_size, unit="B", unit_scale=True, desc=dest.name) as progress,
            ):
                temporary_path = Path(file.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)
                        progress.update(len(chunk))
                        if digest is not None:
                            digest.update(chunk)

        if digest is not None and digest.hexdigest() != md5:
            raise ValueError(f"MD5 mismatch: expected {md5}, got {digest.hexdigest()}")
        temporary_path.replace(dest)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def create_scaler(
    mean_path: str | Path,
    std_path: str | Path,
    feature_names: list[str],
    target_mean: float = 0,
    target_std: float = 1,
) -> Scaler:
    """Create Scaler from mean/std CSV files.

    Args:
        mean_path: Path to mean CSV
        std_path: Path to std CSV
        feature_names: List of feature column names
        target_mean: Target normalization mean
        target_std: Target normalization std

    Returns:
        Scaler instance
    """
    mean = pd.read_csv(mean_path)[feature_names]
    std = pd.read_csv(std_path)[feature_names]
    return Scaler(
        np.array(mean).squeeze(),
        np.array(std).squeeze(),
        target_mean,
        target_std,
    )


def load_feature_names(feature_name_path: str | Path) -> list[str]:
    """Load feature names from text file.

    Args:
        feature_name_path: Path to feature name text file

    Returns:
        List of feature names
    """
    with open(feature_name_path, "r") as f:
        return [line.strip() for line in f.readlines()]


def load_config(config_path: str | Path) -> dict:
    """Load YAML config file.

    Args:
        config_path: Path to YAML config

    Returns:
        Config dict
    """
    import yaml

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _load_sk_scaler(config_path: str | Path) -> tuple[Scaler | None, list[float] | None]:
    """Load scaler and feature_importances from config (YAML/JSON)."""
    path = str(config_path)
    if path.endswith(".json"):
        import json

        with open(path, "r") as f:
            yaml_data = json.load(f)
    elif path.endswith((".yaml", ".yml")):
        with open(path, "r") as f:
            yaml_data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config format: {path}")

    feature_importances = yaml_data.get("feature_importances")
    scaler_dict = yaml_data.get("scaler_value")
    if scaler_dict is None:
        if not {"mean", "std", "target_mean", "target_std"} <= yaml_data.keys():
            return None, feature_importances
        scaler_dict = yaml_data

    if {"min", "max", "target_min", "target_max"} <= scaler_dict.keys():
        mean = np.asarray(scaler_dict["min"])
        std = np.asarray(scaler_dict["max"]) - mean
        target_mean = scaler_dict["target_min"]
        target_std = scaler_dict["target_max"] - target_mean
    else:
        mean = scaler_dict["mean"]
        std = scaler_dict["std"]
        target_mean = scaler_dict["target_mean"]
        target_std = scaler_dict["target_std"]

    scaler = Scaler(mean, std, target_mean, target_std)

    return scaler, feature_importances


def _require_ckpt(filename: str, default_dir: Path, download: str) -> Path:
    default_path = default_dir / filename
    if default_path.is_file():
        return default_path

    raise FileNotFoundError(
        f"{filename} not found at {default_path}\n\n"
        f"To download:\n"
        f"  from egmof import download_{download}\n"
        f"  download_{download}()\n\n"
        f"Or download all:\n"
        f"  from egmof import download_all\n"
        f"  download_all()\n\n"
        f"See: {ZENODO_RECORD}"
    )


def download_desc2mof(dest_dir: str | Path | None = None) -> Path:
    dest_dir = Path(dest_dir or os.path.dirname(DEFAULT_DESC2MOF_CKPT))
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = "desc2mof_best.ckpt"
    info = ZENODO_FILES[filename]
    print(f"[INFO] Downloading {filename} from Zenodo...")
    _download_with_progress(info["url"], dest_dir / filename, info["md5"])
    return dest_dir / filename


def download_mof2desc(dest_dir: str | Path | None = None) -> Path:
    dest_dir = Path(dest_dir or os.path.dirname(DEFAULT_MOF2DESC_CKPT))
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = "mof2desc_best.ckpt"
    info = ZENODO_FILES[filename]
    print(f"[INFO] Downloading {filename} from Zenodo...")
    _download_with_progress(info["url"], dest_dir / filename, info["md5"])
    return dest_dir / filename


def _download_checkpoint_archive(filename: str, dest_dir: str | Path | None) -> Path:
    dest_dir = Path(dest_dir or os.path.join(__root_dir__, "checkpoints"))
    dest_dir.mkdir(parents=True, exist_ok=True)
    info = ZENODO_FILES[filename]
    target = dest_dir / Path(filename).stem
    marker = target / ".egmof-archive-md5"
    if target.exists():
        if marker.is_file() and marker.read_text().strip() == info["md5"]:
            return target
        raise FileExistsError(f"Choose a destination without an existing checkpoint directory: {target}")

    with TemporaryDirectory(prefix=f".{target.name}.", dir=dest_dir) as staging_dir:
        staging = Path(staging_dir)
        zip_path = staging / filename
        print(f"[INFO] Downloading {filename} from Zenodo...")
        _download_with_progress(info["url"], zip_path, info["md5"])
        print(f"[INFO] Extracting {filename}...")
        with ZipFile(zip_path) as archive:
            archive.extractall(staging)
        extracted = staging / target.name
        if not extracted.is_dir():
            raise ValueError(f"{filename} does not contain the expected {target.name} directory.")
        (extracted / marker.name).write_text(info["md5"] + "\n")
        extracted.rename(target)

    print(f"[OK] Saved to {target}")
    return target


def download_prop2desc(dest_dir: str | Path | None = None) -> Path:
    """Download all Prop2Desc task checkpoints and return the extracted directory."""
    return _download_checkpoint_archive("prop2desc_ckpt.zip", dest_dir)


def download_rf(dest_dir: str | Path | None = None) -> Path:
    """Download all task-specific Random Forest models and return their directory."""
    return _download_checkpoint_archive("rf_ckpt.zip", dest_dir)


def download_all(dest_dir: str | Path | None = None) -> dict[str, Path]:
    dest_dir = Path(dest_dir or __root_dir__)
    return {
        "desc2mof": download_desc2mof(dest_dir / "checkpoints" / "desc2mof"),
        "mof2desc": download_mof2desc(dest_dir / "checkpoints" / "mof2desc"),
        "prop2desc": download_prop2desc(dest_dir / "checkpoints"),
        "rf": download_rf(dest_dir / "checkpoints"),
    }
