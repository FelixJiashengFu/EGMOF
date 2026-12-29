"""Tests for consolidated scaling, cal_wmse, bb2tkn, and desc2mof CLI wrappers."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from egmof.desc2mof import EOS_TOKEN, MOF_ENCODE_DICT
from egmof.desc2mof.dataset import CSVDataset as Desc2MOFCSVDataset
from egmof.desc2mof.dataset import MOFGenDataset
from egmof.desc2mof.dataset import Scaler as Desc2MOFScaler
from egmof.desc2mof.dataset import bb2tkn as desc2mof_bb2tkn
from egmof.desc2mof.utils import cal_wmse as desc2mof_cal_wmse
from egmof.generate import cal_wmse as generate_cal_wmse
from egmof.mof2desc.model.dataset import CSVDataset as MOF2DescCSVDataset
from egmof.mof2desc.model.dataset import Desc2MOFOutputDataset
from egmof.mof2desc.model.dataset import Scaler as MOF2DescScaler
from egmof.mof2desc.model.dataset import bb2tkn as mof2desc_bb2tkn
from egmof.mof2desc.model.model import MOF2Desc
from egmof.prop2desc.utils import Scaler as Prop2DescScaler
from egmof.scaling import scale_features


def test_scalers_share_implementation_and_float32_dtype() -> None:
    assert Desc2MOFScaler is MOF2DescScaler
    assert Desc2MOFScaler.__module__ == "egmof.desc2mof.dataset"
    assert Desc2MOFScaler.__qualname__ == "Scaler"

    mean = np.array([10.0, 0.0], dtype=np.float64)
    std = np.array([2.0, 0.0], dtype=np.float64)

    desc_sc = Desc2MOFScaler(mean, std, 0.0, 1.0, eps=0.5)
    assert desc_sc.mean.dtype == torch.float32
    assert desc_sc.std.dtype == torch.float32
    assert desc_sc.decode_eps is False

    prop_sc = Prop2DescScaler(
        mode="standard",
        mean=mean,
        std=std,
        target_mean=10.0,
        target_std=5.0,
        eps=0.5,
    )
    assert prop_sc.mean.dtype == torch.float32
    assert prop_sc.std.dtype == torch.float32
    assert prop_sc.decode_eps is True


def test_scaler_decode_eps_modes_and_183_feature_parity() -> None:
    rng = np.random.default_rng(42)
    mean = rng.normal(size=183).astype(np.float32)
    std = rng.uniform(0.5, 3.0, size=183).astype(np.float32)
    std[0] = 0.0  # constant feature column matching egmof-rs parity test
    eps = 0.5

    x_np = rng.normal(size=(4, 183)).astype(np.float32)
    x_t = torch.from_numpy(x_np)

    # desc2mof / mof2desc default: decode_eps=False
    sc_no_eps = Desc2MOFScaler(mean, std, 1.0, 2.0, eps=eps)
    z_t = sc_no_eps.encode(x_t)
    z_np = sc_no_eps.encode(x_np)
    expected_z = (x_np - mean) / (std + eps)
    assert np.allclose(z_t.numpy(), expected_z, atol=1e-5)
    assert np.allclose(z_np, expected_z, atol=1e-5)

    dec_t = sc_no_eps.decode(z_t)
    dec_np = sc_no_eps.decode(z_np)
    expected_dec_no_eps = z_np * std + mean
    assert np.allclose(dec_t.numpy(), expected_dec_no_eps, atol=1e-5)
    assert np.allclose(dec_np, expected_dec_no_eps, atol=1e-5)
    # Zero-std column decodes to mean when decode_eps=False
    assert np.allclose(dec_t[:, 0].numpy(), mean[0], atol=1e-6)

    # desc2mof with decode_eps=True
    sc_with_eps = Desc2MOFScaler(mean, std, 1.0, 2.0, eps=eps, decode_eps=True)
    assert torch.allclose(sc_with_eps.decode(sc_with_eps.encode(x_t)), x_t, atol=1e-5)
    assert np.allclose(sc_with_eps.decode(sc_with_eps.encode(x_np)), x_np, atol=1e-5)
    assert sc_with_eps.decode_target(1.0) == pytest.approx(1.0 * (2.0 + eps) + 1.0)
    assert sc_no_eps.decode_target(1.0) == pytest.approx(1.0 * 2.0 + 1.0)

    # prop2desc default: decode_eps=True; also supports decode_eps=False
    prop_with_eps = Prop2DescScaler(
        mode="standard", mean=mean, std=std, target_mean=1.0, target_std=2.0, eps=eps
    )
    assert torch.allclose(prop_with_eps.decode(prop_with_eps.encode(x_t)), x_t, atol=1e-5)

    prop_no_eps = Prop2DescScaler(
        mode="standard",
        mean=mean,
        std=std,
        target_mean=1.0,
        target_std=2.0,
        eps=eps,
        decode_eps=False,
    )
    assert np.allclose(
        prop_no_eps.decode(prop_no_eps.encode(x_t)).numpy(),
        expected_dec_no_eps,
        atol=1e-5,
    )


def test_scaler_automatic_device_transfer_on_meta_tensors() -> None:
    desc_sc = Desc2MOFScaler([1.0, 2.0], [3.0, 4.0], 0.0, 1.0)
    prop_std = Prop2DescScaler(
        mode="standard", mean=[1.0, 2.0], std=[3.0, 4.0], target_mean=0.0, target_std=1.0
    )
    prop_mm = Prop2DescScaler(
        mode="minmax", min=[0.0, 0.0], max=[1.0, 2.0], target_min=0.0, target_max=10.0
    )

    x_meta = torch.empty((2, 2), dtype=torch.float32, device="meta")
    y_meta = torch.empty((2, 1), dtype=torch.float32, device="meta")

    assert desc_sc.encode(x_meta).device.type == "meta"
    assert desc_sc.decode(x_meta).device.type == "meta"
    assert prop_std.encode(x_meta).device.type == "meta"
    assert prop_std.decode(x_meta).device.type == "meta"
    assert prop_std.encode(target=y_meta).device.type == "meta"
    assert prop_std.decode(target=y_meta).device.type == "meta"
    assert prop_mm.encode(x_meta).device.type == "meta"
    assert prop_mm.decode(x_meta).device.type == "meta"
    assert prop_mm.encode(target=y_meta).device.type == "meta"
    assert prop_mm.decode(target=y_meta).device.type == "meta"


def test_prop2desc_scaler_buffer_keys_unchanged() -> None:
    std_sc = Prop2DescScaler(
        mode="standard", mean=[0.0], std=[1.0], target_mean=0.0, target_std=1.0
    )
    assert set(std_sc.state_dict().keys()) == {"eps", "mean", "std", "target_mean", "target_std"}

    mm_sc = Prop2DescScaler(
        mode="minmax", min=[0.0], max=[1.0], target_min=0.0, target_max=1.0
    )
    assert set(mm_sc.state_dict().keys()) == {
        "eps",
        "min",
        "max",
        "target_min",
        "target_max",
    }


def test_mof2desc_checkpoint_roundtrip_with_pickled_scaler(tmp_path: Path) -> None:
    config = {
        "learning_rate": 1e-3,
        "warmup_steps": 10,
        "desc_dim": 4,
        "max_token_len": 16,
        "exp_name": "test_ckpt",
    }
    scaler = Desc2MOFScaler([10.0, 20.0, 30.0, 40.0], [2.0, 4.0, 5.0, 0.0], 0.0, 1.0)
    # Simulate a legacy checkpoint where pickled Scaler.__dict__ did not have `decode_eps`
    legacy_scaler = pickle.loads(pickle.dumps(scaler))
    del legacy_scaler.__dict__["decode_eps"]
    assert "decode_eps" not in legacy_scaler.__dict__

    model = MOF2Desc(config, scaler=legacy_scaler)
    ckpt_path = tmp_path / "mof2desc_test.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": {"config": config, "scaler": legacy_scaler},
            "pytorch-lightning_version": "2.6.0",
        },
        ckpt_path,
    )

    loaded = MOF2Desc.load_from_checkpoint(ckpt_path, map_location="cpu", weights_only=False)
    assert isinstance(loaded.scaler, Desc2MOFScaler)
    z = torch.tensor([[1.0, -1.0, 2.0, 3.0]], dtype=torch.float32)
    decoded = loaded.scaler.decode(z)
    assert torch.allclose(decoded, torch.tensor([[12.0, 16.0, 40.0, 40.0]]))


def test_scale_features_and_datasets(tmp_path: Path) -> None:
    feat_path = tmp_path / "features.txt"
    feat_path.write_text("f1\nf2\n", encoding="utf-8")

    df = pd.DataFrame(
        {
            "f1": [1.0, 3.0, 5.0],
            "f2": [10.0, 20.0, 30.0],
            "filename": ["pcu+N101+E1.cif", "pcu+N101+E1.cif", "pcu+N101+E1.cif"],
        }
    )
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    x_raw = df[["f1", "f2"]].to_numpy()
    x_scaled, fitted = scale_features(x_raw, scaled=True, scaler=None, scaler_cls=Desc2MOFScaler)
    assert isinstance(fitted, Desc2MOFScaler)
    assert np.allclose(x_scaled.mean(axis=0), [0.0, 0.0], atol=1e-6)

    ds_desc = Desc2MOFCSVDataset(csv_path, max_len=32, scaled=True, feature_name_dir=feat_path)
    ds_gen = MOFGenDataset(csv_path, max_len=32, scaled=True, feature_name_dir=feat_path)
    ds_mof = MOF2DescCSVDataset(csv_path, max_len=32, scaled=True, feature_name_dir=feat_path)
    ds_out = Desc2MOFOutputDataset([[MOF_ENCODE_DICT["pcu"], EOS_TOKEN]] * 3, x_raw, scaled=True, max_len=32)

    for ds in (ds_desc, ds_gen, ds_mof, ds_out):
        assert isinstance(ds.scaler, Desc2MOFScaler)
        assert ds.scaler.mean.dtype == torch.float32
        assert np.allclose(ds.scaler.mean.numpy(), fitted.mean.numpy())
        assert np.allclose(ds.scaler.std.numpy(), fitted.std.numpy())


def test_cal_wmse_reexport_is_canonical() -> None:
    assert desc2mof_cal_wmse is generate_cal_wmse
    values = torch.zeros((1, 2))
    with pytest.raises(ValueError, match="positive finite sum"):
        desc2mof_cal_wmse(values, values, [0.0, 0.0])


def test_bb2tkn_shared_and_supports_raw_selfies() -> None:
    assert desc2mof_bb2tkn is mof2desc_bb2tkn

    # Known library building block and SELFIES-mapped edge
    assert desc2mof_bb2tkn("N101", MOF_ENCODE_DICT) == ["[CN_6]", "N101", "[SEP]"]
    e1_tokens = desc2mof_bb2tkn("E1", MOF_ENCODE_DICT)
    assert e1_tokens[0] == "[CN_2]" and e1_tokens[-1] == "[SEP]"

    # Raw SELFIES fallback
    raw_selfies = "[Lr][C][=C][Lr]"
    assert desc2mof_bb2tkn(raw_selfies, MOF_ENCODE_DICT) == [
        "[CN_2]",
        "[Lr]",
        "[C]",
        "[=C]",
        "[Lr]",
        "[SEP]",
    ]

    with pytest.raises(KeyError, match="No corresponding SELFIES"):
        desc2mof_bb2tkn("UNKNOWN_BB_XYZ", MOF_ENCODE_DICT)


def test_importing_pretrain_and_predict_does_not_mutate_sharing_strategy() -> None:
    code = (
        "import torch.multiprocessing as mp\n"
        "before = mp.get_sharing_strategy()\n"
        "import egmof.desc2mof.pretrain\n"
        "import egmof.desc2mof.predict\n"
        "after = mp.get_sharing_strategy()\n"
        "assert before == after, f'strategy changed: {before} -> {after}'\n"
    )
    env = dict(os.environ)
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_pretrain_and_predict_cli_wrappers_delegate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from egmof.desc2mof import predict, pretrain

    feat_path = tmp_path / "features.txt"
    feat_path.write_text("f1\nf2\n", encoding="utf-8")
    mean_path = tmp_path / "mean.csv"
    std_path = tmp_path / "std.csv"
    pd.DataFrame({"f1": [0.0], "f2": [1.0]}).to_csv(mean_path, index=False)
    pd.DataFrame({"f1": [1.0], "f2": [2.0]}).to_csv(std_path, index=False)
    target_path = tmp_path / "target.csv"
    pd.DataFrame({"f1": [0.5, 1.5], "f2": [2.0, 3.0]}).to_csv(target_path, index=False)

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "seed": 7,
        "train_data_dir": str(tmp_path / "train.csv"),
        "val_data_dir": str(tmp_path / "val.csv"),
        "test_data_dir": str(tmp_path / "test.csv"),
        "target_data_dir": str(target_path),
        "desc2mof_ckpt_dir": str(tmp_path / "fake.ckpt"),
        "feature_name_dir": str(feat_path),
        "mean_dir": str(mean_path),
        "std_dir": str(std_path),
        "max_epochs": 5,
        "batch_size": 8,
        "num_workers": 0,
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    train_calls: list[dict] = []

    def fake_train_desc2mof(**kwargs):
        train_calls.append(kwargs)
        return "trained_model"

    monkeypatch.setattr(pretrain, "train_desc2mof", fake_train_desc2mof)
    out = pretrain.main(["--config", str(cfg_path), "--accelerator", "cpu", "--devices", "1"])
    assert out == "trained_model"
    assert len(train_calls) == 1
    assert train_calls[0]["accelerator"] == "cpu"
    assert train_calls[0]["max_epochs"] == 5
    assert isinstance(train_calls[0]["scaler"], Desc2MOFScaler)

    run_calls: list[dict] = []

    def fake_run_desc2mof(**kwargs):
        run_calls.append(kwargs)
        return ([], [], None)

    monkeypatch.setattr(
        predict.Desc2MOF,
        "load_from_checkpoint",
        classmethod(lambda cls, path, **kw: types.SimpleNamespace(path=path)),
    )
    monkeypatch.setattr(predict, "run_desc2mof", fake_run_desc2mof)
    predict.main(["--config", str(cfg_path), "--accelerator", "gpu"])
    assert len(run_calls) == 1
    assert run_calls[0]["device"] == "cuda"
    assert run_calls[0]["target_desc"].shape == (2, 2)
    assert isinstance(run_calls[0]["scaler"], Desc2MOFScaler)
