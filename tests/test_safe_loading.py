from __future__ import annotations

import importlib
import json
import pickle
import sys
import types
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import pytest
import skops.io as sio
import torch
import yaml
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestRegressor

from egmof import EGMOF
from egmof.desc2mof.dataset import Scaler
from egmof.desc2mof.model import Desc2MOF
from egmof.mof2desc.model.model import MOF2Desc
from egmof.prop2desc.model import Prop2Desc

_CANARY_EXECUTED = False


def _trigger_canary() -> dict[str, str]:
    global _CANARY_EXECUTED
    _CANARY_EXECUTED = True
    return {"executed": "yes"}


class _CanaryPayload:
    """Inert pickle payload whose __reduce__ flips a module-level flag if executed."""

    def __reduce__(self):
        return (_trigger_canary, ())


def _reset_canary() -> None:
    global _CANARY_EXECUTED
    _CANARY_EXECUTED = False


def _make_prop2desc_config(path: Path) -> Path:
    cfg = OmegaConf.create(
        {
            "in_channels": 16,
            "out_channels": 16,
            "timestep": 10,
            "lr": 1e-3,
            "dim": 16,
            "dim_mults": [1, 2],
            "condition": "numeric",
            "num_classes": 0,
            "cond_dim": 0,
            "scaler_mode": "standard",
            "scaler_value": {
                "mean": [0.0] * 16,
                "std": [1.0] * 16,
                "target_mean": 0.0,
                "target_std": 1.0,
            },
        }
    )
    OmegaConf.save(cfg, path)
    return path


def _make_desc2mof_files(tmp_path: Path) -> tuple[Path, Path, Path, Path, dict]:
    cfg = {
        "feature_size": 183,
        "hid_dim": 32,
        "num_heads": 4,
        "dropout": 0.0,
        "num_layers": 1,
        "topo_size": 1286,
        "metal_node_size": 534,
        "metal_edge_size": 20,
        "selfies_size": 30,
        "cn_size": 11,
        "max_len": 256,
        "max_token_len": 32,
        "learning_rate": 1e-3,
        "warmup_steps": 10,
        "alpha": 0.0,
        "temperature": 1.0,
    }
    cfg_path = tmp_path / "desc2mof.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    feature_names = [f"f{i}" for i in range(183)]
    feat_path = tmp_path / "features.txt"
    feat_path.write_text("\n".join(feature_names) + "\n", encoding="utf-8")

    mean_path = tmp_path / "mean.csv"
    std_path = tmp_path / "std.csv"
    pd.DataFrame([[0.0] * 183], columns=feature_names).to_csv(mean_path, index=False)
    pd.DataFrame([[1.0] * 183], columns=feature_names).to_csv(std_path, index=False)
    return cfg_path, mean_path, std_path, feat_path, cfg


def _make_mof2desc_config(tmp_path: Path) -> tuple[Path, dict]:
    cfg = {
        "learning_rate": 1e-3,
        "warmup_steps": 10,
        "desc_dim": 16,
        "max_token_len": 32,
    }
    cfg_path = tmp_path / "mof2desc.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, cfg


def test_prop2desc_load_rejects_canary_without_executing(tmp_path: Path) -> None:
    _reset_canary()
    cfg_path = _make_prop2desc_config(tmp_path / "prop2desc.yaml")
    evil_ckpt = tmp_path / "evil_prop2desc.ckpt"
    torch.save({"state_dict": {}, "canary": _CanaryPayload()}, evil_ckpt)

    with pytest.raises((pickle.UnpicklingError, ValueError)):
        Prop2Desc.load(evil_ckpt, cfg_path)

    assert _CANARY_EXECUTED is False


def test_desc2mof_load_rejects_canary_without_executing(tmp_path: Path) -> None:
    _reset_canary()
    cfg_path, mean_path, std_path, feat_path, _ = _make_desc2mof_files(tmp_path)
    evil_ckpt = tmp_path / "evil_desc2mof.ckpt"
    torch.save({"state_dict": {}, "canary": _CanaryPayload()}, evil_ckpt)

    egmof = EGMOF(load_pretrained_modules=False)
    with pytest.raises((pickle.UnpicklingError, ValueError)):
        egmof.load_desc2mof(
            ckpt_path=evil_ckpt,
            config_path=cfg_path,
            mean_path=mean_path,
            std_path=std_path,
            feature_name_path=feat_path,
        )

    assert _CANARY_EXECUTED is False


def test_mof2desc_load_rejects_canary_without_executing(tmp_path: Path) -> None:
    _reset_canary()
    cfg_path, _ = _make_mof2desc_config(tmp_path)
    evil_ckpt = tmp_path / "evil_mof2desc.ckpt"
    torch.save({"state_dict": {}, "canary": _CanaryPayload()}, evil_ckpt)
    scaler = Scaler(np.zeros(16), np.ones(16), 0.0, 1.0)

    egmof = EGMOF(load_pretrained_modules=False)
    with pytest.raises((pickle.UnpicklingError, ValueError)):
        egmof.load_mof2desc(
            ckpt_path=evil_ckpt,
            config_path=cfg_path,
            scaler=scaler,
        )

    assert _CANARY_EXECUTED is False


def test_legitimate_checkpoints_load_with_weights_only_and_scoped_safe_globals(
    tmp_path: Path,
) -> None:
    before_globals = list(torch.serialization.get_safe_globals())

    # 1. Prop2Desc with OmegaConf hyper_parameters
    p2d_cfg_path = _make_prop2desc_config(tmp_path / "prop2desc.yaml")
    p2d_cfg = OmegaConf.load(p2d_cfg_path)
    p2d = Prop2Desc(
        in_channels=p2d_cfg.in_channels,
        out_channels=p2d_cfg.out_channels,
        timestep=p2d_cfg.timestep,
        lr=p2d_cfg.lr,
        dim=p2d_cfg.dim,
        dim_mults=p2d_cfg.dim_mults,
        condition=p2d_cfg.condition,
        num_classes=p2d_cfg.num_classes,
        cond_dim=p2d_cfg.cond_dim,
        scaler_mode=p2d_cfg.scaler_mode,
        scaler_value=p2d_cfg.scaler_value,
    )
    trainer = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False)
    trainer.strategy.connect(p2d)
    p2d_ckpt = tmp_path / "prop2desc.ckpt"
    trainer.save_checkpoint(p2d_ckpt)

    loaded_p2d = Prop2Desc.load(p2d_ckpt, p2d_cfg_path)
    assert isinstance(loaded_p2d, Prop2Desc)
    assert loaded_p2d.dim == 16

    # 2. Desc2MOF
    d2m_cfg_path, mean_path, std_path, feat_path, d2m_cfg = _make_desc2mof_files(tmp_path)
    d2m = Desc2MOF(d2m_cfg)
    trainer2 = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False)
    trainer2.strategy.connect(d2m)
    d2m_ckpt = tmp_path / "desc2mof.ckpt"
    trainer2.save_checkpoint(d2m_ckpt)

    egmof = EGMOF(load_pretrained_modules=False)
    egmof.load_desc2mof(
        ckpt_path=d2m_ckpt,
        config_path=d2m_cfg_path,
        mean_path=mean_path,
        std_path=std_path,
        feature_name_path=feat_path,
    )
    assert isinstance(egmof.desc2mof, Desc2MOF)

    # 3. MOF2Desc with Scaler saved in hyper_parameters
    m2d_cfg_path, m2d_cfg = _make_mof2desc_config(tmp_path)
    scaler = Scaler(np.zeros(16), np.ones(16), 0.0, 1.0)
    m2d = MOF2Desc(m2d_cfg, scaler=scaler)
    trainer3 = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False)
    trainer3.strategy.connect(m2d)
    m2d_ckpt = tmp_path / "mof2desc.ckpt"
    trainer3.save_checkpoint(m2d_ckpt)

    egmof.load_mof2desc(
        ckpt_path=m2d_ckpt,
        config_path=m2d_cfg_path,
        scaler=scaler,
    )
    assert isinstance(egmof.mof2desc, MOF2Desc)

    # Scoped context manager must not mutate global safe_globals registry
    assert list(torch.serialization.get_safe_globals()) == before_globals


def test_unsafe_legacy_opt_in_emits_warning(tmp_path: Path) -> None:
    d2m_cfg_path, mean_path, std_path, feat_path, d2m_cfg = _make_desc2mof_files(tmp_path)
    d2m = Desc2MOF(d2m_cfg)
    trainer = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False)
    trainer.strategy.connect(d2m)
    d2m_ckpt = tmp_path / "desc2mof_legacy.ckpt"
    trainer.save_checkpoint(d2m_ckpt)

    egmof = EGMOF(load_pretrained_modules=False)
    with pytest.warns(UserWarning, match="weights_only=False"):
        egmof.load_desc2mof(
            ckpt_path=d2m_ckpt,
            config_path=d2m_cfg_path,
            mean_path=mean_path,
            std_path=std_path,
            feature_name_path=feat_path,
            allow_unsafe_legacy_checkpoint=True,
        )


def test_load_sk_model_rejects_crafted_pickle_without_executing(tmp_path: Path) -> None:
    _reset_canary()
    evil_rf = tmp_path / "evil_rf.pickle"
    with open(evil_rf, "wb") as f:
        pickle.dump(_CanaryPayload(), f)

    with pytest.raises(ValueError, match="not a valid skops archive"):
        EGMOF(skmodel_ckpt_dir=evil_rf, load_pretrained_modules=False)

    assert _CANARY_EXECUTED is False


def test_load_sk_model_loads_skops_and_prefers_yaml_feature_importances(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 4))
    y = 2.0 * x[:, 0] - x[:, 1]
    rf = RandomForestRegressor(n_estimators=5, random_state=0).fit(x, y)

    rf_path = tmp_path / "rf.skops"
    sio.dump(rf, rf_path)

    yaml_fi = [0.7, 0.2, 0.05, 0.05]
    cfg_path = tmp_path / "task.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "feature_importances": yaml_fi,
                "scaler_value": {
                    "mean": [0.0] * 4,
                    "std": [1.0] * 4,
                    "target_mean": 0.0,
                    "target_std": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    egmof = EGMOF(
        prop2desc_config_path=cfg_path,
        skmodel_ckpt_dir=rf_path,
        load_pretrained_modules=False,
    )
    assert isinstance(egmof.sk_model, RandomForestRegressor)
    # YAML feature_importances must be preferred over RF model importances
    assert egmof._sk_feature_importances == yaml_fi

    # Without YAML config, falls back to skops RF feature_importances
    egmof_no_yaml = EGMOF(
        skmodel_ckpt_dir=rf_path,
        load_pretrained_modules=False,
    )
    assert isinstance(egmof_no_yaml.sk_model, RandomForestRegressor)
    assert egmof_no_yaml._sk_feature_importances == rf.feature_importances_.tolist()


def test_load_sk_model_rejects_untrusted_skops_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rf_path = tmp_path / "untrusted.skops"
    sio.dump({"ok": 1}, rf_path)

    monkeypatch.setattr(
        sio, "get_untrusted_types", lambda *, file=None, data=None: ["os.system"]
    )
    with pytest.raises(ValueError, match="untrusted skops types"):
        EGMOF(skmodel_ckpt_dir=rf_path, load_pretrained_modules=False)


def test_lookup_tables_load_from_json_without_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_pickle_load(*args, **kwargs):
        raise AssertionError("pickle.load must not be called")

    monkeypatch.setattr(pickle, "load", _forbid_pickle_load)

    import egmof.desc2mof.dataset as ds_mod
    import egmof.desc2mof.utils as utils_mod

    importlib.reload(ds_mod)
    importlib.reload(utils_mod)

    assert len(ds_mod.bb2selfies) == 248
    assert len(ds_mod.selfies2bb) == 246
    assert len(ds_mod.bb_cn_dict) == 868
    assert len(utils_mod.mof_topo_cn_dict) == 1286

    # mof_topo_cn_dict values are reconstructed as (np.ndarray, int)
    node_cns, edge_count = utils_mod.mof_topo_cn_dict["acs"]
    assert isinstance(node_cns, np.ndarray)
    assert node_cns.tolist() == [6]
    assert edge_count == 1

    # Verify scripts/export_onnx.py:build_metadata also uses zero pickle.load calls
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    # Stub onnx/onnxruntime if absent in lightweight test env
    for mod_name in ("onnx", "onnxruntime"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            stub = types.ModuleType(mod_name)
            if mod_name == "onnx":
                stub.TensorProto = object
                stub.helper = object
            sys.modules[mod_name] = stub

    import export_onnx

    importlib.reload(export_onnx)

    # Call build_metadata directly with tiny models while pickle.load is forbidden
    dim = 16
    p2d = Prop2Desc(
        in_channels=dim,
        out_channels=dim,
        timestep=10,
        lr=1e-3,
        dim=dim,
        dim_mults=[1, 2],
        condition="numeric",
        scaler_mode="standard",
        scaler_value={
            "mean": [0.0] * dim,
            "std": [1.0] * dim,
            "target_mean": 0.0,
            "target_std": 1.0,
        },
    )
    d2m = Desc2MOF(
        {
            "feature_size": dim,
            "hid_dim": 32,
            "num_heads": 4,
            "dropout": 0.0,
            "num_layers": 1,
            "topo_size": 1286,
            "metal_node_size": 534,
            "metal_edge_size": 20,
            "selfies_size": 30,
            "cn_size": 11,
            "max_len": 256,
            "max_token_len": 32,
            "learning_rate": 1e-3,
            "warmup_steps": 10,
            "alpha": 0.0,
            "temperature": 1.0,
        }
    )
    m2d = MOF2Desc(
        {"learning_rate": 1e-3, "warmup_steps": 10, "desc_dim": dim, "max_token_len": 32}
    )
    fake_egmof = types.SimpleNamespace(
        prop2desc=p2d,
        desc2mof=d2m,
        mof2desc=m2d,
        _desc2mof_scaler=Scaler(np.zeros(dim), np.ones(dim), 0.0, 1.0),
        sk_model=None,
        _sk_scaler=None,
        _sk_feature_importances=None,
    )
    meta = export_onnx.build_metadata(fake_egmof, "test_prop", "unit")
    assert len(meta["topo_cn_dict"]) == 1286
    assert len(meta["bb2selfies"]) == 248
    assert len(meta["selfies2bb"]) == 246

    data_dir = Path(__file__).resolve().parents[1] / "src" / "egmof" / "desc2mof" / "data"
    for json_name in (
        "bb2selfies.json",
        "selfies2bb.json",
        "bb_cn_dict.json",
        "mof_topo_cn_dict.json",
    ):
        assert (data_dir / json_name).is_file()
        assert json.loads((data_dir / json_name).read_text(encoding="utf-8"))
