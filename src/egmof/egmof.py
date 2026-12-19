from __future__ import annotations

from pathlib import Path
from pickle import UnpicklingError
from typing import List, Literal, Optional, Union

# import joblib
import numpy as np
import pandas as pd
import yaml


from .utils import (
    ZENODO_RECORD,
    _require_ckpt,
    download_desc2mof,
    download_mof2desc,
    download_prop2desc,
    download_rf,
    download_all,
)

from .prop2desc import (
    Prop2Desc,
    run_train_prop2desc,
)

from .desc2mof import (
    Desc2MOF as Desc2MOFModel,
    Scaler,
)

from .constants import (
    DEFAULT_DESC2MOF_CKPT,
    DEFAULT_DESC2MOF_CONFIG,
    DEFAULT_DESC2MOF_FEATURE_NAME,
    DEFAULT_DESC2MOF_MEAN,
    DEFAULT_DESC2MOF_STD,
    DEFAULT_MOF2DESC_CKPT,
    DEFAULT_MOF2DESC_CONFIG,
)

from .data import Datamodule
from .data.dataset import CSVDataset, TextSplitDataset, JsonSplitDataset
from .train import train_desc2mof, train_mof2desc, train_sk_model as _train_sk_model
from .utils import create_scaler, load_feature_names, load_config, _load_sk_scaler
from .generate import run_desc2mof, run_mof2desc_and_select


class EGMOF:
    """Orchestrator that wires configs → model/datamodule/trainer."""

    def __init__(
        self,
        prop2desc_ckpt_path: Optional[str | Path] = None,
        prop2desc_config_path: Optional[str | Path] = None,
        skmodel_ckpt_dir: Optional[str | Path] = None,
        load_pretrained_modules: bool = True,
        accelerator: Literal["cpu", "cuda"] = "cpu",
        devices: int | List[int] = 1,
    ) -> None:
        self.prop2desc_ckpt_path: Optional[str | Path] = prop2desc_ckpt_path
        self.prop2desc_config_path: Optional[str | Path] = prop2desc_config_path
        self.skmodel_ckpt_dir: Optional[str | Path] = skmodel_ckpt_dir
        self.load_pretrained_modules: bool = load_pretrained_modules
        self.accelerator: Literal["cpu", "cuda"] = accelerator
        self.devices: int | List[int] = devices

        self.prop2desc: Optional[Prop2Desc] = None
        self.desc2mof: Optional[Desc2MOFModel] = None
        self.mof2desc: Optional[object] = None
        self.sk_model: Optional[object] = None
        self._desc2mof_config: dict = {}
        self._desc2mof_feature_names: list[str] = []
        self._desc2mof_feature_name_path = Path(DEFAULT_DESC2MOF_FEATURE_NAME)
        self._desc2mof_scaler: Scaler | None = None
        self._sk_feature_importances: Optional[list[float]] = None
        self._sk_scaler: Optional[object] = None
        self.setup()

    def setup(self):
        if self.load_pretrained_modules:
            self._load_pretrained_desc2mof()
            self._load_pretrained_mof2desc()

        if self.prop2desc_ckpt_path and self.prop2desc_config_path:
            self.load_prop2desc(
                ckpt_path=self.prop2desc_ckpt_path,
                config_path=self.prop2desc_config_path,
            )

        self._load_sk_model()

    def _load_sk_model(self):
        """Load sklearn model and/or scaler with feature importances."""
        if self.skmodel_ckpt_dir:
            skmodel_path = _require_ckpt(
                Path(self.skmodel_ckpt_dir).name,
                Path(self.skmodel_ckpt_dir).parent,
                "rf",
            )
            import joblib
            import sklearn

            try:
                self.sk_model = joblib.load(skmodel_path)
            except (AttributeError, ImportError, TypeError, UnpicklingError, ValueError) as error:
                raise RuntimeError(
                    f"Failed to load the Random Forest checkpoint {skmodel_path} with "
                    f"scikit-learn {sklearn.__version__}. Use the scikit-learn version that "
                    "produced the checkpoint or retrain the Random Forest."
                ) from error
            importances = self.sk_model.feature_importances_.tolist()
            self._sk_feature_importances = importances if any(importances) else None

        if self.prop2desc_config_path:
            scaler, fi_from_yaml = _load_sk_scaler(self.prop2desc_config_path)
            self._sk_scaler = scaler
            if self._sk_feature_importances is None:
                self._sk_feature_importances = fi_from_yaml

    def _load_pretrained_desc2mof(self):
        self.load_desc2mof(
            ckpt_path=DEFAULT_DESC2MOF_CKPT,
            config_path=DEFAULT_DESC2MOF_CONFIG,
            mean_path=DEFAULT_DESC2MOF_MEAN,
            std_path=DEFAULT_DESC2MOF_STD,
            feature_name_path=DEFAULT_DESC2MOF_FEATURE_NAME,
        )

    def _load_pretrained_mof2desc(self):
        if self._desc2mof_scaler is None:
            self._load_pretrained_desc2mof()
        self.load_mof2desc(
            ckpt_path=DEFAULT_MOF2DESC_CKPT,
            config_path=DEFAULT_MOF2DESC_CONFIG,
            scaler=self._desc2mof_scaler,
        )

    def load_prop2desc(self, ckpt_path: str | Path, config_path: str | Path) -> None:
        ckpt_path = _require_ckpt(
            Path(ckpt_path).name,
            Path(ckpt_path).parent,
            "prop2desc",
        )
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"prop2desc config not found: {config_path}\n"
                f"Expected: {config_path}\n\n"
                f"To download:\n"
                f"  from egmof import download_prop2desc\n"
                f"  download_prop2desc()\n\n"
                f"See: {ZENODO_RECORD}"
            )

        if self.prop2desc is not None:
            return
        self.prop2desc = Prop2Desc.load(
            ckpt_path=ckpt_path, config_path=config_path
        ).to(device=self.accelerator)

    def load_desc2mof(
        self,
        ckpt_path: str | Path,
        config_path: str | Path,
        mean_path: str | Path,
        std_path: str | Path,
        feature_name_path: str | Path,
    ) -> None:
        """Load desc2mof model from checkpoint.

        Args:
            ckpt_path: Path to desc2mof checkpoint (.ckpt)
            config_path: Path to desc2mof config YAML
            mean_path: Path to mean CSV for scaler
            std_path: Path to std CSV for scaler
            feature_name_path: Path to feature name text file
        """
        ckpt_path = _require_ckpt(
            Path(ckpt_path).name,
            Path(ckpt_path).parent,
            "desc2mof",
        )
        config_path = Path(config_path)
        mean_path = Path(mean_path)
        std_path = Path(std_path)
        feature_name_path = Path(feature_name_path)

        for path, name in [
            (config_path, "desc2mof config"),
            (mean_path, "desc2mof mean"),
            (std_path, "desc2mof std"),
            (feature_name_path, "feature name"),
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{name} not found: {path}\n"
                    f"Expected: {path}\n\n"
                    f"To download:\n"
                    f"  from egmof import download_desc2mof\n"
                    f"  download_desc2mof()\n\n"
                    f"See: {ZENODO_RECORD}"
                )

        # Load config
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        feature_names = load_feature_names(feature_name_path)
        scaler = create_scaler(mean_path, std_path, feature_names)

        # Load model
        self.desc2mof = Desc2MOFModel.load_from_checkpoint(
            ckpt_path,
            config=config,
            map_location="cpu",
            strict=False,
            weights_only=False,
        )

        # Store for later use
        self._desc2mof_scaler = scaler
        self._desc2mof_feature_names = feature_names
        self._desc2mof_feature_name_path = feature_name_path
        self._desc2mof_config = config

    def load_mof2desc(
        self,
        ckpt_path: str | Path,
        config_path: str | Path,
        scaler: Scaler,
    ) -> None:
        """Load mof2desc model from checkpoint.

        Args:
            ckpt_path: Path to mof2desc checkpoint (.ckpt)
            config_path: Path to mof2desc config YAML
            scaler: Scaler for descriptor normalization (can use desc2mof's scaler)
        """
        ckpt_path = _require_ckpt(
            Path(ckpt_path).name,
            Path(ckpt_path).parent,
            "mof2desc",
        )
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(
                f"mof2desc config not found: {config_path}\n"
                f"Expected: {config_path}\n\n"
                f"To download:\n"
                f"  from egmof import download_mof2desc\n"
                f"  download_mof2desc()\n\n"
                f"See: {ZENODO_RECORD}"
            )

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        from .mof2desc import MOF2Desc as MOF2DescModel

        self.mof2desc = MOF2DescModel.load_from_checkpoint(
            ckpt_path,
            config=config,
            scaler=scaler,
            map_location="cpu",
            strict=False,
            weights_only=False,
        )

    def train(
        self,
        data_path: Optional[str | Path] = None,
        task: Optional[str] = None,
        prop2desc_config_path: Optional[str | Path] = None,
        desc2mof_config_path: Optional[str | Path] = None,
        mof2desc_config_path: Optional[str | Path] = None,
    ):
        if data_path and self.prop2desc is None:
            self.train_prop2desc(data_path, task, prop2desc_config_path)
        if self.desc2mof is None:
            self.train_desc2mof(desc2mof_config_path)
        if self.mof2desc is None:
            self.train_mof2desc(mof2desc_config_path)

    def train_prop2desc(
        self,
        data_path: str | Path = None,
        task: Optional[str] = None,
        prop2desc_config_path: Optional[str | Path] = None,
    ) -> Prop2Desc:
        """train prop2desc model"""
        self.prop2desc = run_train_prop2desc(
            config_path=prop2desc_config_path,
            data_path=data_path,
            task=task,
            accelerator=self.accelerator,
            devices=self.devices,
        )
        return self.prop2desc

    def train_desc2mof(
        self,
        config_path: Optional[str | Path] = None,
        train_data_dir: Optional[str | Path] = None,
        val_data_dir: Optional[str | Path] = None,
        test_data_dir: Optional[str | Path] = None,
        accelerator: str | None = None,
        devices: int | list[int] | None = None,
        max_epochs: int = 200,
        log_dir: str = "./logs_desc2mof",
        ckpt_dir: str = "./ckpt_desc2mof",
    ) -> Desc2MOFModel:
        if config_path is None:
            config_path = DEFAULT_DESC2MOF_CONFIG

        config = load_config(config_path)

        feature_name_path = Path(config.get("feature_name_dir", DEFAULT_DESC2MOF_FEATURE_NAME))
        feature_names = load_feature_names(feature_name_path)
        scaler = create_scaler(
            config.get("mean_dir", DEFAULT_DESC2MOF_MEAN),
            config.get("std_dir", DEFAULT_DESC2MOF_STD),
            feature_names,
        )

        train_dir = train_data_dir or config.get("train_data_dir")
        val_dir = val_data_dir or config.get("val_data_dir")
        test_dir = test_data_dir or config.get("test_data_dir")

        self.desc2mof = train_desc2mof(
            config=config,
            scaler=scaler,
            train_dir=train_dir,
            val_dir=val_dir,
            test_dir=test_dir,
            accelerator=accelerator or self.accelerator,
            devices=self.devices if devices is None else devices,
            max_epochs=max_epochs,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
        )

        self._desc2mof_scaler = scaler
        self._desc2mof_feature_names = feature_names
        self._desc2mof_feature_name_path = feature_name_path
        self._desc2mof_config = config
        return self.desc2mof

    def train_mof2desc(
        self,
        config_path: Optional[str | Path] = None,
        train_data_dir: Optional[str | Path] = None,
        valid_data_dir: Optional[str | Path] = None,
        test_data_dir: Optional[str | Path] = None,
        accelerator: str | None = None,
        devices: int | list[int] | None = None,
        max_epochs: int = 500,
        log_dir: str = "./logs_mof2desc",
        ckpt_dir: str = "./ckpt_mof2desc",
    ):
        if config_path is None:
            config_path = DEFAULT_MOF2DESC_CONFIG

        config = load_config(config_path)

        config.setdefault("feature_name_dir", str(self._desc2mof_feature_name_path))
        feature_names = load_feature_names(config["feature_name_dir"])

        if self._desc2mof_scaler is not None and feature_names == self._desc2mof_feature_names:
            scaler = self._desc2mof_scaler
        else:
            scaler = create_scaler(
                config.get("mean_dir", DEFAULT_DESC2MOF_MEAN),
                config.get("std_dir", DEFAULT_DESC2MOF_STD),
                feature_names,
            )

        train_dir = train_data_dir or config.get("train_data_dir")
        valid_dir = valid_data_dir or config.get("valid_data_dir")
        test_dir = test_data_dir or config.get("test_data_dir")

        self.mof2desc = train_mof2desc(
            config=config,
            scaler=scaler,
            train_dir=train_dir,
            valid_dir=valid_dir,
            test_dir=test_dir,
            accelerator=accelerator or self.accelerator,
            devices=self.devices if devices is None else devices,
            max_epochs=max_epochs,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
        )

        return self.mof2desc

    def train_sk_model(
        self,
        sk_model_config_path: Optional[str | Path] = None,
        train_data_path: Optional[str | Path] = None,
        val_data_path: Optional[str | Path] = None,
        test_data_path: Optional[str | Path] = None,
        target_col: Optional[str] = None,
        scaler_type: Optional[Literal["standard", "minmax"]] = None,
        save_model_path: Optional[str | Path] = None,
        save_config_path: Optional[str | Path] = None,
        descriptor_names_path: Optional[str | Path] = None,
        n_estimators: Optional[int] = None,
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
        **rf_kwargs,
    ) -> dict:
        """Train a RandomForestRegressor on 183 MOF descriptors and update instance state."""
        cfg = {}
        if sk_model_config_path is not None:
            sk_cfg_path = Path(sk_model_config_path)
            if sk_cfg_path.exists():
                cfg = load_config(sk_cfg_path) or {}
            if save_config_path is None:
                save_config_path = sk_cfg_path

        resolved_train = train_data_path if train_data_path is not None else cfg.get("train_data_path")
        if resolved_train is None:
            raise ValueError(
                "train_data_path must be provided directly or via sk_model_config_path."
            )

        result = _train_sk_model(
            train_data_path=resolved_train,
            val_data_path=val_data_path if val_data_path is not None else cfg.get("val_data_path"),
            test_data_path=test_data_path if test_data_path is not None else cfg.get("test_data_path"),
            target_col=target_col if target_col is not None else cfg.get("target_col", "target_property"),
            scaler_type=scaler_type if scaler_type is not None else cfg.get("scaler_type", "standard"),
            save_model_path=save_model_path if save_model_path is not None else cfg.get("save_model_path"),
            save_config_path=save_config_path,
            descriptor_names_path=(
                descriptor_names_path
                if descriptor_names_path is not None
                else cfg.get("descriptor_names_path")
            ),
            n_estimators=n_estimators if n_estimators is not None else cfg.get("n_estimators", 100),
            random_state=random_state if random_state is not None else cfg.get("random_state", 42),
            n_jobs=n_jobs if n_jobs is not None else cfg.get("n_jobs", -1),
            **rf_kwargs,
        )

        self.sk_model = result["model"]
        self._sk_model = result["model"]
        self._sk_scaler = result["scaler"]
        importances = result["feature_importances"]
        self._sk_feature_importances = importances if any(importances) else None
        return result

    def _generate(
        self,
        num_samples: int = 100,
        target_value: Optional[float | int] = None,
        output_type: Literal["df", "token"] = "df",
        topk: int = 5,
        temperature: float = 1.0,
        wmse_target: float = 0.5,
        batch_size: int = 256,
        num_workers: int = 0,
        return_descriptor: bool = False,
    ) -> Union[pd.DataFrame, List[str]]:
        """Generate MOF structures from target property.

        Pipeline:
        1. prop2desc.sample() → descriptor tensor
        2. desc2mof inference → MOF tokens (beam search)
        3. mof2desc + wmse → select best MOFs

        Args:
            num_samples: Number of MOFs to generate per target
            target_value: Target property value for conditional generation
            output_type: 'df' returns DataFrame, 'token' returns MOF name list
            topk: Beam width for desc2mof beam search
            temperature: Sampling temperature for desc2mof
            wmse_target: WMSE threshold for filtering generated MOFs
            batch_size: Batch size for inference
            num_workers: Num workers for DataLoader
            return_descriptor: If True, also return predicted descriptors DataFrame

        Returns:
            DataFrame with generated MOFs (if output_type='df') or list of MOF names.
            If return_descriptor=True, includes predicted descriptor columns in the DataFrame.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if output_type not in {"df", "token"}:
            raise ValueError(f"Unknown output_type: {output_type}")
        if self.prop2desc is None:
            raise ValueError("prop2desc not loaded. Please load or train first.")
        if self.desc2mof is None or self.mof2desc is None:
            raise ValueError("desc2mof/mof2desc not loaded. Please load or train first.")

        self.prop2desc.to(self.accelerator).eval()
        desc_tensor = self.prop2desc.sample(
            num_samples=num_samples,
            target=target_value,
        )
        if len(desc_tensor.shape) == 3:
            desc_tensor = desc_tensor.squeeze(1)

        all_output, _, target_data = run_desc2mof(
            model=self.desc2mof.model,
            target_desc=desc_tensor,
            scaler=self._desc2mof_scaler,
            feature_names=self._desc2mof_feature_names,
            feature_name_dir=self._desc2mof_feature_name_path,
            topk=topk,
            temperature=temperature,
            batch_size=batch_size,
            num_workers=num_workers,
            device=self.accelerator,
        )

        weights = getattr(self, "_sk_feature_importances", None)

        if weights is None:
            print(
                "Warning: _sk_feature_importances not found. "
                "Guided Decoding (WMSE calculation) will be skipped."
            )

        valid_df, _, _ = run_mof2desc_and_select(
            model=self.mof2desc,
            all_output=all_output,
            target_data=target_data,
            feature_size=self._desc2mof_config.get("feature_size", 183),
            weights=weights,
            sk_model=self.sk_model,
            sk_scaler=getattr(self, "_sk_scaler", None),
            desc2mof_scaler=self._desc2mof_scaler,
            topk=topk,
            wmse_target=wmse_target,
            batch_size=batch_size,
            num_workers=num_workers,
            device=self.accelerator,
            return_descriptor=return_descriptor,
            feature_names=self._desc2mof_feature_names,
        )

        print(f"Generated {len(valid_df)} valid MOFs out of {num_samples}")

        if output_type == "df":
            return valid_df
        return valid_df["filename"].tolist()

    def generate(
        self,
        num_samples: int = 100,
        target_value: Optional[float | int] = None,
        topk: int = 5,
        temperature: float = 1.0,
        wmse_target: float = 0.5,
        batch_size: int = 256,
        num_workers: int = 0,
        return_descriptor: bool = False,
        build_cif: bool = False,
        cif_dir: Optional[str | Path] = None,
        new_bb_dir: Optional[str | Path] = None,
        max_workers: Optional[int] = None,
    ) -> pd.DataFrame:
        """Generate MOF structures, optionally building CIF files.

        Args:
            num_samples: Number of MOFs to generate
            target_value: Target property value for conditional generation
            topk: Beam width for desc2mof beam search
            temperature: Sampling temperature for desc2mof
            wmse_target: WMSE threshold for filtering generated MOFs
            batch_size: Batch size for inference
            num_workers: Num workers for DataLoader
            return_descriptor: If True, include predicted descriptors in DataFrame
            build_cif: If True, run make_bb + build MOF CIF for each generated MOF
            cif_dir: Directory to save CIF files (required if build_cif=True)
            new_bb_dir: Directory for custom BB xyz files (default: builder/new_bbs)
            max_workers: Max parallel workers for xTB optimization and CIF building
                (default: bounded CPU count up to 8)

        Returns:
            DataFrame with filename, wmse, pred_value (+ descriptors if return_descriptor=True).
            If build_cif=True, also includes 'cif' column with saved CIF filenames.
        """
        df = self._generate(
            num_samples=num_samples,
            target_value=target_value,
            output_type="df",
            topk=topk,
            temperature=temperature,
            wmse_target=wmse_target,
            batch_size=batch_size,
            num_workers=num_workers,
            return_descriptor=return_descriptor,
        )

        if not build_cif:
            return df

        # ── CIF building ───────────────────────────────────────────────────
        from concurrent.futures import ThreadPoolExecutor

        from .builder import __builder_dir__
        from .builder.build_MOFs import _resolve_max_workers, name_to_mof
        from .builder.make_bbs import get_counters, make_bb
        import pormake as pm

        worker_count = _resolve_max_workers(max_workers)

        if cif_dir is None:
            raise ValueError("cif_dir must be provided when build_cif=True")
        cif_dir = Path(cif_dir)
        cif_dir.mkdir(parents=True, exist_ok=True)

        if new_bb_dir is None:
            new_bb_dir = Path(__builder_dir__) / "new_bbs"
        new_bb_dir = Path(new_bb_dir)
        new_bb_dir.mkdir(parents=True, exist_ok=True)

        filenames = df["filename"].tolist()

        # Stage 1: Collect unique novel SELFIES tokens in first-seen order,
        # pre-allocate sequential Gen_E*/Gen_N* names in O(1), and optimize concurrently.
        unique_selfies: list[str] = []
        seen_selfies: set[str] = set()
        for filename in filenames:
            for token in filename.split("+"):
                if token.startswith("[") and "[Lr]" in token and token not in seen_selfies:
                    seen_selfies.add(token)
                    unique_selfies.append(token)

        selfies_to_bb: dict[str, Optional[str]] = {}
        if unique_selfies:
            e_counter, n_counter = get_counters(str(new_bb_dir))
            selfies_jobs: list[tuple[str, str]] = []
            for token in unique_selfies:
                cn = token.count("[Lr]")
                if cn < 2:
                    print(f"  [FAIL] make_bb: {token[:40]}...")
                    selfies_to_bb[token] = None
                    continue
                if cn == 2:
                    e_counter += 1
                    out_name = f"Gen_E{e_counter}.xyz"
                else:
                    n_counter += 1
                    out_name = f"Gen_N{n_counter}.xyz"
                selfies_jobs.append((token, out_name))

            use_parallel_bb = worker_count > 1 and len(selfies_jobs) > 1
            omp_threads = 1 if use_parallel_bb else None

            def _run_make_bb(job: tuple[str, str]) -> tuple[str, bool, str]:
                token, out_name = job
                success, bb_name = make_bb(
                    token,
                    run_dir=str(new_bb_dir),
                    out_name=out_name,
                    omp_num_threads=omp_threads,
                )
                return token, success, bb_name

            if use_parallel_bb:
                with ThreadPoolExecutor(
                    max_workers=min(worker_count, len(selfies_jobs))
                ) as pool:
                    bb_results = list(pool.map(_run_make_bb, selfies_jobs))
            else:
                bb_results = [_run_make_bb(job) for job in selfies_jobs]

            for token, success, bb_name in bb_results:
                if not success:
                    print(f"  [FAIL] make_bb: {token[:40]}...")
                    selfies_to_bb[token] = None
                else:
                    selfies_to_bb[token] = bb_name

        # Stage 2: Resolve MOF names from in-run cache, share pm.Database(bb_dir=new_bb_dir),
        # and build CIFs in parallel while preserving exact DataFrame row order.
        resolved_entries: list[Optional[str]] = []
        for filename in filenames:
            tokens = filename.split("+")
            resolved_tokens = []
            failed = False
            for token in tokens:
                if token.startswith("[") and "[Lr]" in token:
                    bb_name = selfies_to_bb.get(token)
                    if not bb_name:
                        failed = True
                        break
                    resolved_tokens.append(bb_name)
                else:
                    resolved_tokens.append(token)
            resolved_entries.append(None if failed else "+".join(resolved_tokens))

        db = pm.Database()
        needs_new_bb_db = any(
            entry is not None
            and any(tok.startswith(("Gen_", "Custom_")) for tok in entry.split("+")[1:])
            for entry in resolved_entries
        )
        new_bb_db = pm.Database(bb_dir=new_bb_dir) if needs_new_bb_db else None

        cif_by_resolved: dict[str, Optional[str]] = {}
        to_build: list[str] = []
        for resolved in resolved_entries:
            if resolved is None or resolved in cif_by_resolved:
                continue
            cif_path = cif_dir / f"{resolved}.cif"
            if cif_path.exists():
                cif_by_resolved[resolved] = cif_path.name
            else:
                cif_by_resolved[resolved] = None
                to_build.append(resolved)

        def _build_cif(resolved: str) -> tuple[str, Optional[str], str]:
            cif_path = cif_dir / f"{resolved}.cif"
            try:
                mof = name_to_mof(
                    resolved,
                    db=db,
                    new_bb_dir=str(new_bb_dir),
                    new_bb_db=new_bb_db,
                )

                if isinstance(mof, str):
                    return resolved, None, f"  [SKIP] {resolved}: {mof}"

                if np.min(mof.atoms.cell.cellpar()[:3]) < 4.5:
                    return resolved, None, f"  [SKIP] {resolved}: too small cell"

                mof.write_cif(str(cif_path))
                return resolved, cif_path.name, f"  [OK] {cif_path.name}"

            except Exception as e:
                return resolved, None, f"  [ERROR] {resolved}: {e}"

        if worker_count > 1 and len(to_build) > 1:
            with ThreadPoolExecutor(
                max_workers=min(worker_count, len(to_build))
            ) as pool:
                build_results = list(pool.map(_build_cif, to_build))
        else:
            build_results = [_build_cif(resolved) for resolved in to_build]

        for resolved, cif_name, message in build_results:
            print(message)
            cif_by_resolved[resolved] = cif_name

        cif_column = [
            None if resolved is None else cif_by_resolved[resolved]
            for resolved in resolved_entries
        ]

        df = df.copy()
        df["cif"] = cif_column
        return df
