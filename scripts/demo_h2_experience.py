from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from egmof import EGMOF
from egmof.generate import run_desc2mof, run_mof2desc_and_select


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run the 25 g/L hydrogen uptake demo")
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=root / "output" / "py_h2_25.csv")
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")

    prop_ckpt = root / "checkpoints" / "prop2desc" / "h2uptake_18463_best.ckpt"
    prop_cfg = root / "config" / "h2uptake" / "18463.yaml"
    rf_ckpt = root / "checkpoints" / "rf" / "model_h2uptake_18463.pickle"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    t_load0 = time.perf_counter()
    egmof = EGMOF(
        load_pretrained_modules=True,
        prop2desc_ckpt_path=prop_ckpt,
        prop2desc_config_path=prop_cfg,
        skmodel_ckpt_dir=rf_ckpt,
        accelerator=device,
        devices=1,
    )
    t_load = time.perf_counter() - t_load0
    print(f"[TIME] Model loading: {t_load:.3f} s")

    num_samples = args.num_samples
    target_value = 25.0
    topk = 5
    wmse_target = 0.5
    batch_size = 16

    egmof.prop2desc.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    desc_samples = egmof.prop2desc.sample(
        num_samples=num_samples,
        target=target_value,
    )
    if len(desc_samples.shape) == 3:
        desc_samples = desc_samples.squeeze(1)
    if device == "cuda":
        torch.cuda.synchronize()
    t_prop2desc = time.perf_counter() - t0

    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    all_output, _, target_data = run_desc2mof(
        model=egmof.desc2mof.model,
        target_desc=desc_samples,
        scaler=egmof._desc2mof_scaler,
        feature_names=egmof._desc2mof_feature_names,
        feature_name_dir=egmof._desc2mof_feature_name_path,
        topk=topk,
        temperature=1.0,
        batch_size=batch_size,
        num_workers=0,
        device=device,
        decode_names=False,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t_desc2mof = time.perf_counter() - t1

    if device == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    df_valid, df_invalid, _ = run_mof2desc_and_select(
        model=egmof.mof2desc,
        all_output=all_output,
        target_data=target_data,
        feature_size=len(egmof._desc2mof_feature_names),
        weights=egmof._sk_feature_importances,
        sk_model=egmof.sk_model,
        sk_scaler=egmof._sk_scaler,
        desc2mof_scaler=egmof._desc2mof_scaler,
        topk=topk,
        wmse_target=wmse_target,
        batch_size=batch_size,
        num_workers=0,
        device=device,
        return_descriptor=False,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t_mof2desc = time.perf_counter() - t2
    t_total = t_prop2desc + t_desc2mof + t_mof2desc

    out_csv = args.output
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_valid.to_csv(out_csv, index=False)

    print(f"\n=== Python PyTorch ({device}) Timing ===")
    print(f"Prop2Desc ({egmof.prop2desc.timestep}-step DDPM): {t_prop2desc:.3f} s")
    print(f"Desc2MOF  (Beam k={topk})     : {t_desc2mof:.3f} s")
    print(f"MOF2Desc  (+WMSE + RF)    : {t_mof2desc:.3f} s")
    print(f"Total Generation Time     : {t_total:.3f} s")

    n_valid_wmse = len(df_valid)
    n_total = len(df_valid) + len(df_invalid)
    print("\n=== Generation Summary (Target H2 = 25.0 g/L @ 77 K, 5 bar) ===")
    print(f"Passed WMSE < {wmse_target} & valid: {n_valid_wmse} / {n_total} ({100.0 * n_valid_wmse / max(n_total, 1):.1f}%)")
    if "pred_value" in df_valid.columns and len(df_valid) > 0:
        vals = df_valid["pred_value"].to_numpy(dtype=float)
        hit = np.mean(np.abs(vals - target_value) <= 7.49) * 100.0
        print(f"Predicted H2 uptake: mean={vals.mean():.2f} g/L, std={vals.std():.2f} g/L, hit_rate(+-1sigma=7.49)={hit:.1f}%")
    print("\nTop 10 generated MOFs (sorted by lowest WMSE):")
    print(df_valid.sort_values("wmse").head(10).to_string(index=False))
    print(f"\nSaved valid results to {out_csv}")


if __name__ == "__main__":
    main()
