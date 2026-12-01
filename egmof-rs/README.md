# `egmof-rs`: Pure Rust ONNX Inference Engine for EGMOF

`egmof-rs` is a standalone, zero-Python-runtime CLI inference engine for **EGMOF** powered by **ONNX Runtime (`ort`)** and **`rayon`**. It executes the complete property-to-MOF pipeline (`Prop2Desc` → `Desc2MOF` → `MOF2Desc` + `is_valid` + `WMSE` + optional `RandomForest`) natively in Rust.

## Features

- **Zero Python Runtime**: Single compiled binary (`egmof-rs.exe` / `egmof-rs`) reading exported ONNX graphs and `metadata.json`.
- **DDPM & Fast DDIM Samplers**: Supports exact 1,000-step DDPM sampling as well as fast 50-step DDIM sub-sampled denoising (`--sampler ddim --steps 50`).
- **Native Rust Beam Search**: Runs `desc2mof_encoder.onnx` once per batch and iterates `desc2mof_decoder.onnx` with EOS locking and GNMT length penalty (`alpha=0.6`).
- **Parallel Structural Validation**: `rayon`-accelerated `is_valid` checks against `topo_cn_dict`, `bb_cn_dict`, and `[Lr]` SELFIES stoichiometry.
- **Hardware Acceleration**: Supports Windows **DirectML GPU** (`--device dml` / `--device auto`) with automatic CPU fallback (`--device cpu`). On macOS and Linux, DirectML is disabled at compile time and `--device auto` uses CPU (`--device dml` warns once and falls back to CPU).
- **Workbench Integration**: Can be invoked as a standalone subprocess backend from `zao-workbench` (no Python runtime conflict, plus automated `[Lr]` linker extraction for ZAO 4D analysis).

---

## 1. Export ONNX Models from EGMOF Checkpoints

Using the Python virtual environment in the repository root:

```bash
# 1. Download H2 uptake (18463) checkpoints (~174 MB via Zenodo HTTP Range)
.venv\Scripts\python.exe scripts\download_task_ckpt.py

# 2. Export ONNX models + metadata.json and verify numerical parity
.venv\Scripts\python.exe scripts\export_onnx.py
```

This generates `egmof-rs/models/`:
- `prop2desc_unet.onnx` (14.04 MB)
- `desc2mof_encoder.onnx` (10.09 MB)
- `desc2mof_decoder.onnx` (18.15 MB)
- `mof2desc_encoder.onnx` (9.55 MB)
- `rf_model.onnx` (63.98 MB, optional Random Forest property predictor)
- `metadata.json` (64.8 KB: 1,885-token vocabulary, `topo_cn_dict`, `bb_cn_dict`, scalers, feature importances)

---

## 2. Build & Run

CI ([`.github/workflows/egmof-rs.yml`](../.github/workflows/egmof-rs.yml)) runs `cargo build --release --locked`, `cargo test --release --locked` and a CLI smoke test on Windows (DirectML enabled), macOS and Linux (CPU only) whenever `egmof-rs/` changes.

```bash
cd egmof-rs
cargo test --release
cargo build --release

# Fast 50-step DDIM conditional generation on GPU (DirectML)
.\target\release\egmof-rs.exe generate `
  --models-dir models `
  --target 25.0 `
  --num-samples 64 `
  --sampler ddim `
  --steps 50 `
  --topk 5 `
  --wmse-target 0.5 `
  --device dml `
  --output ..\output\rs_ddim50_dml.csv
```

---

## 3. Measured Benchmark (RTX 2080 8 GB, `num_samples=64`, `topk=5`, Target H₂ = `25.0 g/L`)

| Engine / Mode | `Prop2Desc` | `Desc2MOF` (`k=5`) | `MOF2Desc` + Valid + RF | **Total Gen Time** | Valid & WMSE < 0.5 | Predicted H₂ (`mean ± std`) | Hit Rate ($\pm 1\sigma = 7.49$ g/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python PyTorch (CUDA, `batch_size=16`, DDPM-1000)** | 12.306 s | 12.705 s | 0.417 s | **25.428 s** | 62 / 64 (96.9%) | 24.90 ± 2.70 g/L | 98.4% |
| **Rust `egmof-rs` (DirectML GPU, DDPM-1000)** | 16.509 s | **6.072 s** | **0.049 s** | **22.629 s** | 54 / 64 (84.4%) | 24.42 ± 2.42 g/L | **100.0%** |
| **Rust `egmof-rs` (DirectML GPU, DDIM-50)** | **1.253 s** | **6.108 s** | **0.048 s** | **7.410 s** | 55 / 64 (85.9%) | 24.32 ± 2.94 g/L | **96.4%** |

*(Note: Python PyTorch at `batch_size=64` exceeded RTX 2080 8 GB VRAM during 512-step `generate_beam`, requiring `batch_size=16`; `egmof-rs` ran `num_samples=64` in a single batch and achieved **3.4× total speedup** with DDIM-50.)*
