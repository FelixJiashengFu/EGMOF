# `egmof-rs`: Pure Rust ONNX Inference Engine for EGMOF

> 中文版: [README_zh.md](README_zh.md) · Tutorial chapter: [docs/guide/en/07-rust-engine.md](../docs/guide/en/07-rust-engine.md)

`egmof-rs` is a standalone CLI and reusable Rust library for **EGMOF** powered by **ONNX Runtime (`ort`)** and **`rayon`**. It executes the complete property-to-MOF pipeline (`Prop2Desc` → `Desc2MOF` → `MOF2Desc` + `is_valid` + `WMSE` + optional `RandomForest`) natively in Rust, and is tested token-for-token against the original Python code.

## Features

- **Zero Python Runtime**: Single compiled binary (`egmof-rs.exe` / `egmof-rs`) reading exported ONNX graphs and `metadata.json`.
- **DDPM and DDIM** use the checkpoint beta schedule. DDPM uses every timestep. DDIM uses the requested number of steps, capped at the schedule length, and supports optional stochastic updates via `--ddim-eta`.
- **Batched inference** reuses each ONNX session across batches. Use `--batch-size` to limit the samples held in model tensors at once and `--threads` to set ONNX intra-op threads. Rust applications can load `egmof_rs::engine::Engine` once and call `generate` repeatedly.
- **Python-parity Beam Search**: Runs `desc2mof_encoder.onnx` once per batch and iterates `desc2mof_decoder.onnx` on the beams that are still alive, with EOS locking and an optional GNMT length penalty (`--length-penalty`, off by default as in Python). With `--constrain-grammar`, the search enforces topology, coordination numbers, block boundaries, and EOS as it builds each candidate.
- **Parallel Grammar Check**: `rayon`-accelerated `is_valid` with the same failure reasons as Python (`egmof-rs validate` prints them; the one exception is a non-SELFIES token inside a linker, which Python reports as a SELFIES error: usually the decoder raises; where the decoder happens to accept the token, for example as the length index of a branch or ring symbol or as the first token of a linker, the round trip fails instead), plus detection of *novel* SELFIES linkers.
- **Hardware Acceleration**: Windows **DirectML GPU** (`--device dml` / `--device auto`) with automatic CPU fallback (`--device cpu`). On macOS and Linux, DirectML is disabled at compile time and `--device auto` uses CPU (`--device dml` warns once and falls back to CPU).
- **Workbench Integration**: Can be invoked as a subprocess backend from `zao-workbench` (the output CSV keeps its `filename,wmse,pred_value` schema).

---

## 1. Export ONNX Models from EGMOF Checkpoints

From the repository root, use a Python environment with the EGMOF dependencies plus `onnx` and `onnxruntime`. The released H₂ random forest was serialized with scikit-learn 1.6.1. Use that version when exporting the published model.

```bash
uv sync
uv pip install onnx "onnxruntime>=1.31" "scikit-learn==1.6.1"
uv run --no-sync python scripts/download_task_ckpt.py
uv run --no-sync python scripts/export_onnx.py
```

Use `scripts/export_onnx.py --help` to select a different task, config, RF pickle or output directory. Set `--no-rf` to export the neural networks and metadata alone. WMSE weights come from the random forest when supplied, then the task config, and default to equal weights when both sources are absent. Every exported graph is checked against PyTorch or scikit-learn before publishing the bundle.

This generates `egmof-rs/models/`:
- `prop2desc_unet.onnx` (14.04 MB)
- `desc2mof_encoder.onnx` (10.09 MB)
- `desc2mof_decoder.onnx` (18.16 MB)
- `mof2desc_encoder.onnx` (9.55 MB)
- `rf_model.onnx` (52.54 MB, optional Random Forest property predictor)
- `metadata.json` (vocabulary, `topo_cn_dict`, `bb_cn_dict`, `selfies2bb`, scalers incl. `eps`, feature importances, decoder capacity, checkpoint betas, property name/unit)

Metadata written by older versions of the export script still loads: missing `eps` fields default to `1e-6`, and `selfies2bb` is rebuilt from `bb2selfies`. Two SELFIES strings are each shared by two building blocks (E12/E36 and E23/E24); inverting in sorted order keeps the later name (E36, E24), which is exactly what Python's `selfies2bb.pkl` holds.

---

## 2. Build, Test & Run

Use stable Rust 1.92 or later. The locked `ort` release requires ONNX Runtime C API 31.

```bash
cd egmof-rs
cargo test --release --locked      # unit tests + grammar parity against the Python golden file
cargo build --release --locked

# Run on CPU in batches of 16. On Windows, use --device dml for DirectML.
./target/release/egmof-rs generate --models-dir models --target 25.0 --num-samples 64 \
    --batch-size 16 --sampler ddim --steps 50 --topk 5 --constrain-grammar \
    --output ../output/rs_ddim50.csv

./target/release/egmof-rs inspect  --models-dir models              # what is in metadata.json
./target/release/egmof-rs validate --models-dir models --input t.json  # grammar check, no models
```

`validate` reads sequences in egmof-rs beam format: a leading `[SOS]` (id 1) is dropped. Python's `generate_beam` output has it removed already, so prepend `1` to those sequences before checking them.

| `generate` flag | Default | Meaning |
| --- | --- | --- |
| `--target` | 25.0 | property value to condition on |
| `--num-samples` | 64 | descriptor samples; each yields at most one MOF (its best of `--topk` beams), so the CSV has at most this many rows: only samples whose pick is grammar-valid with WMSE < `--wmse-target` are written |
| `--batch-size` | all requested samples | maximum samples per inference batch |
| `--sampler`, `--steps` | `ddim`, 50 | `ddpm` always uses all `T` steps |
| `--ddim-eta` | 0.0 | DDIM noise scale from 0 to 1 |
| `--topk` | 5 | beam width |
| `--temperature` | 1.0 | `log_softmax(logits / T)` in beam search |
| `--max-len` | exported decoder capacity, 512 on legacy bundles | maximum generated tokens, including EOS |
| `--constrain-grammar` | off | limit decoding to canonical MOF token sequences |
| `--length-penalty` | **0.0** | GNMT exponent α; 0 = off (Python default) |
| `--wmse-target` | 0.5 | selection threshold |
| `--hit-window` | prop2desc `target_std` | half-width of the hit-rate window in the summary |
| `--device` | `cpu` | `cpu`, `dml`, `auto` |
| `--threads` | 4 | ONNX Runtime intra-op threads per session |
| `--seed` | 42 | seed for diffusion noise |

Keep the sampler, batch size, model bundle and provider fixed to repeat a seeded run. Changing batch size can change how the random stream is consumed. New decoder exports return one vocabulary row per active beam. Existing full-sequence exports remain supported.

### Building where the ONNX Runtime CDN is unreachable

`ort` downloads prebuilt binaries at build time. Behind a firewall, link against the library shipped in the `onnxruntime` Python wheel instead (Linux shown; on macOS use the `.dylib` and `DYLD_LIBRARY_PATH`):

```bash
pip install -U "onnxruntime>=1.31"   # Cargo.lock pins ort 2.0.0-rc.15, which requests ONNX Runtime C API 31
CAPI=$(python -c "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))")
ln -sf "$CAPI"/libonnxruntime.so.1.* "$CAPI/libonnxruntime.so"; ln -sf "$CAPI"/libonnxruntime.so.1.* "$CAPI/libonnxruntime.so.1"
export ORT_LIB_LOCATION=$CAPI ORT_PREFER_DYNAMIC_LINK=1 LD_LIBRARY_PATH=$CAPI   # keep these set for every cargo command
cargo test --release --locked && cargo build --release --locked
```

The binary is linked dynamically, so `LD_LIBRARY_PATH=$CAPI` must also be set whenever you run `./target/release/egmof-rs`; without the variables a later `cargo build` tries the CDN again. `cargo test` starts ONNX Runtime only when `EGMOF_PARITY_DIR` is set, and `--help` / `inspect` never do, so check the setup with a short `generate` run: an ONNX Runtime older than 1.31 fails there with "The requested API version [31] is not available".

---

## 3. How parity with Python is tested

| Test | What it compares | Where |
| --- | --- | --- |
| Grammar | `validator::check` / `decode_token2mof` vs. Python `is_valid` / `decode_token2mof` on 433 sequences (40 MOFs assembled at random from the real topology and building-block library, 391 corruptions of them of 11 kinds, and 2 edge cases: empty and topology-only), including the exact failure-reason strings (except for a non-SELFIES token inside a linker, where only the verdict is compared) | `tests/grammar.rs`, `tests/data/grammar_golden.json` |
| Beam search | `beam::generate_beam` through ONNX Runtime vs. PyTorch `Decoder.generate_beam` on a tiny random Desc2MOF: **155 beams in 8 configurations** (beam widths 1–5, temperature 1.0–1.7, GNMT α = 0 / 0.6 / 2.0, a run capped by `max_len`, and a decoder biased so that live beams emit `[PAD]`) must match token for token; ten planted bugs (length, memory, cache, `[PAD]` handling, …) each make it fail | `tests/parity.rs`, fixtures from `tests/parity/make_fixtures.py onnx` |
| End-to-end | `generate` with DDPM, batched stochastic DDIM, session reuse, and a grammar-valid fixture that checks the chosen name and RF prediction in CSV | `tests/engine.rs` and CI job `parity` |
| Unit | schedules (incl. DDIM recovering `x0` from oracle noise), scaler `eps` placement (incl. the desc2mof encode/decode hops), GNMT formula, beam selection and the pass rule | `src/*.rs` |

The golden files are produced **by the original Python functions**, not by a re-implementation. CI regenerates the grammar file and fails if it differs from the committed one.

**One documented difference:** for a multi-token SELFIES segment Python also requires the round trip `selfies.encoder(selfies.decoder(s)) == s`. Rust does not ship a SELFIES implementation; instead it requires every token of the segment to be a SELFIES symbol and reports linkers that are not in the library as `novel` (summary line in `generate`, column in `validate`). All 248 library SELFIES pass Python's round trip, so a sequence that Rust accepts and Python rejects always contains a novel linker; the grammar test checks this on its 433 sequences.

---

## 4. Earlier Python parity fixes

| Area | Before | Now | Why it matters |
| --- | --- | --- | --- |
| `--max-len` default | 64 | 512 | Library organic blocks are long: median 44 SELFIES tokens over all 248 (two-connected edges alone: median 36, max 92; the hexatopic organic node N704: 298); 7 of the 40 golden library MOFs need more than 64 tokens and were cut off, which shows up as invalid beams |
| Length penalty | always α = 0.6, length counted SOS | off by default (`--length-penalty`), length excludes SOS like Python | Python's `run_desc2mof` calls `generate_beam` without the penalty |
| Scaler `eps` | dropped; `std ≈ 0` replaced by 1 | `(x − mean)/(std + 1e-6)` exactly where Python uses it | 27 descriptor columns have std = 0, so the inputs to Desc2MOF differed on those columns |
| MOF names | raw SELFIES printed for library linkers | mapped back through `selfies2bb` (`pcu+N101+E1`) | 36 of 40 golden library MOFs contain a SELFIES linker |
| DDIM schedule | `steps + 1` network calls | exactly `steps`, from `T` to 1 | `--steps 50` now means 50 |
| `[PAD]` emitted by a live beam | decoder output read at the last position; exported decoder did not mask `[PAD]` keys | read at index (number of non-`[PAD]` tokens − 1) and `[PAD]` keys masked, as in Python's `next_logits` (once a `[PAD]` sits inside the row, that index is not the rightmost non-`[PAD]` position) | rare with trained weights, but the beams diverged from Python after it. **Re-export the decoder** with the new `scripts/export_onnx.py` |
| Beam search cost | decoder run on all beams, memory copied every step | only live beams, memory re-gathered only when that set changes | finished beams no longer cost decoder time |
| Robustness | silent wrong results on bad input | checks for empty runs, `topk > vocab`, `max_len > 512`, non-standard scalers, mismatched metadata lengths | readable errors instead of panics |
| CLI | `generate` | + `inspect`, `validate`, `--hit-window`; summary shows grammar-valid beams and novel linkers; property name/unit from metadata | |

---

## 5. Published H₂ Checkpoint Smoke Test

A Linux CPU run with the published 18463 bundle used a target of 25 g/L, 12 samples, batches of 4, width 3, 20 DDIM steps and seed 42. The default search yielded 35 of 36 grammar-valid beams. With `--constrain-grammar`, 36 of 36 passed. Both runs wrote 12 identical selected rows with WMSE below 0.5. The mean RF prediction was 24.90 g/L.

## 6. Historical Benchmark (RTX 2080 8 GB, `num_samples=64`, `topk=5`, Target H₂ = `25.0 g/L`)

> These numbers were measured **before** the parity fixes above: `--max-len 64`, GNMT α = 0.6 with SOS counted in the length, the old `std ≈ 0 → 1` scaler (no eps) and the old `steps + 1` DDIM schedule (51 network calls for `--steps 50`). Only the first two can be approximated with flags (`--max-len 64 --length-penalty 0.6`; the length now excludes SOS), so the current binary cannot reproduce these numbers. The lower Rust pass rate in the 'Valid & WMSE < 0.5' column (84–86 % vs. 97 %) is consistent with the 64-token cap; a re-measurement with the new defaults is still to be done.

| Engine / Mode | `Prop2Desc` | `Desc2MOF` (`k=5`) | `MOF2Desc` + Valid + RF | **Total Gen Time** | Valid & WMSE < 0.5 | Predicted H₂ (`mean ± std`) | Hit Rate ($\pm 1\sigma = 7.49$ g/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python PyTorch (CUDA, `batch_size=16`, DDPM-1000)** | 12.306 s | 12.705 s | 0.417 s | **25.428 s** | 62 / 64 (96.9%) | 24.90 ± 2.70 g/L | 98.4% |
| **Rust `egmof-rs` (DirectML GPU, DDPM-1000)** | 16.509 s | **6.072 s** | **0.049 s** | **22.629 s** | 54 / 64 (84.4%) | 24.42 ± 2.42 g/L | **100.0%** |
| **Rust `egmof-rs` (DirectML GPU, DDIM-50)** | **1.253 s** | **6.108 s** | **0.048 s** | **7.410 s** | 55 / 64 (85.9%) | 24.32 ± 2.94 g/L | **96.4%** |

*(Python PyTorch at `batch_size=64` exceeded RTX 2080 8 GB VRAM during 512-step `generate_beam`, requiring `batch_size=16`; `egmof-rs` ran `num_samples=64` in a single batch.)*

## License

MIT, same as the EGMOF repository (see [`../LICENSE`](../LICENSE), © 2026 Yeonghun Kang). The paper figures in `docs/figures` are [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (Han, Kang *et al.*, *Nat. Commun.* 2026).
