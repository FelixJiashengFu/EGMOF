# Chapter 7 · egmof-rs: porting a model faithfully, and proving it

> 中文版: [../zh/07-rust-engine.md](../zh/07-rust-engine.md) · Index: [../README.md](../README.md) · Engine README: [../../../egmof-rs/README.md](../../../egmof-rs/README.md)

**Goals**

1. Map every Python inference step to its Rust counterpart.
2. Understand the ONNX boundary: what is exported, what is re-implemented.
3. Learn the testing pattern used here: *golden files produced by the original code*, plus mutation checks that prove the tests can fail.

---

## 7.1 The map

| Stage | Python (`src/egmof/`) | Rust (`egmof-rs/src/`) | Exported as ONNX? |
| --- | --- | --- | --- |
| target scaling | `prop2desc.utils.Scaler.standard_encode_target` | `ScalerConfig::encode_target` | no (arithmetic) |
| UNet ε-prediction | `prop2desc.unet.Unet1D` | `prop2desc_unet.onnx` | **yes** |
| DDPM loop | `Prop2Desc.sample` | `diffusion::sample_descriptors` (`Ddpm`) | no |
| DDIM loop | (none) | `diffusion::ddim_update` | no |
| descriptor rescaling | `prop2desc` decode → `desc2mof` encode | `ScalerConfig::decode(.., true)` → `Metadata::encode_desc2mof` | no |
| encoder | `Decoder.pos_encoder` + `Encoder` | `desc2mof_encoder.onnx` | **yes** |
| one decoder step | `Decoder.next_logits` (inside `generate_beam`) | `desc2mof_decoder.onnx` via `beam::OnnxStepModel` | **yes** |
| beam search | `Decoder.generate_beam` | `beam::beam_search` | no |
| grammar + names | `desc2mof.utils.is_valid`, `decode_token2mof` | `validator::check`, `decode_token2mof` | no |
| re-encoding | `MOF2Desc` / `MOFEncoder` | `mof2desc_encoder.onnx` | **yes** |
| WMSE + selection | `generate.run_mof2desc_and_select` | `wmse::run_mof2desc_and_select`, `select_beam` | no |
| property estimate | sklearn RF | `rf_model.onnx` (via `skl2onnx`) | **yes** |

Rule of thumb: **neural networks cross the boundary as ONNX graphs; control flow and bookkeeping are re-implemented.** Neural-network graphs are checked numerically at export (`scripts/export_onnx.py`, `max |diff| ≤ 1e-2`; for the decoder it is ~10⁻⁶); for the RF graph the difference from scikit-learn is only printed. The re-implemented parts are where bugs hide, so that is where the tests are.

Two export details. The decoder wrapper re-implements multi-head attention with plain matrix products (`_mha_forward`) so the exported graph has no fused kernels whose semantics differ between runtimes. And the decoder is exported **without a KV cache**: each step re-runs the whole prefix, so a sequence of length `T` costs `O(T²)` work (step `t` repeats the projections, feed-forward layers and output head for all `t` positions). Self-attention adds an `O(T³)` term, but at this model size (`d = 256`, 3 layers) it is only about 12 % of the work even at `T = 512`. With cached keys/values each step handles one new position. Adding cached keys/values as extra ONNX inputs/outputs is the obvious next speed-up.

## 7.2 The bugs, and how each was caught

The first port worked and was fast, but it diverged from Python in ways that a quick visual check would not reveal:

| Bug | Symptom | How it was found |
| --- | --- | --- |
| `max_len = 64` | beams truncated mid-linker → invalid | library statistics (all 248 organic blocks: median 44 SELFIES tokens, max 298; two-connected edges alone: median 36, max 92); 7 of 40 golden library MOFs exceed 64 tokens |
| GNMT α = 0.6 always on; length counted SOS | different beam ranking from Python | reading `run_desc2mof`; the parity test's `gnmt_strong_k5` run fails if SOS is counted in the length (a constant +1) |
| scaler `eps` dropped, `std≈0 → 1` | different Desc2MOF inputs on 27 columns | `std_all.csv` has 27 exact zeros (Chapter 2) |
| SELFIES not mapped back to names | raw SELFIES as `filename` | the grammar golden test compares names with Python |
| DDIM ran `steps + 1` network calls | `--steps 50` meant 51 | unit test asserting `len == steps` |
| a live beam that emits `[PAD]` | Python masks `[PAD]` keys and reads the output at index (number of non-`[PAD]` tokens − 1), which is the last position while the row has no `[PAD]` but not the rightmost non-`[PAD]` position once a live beam goes on after one; Rust read the last position and the exported decoder masked nothing, so the beams diverged after a `[PAD]` | an independent review of this PR; now covered by a fixture decoder biased towards `[PAD]` |

Everything else (`topk ≥ 1`, `max_len ≤ 512`, scaler mode, metadata lengths) now fails with a readable error instead of producing silent nonsense.

## 7.3 The testing pattern

**Golden files from the original code.** A re-implementation tested against itself proves nothing. `egmof-rs/tests/parity/make_fixtures.py` imports the *original* Python functions and records their outputs:

* `grammar` → `tests/data/grammar_golden.json`: 433 sequences (40 random library MOFs built with the real `bb2tkn`, plus 11 kinds of corruption: dropped segment, double `[SEP]`, wrong building block, non-topology first token, truncation at 64, a missing `[Lr]`, a mutated SELFIES symbol, relabelled CN tokens, a SELFIES symbol in a building-block slot, a node token inside a linker, and a stray `[SOS]` in the middle; plus 2 edge cases, an empty and a topology-only sequence). Python's verdicts, *exact failure-reason strings* and names are stored; `tests/grammar.rs` must reproduce them. The one exception is a non-SELFIES token inside a linker: Rust names the token, Python only sees its SELFIES check fail (usually the decoder raises; where the decoder happens to accept the token, for example as the length index of a `[Branch]` or `[Ring]` symbol or as the first token of a linker, the round trip fails instead), so for those cases only the verdict is compared. CI regenerates the file and fails if it changed, and `tests/test_grammar.py` checks it from the Python side.
* `onnx` → a tiny random `Desc2MOF` (real class, `hid_dim = 32`), exported with the real wrappers, plus the sequences PyTorch's `generate_beam` returns in 8 configurations. Two choices keep the fixture honest: the cross-attention weights are scaled up so that different descriptors decode to different beams (otherwise a bug that mixes up samples goes unseen), and a second decoder, identical except for a bias towards `[PAD]`, makes live beams emit `[PAD]`. `make_fixtures.py` refuses to write fixtures in which no beam finishes, no live beam emits `[PAD]`, or every sample of a beam run decodes to the same beams. `tests/parity.rs` replays everything through ONNX Runtime: **155/155 beams identical**. The same directory doubles as a `--models-dir` for a `generate` smoke run, which only checks that every stage runs (random weights give no grammar-valid MOFs).

**Mutation checks: can the test fail?** A test that cannot fail is decoration. Each of these bugs was planted on purpose and must make the parity test fail: SOS counted in the length; the length growing by 2 per step; a frozen beam's length still growing; ranking by the raw instead of the penalised score; temperature ignored; `max_len − 1` steps; every row reading sample 0's encoder memory; the memory cache keyed on the number of live rows instead of the set; the output read at the last position instead of at index (number of non-`[PAD]` tokens − 1) (reading at the rightmost non-`[PAD]` position fails too); and a decoder exported without the `[PAD]` mask. All ten are caught. The first version of the fixture missed three of them (SOS in the length, the cache bug and the `[PAD]` read), which is why it now scales cross-attention, adds the `[PAD]` decoder and checks that samples differ. The odd-looking configuration list (α = 2 with temperature 1.3, a run capped at 5 tokens) exists for the same reason.

**One honest gap.** Python rejects some SELFIES segments by the round trip `encoder(decoder(s)) == s`. Rust has no SELFIES implementation, so it cannot. Instead of hiding this, `validator.rs` reports such linkers as *novel*, `generate` prints how many passing MOFs contain one, and the grammar test checks, on its 433 sequences, that every sequence Rust accepts and Python rejects contains such a linker. (That holds in general too: all 248 library SELFIES pass Python's round trip, so a failing one cannot be a library linker.)

> 📖 **Textbook link.** Klabnik & Nichols, *The Rust Programming Language*, **Ch. 11 "Writing Automated Tests"** (unit vs. integration tests, the `tests/` directory) and **Ch. 16 "Fearless Concurrency"** (why `rayon`'s `par_iter` over read-only metadata is data-race free). Golden-file (characterisation) testing: Feathers, *Working Effectively with Legacy Code* (Prentice Hall, 2004), the chapter on characterisation tests.

## 7.4 Reproduce everything yourself

```bash
# Python side (CPU is enough)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install lightning transformers "pandas<3" scikit-learn selfies omegaconf einops pyyaml tqdm requests "numpy<2" pytest onnx onnxscript onnxruntime
python -m pytest -q tests                                              # 21 Python tests

# Rust side
python egmof-rs/tests/parity/make_fixtures.py onnx /tmp/egmof-parity
cd egmof-rs
EGMOF_PARITY_DIR=/tmp/egmof-parity cargo test --release                 # unit + grammar + beam parity
cargo run --release -- generate --models-dir /tmp/egmof-parity --num-samples 4 --steps 5 --max-len 48
```

With the real checkpoints:

```bash
pip install skl2onnx                      # otherwise the RF export is skipped and there is no pred_value
python scripts/download_task_ckpt.py      # H2 uptake checkpoints from Zenodo
python scripts/export_onnx.py             # writes egmof-rs/models/
cd egmof-rs && cargo run --release -- generate --models-dir models --target 25.0
```

Keep the defaults (`--max-len 512`, DDIM with 50 steps). Do **not** reuse `--max-len 48 --steps 5` from the smoke run: 21 of the 40 golden library MOFs need more than 48 tokens. Re-measuring the benchmark table with the new defaults is left as an exercise, and it is a genuinely useful one.

## Exercises

1. Add a KV cache to the decoder export: which ONNX inputs and outputs are needed per layer? How does the per-step cost change?
2. Write a Rust test showing that `validate_batch` returns the same verdicts as a sequential loop. Why is this guaranteed by construction?
3. The DDIM sampler is deterministic given the initial noise. Design an experiment that measures how far DDIM-50 samples drift from DDPM-1000 samples in descriptor space (hint: Chapter 6's 1-D EMD per descriptor, weighted by feature importance).

<details><summary>Hints</summary>

1. Per decoder layer: the self-attention keys and values of the positions already generated (`past_key`, `past_value`, shape `[rows, heads, t, head_dim]`) as inputs and the same with `t + 1` positions as outputs. The cross-attention keys and values of the encoder memory do not change between steps, so compute them once. A step then processes one new position: `O(1)` projections and `O(t)` attention instead of `O(t)` and `O(t²)`. Keep the `[PAD]` key mask over the cached positions, and remember that beams are reordered after every step, so the cache must be gathered with the same beam indices.
2. `check` and `decode_token2mof` are pure functions of `(seq, &meta)`: no shared mutable state, so the order of evaluation cannot matter, and rayon's indexed `par_iter().map().unzip()` writes each result at its input's position. The test: compare `validate_batch(&seqs, &meta)` with `seqs.iter().map(...)` on the golden sequences.
3. Fix the target and draw `N` initial noises; run DDIM-50 and DDPM-1000 from the same noises; for each of the 183 descriptors compute the 1-D EMD between the two sets of `N` values (in the scaled space) and take the importance-weighted mean. Compare it with the same number for two DDPM-1000 runs with different seeds: that is the noise floor, and DDIM only "drifts" by what exceeds it.
</details>
