# Chapter 5 · MOF2Desc, WMSE and the random forest: choosing among beams

> 中文版: [../zh/05-mof2desc-wmse-rf.md](../zh/05-mof2desc-wmse-rf.md) · Index: [../README.md](../README.md)

**Goals**

1. Explain why a generator benefits from an *inverse* model that checks its work.
2. Derive the weighted MSE used for selection and say where the weights come from.
3. Know what the random-forest `pred_value` is (an estimate, not a measurement) and its caveats.

---

## 5.1 The problem: many recipes, one descriptor

Desc2MOF returns `k = 5` beams per requested descriptor. Several can be grammatically valid but describe different MOFs, because the map MOF → descriptor is many-to-one (Chapter 2). Which beam should we keep?

EGMOF's answer: *re-encode each beam back into descriptor space and keep the one that lands closest to what was asked for.* That needs a model going the other way, MOF tokens → descriptors: **MOF2Desc**.

## 5.2 MOF2Desc in one table

| Part | What it does | Code |
| --- | --- | --- |
| input cleaning | drop `[PAD] [SOS] [EOS]`, right-pad, attention mask | `Desc2MOFOutputDataset` (Python), `run_mof2desc` (Rust) |
| embedding | token + learned position embeddings, a learnable `[CLS]` vector in front | `MOFEncoder` |
| encoder | 3 pre-norm Transformer layers (GELU, FF 512) | `MOFEncoder.encoder` |
| pooling | take the `[CLS]` output, add a residual MLP | `pooled + mlp(pooled)` |
| head | `Linear(256, 183)` → predicted *scaled* descriptor | `regressor` |

It is a regression Transformer trained with MSE on the same ~500k PORMAKE MOFs as Desc2MOF. Using `[CLS]` pooling is the BERT recipe: one vector summarises the whole sequence.

> 📖 **Textbook link.** Encoder-only Transformers and `[CLS]` pooling: Prince, *Understanding Deep Learning*, **Ch. 12** (BERT-style encoders); Bishop & Bishop, **Ch. 12**. Using a learned inverse model as a verifier is a form of *cycle consistency*; the same idea appears as reconstruction error in autoencoders (Prince **Ch. 17**, Bishop & Bishop **Ch. 19**).

## 5.3 Weighted MSE

For a target descriptor `x` and a beam's re-encoded descriptor `x̂` (both in the scaled desc2mof space):

```
WMSE(x, x̂) = Σ_d w_d (x̂_d − x_d)² / Σ_d w_d
```

The weights `w_d` are the **feature importances of a random forest** trained to predict the target property from descriptors. So the distance cares most about the descriptors that matter for *this* property. For the H₂ task (`config/h2uptake/18463.yaml`) the void fraction `vf` alone carries **0.80** of the total weight and the surface area per volume `sa` another **0.08**; the 27 constant RAC columns (Chapter 2) get exactly 0, and so does `lc-I-0-all`, which is constant in this task's training set (28 zeros in all). In practice WMSE for H₂ is "does the beam have the requested porosity". Dividing by `Σ w_d` makes the number comparable across tasks; the default acceptance threshold is `wmse < 0.5` (in units of squared standard deviations).

**Selection rule** (`run_mof2desc_and_select` in `generate.py`, `select_beam` in `egmof-rs/src/wmse.rs`):

1. among *valid* beams, take the one with minimum WMSE;
2. if no beam is valid, report beam 0 (Python: `argmin` over an all-`inf` row returns 0) but mark the sample as failed;
3. a sample *passes* iff some beam is valid **and** the chosen WMSE `< wmse_target`.

The Python tests in `tests/test_selection.py` check all three rules with a stub MOF2Desc, including a valid beam whose WMSE is exactly the target (it fails: the comparison is strict). In Rust, `selection_prefers_lowest_wmse_among_valid` checks rules 1–2 including numpy's tie-breaking (first index wins), and `pass_rule_needs_a_valid_beam_and_wmse_strictly_below_target` checks rule 3.

## 5.4 The random forest: where `pred_value` comes from

A random forest (Breiman, *Mach. Learn.* **45**, 5 (2001)) averages many decision trees, each grown on a bootstrap sample with a random subset of features considered at each split. EGMOF uses it twice:

* **weights**: `feature_importances_` (mean decrease in impurity) become `w_d` above;
* **prediction**: the chosen beam's re-encoded descriptor is decoded to physical units, re-scaled with the RF's own scaler, and fed to the forest → `pred_value`.

Be precise about what `pred_value` is: a surrogate model's estimate of the property of a *descriptor predicted from a generated recipe*. Errors compound (MOF2Desc error + RF error). The paper validates hits with GCMC simulations on built structures (Chapter 6); `pred_value` is a fast screen, not a result. Impurity-based importances are also known to favour continuous, high-variance features (Strobl *et al.*, *BMC Bioinformatics* **8**, 25 (2007)); permutation importance would be a more careful choice.

> 📖 **Textbook link.** Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed., 2009), **§9.2 "Tree-Based Methods"** and **Ch. 15 "Random Forests"** (incl. §15.3.2 variable importance). James *et al.*, *An Introduction to Statistical Learning* (2nd ed., 2021), **Ch. 8 "Tree-Based Methods"**.

## 5.5 Precision about scaling (a real parity bug)

The chain of scalers in Stage C is easy to get wrong:

```
MOF2Desc output (desc2mof-scaled)
   │  desc2mof Scaler.decode:  x · std + mean            (no eps!)
   ▼
physical descriptor
   │  RF Scaler.encode:        (x − mean_rf) / (std_rf + 1e-6)
   ▼
RF input ──RF──▶ scaled property ── decode_target: y · target_std + target_mean ──▶ pred_value
```

`egmof-rs/src/metadata.rs` now documents each arrow with the Python function it mirrors; the original Rust port used `/ std` (with `std ≈ 0 → 1`) in the encode steps.

## Exercises

1. Two beams have WMSE 0.12 (invalid) and 0.31 (valid). Which is chosen, and does the sample pass with `wmse_target = 0.5`? With `0.3`?
2. Why compute WMSE in the *scaled* space rather than in physical units?
3. Suggest a cheap way to estimate how much of `pred_value`'s error comes from MOF2Desc rather than from the RF. (Hint: take training MOFs with known descriptors.)

<details><summary>Answers</summary>

1. The valid one (0.31). Passes at 0.5, fails at 0.3.
2. Physical units differ by orders of magnitude (`cv` vs `vf`); unscaled MSE would be dominated by the largest-unit features regardless of the weights.
3. Compare RF(true descriptor) with RF(MOF2Desc(tokens of the same MOF)) on held-out MOFs.
</details>
