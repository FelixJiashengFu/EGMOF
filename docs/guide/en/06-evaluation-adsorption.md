# Chapter 6 · Judging the output: adsorption, GCMC and generative metrics

> 中文版: [../zh/06-evaluation-adsorption.md](../zh/06-evaluation-adsorption.md) · Index: [../README.md](../README.md)

**Goals**

1. Know what "H₂ uptake at 77 K and 5 bar, in g/L" means physically and how it is computed (GCMC).
2. Define validity, hit rate, uniqueness and novelty precisely, and spot the traps in each.
3. Read the paper's Fig. 5 (Earth Mover's Distance vs. feature importance) as a statement about what the diffusion model learned.

The paper's results are summarised figure by figure in the main README (section 7 / 第 6 节). This chapter supplies the background needed to judge them.

---

## 6.1 Adsorption in one page

Gas molecules near a solid surface feel an attractive potential (van der Waals dispersion, plus electrostatics for polar gases). At equilibrium more molecules sit in the pores than in the same volume of bulk gas; the excess is **adsorption**. For H₂ the interaction is weak (a few kJ mol⁻¹), so useful amounts adsorb only at cryogenic temperature (77 K, liquid nitrogen) and moderate pressure. *Volumetric* uptake (g of H₂ per L of crystal) is what matters for a tank, which is why density (Chapter 2) converts between per-gram and per-litre numbers.

Simple isotherm models (Langmuir: monolayer, independent sites) give intuition: uptake rises with pressure and saturates when sites fill. MOFs with high void fraction and surface area per volume have more "sites", which is why `vf` and `sa` dominate the H₂ feature importances (Chapter 5).

> 📖 **Textbook link.** Atkins & de Paula, *Physical Chemistry*, the chapter on processes at solid surfaces (adsorption isotherms; chapter number depends on the edition). Rouquerol *et al.*, *Adsorption by Powders and Porous Solids* (2nd ed., 2014), introductory chapters on physisorption. Ruthven, *Principles of Adsorption and Adsorption Processes* (Wiley, 1984).

## 6.2 GCMC: how the labels were made

The 18,463 H₂ labels come from **grand-canonical Monte Carlo** (GCMC, RASPA). In the grand-canonical ensemble the volume `V`, temperature `T` and chemical potential `μ` (set by the gas pressure through an equation of state) are fixed; the number of adsorbed molecules fluctuates. A simulation repeatedly proposes to

* move or rotate a molecule (accepted with the Metropolis rule),
* insert a molecule at a random position,
* delete a random molecule,

with acceptance probabilities chosen so that configurations are visited with the grand-canonical weight `∝ exp(β μ N − β U) / (Λ^{3N} N!) · V^N`. The average `⟨N⟩` is the uptake. The paper also uses GCMC to verify generated structures (e.g. a 25 g/L target giving 25.03 g/L in Fig. 2b).

> 📖 **Textbook link.** Frenkel & Smit, *Understanding Molecular Simulation* (2nd ed., Academic Press, 2002), **Ch. 3** (Monte Carlo, Metropolis) and **Ch. 5 "Monte Carlo Simulations in Various Ensembles"** (§5.6 grand-canonical ensemble). Metropolis sampling in ML texts: Bishop, *PRML*, **Ch. 11 "Sampling Methods"**.

## 6.3 Metrics, precisely

Let `G` be the set of generated MOFs for a target `y*`, and `σ` the training standard deviation of the property.

| Metric | Definition | Trap |
| --- | --- | --- |
| **Validity** | fraction of `G` that passes the grammar (`is_valid`) and, for built CIFs, the geometry/chemistry checks (in this repository the builder's atom-count, metal and 4.5 Å cell-length filters; the paper also applies MOFChecker and MOSAEC) | grammar validity ≠ synthesisability; always say which checks were applied |
| **Hit rate (ε = 1σ)** | fraction of valid MOFs with `\|y(m) − y*\| ≤ σ` | `y(m)` from a surrogate (RF, PMTransformer) is cheaper but noisier than GCMC; with σ = 7.49 g/L the window for H₂ is 15 g/L wide |
| **Uniqueness** | distinct names / valid names | beam search with the same descriptor can return duplicates |
| **Novelty** | fraction not in the training set; for building blocks, SELFIES linkers not in the PORMAKE library | novel ≠ good; check synthetic accessibility (the paper reports SCScore < 4) |

`egmof-rs generate` reports, per run: grammar-valid beams, samples passing "valid & WMSE < target", the RF-predicted hit rate (window = ±`target_std` by default, `--hit-window` to change it), and how many passing samples contain a novel linker.

## 6.4 Earth Mover's Distance and Fig. 5

To ask *which descriptors the diffusion model actually moves* when the target changes, the paper compares the distribution of each descriptor in the training data with its distribution in generated samples, using the **Earth Mover's (Wasserstein-1) distance**. In 1-D it has a closed form, the area between the two cumulative distribution functions:

```
W1(P, Q) = ∫ | F_P(x) − F_Q(x) | dx
```

Fig. 5 plots EMD against RF feature importance. For H₂, `vf` and `sa` have both high importance and high EMD (the model moves what matters), while `mc-chi-0-all` barely moves. For band gaps the picture flips to metal-centre RACs. This is a nice sanity check that conditioning works *for the right reasons*.

```python
# 1-D EMD in three lines (equal-size samples): sort both and average the gaps.
import numpy as np
def emd_1d(a, b): return np.mean(np.abs(np.sort(a) - np.sort(b)))
```

> 📖 **Textbook link.** Peyré & Cuturi, *Computational Optimal Transport* (Now Publishers, 2019), the chapters introducing the Wasserstein distance and its 1-D closed form.

## Exercises

1. With `target_mean = 15.87` and `σ = 7.49` g/L, what is the hit window for a 30 g/L target? What fraction of a normal training distribution already lies in it?
2. Why can hit rate *increase* when validity decreases? Give a concrete mechanism in EGMOF.
3. Prove the `emd_1d` shortcut for two samples of equal size `n` (hint: the optimal transport plan between sorted 1-D samples is the identity matching).

<details><summary>Hints</summary>

1. [22.51, 37.49] g/L; `P(z ∈ [0.89, 2.89]) ≈ 0.185` for a normal distribution, so a random training MOF hits ~19 % of the time. A hit rate must beat that baseline to mean anything.
2. Stricter filtering (lower `wmse_target`) removes more samples but keeps those whose descriptors match the request, which are more likely to hit.
</details>
