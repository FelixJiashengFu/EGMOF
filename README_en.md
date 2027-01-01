# EGMOF: Efficient Generative Model for Metal-Organic Frameworks

[![arXiv](https://img.shields.io/badge/arXiv-2511.03122-b31b1b.svg)](https://arxiv.org/abs/2511.03122)
[![Nature Communications](https://img.shields.io/badge/Nature%20Communications-10.1038%2Fs41467--026--79640--0-0077B5.svg)](https://doi.org/10.1038/s41467-026-79640-0)
[![Zenodo](https://img.shields.io/badge/Zenodo-19362907-blue.svg)](https://zenodo.org/records/19362907)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch-Lightning-792EE5.svg)](https://lightning.ai/)

> 🌐 [简体中文](README.md) | **English**

<a href="https://github.com/FelixJiashengFu/EGMOF#start-of-content" title="Open the repository and select Star at the top right"><img src=".github/star.svg" width="182" height="36" alt="Star this fork · EGMOF"></a>

EGMOF is a PyTorch Lightning-based hybrid Diffusion–Transformer framework for the inverse design of Metal-Organic Frameworks (MOFs). Instead of learning a direct, data-hungry mapping from target properties to 3D crystal coordinates, EGMOF bridges property space and structural space through a universal **183-dimensional physicochemical and geometric descriptor vector**, enabling rapid task adaptation with as few as **1,000 labeled MOFs**.

[**Open the interactive field guide**](https://felixjiashengfu.github.io/EGMOF/) · [Mathematical derivations](docs/guide/model-derivations_en.md) · [Crystal chemistry & adsorption](docs/guide/structure-and-adsorption_en.md) · [Complete repository tree](docs/ARCHITECTURE.md)

<p align="center">
  <a id="paper-fig-1" href="docs/figures/fig1_framework.png"><img src="docs/figures/fig1_framework.png" alt="Figure 1: EGMOF Framework and Architecture" width="90%" /></a>
</p>

**Read Figure 1 from left to right.** A hydrogen uptake target fixes the condition for sampling. The diffusion model proposes a descriptor vector, and the Transformer can decode several crystal recipes from that same vector. Follow one **25 g/L** example through the [model calculations](docs/guide/model-derivations_en.md), then check what a property claim requires in the [adsorption chapter](docs/guide/structure-and-adsorption_en.md). Figure 1 and the six results figures follow Han, Kang *et al.*, [arXiv v3](https://arxiv.org/abs/2511.03122v3), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

> 📚 **Study guide**: [`docs/guide/`](docs/guide/README.md) walks through EGMOF in 7 bilingual chapters (chemistry, machine learning, engineering), maps every concept to a specific textbook chapter ([textbook map](docs/guide/TEXTBOOKS.md)), and includes derivations, worked examples and exercises. This README says *what*; the guide says *why* and *how to check it*.
>
> 🦀 **Rust inference engine**: [`egmof-rs/`](egmof-rs/README.md) runs exported ONNX models with batched inference, optional grammar-constrained decoding, DDPM and configurable stochastic DDIM. The default beam search is checked token for token against PyTorch. See the [Rust engine guide](egmof-rs/README.md) and [Chapter 7](docs/guide/en/07-rust-engine.md).
>
> 🌐 **Related work and ecosystem**: [`docs/RELATED_WORK_en.md`](docs/RELATED_WORK_en.md) places EGMOF in the landscape of MOF generation and inverse design: related methods, metric definitions, datasets, evaluation tools, the tool chain and hydrogen-storage targets, each with its source.

> Forked from [`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF) · Paper: *EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture* ([Nature Communications, 2026](https://doi.org/10.1038/s41467-026-79640-0) · [arXiv:2511.03122](https://arxiv.org/abs/2511.03122))

---

### Table of Contents

- [1. Paper Overview and Core Breakthroughs](#1-paper-overview-and-core-breakthroughs)
- [2. End-to-End Architecture and Tensor Dataflow](#2-end-to-end-architecture-and-tensor-dataflow)
- [3. 183-D Descriptor Space Mathematics](#3-183-d-descriptor-space-mathematics)
- [4. Deep Code-Level Model Anatomy](#4-deep-code-level-model-anatomy)
  - [4.1 Prop2Desc: 1D Conditional DDPM](#41-prop2desc-1d-conditional-ddpm)
  - [4.2 Desc2MOF: Seq2Seq Transformer and Decoding](#42-desc2mof-seq2seq-transformer-and-decoding)
  - [4.3 MOF2Desc: Transformer Encoder and WMSE Guidance](#43-mof2desc-transformer-encoder-and-wmse-guidance)
- [5. Training Hyperparameter Matrix](#5-training-hyperparameter-matrix)
- [6. 3D Crystal Builder and Novel Linker Pipeline](#6-3d-crystal-builder-and-novel-linker-pipeline)
- [7. Experimental Benchmarks and Figure Walkthrough](#7-experimental-benchmarks-and-figure-walkthrough)
  - [7.1 Datasets and Benchmarking Overview](#71-datasets-and-benchmarking-overview)
  - [7.2 Figure-by-Figure Results (Fig. 2 to Fig. 7)](#72-figure-by-figure-results-fig-2-to-fig-7)
  - [7.3 Verified Limitations and Scope](#73-verified-limitations-and-scope)
- [8. Quick Start and Complete Reference Guide](#8-quick-start-and-complete-reference-guide)
  - [8.1 Installation](#81-installation)
  - [8.2 Download Checkpoints](#82-download-checkpoints)
  - [8.3 Create EGMOF Instance](#83-create-egmof-instance)
  - [8.4 Train Models](#84-train-models)
  - [8.5 Generate MOFs](#85-generate-mofs)
  - [8.6 Default Paths](#86-default-paths)
  - [8.7 Sklearn Model (Optional)](#87-sklearn-model-optional)
  - [8.8 Training Config Files and Preset Properties](#88-training-config-files-and-preset-properties)
  - [8.9 Data Format](#89-data-format)
  - [8.10 API Reference](#810-api-reference)
  - [8.11 Project Structure](#811-project-structure)
- 📚 [Study guide: 7 chapters + textbook map](docs/guide/README.md) · 🦀 [egmof-rs README](egmof-rs/README.md) · 🌐 [Related work and ecosystem](docs/RELATED_WORK_en.md)

---

## 1. Paper Overview and Core Breakthroughs

- **Title**: *EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture*
- **Authors**: Seunghee Han¹‡, Yeonghun Kang²,³,⁴‡, Taeun Bae¹, Junho Kim¹, Younghun Kim¹, Varinia Bernales⁵,⁶, Alán Aspuru-Guzik²,³,⁵,⁶,⁷,⁸,⁹,¹⁰,¹¹*, Jihan Kim¹* (‡ equal contribution; * corresponding authors: `jihankim@kaist.ac.kr`, `alan@aspuru.com`)
- **Affiliations**: (1) KAIST; (2) Dept. of Chemistry, Univ. of Toronto; (3) Vector Institute; (4) Sungkyunkwan Univ.; (5) Acceleration Consortium; (6) Dept. of Computer Science, UofT; (7) Dept. of Materials Science and Engineering, UofT; (8) Dept. of Chemical Engineering & Applied Chemistry, UofT; (9) Institute of Medical Science, UofT; (10) CIFAR; (11) NVIDIA.
- **Publication**: *Nature Communications* (2026), DOI: [`10.1038/s41467-026-79640-0`](https://doi.org/10.1038/s41467-026-79640-0) · Preprint: [arXiv:2511.03122](https://arxiv.org/abs/2511.03122) (v1: 5 Nov 2025; v2: 10 Apr 2026; v3: 19 Apr 2026) · Checkpoints: [Zenodo 19362907](https://zenodo.org/records/19362907) · Upstream Repository: [`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF)

### Why Traditional MOF Inverse Design Struggles

1. **Vast Chemical & 3D Structural Space**: Generating valid, chemically synthesizable periodic frameworks directly in 3D atomic coordinates or full molecular graphs is notoriously error-prone.
2. **Scarcity of Property-Labeled Data**: High-accuracy simulated or experimentally measured properties (e.g., gas uptakes at specific $T/P$, bandgaps, thermal stability) are often available for only a few thousand MOFs—far below the **250k–290k** structures required to train end-to-end 3D baselines such as MOFDiff or MOFFUSION.
3. **Prohibitive Retraining Cost Across Tasks**: End-to-end generative models must relearn crystal validity and topology rules from scratch for every new target property.

### EGMOF's Modular Descriptor-Mediated Breakthroughs

- **Two-Stage Decoupling + Reverse Verification**: Inverse design is factored into `Prop2Desc` (target property $\rightarrow$ 183-D descriptor vector), `Desc2MOF` (183-D descriptor vector $\rightarrow$ discrete MOF construction sequence), and `MOF2Desc` (reverse descriptor predictor for Weighted MSE candidate ranking).
- **Pretrain Once, Adapt Everywhere**: `Desc2MOF` and `MOF2Desc` learn a task-agnostic bidirectional mapping between structures and 183-D descriptors on **~500,000** hypothetical PORMAKE MOFs. Adapting to a new target property only requires training the lightweight 1D diffusion model `Prop2Desc`, cutting training time per epoch by **53%** and GPU memory consumption by **82%**.
- **Small-Data Robustness & Novel Chemistry**: Maintains strong validity and hit rates down to **1,000 samples**, and introduces a **30-token SELFIES vocabulary with `[Lr]` connection placeholders** so `Desc2MOF` can invent previously unseen organic nodes and linkers beyond the PORMAKE library.

[Open Figure 1 at full size](docs/figures/fig1_framework.png)

> **Figure 1.** *Schematic Illustration of the Efficient Generation Model for MOFs (EGMOF) and its Architecture. (a) Conceptualization of the descriptor-based inverse design process. (b) Detailed architecture showing the Prop2Desc diffusion model generating the descriptor and the Desc2MOF transformer predicting the MOF structure. The symbol “Ⓒ” denotes concatenate operation.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

---

## 2. End-to-End Architecture and Tensor Dataflow

The top-level [`EGMOF`](src/egmof/egmof.py) orchestrator and [`generate.py`](src/egmof/generate.py) connect the three PyTorch Lightning models (`Prop2Desc`, `Desc2MOF`, `MOF2Desc`), an optional scikit-learn Random Forest (`sk_model`), and the 3D crystal builder (`make_bb` + `name_to_mof`):

```mermaid
flowchart LR
    P["Target Property<br/>(numeric / binary / class / null)"] --> P2D["Prop2Desc (Unet1D)<br/>1D Conditional DDPM (T=1000)"]
    P2D -->|"Sample & inverse-scale<br/>[B, 183] descriptors"| D2M["Desc2MOF (Seq2Seq Transformer)<br/>generate_beam(beam_width=topk)"]
    D2M -->|"[B, topk, 512]"| VAL["is_valid grammar mask"]
    D2M -->|"All candidates"| M2D["MOF2Desc predicts [B*topk, 183]"]
    VAL --> SEL["Weighted path: minimum valid WMSE and cutoff<br/>Unweighted path: see tensor trace below"]
    M2D --> SEL
    SEL -->|"build_cif=True"| BB["selfies2bb / make_bbs<br/>RDKit ETKDGv3 + xTB -> .xyz"]
    BB --> CIF["PORMAKE 3D Assembly<br/>(build_MOFs.py -> .cif)"]
```

### Exact Tensor Shape Trace (`EGMOF.generate`)

1. **`Prop2Desc.sample(num_samples=B, target=target_value)`** ([`egmof.py`](src/egmof/egmof.py#L491-L496)):
   - Scales scalar `target` via `Scaler.encode_target`, samples Gaussian noise $x_T \sim \mathcal{N}(0, I)$ in padded `[B, 1, 184]` space, runs 1,000 reverse DDPM steps, slices `[:, :, :183]`, and inverse-scales via `Scaler.decode()`. The caller squeezes the singleton channel to get `[B, 183]`.
2. **`run_desc2mof(...)`** ([`generate.py`](src/egmof/generate.py#L45-L87)):
   - Wraps `[B, 183]` in `MOFGenDataset` (normalizing with `desc2mof` `mean_all.csv`/`std_all.csv` and unsqueezing to `[B, 183, 1]`).
   - Runs `Desc2MOF.model.generate_beam(..., beam_width=topk, temperature=temperature)` $\rightarrow$ `preds [B, topk, 512]`, reshaped into `B * topk` candidate sequences (`all_output`) and decoded via `decode_token2mof` into MOF name strings (`mof_names`).
3. **`run_mof2desc_and_select(...)`** ([`generate.py`](src/egmof/generate.py#L90-L194)):
   - Validates all `B * topk` sequences via `is_valid(all_output, SEP_TOKEN_ID=3)`.
   - Evaluates sequences with `Desc2MOFOutputDataset` (`[B * topk, 512]`, stripping `PAD`/`SOS`/`EOS` before re-padding) through `MOF2Desc` $\rightarrow$ predicted normalized descriptors `[B * topk, 183]`.
   - With weights available, computes feature-importance-weighted MSE (`cal_wmse`) against scaled target descriptors, picks the lowest-WMSE valid beam per sample, retains candidates satisfying `wmse < wmse_target` (default `0.5`), and optionally computes `pred_value` via `sk_predict`.
   - Returns a Pandas `DataFrame` (`filename`, `wmse` when weights are available, optional `pred_value`, and optional 183 decoded descriptor columns if `return_descriptor=True`).
   - Without weights, Python selects beam 0 and retains the group if any beam is valid. If a later beam passes, an invalid first beam can therefore be returned.
4. **3D Materialization (`build_cif=True`)** ([`egmof.py`](src/egmof/egmof.py#L550-L620)):
   - Detects any token containing `[Lr]`, builds `.xyz` via `make_bb`, resolves `topology+node+edge` with `name_to_mof`, enforces cell/atom/metal validity checks, and populates the `cif` column.

---

## 3. 183-D Descriptor Space Mathematics

EGMOF uses a fixed, ordered **183-dimensional descriptor vector** (defined in [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json) and [`src/egmof/desc2mof/data/feature_name.txt`](src/egmof/desc2mof/data/feature_name.txt)) combining **176 Revised Autocorrelations (RACs)** and **7 Zeo++ geometric features**.

### Revised Autocorrelations (176 Dimensions)

Given a crystal connectivity graph $\mathcal{G}$, starting atom scope $\mathcal{S} \subseteq \mathcal{G}$, topological bond-path distance $d_{ij}$ between atoms $i$ and $j$, and heuristic atomic property $p_i$, product RACs ($P_d$) and difference $D$-RACs ($D_d$) at bond depth $d \in \{0, 1, 2, 3\}$ are defined as:

$$P_d(\mathcal{S}, p) = \sum_{i \in \mathcal{S}} \sum_{j \in \mathcal{G}} p_i \, p_j \, \delta(d_{ij}, d), \qquad D_d(\mathcal{S}, p) = \sum_{i \in \mathcal{S}} \sum_{j \in \mathcal{G}} (p_i - p_j) \, \delta(d_{ij}, d)$$

where $\delta(\cdot, \cdot)$ is the Kronecker delta and $p$ spans electronegativity ($\chi$), nuclear charge ($Z$), identity ($I = 1$), topology/coordination ($T$), covalent radius ($S$), and polarizability ($\alpha$):

| Chemical Scope ($\mathcal{S}$) | Prefix in `feature_name.txt` | Variants | Atomic Properties ($p$) | Depths ($d$) | Dims |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Full Metal SBU** (each SBU, averaged; molSimplify `f-sbu-*`) | `f-{prop}-{d}-all` | Product ($P_d$) | $\chi, Z, I, T, S$ (5) | `0, 1, 2, 3` (4) | **20** |
| **Metal Center** | `mc-*`, `D_mc-*` | Product + Difference ($P_d, D_d$) | $\chi, Z, I, T, S$ (5) | `0, 1, 2, 3` (4) | **40** |
| **Full Ligand** | `f-lig-{prop}-{d}` | Product ($P_d$) | $\chi, Z, I, T, S$ (5) | `0, 1, 2, 3` (4) | **20** |
| **Linker Connecting Region** | `lc-*`, `D_lc-*` | Product + Difference ($P_d, D_d$) | $\chi, Z, I, T, S, \alpha$ (6) | `0, 1, 2, 3` (4) | **48** |
| **Functional Groups** | `func-*`, `D_func-*` | Product + Difference ($P_d, D_d$) | $\chi, Z, I, T, S, \alpha$ (6) | `0, 1, 2, 3` (4) | **48** |

> **Paper vs. Code Note**: The paper's Methods text summarizes the five core RAC properties ($Z, T, I, S, \chi$), whereas `molSimplify`'s `get_MOF_descriptors(..., 3, ...)` and the repository's 183-feature schema (`descriptor_name.json` / `feature_name.txt`) also include polarizability $\alpha$ (`alpha`) in `lc`/`D_lc` and `func`/`D_func`, giving $20 + 40 + 20 + 48 + 48 = 176$ RACs.

### Zeo++ Pore & Geometric Features (7 Dimensions)

Computed with a probe radius of **`1.2 Å`** (`-ha` high-accuracy mode) by [`src/egmof/descriptors/get_all_descriptors.py`](src/egmof/descriptors/get_all_descriptors.py):

1. **Primitive Cell Standardization** (`cif_to_rac`): Loads the `.cif` via `pymatgen.io.cif.CifParser` and converts it to its primitive cell via `s.get_primitive_structure()` before invoking `molSimplify`'s `get_MOF_descriptors(..., 3, ...)`.
2. **Zeo++ Pore Analysis** (`cif_to_zeo`): Executes three `network` commands (auto-downloading and compiling Zeo++ from GitHub if missing):
   - `network -ha -sa 1.2 1.2 5000 <cif>` (5,000 MC samples) $\rightarrow$ `sa` (`ASA_m^2/cm^3`, accessible surface area per volume, the unit of the training data; older code stored the per-cell `ASA_A^2` by mistake), `cv` (`Unitcell_volume`), `density` (`Density`).
   - `network -ha -vol 1.2 1.2 50000 <cif>` (50,000 MC samples) $\rightarrow$ `vf` (`AV_Volume_fraction`, void fraction).
   - `network -ha -res <cif>` $\rightarrow$ `di` (largest included sphere), `df` (largest free sphere), `dif` (largest included sphere along free path).
3. **Column Normalization & Merge** (`_rename_rac_columns`): Maps `f-sbu-*` $\rightarrow$ `f-*-all`, `f-link-*` $\rightarrow$ `f-lig-*`, and appends `-all` to `(D_mc|D_lc|D_func|mc|lc|func)-*` before exporting the 183 columns + `filename`.

---

### Read two pore diameters from a real crystal

Two rows in the bundled Zeo++ output have almost the same largest included sphere. In `ecf+N331+Custom_E30` it is **17.61 Å** and in `srs+N298+E0` it is **17.63 Å**. Follow the two rows across the chart: the largest sphere that can traverse a periodic path measures **9.15 Å** in the first framework and **16.43 Å** in the second. A cavity can accommodate a large guest even when a narrower window limits access.

![Free and included sphere diameters for eight repository CIF examples, sorted by free diameter](docs/illustrations/pore-windows.png)

Each pair comes from one bundled `.res` file. Read the circle against the free-sphere diameter and the diamond against the included-sphere diameter. Together they describe geometric access. To predict equilibrium loading, specify the gas, temperature, fugacity and host–guest interactions. [Raw Zeo++ output](src/egmof/descriptors/cif_opt) · [Plot script](docs/illustrations/plot_pore_windows.py) · [From crystal volume to H₂ uptake](docs/guide/structure-and-adsorption_en.md)

## 4. Deep Code-Level Model Anatomy

### 4.1 Prop2Desc: 1D Conditional DDPM

Implemented in [`src/egmof/prop2desc/model.py`](src/egmof/prop2desc/model.py), [`scheduler.py`](src/egmof/prop2desc/scheduler.py), and [`unet.py`](src/egmof/prop2desc/unet.py).

#### Mathematical Formulation ($T = 1{,}000$)

- **Forward Noising Chain**:
  $$q(X_{1:T} \mid X_0) = \prod_{t=1}^T q(X_t \mid X_{t-1}), \quad q(X_t \mid X_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}\, X_{t-1},\; \beta_t I\right)$$
- **Closed-Form $q$-Sampling (`BetaScheduler.q_sample`)**:
  $$q(X_t \mid X_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t}\, X_0,\; (1-\bar{\alpha}_t)I\right), \quad x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \quad \bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$$
- **Reverse Denoising & Training Objective**:
  $$p_\theta(X_{0:T}) = p(X_T)\prod_{t=1}^T p_\theta(X_{t-1} \mid X_t), \quad p_\theta(X_{t-1} \mid X_t) = \mathcal{N}\left(\mu_\theta(X_t, t, c),\; \sigma_t^2 I\right)$$
  The implementation uses the simplified DDPM objective, an unweighted noise-prediction MSE: `F.mse_loss(pred_noise, noise)` with $t \sim \mathcal{U}\{1, \dots, 1000\}$ (`uniform_sample_t`).
- **Reverse Sampling Step (`Prop2Desc.sample`)**: Iterating $t = 1000, \dots, 1$ with $z \sim \mathcal{N}(0, I)$:
  $$\mu_\theta(x_t, t, c) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon_\theta(x_t, t, c)\right), \quad x_{t-1} = \mu_\theta(x_t, t, c) + \sigma_t z, \quad \tilde{\beta}_t = \sigma_t^2 = \beta_t \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}$$

#### `BetaScheduler` & Zero-Prepend Indexing (`scheduler.py`)

`BetaScheduler._get_betas()` prepends a `0.0` at index `0` (`torch.cat([torch.zeros([1]), betas], dim=0)`), creating a length `T + 1 = 1001` buffer where index `0` corresponds to $\beta_0 = 0, \alpha_0 = 1, \bar{\alpha}_0 = 1, \sigma_0 = 0$, and active diffusion steps run over `1..T`:

- **`linear` (default in `BetaScheduler` and `Prop2Desc`)**: `torch.linspace(beta_start=0.0001, beta_end=0.02, T)`.
- **`cosine` (Nichol & Dhariwal, $s = 0.008$)**: $f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\frac{\pi}{2}\right)$, $\beta_t = \text{clip}\left(1 - \frac{f(t)}{f(t-1)},\, 0.0001,\, 0.9999\right)$.

#### `Unet1D` Layer-by-Layer Tensor Pipeline (`dim=183, in_channels=96, dim_mults=[1, 2], condition='numeric'`)

| Stage / Module | Operation & Implementation Details | Output Tensor Shape |
| :--- | :--- | :--- |
| **Input & Padding** (`parse_descriptor`) | Unsqueeze `[B, 183]` $\rightarrow$ `[B, 1, 183]`; zero-pad by `dim_mults[-1] - (dim % dim_mults[-1]) = 1` | `[B, 1, 184]` |
| **Condition Injection** (`get_cond_batch`) | Broadcast scalar/vector `cond` (`numeric`/`binary`) to `[B, 1, 184]` (or `nn.Embedding(num_classes, cond_dim)` for `class`); concat along `dim=1` (`[B, 1, 184]` if `condition=None`) | `[B, 2, 184]` |
| **Initial Conv** (`init_conv`) | `Conv1d(2, 96, kernel_size=7, padding=3)`; clone output as initial residual `r` | `[B, 96, 184]` |
| **Timestep Embedding** (`time_mlp`) | `SinusoidalPosEmb(96, theta=10000)` $\rightarrow$ `Linear(96, 384)` $\rightarrow$ `GELU` $\rightarrow$ `Linear(384, 384)` | `[B, 384]` |
| **Down Stage 0** (`downs[0]: 96→96`) | 2× `ResnetBlock(96, 96)` (`Conv1d(k=3,p=1)` + `RMSNorm` + FiLM `x * (scale + 1) + shift` + `SiLU` + `Dropout`), `Residual(PreNorm(LinearAttention(96, heads=4, dim_head=32)))` (push 2 skips to `h`), `Downsample(Conv1d(96, 96, k=4, s=2, p=1))` | `[B, 96, 92]` |
| **Down Stage 1** (`downs[1]: 96→192`) | 2× `ResnetBlock(96, 96)` + `Residual(PreNorm(LinearAttention(96)))` (push 2 skips to `h`), `Conv1d(96, 192, k=3, p=1)` (`is_last`, no spatial downsample) | `[B, 192, 92]` |
| **Bottleneck** (`mid`) | `ResnetBlock(192, 192)` $\rightarrow$ `Residual(PreNorm(Attention(192, heads=4, dim_head=32)))` (full dot-product attention) $\rightarrow$ `ResnetBlock(192, 192)` | `[B, 192, 92]` |
| **Up Stage 0** (`ups[0]: 192→96`) | Pop & concat skips twice (`192+96=288` $\rightarrow$ `ResnetBlock(288, 192)`), `Residual(PreNorm(LinearAttention(192)))`, `Upsample(scale_factor=2, mode='nearest') + Conv1d(192, 96, k=3, p=1)` | `[B, 96, 184]` |
| **Up Stage 1** (`ups[1]: 96→96`) | Pop & concat skips twice (`96+96=192` $\rightarrow$ `ResnetBlock(192, 96)`), `Residual(PreNorm(LinearAttention(96)))`, `Conv1d(96, 96, k=3, p=1)` (`is_last`, no upsample) | `[B, 96, 184]` |
| **Final Head** | Concat initial residual `r` $\rightarrow$ `[B, 192, 184]` $\rightarrow$ `ResnetBlock(192, 96)` $\rightarrow$ `Conv1d(96, 1, k=1)` | `[B, 1, 184]` |
| **Post-Processing** (`sample`) | Slice `[:, :, :183]`, apply `Scaler.decode()`, then `squeeze(1)` in the calling function | `[B, 1, 183]` → `[B, 183]` |

---

### 4.2 Desc2MOF: Seq2Seq Transformer and Decoding

Implemented in [`src/egmof/desc2mof/dataset.py`](src/egmof/desc2mof/dataset.py), [`model.py`](src/egmof/desc2mof/model.py), and [`utils.py`](src/egmof/desc2mof/utils.py).

#### Exact 1,885-Token Vocabulary Layout

| Token Category | Token ID Range | Count | Source / Description |
| :--- | :---: | :---: | :--- |
| **Special Control Tokens** | `0 .. 3` | **4** | `PAD=0`, `SOS=1`, `EOS=2`, `SEP=3` |
| **Topologies** | `4 .. 1289` | **1,286** | `topology.txt` (net codes, e.g., `ilc`, `pcu`, `srs`) |
| **Metal Nodes** | `1290 .. 1823` | **534** | `metal_node.txt` (PORMAKE nodes, e.g., `N331`, `N431`) |
| **Metal Edges** | `1824 .. 1843` | **20** | `metal_edge.txt` (predefined metal edges) |
| **Organic SELFIES Subwords** | `1844 .. 1873` | **30** | `selfies.txt` (bracketed SELFIES tokens incl. `[Lr]` connection marker) |
| **Coordination Numbers** | `1874 .. 1884` | **11** | `cn.txt`: `[CN_2]` .. `[CN_10]`, `[CN_12]`, `[CN_24]` |
| **Total Vocabulary** | **`0 .. 1884`** | **1,885** | Verified by `assert self.cn_end == self.total_vocab_size` |

**Formal Sequence Grammar** (`max_token_len = 512`):
```text
[SOS] + topology + ([CN_k] + BB_or_SELFIES_tokens + [SEP])* + [EOS]
```
Each sequence encodes one topology followed by up to **4 building block segments** (at most 2 nodes and 2 edges), where each block is preceded by its coordination number token `[CN_k]` and terminated by `[SEP]`.

#### Encoder–Decoder Architecture (`hid_dim=256, num_heads=8, num_layers=3, ff_dim=1024, dropout=0.1`)

- **Encoder** (`EmbeddingWithPositionalEncoding` + `Encoder`): Maps `[B, 183, 1]` through `Linear(1, 256)` + sinusoidal positional encoding (`max_len=512`) + `Dropout(0.1)` into a 3-layer `nn.TransformerEncoder` (`d_model=256, nhead=8, dim_feedforward=1024`), producing encoder memory `[B, 183, 256]`.
- **Decoder** (`TokenEmbedding` + `PositionalEncodingOnly` + `TransformerDecoder`): Embeds right-shifted target tokens (`Embedding(1885, 256)`) with sinusoidal PE, feeds through a 3-layer `nn.TransformerDecoder` with causal upper-triangular mask (`torch.triu(..., diagonal=1)`) and padding mask (`target_input == 0`), and projects via `output_head: Linear(256, 1885)` to logits `[B, T, 1885]`.

#### Training objectives in this fork

- **Cross-Entropy Loss**:
  $$L_{CE} = -\frac{1}{N} \sum_{i=1}^B \sum_{t=1}^T \mathbf{1}[y_{i,t} \neq \text{PAD}] \log p_{i,t,y_{i,t}}, \qquad p_{i,t,v} = \frac{\exp(z_{i,t,v})}{\sum_{v'=1}^V \exp(z_{i,t,v'})}$$
- **Structural Combination Loss**:
  $$L_{comb} = \frac{1}{B} \sum_{i=1}^B \sum_{t=1}^T \sum_{v \notin V_{i,t}} p_{i,t,v}$$

$N$ counts non-PAD targets in the batch. Under teacher forcing, the **reference topology, reference token role and expected segment connectivity** determine the allowed set $V_{i,t}$. A block-content position admits library tokens of matching connectivity and SELFIES subwords. The fallback mask admits the whole vocabulary and gives PAD positions zero penalty. The auxiliary term sums over positions and averages over samples. [Mask construction and reduction](src/egmof/desc2mof/model.py#L105-L188)

This fork optimizes $L_{CE}+\alpha L_{comb}$ when `alpha > 0` and uses cross-entropy alone otherwise. The training preset sets `alpha: 0.1`. Probability shared between two compatible blocks avoids the combination penalty, while cross-entropy still rewards the reference token. [Training branch](src/egmof/desc2mof/model.py#L338-L382) · [Configuration](config/desc2mof_training_config.yaml) · [Worked example](docs/guide/model-derivations_en.md)

#### Decoding Modes (`generate_beam` vs. `generate_beam_session_greedy`)

1. **`generate_beam` (default in `run_desc2mof`)** ([`model.py`](src/egmof/desc2mof/model.py#L1677-L1900)): Standard autoregressive beam search (`beam_width=5`, `temperature=1.0`). Features **EOS-locking** (once a beam ends in `[EOS]`, future steps force `[EOS]` with zero length increment) and optional **GNMT length penalty**: $\text{lp}(L) = \left(\frac{5 + L}{6}\right)^{0.6}$.
2. **`generate_beam_session_greedy`** ([`model.py`](src/egmof/desc2mof/model.py#L1902-L2254)): Block-structured hybrid decoding. First beam-expands the topology token; then, for up to `max_blocks=4` segments, beam-expands `[CN_k]` + first block token and switches to `greedy_until_sep` to greedily decode multi-token SELFIES strings until `[SEP]`/`[EOS]`/`[PAD]`, tracking ragged sequence ends via `last_valid_token`.

#### 4-Step `is_valid` Verification Rules (`desc2mof/utils.py`)

Every candidate sequence is checked by [`is_valid`](src/egmof/desc2mof/utils.py#L56-L197) against four rules:
1. **Non-Empty Check**: Strip `EOS` and `PAD`; reject if empty.
2. **Topology Lookup**: Require `seq[0]` in `topo_cn_dict`, deriving `expected_cns = [int(x) for x in node_cns] + [2] * edge_count`.
3. **Segment & CN Structure**: Split `seq[1:]` at `SEP_TOKEN_ID`, remove `CN_IDS` inside each segment, drop empty segments, and require `len(clean_segments) == len(expected_cns)`.
4. **Building-Block Validity**:
   - **Single-token BB**: Must exist in `bb_cn_dict` with `bb_cn_dict[tok] == exp_cn`.
   - **Multi-token SELFIES**: Must satisfy `segment.count(LR_TOKEN) == exp_cn` and pass canonical round-trip invariance `selfies_str == selfies.encoder(selfies.decoder(selfies_str))`.

---

### 4.3 MOF2Desc: Transformer Encoder and WMSE Guidance

Implemented in [`src/egmof/mof2desc/model/model.py`](src/egmof/mof2desc/model/model.py) and [`src/egmof/generate.py`](src/egmof/generate.py).

#### `MOFEncoder` Layer Architecture

| Layer / Component | Configuration & Operation | Output Shape |
| :--- | :--- | :--- |
| **Input Preparation** (`Desc2MOFOutputDataset`) | Strip `[PAD]`, `[SOS]`, `[EOS]`; truncate/pad to `max_len=512` (`attention_mask`) | `[B, T]` (`T <= 512`) |
| **Token & CLS Embedding** | `tok_emb = Embedding(1885, 256, padding_idx=0)`; prepend learnable `cls` (`[1, 1, 256]`, $\mathcal{N}(0, 0.02^2)$) | `[B, T+1, 256]` |
| **Positional Embedding** | `pos_emb = Embedding(513, 256)` added elementwise across indices `0..T` | `[B, T+1, 256]` |
| **Transformer Encoder** | 3-layer Pre-Norm `nn.TransformerEncoderLayer` (`d_model=256, nhead=8, dim_feedforward=512, activation="gelu", dropout=0.1, norm_first=True`) + `LayerNorm(256)` | `[B, T+1, 256]` |
| **CLS Pooling & Residual MLP** | Extract `h[:, 0, :]`; apply `pooled + MLP(pooled)` where `MLP` is `Linear(256, 256) -> GELU -> Dropout(0.1) -> Linear(256, 256)` | `[B, 256]` |
| **Descriptor Regressor** | `Linear(256, 183)` | `[B, 183]` |

> **Config Discrepancy Note**: [`config/mof2desc_training_config.yaml`](config/mof2desc_training_config.yaml#L4-L6) lists `latent_dim: 128`, `hid_dim1: 64`, `hid_dim2: 32`, which are **ignored** by `MOF2Desc.__init__` and `MOFEncoder` (hardcoded to `d_model=256`, `dim_feedforward=512`, `mlp_hidden=256`, `target_dim=183`).

#### Normalized WMSE Selection & Optional RF Prediction

For each sample's `topk` candidate sequences (default `5`), `MOF2Desc` predicts normalized descriptors $\hat{x}$, and [`cal_wmse`](src/egmof/generate.py#L9-L17) scores each candidate against the target normalized descriptor $x$ using Random Forest feature importance weights $w_d$ (`_sk_feature_importances`):

$$\text{WMSE}(x, \hat{x}) = \frac{\sum_{d=1}^{183} w_d (\hat{x}_d - x_d)^2}{\sum_{d=1}^{183} w_d}$$

With weights available, among `is_valid` beams, the candidate with the **minimum WMSE** is selected and retained if **`wmse < 0.5`** by default. Without weights, Python selects beam 0 if any beam in its group passes the grammar check. Beam 0 itself can therefore be invalid. When a scikit-learn Random Forest model (`sk_model`) and `sk_scaler` are loaded, `sk_predict` maps the decoded `MOF2Desc` descriptors back to the target property scale (`pred_value`).

---

## 5. Training Hyperparameter Matrix

| Hyperparameter / Spec | `Prop2Desc` | `Desc2MOF` | `MOF2Desc` |
| :--- | :--- | :--- | :--- |
| **Mapping Direction** | Target Property $\rightarrow$ 183-D Desc | 183-D Desc $\rightarrow$ MOF Tokens | MOF Tokens $\rightarrow$ 183-D Desc |
| **Backbone** | 1D Conditional `Unet1D` (DDPM) | 3L Encoder + 3L Causal Decoder | 3L Pre-Norm `MOFEncoder` + ResMLP |
| **Model Width / Heads** | `in_channels=96`, `dim_mults=[1, 2]`* | `hid_dim=256`, `heads=8`, `ff=1024` | `d_model=256`, `heads=8`, `ff=512` |
| **Input / Output Shape** | `[B, 2, 184]` $\rightarrow$ `[B, 1, 184]` | `[B, 183, 1]` $\rightarrow$ `[B, T, 1885]` | `[B, T]` $\rightarrow$ `[B, 183]` |
| **Diffusion / Sequence Limit** | `T = 1000` (`linear` default) | `max_token_len = 512`, vocab `1,885` | `max_len = 512` (`+1 [CLS]`), vocab `1,885` |
| **Loss Function** | Noise MSE (`F.mse_loss`) | Non-PAD cross-entropy + `alpha` × structural combination loss | Descriptor MSE (`F.mse_loss`) |
| **Optimizer & LR** | `AdamW`, `lr = 3e-4`* | `AdamW`, `lr = 1e-3` | `AdamW`, `lr = 1e-3` |
| **LR Schedule & Warmup** | Constant `lr` in code (paper notes cosine `0.05`) | Cosine w/ warmup ratio `0.1` | Cosine w/ warmup ratio `0.05` |
| **Batch Size / Epochs** | `64` / `2000` (`1000` in H₂ preset)* | `256` / `200` | `256` / `500` |
| **Precision / Scaling** | `precision=16`, `Scaler(standard/minmax)` | `Scaler(mean_all, std_all)` | Reuses `Desc2MOF` `Scaler` |
| **Training Corpus** | Task-specific (`1k–18.46k`+ MOFs) | `~500k` PORMAKE MOFs (`70/15/15`) | `~500k` PORMAKE MOFs (`70/15/15`) |

> \* Preset YAML configs in `config/h2uptake/` and `config/various_dataset/` override defaults per task (e.g., `config/various_dataset/bandgap.yaml` uses `dim_mults=[1, 2, 4]`, `lr=0.001`, `max_epochs=500`; `config/h2uptake/18463.yaml` uses `max_epochs=1000`).  

---

## 6. 3D Crystal Builder and Novel Linker Pipeline

When `build_cif=True` in `EGMOF.generate()` (or when calling `make_bbs.py` / `build_MOFs.py` directly), discrete token predictions are converted into 3D periodic crystal structures (`.cif`):

### Step 1: SELFIES-to-3D Building Block Generation (`src/egmof/builder/selfies2bb.py`, `make_bbs.py`)

For any token sequence containing `[Lr]` connection points:
1. **Decode & Sanitize**: `selfies.decoder(selfies_str)` $\rightarrow$ `RDKit Chem.MolFromSmiles(..., sanitize=True)`.
2. **Placeholder Replacement**: Record `[Lr]` atom indices, temporarily replace `[Lr]` with Hydrogen (`atomicNum=1`), and call `Chem.AddHs(mol)` for force-field/quantum-chemistry stability.
3. **3D Conformer Embedding**: Generate an initial 3D conformer using `AllChem.ETKDGv3(randomSeed=seed)` and `AllChem.EmbedMolecule`.
4. **Geometry Optimization**:
   - Default **`xtb`**: Runs `xtb seed.input.xyz --gfn 2 --opt tight --chrg 0 --uhf 0` (GFN2-xTB; auto-downloads xTB `v6.7.1` if absent).
   - Fallback **`uff` / `mmff`**: RDKit `UFF` or `MMFF94`/`MMFF94s` (`maxIters=2000`).
5. **Dummy Atom Restoration & Normalization**: Restore `[Lr]` sites as dummy connection atoms `X` (`atomicNum=0`), adjust each `X–neighbor` bond length to exactly **`0.75 Å`** via `set_dummy_X_bond_length(..., target_len=0.75)`, and write extended XYZ (`mol_to_extended_xyz` with `S`/`D`/`T`/`A` bond records).
6. **Node/Edge Classification (`make_bb`)**: Skips fragments with `[Lr]` count `< 2`; saves `cn == 2` as organic edge **`Gen_E{n}.xyz`** and `cn > 2` as organic node **`Gen_N{n}.xyz`**.

### Step 2: PORMAKE Assembly & 4 Physical Rejection Filters (`src/egmof/builder/build_MOFs.py`, `egmof.py`)

[`name_to_mof`](src/egmof/builder/build_MOFs.py#L50-L106) combines standard `pm.Database()` blocks (`N*`, `E*`, with `E0` mapped to `None`) and novel `Gen_N*`/`Gen_E*` blocks via `pm.Builder().build_by_type(_topology, _node_bbs, _edge_bbs)`, rejecting structures (`cif=None`) under four guards:
1. **Atom Count Overflow**: `n_atoms > 5000` (returns `"Many Atoms"`).
2. **Metal-Free Organic Framework**: `not has_metal` across all building blocks (returns `"COF"`).
3. **Collapsed Unit Cell**: `np.min(mof.atoms.cell.cellpar()[:3]) < 4.5` Å (skipped).
4. **Upper Cell Cutoff**: In `build_materials()`, `np.max(mof.atoms.cell.cellpar()[:3]) >= cutoff` (default `1e9` Å, skipped), plus any `make_bb` or PORMAKE assembly exception.

---

## 7. Experimental Benchmarks and Figure Walkthrough

**Navigate the paper by question**

[1. What crosses the model boundary?](#paper-fig-1) · [2. Does the distribution follow the target?](#paper-fig-2) · [3. What changes as the training set shrinks?](#paper-fig-3) · [4. Does performance carry across properties?](#paper-fig-4) · [5. Which descriptor distributions shift?](#paper-fig-5) · [6. What does guided selection add?](#paper-fig-6) · [7. What changes along denoising time?](#paper-fig-7)

### 7.1 Datasets and Benchmarking Overview

| Dataset / Benchmark | Scale & Split | Purpose & Key Statistics |
| :--- | :--- | :--- |
| **PORMAKE Pretraining Corpus** | ~500,000 hypothetical MOFs (`70% / 15% / 15%`) | Universal pretraining for `Desc2MOF` (`0.80` token accuracy) and `MOF2Desc` |
| **H₂ Uptake @ 77 K, 5 bar** | 18,463 disjoint PORMAKE MOFs (RASPA GCMC) | Training mean `15.87 g/L`, std `7.49 g/L`, range `0–37.77 g/L`; small-data ablations at `1k, 2.2k, 5k, 10k, 18.463k` |
| **29 Diverse Property Datasets** | 5 sources: PORMAKE (2), hMOF (16; 137,652 cited), CoRE MOF (6; 10,143 cited), QMOF (3; 20,373 cited), Text-mined (2) | Gas uptake/diffusivity/selectivity, bandgap, CBM/VBM, experimental density, and thermal stability evaluated at $\mu, \mu \pm \sigma$ |

### 7.2 Figure-by-Figure Results (Fig. 2 to Fig. 7)

#### Figure 2 — Conditional Generation for H₂ Uptake (77 K, 5 bar)

<p align="center">
  <a id="paper-fig-2" href="docs/figures/fig2_h2_conditional_generation.png"><img src="docs/figures/fig2_h2_conditional_generation.png" alt="Figure 2: Conditional Generation Results for H2 Uptake" width="88%" /></a>
</p>

> **Figure 2.** *Conditional Generation Results for H2 Uptake at 77 K and 5 bar. (a) Violin plots comparing H2 uptake distributions for the training data, unconditional generation, and conditional generation at various target values (10 - 30 g/L). The white line within each plot represents the median, and the inner box indicates the interquartile range (IQR), spanning from the 25th to the 75th percentile. (b) Representative examples of MOF structures generated for unconditional and conditional generation. The corresponding representations of MOF tokens are provided in Table S5.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **How wide is the distribution at a given target?** In (a), read the median and inner quartiles along the horizontal uptake axis. The unconditional mean is 17.36 g/L versus 15.87 g/L in training, both with standard deviation 7.49 g/L. In discussing peak alignment, the v3 text reports an average deviation of about 2.93 g/L without specifying an estimator for the individual peak locations. [Preprint v3, p. 8](https://arxiv.org/pdf/2511.03122v3#page=8)
- **Reading a single crystal.** Panel (b) gives force-field GCMC results for six examples. Gen5 yields 25.03 g/L at a target of 25.00 g/L, a single absolute error of 0.03 g/L. Computing batch MAE requires every evaluated structure.

#### Figure 3 — Baseline Comparison & Compute Efficiency

<p align="center">
  <a id="paper-fig-3" href="docs/figures/fig3_benchmark_comparison.png"><img src="docs/figures/fig3_benchmark_comparison.png" alt="Figure 3: Benchmark Comparison and Efficiency" width="88%" /></a>
</p>

> **Figure 3.** *Performance and Computational Efficiency Comparison of EGMOF Against Existing Generative Models (MOFDiff, MOFFUSION, and GA). (a) Validity and (b) Hit rate (ε = 1σ) measured against varying training dataset sizes (1k - 18k). Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target proeprty (c) Training Time per Epoch and (d) Training Memory Usage (GiB) for each model, highlighting EGMOF's superior performance and computational efficiency.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **What happens with 1,000 property-labelled examples?** Hold the training size fixed along the horizontal axis in (a,b) and compare the two metrics. Validity counts generated structures that assemble in PORMAKE and complete geometry optimization. A hit requires the evaluated property to fall within one training-set standard deviation of the target. Report the numbers attempted, evaluated and within tolerance separately when reproducing these metrics. The preprint reports averages of 94% validity and 91% hit rate across training sizes. [Preprint v3, benchmark definitions](https://arxiv.org/pdf/2511.03122v3#page=10)
- **Training cost.** Panels (c,d) compare task-specific training with a pretrained Desc2MOF. EGMOF uses about 29 s/epoch and 3.2 GiB in the reported setup. The closest time bar is MOFDiff at about 61 s/epoch, while the closest memory bar is MOFFUSION at about 17.3 GiB.

#### Figure 4 — Generalization Across 29 Diverse Properties & 5 Databases

<p align="center">
  <a id="paper-fig-4" href="docs/figures/fig4_diverse_databases.png"><img src="docs/figures/fig4_diverse_databases.png" alt="Figure 4: Performance Across Diverse Databases" width="88%" /></a>
</p>

> **Figure 4.** *Performance of the EGMOF’s model Conditional Generation Across Diverse Databases. (a) Hit Rate comparison across 29 diverse properties, showing broad applicability. Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target proeprty. (b) Correlation between the Hit Rate of the EGMOF generative model and R2 score of the prediction model (Random Forest). The dashed line represents the trend line, and the shaded gray region indicates the area within one standard deviation of the trend. (c) Average Validity of generated structures for each source database: PORMAKE, hMOF, CoREMOF, QMOF, and Text-mined datasets. The error bars indicate the 95% confidence interval (CI) of the mean validity.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **Which predictions were checked?** Panel (a) averages three targets for each task. Fine-tuned PMTransformer models estimate generated-structure properties, with independent RASPA checks on a subset of adsorption tasks. The v3 paper reports 83% mean hit rate and 87% mean validity. In (b), RF descriptor-to-property $R^2$ and generator hit rate are positively associated across tasks. In (c), error bars are 95% confidence intervals on mean validity by database. [Preprint v3, evaluation protocol](https://arxiv.org/pdf/2511.03122v3#page=12)
- **QMOF Bandgap Spotlight**: MOFFUSION and GA fail due to PORMAKE library constraints, and MOFDiff discards `>65%` of entries (`29%` validity, `64%` hit rate); **EGMOF processes `85%` of the QMOF data and achieves `73%` validity and `78%` hit rate**.
- **New building blocks and screening.** The authors report 120 MOFs containing new building blocks that passed MOFChecker and MOSAEC across the diverse datasets, and separately illustrate 10 examples from the H₂ benchmark. They describe 20 new organic nodes and 63 new organic edges and assess synthetic complexity with SCScore. Experimental synthesis would require separate evidence.

#### Figure 5 — Descriptor Shifts, Feature Importance & Earth Mover's Distance (EMD)

<p align="center">
  <a id="paper-fig-5" href="docs/figures/fig5_descriptor_distributions_emd.png"><img src="docs/figures/fig5_descriptor_distributions_emd.png" alt="Figure 5: Descriptor Distributions and EMD Analysis" width="88%" /></a>
</p>

> **Figure 5** *Descriptor distributions and their relationship to feature importance for H2 uptake and bandgap. Distributions of void fraction and mc-chi-0-all for (a) H2 uptake (10, 20, and 30 g/L) and (b) bandgap at different target values (mean-std, mean, mean+std). Feature importance versus Earth Mover’s Distance (EMD) for (c) H₂ uptake and (d) bandgap. Region 1 denotes descriptors with both high feature importance and high EMD values, while Region 2 denotes descriptors with low feature importance but high EMD values.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **Which way did a descriptor move?** In (a) the center of the void-fraction distribution shifts down from roughly 0.7 to 0.3 as the H₂ target rises from 10 to 30 g/L. In (b), changing the band-gap target produces a clearer shift in the metal-centred RAC `mc-chi-0-all`. Panels (c,d) plot RF feature importance on the logarithmic horizontal axis and EMD on the vertical axis. EMD measures the size of a distribution shift. Panels (a,b) give its direction. Features correlated with important predictors can move together.

#### Figure 6 — WMSE Guided Decoding Impact

<p align="center">
  <a id="paper-fig-6" href="docs/figures/fig6_guided_decoding.png"><img src="docs/figures/fig6_guided_decoding.png" alt="Figure 6: Guided Decoding Strategy and Impact" width="88%" /></a>
</p>

> **Figure 6** *Guided decoding strategy and its impact on hit ratio in EGMOF. (a) Schematic illustration of guided decoding in Desc2MOF, where feature importance is used as weights in the weighted descriptor distance during MOF token generation. More information about the decoding strategy can be found in the Methods section. (b) Comparison of hit ratio with and without guided decoding, showing improved performance with guidance. Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target property.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **How does the ranking affect the hit rate?** In (a), the implementation scores the decoded beams with MOF2Desc and ranks valid candidates by WMSE. The paper uses five beams and a distance cutoff of 0.5. In (b), read the GA, unguided, equal-weight and weighted bars against the truncated vertical axis. The authors report a 5.44% improvement over unguided decoding in this experiment. [Candidate selection](src/egmof/generate.py)

#### Figure 7 — Denoising Trajectory Visualization (Target: 30.00 g/L H₂)

<p align="center">
  <a id="paper-fig-7" href="docs/figures/fig7_denoising_trajectory.png"><img src="docs/figures/fig7_denoising_trajectory.png" alt="Figure 7: Conditional Generation Denoising Trajectory" width="88%" /></a>
</p>

> **Figure 7** *Visualization of the Conditional Generation Process for H2 Uptake (77 K, 5 bar). (a) Trajectory and stabilization of the MOF in the Top two descriptor VF and SA space. (b) Convergence of H2 uptake values over denoising timesteps. (c) MOF structure evolution with (d) uptake error (mean absolute error, g/L) and (e) Weighted descriptor distance. Details of the weighted descriptor distance are provided in Method section. The corresponding representations of MOF Tokens are provided in Table S16.*
> — Source: Han, Kang et al., *Nature Communications* 2026 / [arXiv:2511.03122](https://arxiv.org/abs/2511.03122), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

- **What does time measure?** The horizontal axis in (b,d,e) counts reverse diffusion steps. Each intermediate descriptor can decode to a different crystal. Panel (a) projects the trajectory onto void fraction and surface area per volume, while (c) shows candidates for a 30 g/L target. Predicted uptake can overshoot (34.71 g/L at step 177) and changes direction again later. The final candidate gives 28.65 g/L, an absolute error of 1.35 g/L for this trajectory. Panel (e) tracks a separate quantity, descriptor distance. These snapshots trace model inference and carry no physical time unit.

### 7.3 Verified Limitations and Scope

1. **Boundary Extrapolation**: When targeting extreme bounds of the training range (`0` or `37.77 g/L`), generated distributions shift strongly toward the extreme but do not consistently reach the exact boundary value.
2. **Information captured by the descriptors.** Panel 4b shows a positive association across tasks between RF descriptor-to-property $R^2$ and conditional hit rate. Data coverage and errors of the evaluation model also affect the interpretation of individual tasks.
3. **Experimental–Hypothetical Domain Gap**: Because `Desc2MOF` is pretrained solely on hypothetical PORMAKE MOFs, its descriptor distribution only partially overlaps with experimental/DFT databases (CoRE MOF, QMOF, text-mined), yielding lower validity on those datasets than on PORMAKE/hMOF.
4. **Experimental Property Scope & Surrogate Evaluation**: Text-mined properties were restricted to those insensitive to synthesis/measurement condition variations, and large-scale evaluation across the 29 datasets relied primarily on `PMTransformer` surrogate predictions (supplemented by GCMC verification on representative cases).

---

## 8. Quick Start and Complete Reference Guide

### 8.1 Installation

```bash
git clone https://github.com/FelixJiashengFu/EGMOF.git
cd EGMOF
uv sync
```

### 8.2 Download Checkpoints

For H₂ uptake only, use `scripts/download_task_ckpt.py` to fetch that task's weights. The published H₂ random forest was serialized with scikit-learn 1.6.1. [Rust export and inference guide](egmof-rs/README.md)

```python
from egmof import (
    download_all,
    download_desc2mof,
    download_mof2desc,
    download_prop2desc,
    download_rf,
)

# Download all checkpoints (~11 GB extracted)
download_all()

# Or download individually
download_desc2mof()    # 79 MB
download_mof2desc()    # 29 MB
download_prop2desc()   # 3.0 GB (zip extracted)
download_rf()          # 3.5 GB (zip extracted)
```

All checkpoints are hosted on Zenodo ([`https://zenodo.org/records/19362907`](https://zenodo.org/records/19362907)) and verified by MD5 checksums on download:

| File | Size | Destination / Purpose |
| :--- | :---: | :--- |
| `desc2mof_best.ckpt` | 79 MB | `checkpoints/desc2mof/desc2mof_best.ckpt` |
| `mof2desc_best.ckpt` | 29 MB | `checkpoints/mof2desc/mof2desc_best.ckpt` |
| `prop2desc_ckpt.zip` | 3.0 GB | `checkpoints/prop2desc_ckpt/` |
| `rf_ckpt.zip` | 3.5 GB | `checkpoints/rf_ckpt/` |

If checkpoints are missing, EGMOF raises a `FileNotFoundError` with download instructions:

```text
FileNotFoundError: desc2mof_best.ckpt not found at checkpoints/desc2mof/desc2mof_best.ckpt

To download:
  from egmof import download_desc2mof
  download_desc2mof()

Or download all:
  from egmof import download_all
  download_all()

See: https://zenodo.org/records/19362907
```

### 8.3 Create EGMOF Instance

```python
from egmof import EGMOF

# Auto-loads pretrained desc2mof + mof2desc using defaults
egmof = EGMOF(
    load_pretrained_modules=True,  # loads desc2mof & mof2desc
    prop2desc_ckpt_path="path/to/prop2desc.ckpt",
    prop2desc_config_path="path/to/prop2desc_config.yaml",
    skmodel_ckpt_dir="path/to/sk_model.pkl",  # Optional: for pred_value
    accelerator="cuda",
    devices=1,
)

# Or disable auto-loading, then call setup() manually
egmof = EGMOF(load_pretrained_modules=False)
egmof.setup()

# Or manually load specific models
egmof = EGMOF(load_pretrained_modules=False)
egmof.load_desc2mof(
    ckpt_path="...",
    config_path="...",
    mean_path="...",
    std_path="...",
    feature_name_path="...",
)
egmof.load_mof2desc(ckpt_path="...", config_path="...", scaler=egmof._desc2mof_scaler)
```

### 8.4 Train Models

**Tip:** With `load_pretrained_modules=True`, the descriptor `Scaler` is already loaded; `train_desc2mof` and `train_mof2desc` reuse it automatically.

```python
# Train prop2desc on a new target property
egmof.train_prop2desc(
    data_path="/path/to/data/",
    task="target",
    prop2desc_config_path="config/prop2desc_training_config.yaml",
)

# Train desc2mof (reuses scaler if already loaded)
egmof.train_desc2mof(
    accelerator="gpu",
    devices=1,
    max_epochs=200,
)

# Train mof2desc (reuses scaler from desc2mof)
egmof.train_mof2desc(
    accelerator="gpu",
    devices=1,
    max_epochs=500,
)
```

### 8.5 Generate MOFs

```python
# Basic generation
df = egmof.generate(
    num_samples=100,
    target_value=150.0,  # target property value
)

# Generate + build CIF files in one step
df = egmof.generate(
    num_samples=100,
    target_value=10.0,
    build_cif=True,
    cif_dir="./output/cifs",
    new_bb_dir="./output/new_bbs",  # where novel SELFIES building blocks are saved
)

# Include 183 predicted descriptors in output DataFrame
df = egmof.generate(
    num_samples=100,
    target_value=100.0,
    return_descriptor=True,
)
```

**Output DataFrame Columns:**
- `filename`: Generated MOF name (`topology+node+edge` format, with SELFIES strings for novel organic BBs)
- `wmse`: Weighted MSE vs. target descriptor (requires `feature_importances` in config or loaded `sk_model`)
- `pred_value`: Predicted property (only when `sk_model` is loaded)
- `cif`: CIF filename written to `cif_dir` (only when `build_cif=True`; `None` if geometry/xTB checks fail)
- 183 descriptor columns matching `feature_name.txt` / `descriptor_name.json` (only when `return_descriptor=True`)

### 8.6 Default Paths

| Resource | Default Path |
| :--- | :--- |
| `desc2mof` checkpoint | `checkpoints/desc2mof/desc2mof_best.ckpt` |
| `desc2mof` config | `config/desc2mof_training_config.yaml` |
| `desc2mof` mean | `src/egmof/desc2mof/data/mean_all.csv` |
| `desc2mof` std | `src/egmof/desc2mof/data/std_all.csv` |
| `desc2mof` feature names | `src/egmof/desc2mof/data/feature_name.txt` |
| `mof2desc` checkpoint | `checkpoints/mof2desc/mof2desc_best.ckpt` |
| `mof2desc` config | `config/mof2desc_training_config.yaml` |
| `prop2desc` config | `config/prop2desc_training_config.yaml` |

### 8.7 Sklearn Model (Optional)

To populate `pred_value` in the generated output DataFrame, provide a trained Random Forest `.pkl` along with a task config YAML/JSON containing `feature_importances` and `scaler_value`:

```python
egmof = EGMOF(
    skmodel_ckpt_dir="path/to/sk_model.pkl",
    prop2desc_config_path="path/to/config.yaml",  # contains feature_importances & scaler_value
)
```

- **Required keys in `prop2desc_config`**:
  - `feature_importances`: 183-element weight list for WMSE ranking
  - `scaler_value`: `{mean, std, target_mean, target_std}` for descriptor and target standardization
- **Without `skmodel_ckpt_dir`**:
  - `wmse` is still computed whenever `feature_importances` is present in `prop2desc_config_path`
  - `pred_value` is omitted from the output DataFrame

### 8.8 Training Config Files and Preset Properties

- **Base Model & Training Configs (`config/`)**:
  - `prop2desc_model_config.yaml` — `Prop2Desc` model + datamodule defaults
  - `prop2desc_training_config.yaml` — full `Prop2Desc` training configuration
  - `desc2mof_training_config.yaml` — `Desc2MOF` architecture, vocab sizes, and training hyperparameters
  - `mof2desc_training_config.yaml` — `MOF2Desc` training hyperparameters
- **H₂ Uptake Small-Data Ablations (`config/h2uptake/`)**:
  - `1000.yaml`, `2200.yaml`, `5000.yaml`, `10000.yaml`, `18463.yaml`
- **29 Preset Diverse Property Configs (`config/various_dataset/`)**:
  - **Gas Adsorption**: `CarbonDioxide_298_0.5.yaml`, `CarbonDioxide_298_2.5.yaml`, `Methane_298_0.5.yaml`, `Methane_298_0.9.yaml`, `Methane_298_2.5.yaml`, `Methane_298_4.5.yaml`, `Methane_298_35.0.yaml`, `Hydrogen_77_2.0.yaml`, `Hydrogen_77_100.0.yaml`, `N2uptake.yaml`, `Nitrogen_298_0.9.yaml`, `O2uptake.yaml`, `Ar_uptake.yaml`, `Krypton_273_1.0.yaml`, `Krypton_273_5.0.yaml`, `Krypton_273_10.0.yaml`, `Xenon_273_1.0.yaml`, `Xenon_273_5.0.yaml`, `Xenon_273_10.0.yaml`, `1bar.yaml`
  - **Thermodynamics & Transport**: `henry_co2.yaml`, `diffusivity_log.yaml`, `N2diffusivity_dilute_log.yaml`, `O2diffusivity_dilute_log.yaml`
  - **Electronic & Physical Properties**: `bandgap.yaml`, `cbm.yaml`, `vbm.yaml`, `density.yaml`, `tsr.yaml`

### 8.9 Data Format

`Prop2Desc` supports three dataset classes via `src/egmof/data/dataset.py`:
- **`CSVDataset`**: Expects `train.csv`, `val.csv`, `test.csv` (or `{split}_{task}.csv` when `task` is set).
- **`TextSplitDataset`**: Reads `total.csv` + `{split}.txt` (or `{split}_{task}.txt`) containing structure filenames.
- **`JsonSplitDataset`**: Reads `total.csv` + `{split}.json` (or `{split}_{task}.json`) mapping filenames to target values.

Expected CSV schema:

```csv
target,f-chi-0-all,f-chi-1-all,...,dif
150.5,0.12,0.34,...,4.89
```

- `target` (or custom `target` column name): Target property value.
- **183 Descriptor Columns**: Must match the exact feature names in [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json).

### 8.10 API Reference

#### `EGMOF` Class

```python
EGMOF(
    prop2desc_ckpt_path: Optional[str | Path] = None,
    prop2desc_config_path: Optional[str | Path] = None,
    skmodel_ckpt_dir: Optional[str | Path] = None,
    load_pretrained_modules: bool = True,
    accelerator: Literal["cpu", "cuda"] = "cpu",
    devices: int | List[int] = 1,
)
```

#### Methods

| Method | Description |
| :--- | :--- |
| `load_prop2desc(ckpt_path, config_path)` | Load `Prop2Desc` checkpoint and config |
| `load_desc2mof(ckpt_path, config_path, mean_path, std_path, feature_name_path)` | Load `Desc2MOF` checkpoint and descriptor `Scaler` |
| `load_mof2desc(ckpt_path, config_path, scaler)` | Load `MOF2Desc` checkpoint (reuses `Desc2MOF` `Scaler`) |
| `train_prop2desc(data_path, task, prop2desc_config_path)` | Train `Prop2Desc` diffusion model |
| `train_desc2mof(config_path, train_data_dir, val_data_dir, test_data_dir, ...)` | Train `Desc2MOF` Seq2Seq Transformer |
| `train_mof2desc(config_path, train_data_dir, valid_data_dir, test_data_dir, ...)` | Train `MOF2Desc` reverse predictor |
| `generate(num_samples, target_value, ...)` | Generate MOFs (and optionally `.cif` files) from target property |

#### `generate()` Parameters

```python
egmof.generate(
    num_samples: int = 100,
    target_value: float | int | None = None,
    topk: int = 5,                        # beam search width
    temperature: float = 1.0,             # sampling temperature for desc2mof
    wmse_target: float = 0.5,             # WMSE acceptance threshold
    batch_size: int = 256,
    num_workers: int = 0,
    return_descriptor: bool = False,      # append 183 predicted descriptor columns
    build_cif: bool = False,              # run make_bb + PORMAKE assembly
    cif_dir: str | Path | None = None,    # required when build_cif=True
    new_bb_dir: str | Path | None = None, # output dir for novel SELFIES BBs
)
```

### 8.11 Project Structure

[Complete tracked tree and Python ↔ ONNX ↔ Rust architecture](docs/ARCHITECTURE.md) · [Read on the website](https://felixjiashengfu.github.io/EGMOF/read/ARCHITECTURE.html)

```text
EGMOF/
├── checkpoints/                # Default checkpoint directory (desc2mof, mof2desc, ...)
├── config/
│   ├── prop2desc_model_config.yaml
│   ├── prop2desc_training_config.yaml
│   ├── desc2mof_training_config.yaml
│   ├── mof2desc_training_config.yaml
│   ├── h2uptake/               # 5 H2 data-efficiency presets (1k–18.463k)
│   └── various_dataset/        # 29 preset property configs (gas, transport, electronic)
├── docs/
│   ├── figures/                # Paper figures (fig1..fig7)
│   ├── guide/                  # Study guide: zh/ and en/ (7 chapters each) + TEXTBOOKS.md
│   ├── RELATED_WORK.md         # Related work and ecosystem (Chinese)
│   └── RELATED_WORK_en.md      # Related work and ecosystem (English)
├── tests/                      # pytest: diffusion formulas, grammar golden file, WMSE selection, Zeo++ sa parsing
├── scripts/
│   ├── download_task_ckpt.py   # Download all H2-uptake (18463) checkpoints: Desc2MOF, MOF2Desc, Prop2Desc, RF
│   └── export_onnx.py          # Export ONNX graphs + metadata.json for egmof-rs
├── egmof-rs/                   # Rust ONNX engine (DDPM/DDIM, beam search, validation, selection) + parity tests
├── .github/workflows/          # CI: egmof-rs build + parity, Python tests
├── pyproject.toml              # Package metadata & dependencies (Python >=3.12)
└── src/egmof/
    ├── __init__.py             # Public exports: EGMOF & Zenodo download helpers
    ├── constants.py            # Default checkpoint, config, and scaler paths
    ├── egmof.py                # Top-level EGMOF orchestrator
    ├── train.py                # DataLoader builders & Lightning training for desc2mof/mof2desc
    ├── generate.py             # run_desc2mof, run_mof2desc_and_select, cal_wmse, sk_predict
    ├── utils.py                # Config/scaler loaders & MD5-verified Zenodo downloaders
    ├── data/                   # LightningDataModule, CSVDataset, TextSplitDataset, JsonSplitDataset
    ├── descriptors/            # 183-D RAC (molSimplify) + Zeo++ extraction pipeline
    ├── prop2desc/              # 1D Conditional DDPM (Prop2Desc, Unet1D, BetaScheduler, Scaler)
    ├── desc2mof/               # Seq2Seq Transformer, 1,885-token vocab, beam decoders, is_valid
    ├── mof2desc/               # Reverse Transformer encoder (MOF2Desc, MOFEncoder)
    └── builder/                # SELFIES -> RDKit/xTB 3D building blocks & PORMAKE CIF assembly
```
