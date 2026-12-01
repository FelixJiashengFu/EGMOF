# EGMOF: Efficient Generative Model for Metal-Organic Frameworks (v.0.0.2)

[![arXiv](https://img.shields.io/badge/arXiv-2511.03122-b31b1b.svg)](https://arxiv.org/abs/2511.03122)
[![Zenodo](https://img.shields.io/badge/Zenodo-Checkpoints-blue.svg)](https://zenodo.org/records/19362907)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch-Lightning-792EE5.svg)](https://lightning.ai/)

EGMOF is a PyTorch Lightning-based generative model for Metal-Organic Frameworks (MOFs) that learns to generate MOF structures from target properties using a diffusion model (`prop2desc`) and a transformer decoder (`desc2mof`).

> Forked from [`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF) · Paper: *EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture* ([arXiv:2511.03122](https://arxiv.org/abs/2511.03122))

### 📑 目录 / Table of Contents
- [📖 项目全景深度解读 (Chinese Walkthrough)](#-项目全景深度解读-chinese-walkthrough)
  - [1. 研究背景与核心亮点](#1-研究背景与核心亮点)
  - [2. 核心思想与端到端流程](#2-核心思想与端到端流程)
  - [3. 183 维描述符体系 (`src/egmof/descriptors/`)](#3-183-维描述符体系-srcegmofdescriptors)
  - [4. 三大核心模型架构详解](#4-三大核心模型架构详解)
  - [5. 3D 晶体结构组装与新配体构建 (`src/egmof/builder/`)](#5-3d-晶体结构组装与新配体构建-srcegmofbuilder)
  - [6. 预置配置与性质任务矩阵 (`config/`)](#6-预置配置与性质任务矩阵-config)
  - [7. 代码模块职责总览](#7-代码模块职责总览)
- [📘 English Documentation & Quick Start](#-english-documentation--quick-start)

---

## 📖 项目全景深度解读 (Chinese Walkthrough)

### 1. 研究背景与核心亮点

金属有机框架（MOFs）由金属节点（Metal Nodes）、金属边（Metal Edges）与有机连接体（Organic Linkers）按特定拓扑网络（Topology）组装而成，化学与结构空间极其庞大。传统 MOF 逆向设计面临三大瓶颈：
1. **化学空间巨大**：直接在 3D 原子坐标或全图空间生成合法且可合成的 MOF 晶体极其困难；
2. **性质标注数据稀缺**：许多实验测得或高精度计算得到的性质（如特定气体吸附、带隙、热稳定性等）往往只有数千甚至上千条样本；
3. **迁移成本高**：每换一个目标性质，往往需要从头重新训练整套生成模型。

**EGMOF 的核心突破：**
- **描述符解耦范式**：将「性质 → MOF 结构」拆解为「性质 → 183 维物理化学/几何描述符（`Prop2Desc`）」与「183 维描述符 → MOF 构筑序列（`Desc2MOF`）」两个阶段，并引入反向验证器（`MOF2Desc`）。
- **一次预训练，跨任务复用**：`Desc2MOF` 与 `MOF2Desc` 仅依赖通用的「结构 ↔ 描述符」映射，预训练一次即可在任意新性质上直接复用；切换新任务时**只需训练轻量的 1D 条件扩散模型 `Prop2Desc`**。
- **小数据高效与高结构合法性**：在最低仅 **1,000 条样本** 的条件下依然能保持优异生成质量；在 H₂ 吸附基准任务中实现 **94–95%+ 的结构有效率**与高命中率，并在涵盖 CoREMOF、QMOF 及文本挖掘实验数据的 **29 类性质数据集**上验证了通用性。

---

### 2. 核心思想与端到端流程

EGMOF 采用 **Hybrid Diffusion–Transformer（混合扩散–Transformer）** 架构，端到端推理与验证流程如下：

```mermaid
flowchart LR
    P["目标性质 Target Property<br/>(numeric / binary / class)"] --> P2D["Prop2Desc<br/>1D 条件扩散模型 (UNet1D)"]
    P2D -->|"采样生成 183 维目标描述符"| D2M["Desc2MOF<br/>Transformer Encoder-Decoder<br/>(Beam Search top-k)"]
    D2M -->|"生成候选 MOF Token 序列<br/>topology + N1 + N2 + E1 + E2 / SELFIES"| M2D["MOF2Desc<br/>Transformer Encoder 反向验证器"]
    M2D -->|"预测 183 维描述符并计算 WMSE"| FILT{"有效性校验 &<br/>WMSE < threshold?"}
    FILT -->|"是 (筛选最优候选)"| OUT["输出 DataFrame<br/>(filename, wmse, pred_value)"]
    OUT -->|"build_cif=True"| BB["make_bbs / xTB 优化<br/>(若含 [Lr] 新型 SELFIES 配体)"]
    BB --> CIF["PORMAKE 3D 晶体组装<br/>(build_MOFs.py → .cif)"]
    FILT -->|"否"| DROP["过滤丢弃"]
```

**为什么引入“双向闭环”（`Desc2MOF` + `MOF2Desc`）？**
- `Desc2MOF` 通过 Beam Search（默认 `topk=5`）为同一组目标描述符生成多个候选 MOF 序列；
- `MOF2Desc` 将这些候选序列反向映射回 183 维描述符空间，结合任务配置中的特征重要性权重 `feature_importances` 计算 **加权均方误差（WMSE）**；
- 最终自动过滤语法/结构无效序列，并在有效候选中挑选 **WMSE 最小且低于 `wmse_target`** 的最优 MOF；若同时加载了可选的 `sklearn` 代理模型（如随机森林 `rf_ckpt`），还会直接给出预测性质值 `pred_value`。

---

### 3. 183 维描述符体系 (`src/egmof/descriptors/`)

EGMOF 选用 **183 维固定顺序特征** 作为“性质空间”与“MOF 结构空间”之间的通用语义桥梁（完整特征名见 [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json)）：

| 类别 | 维度 | 工具来源 | 具体特征构成 |
| :--- | :---: | :--- | :--- |
| **RAC 化学描述符** | **176** | `molSimplify` | 修正自相关函数（Revised Autocorrelations，深度 $d=0\text{–}3$），覆盖五类化学局部环境：<br>• 全晶胞 `f-*`（20 维：`chi, Z, I, T, S`）<br>• 金属中心 `mc-*` 与差分 `D_mc-*`（40 维）<br>• 完整配体 `f-lig-*`（20 维）<br>• 配体连接区 `lc-*` 与差分 `D_lc-*`（48 维，含极化率 `alpha`）<br>• 官能团 `func-*` 与差分 `D_func-*`（48 维，含 `alpha`） |
| **孔隙与几何描述符** | **7** | `Zeo++` (`network`) | `sa`（比表面积）、`cv`（晶胞体积）、`density`（晶体密度）、`vf`（孔隙体积分数）、`di`（最大包含球径）、`df`（最大自由球径）、`dif`（孔道可达性） |

**`get_all_descriptors.py` 四步计算流水线：**
1. **原胞标准化**：使用 `pymatgen` 将输入 `.cif` 转换为原胞（Primitive Cell）；
2. **RAC 计算**：调用 `molSimplify` 提取 176 维化学自相关特征；
3. **Zeo++ 孔隙分析**：自动调用（或首次自动下载编译）Zeo++ `network` 二进制，依次执行 `-ha -sa 1.2 1.2 5000`、`-ha -vol 1.2 1.2 50000` 与 `-ha -res`；
4. **特征合并**：将 RAC 与 Zeo++ 特征按标准 183 维顺序合并导出为 `.csv`。

---

### 4. 三大核心模型架构详解

#### ① `Prop2Desc` — 性质到描述符的条件扩散模型 (`src/egmof/prop2desc/`)
- **核心网络**：`Unet1D`（`in_channels=96`, `dim=183`, `dim_mults=[1, 2]`）配合 `BetaScheduler`（默认扩散步数 `timestep=1000`）。
- **条件机制**：支持四种条件模式——`numeric`（连续数值目标，最常用）、`binary`（二分类）、`class`（多分类，通过 `nn.Embedding(num_classes, cond_dim)` 注入）以及 `null`（无条件生成）。
- **数据标准化**：内置 `Scaler`（支持 `standard` / `minmax`），通过配置文件中的 `scaler_value`（`mean, std, target_mean, target_std`）实现性质与 183 维描述符的联合归一化与反归一化。

#### ② `Desc2MOF` — 描述符到 MOF 序列的 Transformer (`src/egmof/desc2mof/`)
- **网络结构**：基于 Transformer Encoder-Decoder（默认 `hid_dim=256`, `num_heads=8`, `num_layers=3`, `dropout=0.1`, `max_token_len=512`），将 183 维连续描述符向量编码后自回归解码为离散 MOF Token 序列。
- **结构化词表体系**：
  - **特殊控制 Token**：`[PAD]=0`, `[SOS]=1`, `[EOS]=2`, `[SEP]=3`；
  - **构筑模块与连接 Token**：
    - `topology`（**1,286** 种网络拓扑）
    - `metal_node`（**534** 种金属节点，如 `N331`）
    - `metal_edge`（**20** 种金属边）
    - `selfies`（**30** 种有机配体 SELFIES 子词 Token，支持组合出未见过的全新配体）
    - `cn`（**11** 种配位数 Token，用于约束拓扑与构筑单元的配位匹配）。
- **MOF 命名格式**：解码后映射为 `topology+N1+N2+E1+E2`（例如 `ilc+N431+E173`）；当包含新生成有机边时，边位置直接以包含 `[Lr]` 连接位点标记的 SELFIES 字符串表示。
- **训练与解码**：训练时结合标准 Seq2Seq 交叉熵损失与可选结构组合惩罚损失（`cal_combination_loss`）；推理时使用 `generate_beam` 进行集束搜索（`beam_width=topk`, `temperature`）。

#### ③ `MOF2Desc` — 反向验证与排序器 (`src/egmof/mof2desc/`)
- **网络结构**：`MOFEncoder`（Transformer Encoder，`latent_dim=128`, `hid_dim1=64`, `hid_dim2=32`, `desc_dim=183`），复用 `Desc2MOF` 的描述符归一化 `scaler`。
- **WMSE 筛选机制**：接收 `Desc2MOF` 生成的 `num_samples × topk` 条候选序列，先用 `_parse_mof_output` 检验语法与 `[SEP]` 结构完整性，再预测其 183 维描述符，按以下加权均方误差挑选每个样本的最佳候选：
  $$\text{WMSE} = \sum_{i=1}^{183} w_i \cdot (\hat{d}_i - d_i^{\text{target}})^2$$
  其中权重 $w_i$ 来自目标任务配置文件中的 `feature_importances`（如随机森林特征重要性）。
- **可选性质打分**：若配置了 `skmodel_ckpt_dir`（`.pkl` 格式的 `scikit-learn` 模型），通过 `sk_predict` 对反归一化后的预测描述符估算最终目标性质 `pred_value`。

---

### 5. 3D 晶体结构组装与新配体构建 (`src/egmof/builder/`)

当调用 `egmof.generate(..., build_cif=True, cif_dir=..., new_bb_dir=...)` 时，EGMOF 会自动完成从符号序列到 3D 晶体文件（`.cif`）的实体化构建：
1. **新配体识别与 3D 构筑 (`make_bbs.py` / `selfies2bb.py`)**：自动检测含 `[Lr]` 连接位点标记的新型 SELFIES 字符串，将其转换为分子三维坐标并调用 **xTB** 进行半经验量子化学几何优化，保存为 `.xyz` 构筑单元文件；
2. **PORMAKE 拓扑组装 (`build_MOFs.py`)**：结合目标拓扑（`topology`）、金属节点（`N*`）与有机边（`E*` 或新生成的 `.xyz`），通过 `pormake` 组装完整三维周期性晶体；
3. **几何合理性过滤**：自动过滤晶胞边长 `< 4.5 Å` 或 xTB 优化失败的异常结构（对应结果行 `cif=None`）。

---

### 6. 预置配置与性质任务矩阵 (`config/`)

仓库内置了丰富的任务配置，可直接用于复现论文实验或微调迁移：

- **数据效率消融 (`config/h2uptake/`)**：提供 `1000.yaml`、`2200.yaml`、`5000.yaml`、`10000.yaml`、`18463.yaml`，用于验证不同样本规模下的 H₂ 吸附生成性能；
- **29 类多性质基准 (`config/various_dataset/`)**：
  - **气体吸附**：`CO2`（298 K, 0.5/2.5 bar）、`CH4`（298 K, 0.5/0.9/2.5/4.5/35.0 bar）、`H2`（77 K, 2.0/100.0 bar）、`N2`（`N2uptake`, `Nitrogen_298_0.9`）、`O2`（`O2uptake`）、`Ar`（`Ar_uptake`）、`Kr`（273 K, 1.0/5.0/10.0 bar）、`Xe`（273 K, 1.0/5.0/10.0 bar）、`1bar`；
  - **热力学与传质**：`henry_co2`（CO₂ 亨利系数）、`diffusivity_log`、`N2diffusivity_dilute_log`、`O2diffusivity_dilute_log`；
  - **电子与物理性质**：`bandgap`（带隙）、`cbm`（导带底）、`vbm`（价带顶）、`density`（密度）、`tsr`（热稳定性）。
- **Zenodo 预训练权重（[records/19362907](https://zenodo.org/records/19362907)）**：包含通用 `desc2mof_best.ckpt`（79 MB）、`mof2desc_best.ckpt`（29 MB）、多任务 `prop2desc_ckpt.zip`（3.0 GB）与随机森林评估模型 `rf_ckpt.zip`（3.5 GB），支持通过 `from egmof import download_all` 一键拉取。

---

### 7. 代码模块职责总览

| 模块 / 文件 | 核心职责 |
| :--- | :--- |
| [`src/egmof/egmof.py`](src/egmof/egmof.py) | 顶层 `EGMOF` 编排类：统一封装模型加载（`setup` / `load_*`）、训练（`train_*`）与端到端生成（`generate`） |
| [`src/egmof/train.py`](src/egmof/train.py) | `desc2mof` 与 `mof2desc` 的 DataLoader 构建与 PyTorch Lightning `Trainer` 训练入口 |
| [`src/egmof/generate.py`](src/egmof/generate.py) | 推理核心逻辑：`run_desc2mof`、`run_mof2desc_and_select`、`cal_wmse`、`sk_predict` |
| [`src/egmof/utils.py`](src/egmof/utils.py) / [`constants.py`](src/egmof/constants.py) | 配置加载、标准化 `Scaler` 构建、特征名读取及 Zenodo 权重下载工具 |
| [`src/egmof/data/`](src/egmof/data/) | 统一 `LightningDataModule` 与 `CSVDataset` / `TextSplitDataset` / `JsonSplitDataset` |
| [`src/egmof/prop2desc/`](src/egmof/prop2desc/) | 1D 条件扩散模型（`Prop2Desc`、`Unet1D`、`BetaScheduler`、采样与训练） |
| [`src/egmof/desc2mof/`](src/egmof/desc2mof/) | 描述符到 MOF Token 序列模型（`Desc2MOF`、词表字典、Beam Search 解码） |
| [`src/egmof/mof2desc/`](src/egmof/mof2desc/) | MOF Token 到描述符反向预测模型（`MOF2Desc`、`MOFEncoder`） |
| [`src/egmof/descriptors/`](src/egmof/descriptors/) | 183 维 RAC（`molSimplify`）+ `Zeo++` 描述符一键提取工具 |
| [`src/egmof/builder/`](src/egmof/builder/) | SELFIES 转 3D 构筑单元（`xTB`）与 `PORMAKE` MOF 晶体（`.cif`）组装工具 |

---

## 📘 English Documentation & Quick Start

### Architecture Overview

```
Property → [prop2desc] → Descriptor → [desc2mof] → MOF tokens → [mof2desc] → Validation
                                              ↑
                                         (beam search)
```

- **prop2desc**: Diffusion model that generates descriptors from target property
- **desc2mof**: Transformer encoder-decoder that converts descriptors to MOF SELFIES tokens
- **mof2desc**: Validates generated MOFs by computing weighted MSE between predicted and target descriptors

---

### Quick Start

### 0. Installation

```bash
git clone https://github.com/Yeonghun1675/EGMOF.git
cd EGMOF
uv sync
```

### 1. Download Checkpoints (if needed)

```python
from egmof import (
    download_all,
    download_desc2mof,
    download_mof2desc,
    download_prop2desc,
    download_rf,
)

# Download all checkpoints (~11 GB)
download_all()

# Or download individually
download_desc2mof()    # 79 MB
download_mof2desc()     # 29 MB
download_prop2desc()   # 3.0 GB (zip extracted)
download_rf()          # 3.5 GB (zip extracted)
```

If checkpoints are missing, EGMOF will show an error with download instructions:
```
FileNotFoundError: desc2mof_best.ckpt not found at checkpoints/desc2mof/desc2mof_best.ckpt

To download:
  from egmof import download_desc2mof
  download_desc2mof()

Or download all:
  from egmof import download_all
  download_all()

See: https://zenodo.org/records/19362907
```

---

### 2. Create EGMOF instance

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
egmof.setup()  # loads desc2mof & mof2desc using defaults

# Or manually load specific models
egmof = EGMOF(load_pretrained_modules=False)
egmof.load_desc2mof(ckpt_path="...", config_path="...", ...)
egmof.load_mof2desc(ckpt_path="...", config_path="...", scaler=egmof._desc2mof_scaler)
```

### 3. Train models

**Tip:** With `load_pretrained_modules=True`, scaler is already loaded. `train_desc2mof` and `train_mof2desc` will reuse it automatically.

```python
# Train prop2desc
egmof.train_prop2desc(
    data_path="/path/to/data/",
    target_property="target",
    prop2desc_config_path="config/prop2desc_model_config.yaml",
)

# Train desc2mof (will reuse scaler if already loaded)
egmof.train_desc2mof(
    accelerator="gpu",
    devices=1,
    max_epochs=200,
)

# Train mof2desc (will reuse scaler from desc2mof)
egmof.train_mof2desc(
    accelerator="gpu",
    devices=1,
    max_epochs=500,
)
```

### 4. Generate MOFs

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

# Include descriptors in output
df = egmof.generate(
    num_samples=100,
    target_value=100.0,
    return_descriptor=True,
)
```

**Output DataFrame columns:**
- `filename`: Generated MOF name (e.g. `ilc+N431+E173` or SELFIES token for novel BBs)
- `wmse`: Weighted MSE vs target descriptor (if `feature_importances` in config)
- `pred_value`: Predicted property (if sklearn model loaded)
- `cif`: CIF filename saved to `cif_dir` (only when `build_cif=True`)
- 183 descriptor columns (only when `return_descriptor=True`)

---

## Checkpoint Download

All checkpoints are available at Zenodo: https://zenodo.org/records/19362907

| File               | Size   |
| ------------------ | ------ |
| desc2mof_best.ckpt | 79 MB  |
| mof2desc_best.ckpt | 29 MB  |
| prop2desc_ckpt.zip | 3.0 GB |
| rf_ckpt.zip        | 3.5 GB |

---

## Default Paths

| Model                  | Default Path                               |
| ---------------------- | ------------------------------------------ |
| desc2mof checkpoint    | `checkpoints/desc2mof/desc2mof_best.ckpt`  |
| desc2mof config        | `config/desc2mof_training_config.yaml`     |
| desc2mof mean          | `src/egmof/desc2mof/data/mean_all.csv`     |
| desc2mof std           | `src/egmof/desc2mof/data/std_all.csv`      |
| desc2mof feature names | `src/egmof/desc2mof/data/feature_name.txt` |
| mof2desc checkpoint    | `checkpoints/mof2desc/mof2desc_best.ckpt`  |
| mof2desc config        | `config/mof2desc_training_config.yaml`     |

---

## Sklearn Model (Optional)

For `pred_value` column in generate output, load sklearn model:

```python
egmof = EGMOF(
    skmodel_ckpt_dir="path/to/sk_model.pkl",
    prop2desc_config_path="path/to/config.yaml",  # contains feature_importances & scaler
)
```

**Requirements in prop2desc_config:**
- `feature_importances`: list of weights for WMSE calculation
- `scaler_value`: {mean, std, target_mean, target_std} for descriptor normalization

If sklearn model not loaded:
- `wmse` column: still available if `feature_importances` in config
- `pred_value` column: not available

---

## Training Config Files

Example config files are in `config/`:
- `prop2desc_model_config.yaml` - prop2desc model configuration
- `prop2desc_training_config.yaml` - prop2desc training configuration
- `desc2mof_training_config.yaml` - desc2mof training configuration
- `mof2desc_training_config.yaml` - mof2desc training configuration

**Pre-configured property configs:**
- `config/h2uptake/` - H2 uptake models (1000, 2200, 5000, 10000, 18463)
- `config/various_dataset/` - Various gas uptake models (CO2, CH4, N2, etc.)

---

## Data Format

Expected CSV format for training data (`train.csv`, `val.csv`, `test.csv`):
```csv
target,feature_1,feature_2,...,feature_183
150.5,0.12,0.34,...,0.89
```

- `target`: Column name for your property
- **Descriptor columns**: Must match exactly the 183 features in `src/egmof/data/descriptor_name.json`

---

## API Reference

### EGMOF Class

```python
EGMOF(
    prop2desc_ckpt_path: Optional[str | Path] = None,
    prop2desc_config_path: Optional[str | Path] = None,
    skmodel_ckpt_dir: Optional[str | Path] = None,  # sklearn model for pred_value
    load_pretrained_modules: bool = True,
    accelerator: Literal["cpu", "cuda"] = "cpu",
    devices: int | List[int] = 1,
)
```

### Methods

| Method                                                                          | Description                                       |
| ------------------------------------------------------------------------------- | ------------------------------------------------- |
| `load_prop2desc(ckpt_path, config_path)`                                        | Load prop2desc checkpoint                         |
| `load_desc2mof(ckpt_path, config_path, mean_path, std_path, feature_name_path)` | Load desc2mof checkpoint + scaler                 |
| `load_mof2desc(ckpt_path, config_path, scaler)`                                 | Load mof2desc checkpoint (reuses desc2mof scaler) |
| `train_prop2desc(data_path, target_property, config_path)`                      | Train prop2desc model                             |
| `train_desc2mof(config_path, train_data_dir, ...)`                              | Train desc2mof model                              |
| `train_mof2desc(config_path, train_data_dir, ...)`                              | Train mof2desc model                              |
| `generate(num_samples, target_value, ...)`                                      | Generate MOFs from target property                |

### generate() Parameters

```python
egmof.generate(
    num_samples: int = 100,
    target_value: float | int | None = None,
    topk: int = 5,                  # beam search width
    temperature: float = 1.0,
    wmse_target: float = 0.5,       # WMSE threshold for filtering
    batch_size: int = 256,
    num_workers: int = 0,
    return_descriptor: bool = False, # include 183 descriptor columns in output
    build_cif: bool = False,         # run make_bb + build_MOF after generation
    cif_dir: str | Path | None = None,      # where to save CIF files
    new_bb_dir: str | Path | None = None,   # where to save novel SELFIES BBs
)
```

**Output columns** (DataFrame):
- `filename`: Generated MOF name (`topology+node+edge` format, SELFIES for novel edges)
- `wmse`: Weighted MSE vs target descriptor (requires `feature_importances` in config)
- `pred_value`: Predicted property value (requires sklearn model)
- `cif`: CIF filename written to `cif_dir` (only when `build_cif=True`)
- 183 descriptor columns named per `descriptor_name.json` (only when `return_descriptor=True`)

**Notes:**
- `build_cif=True` automatically detects novel SELFIES building blocks (tokens containing `[Lr]`), creates them via `make_bb` (xtb optimization), then assembles full MOF CIFs via pormake
- MOFs that fail geometry checks (cell < 4.5 Å) or xtb optimization are skipped with `cif=None`

---

## Project Structure

```
src/egmof/
├── egmof.py              # Main orchestrator (simple wrapper)
├── egmof_backup.py       # Original implementation
├── train.py              # train_desc2mof, train_mof2desc, dataloader creators
├── utils.py              # create_scaler, load_config, load_feature_names
├── generate.py           # run_desc2mof, run_mof2desc_and_select, cal_wmse, sk_predict
├── data/                 # LightningDataModule + datasets
├── descriptors/          # RAC + Zeo++ calculator
├── desc2mof/             # Descriptor → MOF (Transformer)
├── mof2desc/             # MOF → Descriptor (validation)
├── prop2desc/            # Property → Descriptor (Diffusion)
└── builder/              # MOF building blocks
```

### Module Details

- **`egmof.py`**: Entry point - loads models, calls training functions
- **`train.py`**: Core training logic - creates dataloaders, sets up Trainer, runs training
- **`utils.py`**: Helper functions - scaler creation, config loading, feature name loading
- **`generate.py`**: Generation helpers - run_desc2mof, run_mof2desc_and_select, cal_wmse, sk_predict
