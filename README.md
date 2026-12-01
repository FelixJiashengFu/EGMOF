# EGMOF: Efficient Generative Model for Metal-Organic Frameworks (v.0.0.2)

[![arXiv](https://img.shields.io/badge/arXiv-2511.03122-b31b1b.svg)](https://arxiv.org/abs/2511.03122)
[![Zenodo](https://img.shields.io/badge/Zenodo-Checkpoints-blue.svg)](https://zenodo.org/records/19362907)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch-Lightning-792EE5.svg)](https://lightning.ai/)

EGMOF is a PyTorch Lightning-based generative model for Metal-Organic Frameworks (MOFs) that learns to generate MOF structures from target properties using a diffusion model (`prop2desc`) and a transformer decoder (`desc2mof`).

> Forked from [`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF) · Paper: *EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture* ([arXiv:2511.03122](https://arxiv.org/abs/2511.03122))

### 📑 目录 / Table of Contents
- [📖 项目全景深度解读 (Chinese Walkthrough)](#-项目全景深度解读-chinese-walkthrough)
  - [1. 论文信息、研究背景与核心亮点](#1-论文信息研究背景与核心亮点)
  - [2. 核心思想与端到端张量流水线](#2-核心思想与端到端张量流水线)
  - [3. 183 维描述符体系 (`src/egmof/descriptors/`)](#3-183-维描述符体系-srcegmofdescriptors)
  - [4. 三大核心模型架构与数学原理详解](#4-三大核心模型架构与数学原理详解)
  - [5. 3D 晶体结构组装与新配体构建 (`src/egmof/builder/`)](#5-3d-晶体结构组装与新配体构建-srcegmofbuilder)
  - [6. 数据集、基准测试结果与局限性分析](#6-数据集基准测试结果与局限性分析)
  - [7. 预置配置与代码模块职责总览](#7-预置配置与代码模块职责总览)
- [📘 English Documentation & Quick Start](#-english-documentation--quick-start)

---

## 📖 项目全景深度解读 (Chinese Walkthrough)

### 1. 论文信息、研究背景与核心亮点

- **论文题目**：*EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture*
- **作者团队**：Seunghee Han, Yeonghun Kang, Taeun Bae, Junho Kim, Younghun Kim, Varinia Bernales, Alán Aspuru-Guzik, Jihan Kim（KAIST、多伦多大学、Vector Institute、成均馆大学等）
- **发表信息**：*Nature Communications* (2026), DOI: `10.1038/s41467-026-79640-0` · 预印本：[arXiv:2511.03122](https://arxiv.org/abs/2511.03122) · 权重仓库：[Zenodo 19362907](https://zenodo.org/records/19362907)

金属有机框架（MOFs）由金属节点（Metal Nodes）、金属边（Metal Edges）与有机连接体（Organic Linkers）按特定拓扑网络（Topology）组装而成，化学与结构空间极其庞大。传统 MOF 逆向设计面临三大瓶颈：
1. **化学与结构空间巨大**：直接在 3D 原子坐标或全图空间生成合法且可合成的 MOF 晶体极其困难；
2. **性质标注数据稀缺**：许多实验测得或高精度计算得到的性质（如特定气体吸附、带隙、热稳定性等）往往只有数千甚至上千条样本，难以支撑从头训练大型生成模型（如 MOFDiff/MOFFUSION 通常需要 250k–290k 数据）；
3. **跨任务迁移成本高**：每换一个目标性质，往往需要重新训练整套结构生成模型，算力与时间开销极大。

**EGMOF 的模块化描述符解耦范式（Modular Descriptor-Mediated Paradigm）：**
- **两阶段解耦 + 反向验证**：将「性质 → MOF 结构」拆解为「目标性质 → 183 维物理化学/几何描述符（`Prop2Desc`）」与「183 维描述符 → MOF 构筑序列（`Desc2MOF`）」，并引入反向验证器（`MOF2Desc`）构成闭环排序；
- **一次预训练，跨任务复用**：`Desc2MOF` 与 `MOF2Desc` 仅学习通用的「结构 ↔ 183 维描述符」映射，在 ~500k 理论 MOF 上预训练一次即可跨任务复用；切换新性质时**仅需重新训练轻量的 1D 条件扩散模型 `Prop2Desc`**，单 epoch 训练时间减少 **53%**，显存占用减少 **82%**；
- **小数据高效与化学新颖性**：在低至 **1,000 条样本**的消融条件下依然表现优异；通过引入含 `[Lr]` 连接位点标记的 SELFIES 子词词表，可组合生成未见过的全新有机节点与连接体，并在 29 类多样化性质数据集上展现出极强的泛化能力。

---

### 2. 核心思想与端到端张量流水线

EGMOF 采用 **Hybrid Diffusion–Transformer（混合扩散–Transformer）** 架构，端到端推理与校验流程（见 [`src/egmof/egmof.py`](src/egmof/egmof.py) 与 [`src/egmof/generate.py`](src/egmof/generate.py)）如下：

```mermaid
flowchart LR
    P["目标性质 Target Property<br/>(numeric / binary / class / null)"] --> P2D["Prop2Desc (Unet1D)<br/>1D 条件扩散采样"]
    P2D -->|"生成并反归一化<br/>[B, 183] 目标描述符"| D2M["Desc2MOF (Seq2Seq Transformer)<br/>Beam Search (beam_width=topk)"]
    D2M -->|"输出候选 Token 序列<br/>[B, topk, 512]"| VAL{"is_valid 四步校验<br/>拓扑/配位数/SELFIES"}
    VAL -->|"有效序列"| M2D["MOF2Desc (MOFEncoder)<br/>反向预测 [B_valid, 183] 描述符"]
    M2D -->|"计算加权均方误差 WMSE<br/>过滤 wmse < 0.5"| SEL["筛选最低 WMSE 最优候选<br/>+ 可选 RF 预测 pred_value"]
    SEL -->|"build_cif=True"| BB["selfies2bb / make_bbs<br/>RDKit + xTB 优化生成 .xyz"]
    BB --> CIF["PORMAKE 3D 晶体组装<br/>(build_MOFs.py → .cif)"]
    VAL -->|"无效序列"| DROP["过滤丢弃"]
```

**核心推理编排逻辑：**
1. `prop2desc.sample(num_samples, target)` 生成形状为 `[B, 183]` 的目标物理化学描述符；
2. `run_desc2mof` 调用 `Desc2MOF.model.generate_beam(..., beam_width=topk, temperature=temperature)`，为每个样本生成 `topk`（默认 `5`）条最长 `512` 的离散 Token 序列 `[B, topk, 512]`；
3. `run_mof2desc_and_select` 对候选序列执行 `is_valid` 语法与配位校验，再由 `MOF2Desc` 反向预测 183 维描述符，结合任务配置中的随机森林特征重要性权重 `_sk_feature_importances` 计算 **WMSE**，保留每个样本中有效且 `wmse < wmse_target`（默认 `0.5`）的最优候选；若加载了 `sk_model`（`.pkl`），则同步调用 `sk_predict` 输出 `pred_value`；
4. 若开启 `build_cif=True`，则调用 `make_bb` 与 `name_to_mof` 完成 3D 晶体组装与几何合理性过滤。

---

### 3. 183 维描述符体系 (`src/egmof/descriptors/`)

EGMOF 选用 **183 维固定顺序特征** 作为性质空间与晶体结构空间之间的通用语义桥梁（完整特征名见 [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json) 与 [`src/egmof/desc2mof/data/feature_name.txt`](src/egmof/desc2mof/data/feature_name.txt)）：

| 类别 | 维度 | 工具来源 | 具体特征与计算细节 |
| :--- | :---: | :--- | :--- |
| **RAC 化学描述符** | **176** | `molSimplify` | 修正自相关函数（Revised Autocorrelations，深度 $d=0\text{–}3$），基于原子属性（电负性 $\chi$、核电荷数 $Z$、拓扑度 $T$、恒等 $I$、共价半径 $S$ 及极化率 $\alpha$）的乘积与差分，覆盖五类局部化学环境：<br>• 全晶胞 `f-*`（20 维）<br>• 金属中心 `mc-*` 与差分 `D_mc-*`（40 维）<br>• 完整配体 `f-lig-*`（20 维）<br>• 配体连接区 `lc-*` 与差分 `D_lc-*`（48 维，含 `alpha`）<br>• 官能团 `func-*` 与差分 `D_func-*`（48 维，含 `alpha`） |
| **孔隙与几何描述符** | **7** | `Zeo++` (`network`) | 探测半径 $1.2\text{ Å}$ 下提取：`sa`（`ASA_A^2`，比表面积）、`cv`（`Unitcell_volume`，晶胞体积）、`density`（`Density`，晶体密度）、`vf`（`AV_Volume_fraction`，孔隙体积分数）、`di`（最大包含球径）、`df`（最大自由球径）、`dif`（孔道可达球径） |

**[`get_all_descriptors.py`](src/egmof/descriptors/get_all_descriptors.py) 四步流水线：**
1. **原胞标准化**：调用 `pymatgen` 的 `get_primitive_structure()` 将输入 `.cif` 转换为原胞；
2. **RAC 提取**：调用 `molSimplify.Informatics.MOF.MOF_descriptors.get_MOF_descriptors(..., 3, ...)` 计算 176 维特征并重命名对齐标准列名；
3. **Zeo++ 孔隙分析**：调用 `Zeo++` 的 `network` 二进制（首次运行可自动下载编译），依次执行三条命令：
   - `network -ha -sa 1.2 1.2 5000 <cif>` → 提取 `sa`, `cv`, `density`
   - `network -ha -vol 1.2 1.2 50000 <cif>` → 提取 `vf`
   - `network -ha -res <cif>` → 提取 `di`, `df`, `dif`
4. **特征合并**：按标准 183 维顺序拼接导出为 `.csv`。

---

### 4. 三大核心模型架构与数学原理详解

#### ① `Prop2Desc` — 1D 条件去噪扩散模型 (`src/egmof/prop2desc/`)

**数学公式（1D DDPM，$T = 1{,}000$）：**
- **前向加噪过程（Forward Chain）**：
  $$q(X_{1:T} \mid X_0) = \prod_{t=1}^T q(X_t \mid X_{t-1}), \quad q(X_t \mid X_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t} X_{t-1},\; \beta_t I\right)$$
  利用重参数化技巧可直接从 $X_0$ 封闭形式采样任意时刻 $t$：
  $$q(X_t \mid X_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t} X_0,\; (1-\bar{\alpha}_t)I\right), \quad x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon, \quad \bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$$
  代码中 [`scheduler.py`](src/egmof/prop2desc/scheduler.py) 的 `BetaScheduler` 支持 `linear`（$\beta_{\text{start}}=0.0001, \beta_{\text{end}}=0.02, T=1000$）与 `cosine`（$s=0.008$，裁剪至 $[0.0001, 0.9999]$）两种调度（索引 `0` 处前置 `0`）。
- **反向去噪过程（Reverse Process）与训练目标**：
  $$p_\theta(X_{0:T}) = p(X_T)\prod_{t=1}^T p_\theta(X_{t-1} \mid X_t), \quad p_\theta(X_{t-1} \mid X_t) = \mathcal{N}\left(\mu_\theta(X_t, t, c),\; \sigma_t^2 I\right)$$
  变分下界简化为噪声预测 MSE 损失：`F.mse_loss(pred_noise, noise)`（$t \sim \mathcal{U}\{1, \dots, 1000\}$，优化器 `AdamW(lr=0.0003)`）。
- **逐步采样更新（`sample()`）**：从 $t = 1000 \dots 1$ 迭代：
  $$\mu_\theta(x_t, t, c) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t, t, c)\right), \quad x_{t-1} = \mu_\theta + \sigma_t z, \quad \sigma_t = \sqrt{\beta_t \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}}$$

**`Unet1D` 张量流水线（[`model.py`](src/egmof/prop2desc/model.py) & [`unet.py`](src/egmof/prop2desc/unet.py)）：**
1. **输入填充与条件拼接**：`parse_descriptor` 将 `[B, 183]` 重塑为 `[B, 1, 183]`，并零填充 1 维至 `dim_mults[-1]=2` 的倍数 `[B, 1, 184]`；`get_cond_batch` 将条件向量（支持 `numeric`、`binary`、`class` 的 `nn.Embedding` 或 `null`）扩展至 `[B, 1, 184]` 并沿通道维拼接为 `[B, 2, 184]`；
2. **初始卷积与时间步嵌入**：`init_conv`（`Conv1d(2, 96, k=7, p=3)`）输出 `[B, 96, 184]` 并保留残差 `r`；`time_mlp` 经 `SinusoidalPosEmb(96, theta=10000) → Linear(96, 384) → GELU → Linear(384, 384)` 生成时间条件向量；
3. **两级下采样（`downs`）**：通道维度为 `[(96, 96), (96, 192)]`，每级包含 2 个 `ResnetBlock`（`Conv1d(k=3,p=1)` + `RMSNorm` + FiLM 仿射调制 `x*(scale+1)+shift` + `SiLU` + `Dropout`）、`Residual(PreNorm(LinearAttention(heads=4, dim_head=32)))`，第 0 级通过 `Conv1d(96, 96, k=4, s=2, p=1)` 下采样至 `[B, 96, 92]`，第 1 级输出 `[B, 192, 92]`；
4. **瓶颈层（`mid`）**：`ResnetBlock(192, 192) → Residual(PreNorm(Attention(192, heads=4, dim_head=32))) → ResnetBlock(192, 192)`，保持 `[B, 192, 92]`；
5. **两级上采样与输出**：每级通过跳跃连接拼接（`288 → 192`、`192 → 96`）与 `Upsample(scale_factor=2, mode='nearest') + Conv1d(k=3, p=1)` 恢复至 `[B, 96, 184]`；与初始残差 `r` 拼接为 `[B, 192, 184]`，经 `ResnetBlock(192, 96) → Conv1d(96, 1, k=1)` 输出 `[B, 1, 184]`；
6. **切片与反归一化**：采样完成后切片 `[:, :, :183]`，经 `Scaler.decode()` 还原为原始物理量纲的 183 维描述符。

---

#### ② `Desc2MOF` — 描述符到 MOF 序列的 Transformer (`src/egmof/desc2mof/`)

**1,885-Token 精确词表布局（[`dataset.py`](src/egmof/desc2mof/dataset.py)）：**

| Token 类别 | ID 范围 | 数量 | 说明 |
| :--- | :---: | :---: | :--- |
| 特殊控制符 | `0..3` | 4 | `PAD=0`, `SOS=1`, `EOS=2`, `SEP=3` |
| `topology.txt` | `4..1289` | 1,286 | 拓扑网络类型（如 `ilc`, `pcu`） |
| `metal_node.txt` | `1290..1823` | 534 | 预定义金属节点（如 `N331`, `N431`） |
| `metal_edge.txt` | `1824..1843` | 20 | 预定义金属边 |
| `selfies.txt` | `1844..1873` | 30 | 有机配体 SELFIES 子词（含 `[Lr]` 连接位点标记） |
| `cn.txt` | `1874..1884` | 11 | 配位数约束（`[CN_2]`..`[CN_10]`, `[CN_12]`, `[CN_24]`） |

标准序列格式（`max_token_len=512`）：`[SOS] + topo + ([CN_k] + bb_or_selfies_tokens + [SEP])* + [EOS]`（最多包含 2 个节点与 2 个边片段）。

**Encoder–Decoder 架构（[`desc2mof/model.py`](src/egmof/desc2mof/model.py)）：**
- **Encoder**：`EmbeddingWithPositionalEncoding`（`Linear(1, 256)` + 正弦位置编码 `max_len=512`，`Dropout(0.1)`）将 `[B, 183, 1]` 映射为 `[B, 183, 256]`，经 3 层 `TransformerEncoder`（`d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1`）输出编码记忆 `memory [B, 183, 256]`；
- **Decoder**：`TokenEmbedding(1885, 256)` + `PositionalEncodingOnly(256, dropout=0.1)` 经 3 层带因果上三角掩码（`triu`）的 `TransformerDecoder`（`d_model=256, nhead=8, ff_dim=1024`）与 `Linear(256, 1885)` 输出 logits `[B, T, 1885]`。

**训练损失与代码实现细节：**
- **交叉熵损失**：
  $$L_{CE} = -\frac{1}{N} \sum_{i=1}^B \sum_{t=1}^T \mathbf{1}[y_{i,t} \neq \text{PAD}] \log p_{i,t,y_{i,t}}, \quad p_{i,t,v} = \text{softmax}(z_{i,t})_v$$
- **结构组合惩罚损失（论文定义）**：
  $$L_{comb} = \frac{1}{B} \sum_{i=1}^B \sum_{t=1}^T \sum_{v \notin V_{i,t}} p_{i,t,v}$$
  用于惩罚在当前预测拓扑下属于非法集合 $v \notin V_{i,t}$ 的概率质量。
- **代码实现细节说明**：在当前仓库的 `Desc2MOF.training_step` 中，实际仅计算 `F.cross_entropy(logits.view(-1, 1885), target_output.view(-1), ignore_index=0)`（配合 `AdamW(lr=1e-3)` 与 `warmup_steps=0.1` 的余弦学习率调度）；而 [`config/desc2mof_training_config.yaml`](config/desc2mof_training_config.yaml) 中的 `alpha: 0.1` 及 `desc2mof/model.py` 文档注释中提到的 `cal_combination_loss` 目前仅作为预留配置/注释存在，未在训练步中实际调用。

**两种解码模式与四步 `is_valid` 校验：**
- **`generate_beam`（默认推理）**：`run_desc2mof` 使用标准集束搜索（`beam_width=5`, `temperature=1.0`），支持 EOS 锁定及可选的 GNMT 长度惩罚 `((5 + L)/6)^{0.6}`；
- **`generate_beam_session_greedy`**：先对拓扑进行 beam 扩展，再对最多 `max_blocks=4` 个构筑块依次进行 `CN + 首 Token` 的 beam 扩展，随后调用 `greedy_until_sep` 贪心解码 SELFIES 子词直到遇到 `[SEP]`/`[EOS]`/`[PAD]`；
- **`is_valid` 四步规则（[`desc2mof/utils.py`](src/egmof/desc2mof/utils.py)）**：
  1. 去除 `EOS`/`PAD` 后序列非空；
  2. 首 Token `seq[0]` 存在于 `topo_cn_dict`，提取期望配位数列表 `expected_cns = node_cns + [2] * edge_count`；
  3. 按 `SEP_TOKEN_ID` 分段并剥离 `CN_IDS`，要求有效片段数 `len(clean_segments) == len(expected_cns)`；
  4. 单 Token 构筑单元必须满足 `bb_cn_dict[tok] == exp_cn`；多 Token SELFIES 必须满足 `[Lr]` 出现次数等于 `exp_cn`，且能通过 `selfies_str == selfies.encoder(selfies.decoder(selfies_str))` 的往返一致性校验。

---

#### ③ `MOF2Desc` — 反向验证器与 WMSE 排序 (`src/egmof/mof2desc/`)

- **网络结构（[`mof2desc/model/model.py`](src/egmof/mof2desc/model/model.py)）**：`MOFEncoder` 使用 `Embedding(1885, 256, padding_idx=0)`、可学习 `[CLS]` 向量（`[1, 1, 256]`）及 `pos_emb: Embedding(513, 256)`，送入 3 层 Pre-Norm `TransformerEncoder`（`d_model=256, nhead=8, dim_feedforward=512, activation="gelu", norm_first=True`）与 `LayerNorm(256)`，提取 `[CLS]` 表示经残差 MLP（`256 → 256 (GELU, Dropout 0.1) → 256`）与 `Linear(256, 183)` 输出预测描述符。
  > **实现细节提示**：[`config/mof2desc_training_config.yaml`](config/mof2desc_training_config.yaml) 中配置的 `latent_dim: 128, hid_dim1: 64, hid_dim2: 32` 在 `MOF2Desc.__init__` 中并未被使用（实际硬编码维度为 `256`）。
- **训练目标**：纯 MSE 损失 `F.mse_loss(y_hat, y)`，优化器 `AdamW(lr=1e-3)` + `0.05` 预热比例的余弦调度，复用 `Desc2MOF` 的描述符归一化 `Scaler`。
- **加权均方误差（WMSE）引导筛选**：对每个样本的 `topk` 条有效候选序列，结合随机森林特征重要性权重 $w_d$（`feature_importances`）计算：
  $$\text{WMSE}(x, \hat{x}) = \frac{\sum_{d=1}^{183} w_d (x_d - \hat{x}_d)^2}{\sum_{d=1}^{183} w_d}$$
  选取 WMSE 最小且满足 `wmse < 0.5`（默认 `wmse_target=0.5`）的候选作为最终输出。

---

### 5. 3D 晶体结构组装与新配体构建 (`src/egmof/builder/`)

当调用 `egmof.generate(..., build_cif=True, cif_dir=..., new_bb_dir=...)` 时，EGMOF 自动完成从离散 Token 到 3D 周期性晶体（`.cif`）的实体化流程：

1. **新配体 3D 构象生成与半经验优化（[`selfies2bb.py`](src/egmof/builder/selfies2bb.py)）**：
   - 将含 `[Lr]` 的 SELFIES 解码为 SMILES（`RDKit MolFromSmiles(..., sanitize=True)`），将 `[Lr]` 临时替换为 `H` 并 `Chem.AddHs`；
   - 使用 `ETKDGv3` 生成初始 3D 构象，随后调用 **`xtb <xyz> --gfn 2 --opt tight --chrg 0 --uhf 0`** 进行半经验量子化学几何优化（可选回退至 RDKit `UFF` / `MMFF94`，`maxIters=2000`）；
   - 将原 `[Lr]` 位点恢复为虚拟连接原子 `X`（`atomicNum=0`），通过 `set_dummy_X_bond_length(..., target_len=0.75)` 将连接键长标准化为 `0.75 Å`，导出为扩展 XYZ 格式。
2. **构筑单元分类保存（[`make_bbs.py`](src/egmof/builder/make_bbs.py)）**：跳过 `[Lr]` 数量 `< 2` 的无效片段；`cn == 2` 保存为有机边 `Gen_E{n}.xyz`，`cn > 2` 保存为有机节点 `Gen_N{n}.xyz`。
3. **PORMAKE 拓扑组装与几何过滤（[`build_MOFs.py`](src/egmof/builder/build_MOFs.py)）**：调用 `pm.Builder().build_by_type(_topology, _node_bbs, _edge_bbs)` 组装三维晶体，并自动过滤以下异常结构（对应结果行 `cif=None`）：
   - 晶胞原子数 `n_atoms > 5000`（标记 `"Many Atoms"`）；
   - 不含金属原子 `not has_metal`（标记 `"COF"`）；
   - 晶胞最小边长 `min(cellpar[:3]) < 4.5 Å` 或最大边长超出阈值（`1e9`）。

---

### 6. 数据集、基准测试结果与局限性分析

#### 6.1 训练语料与测试基准统计
- **`Desc2MOF` / `MOF2Desc` 通用预训练语料**：约 **500,000** 个 PORMAKE 理论 MOF（按 `70%` 训练 / `15%` 验证 / `15%` 测试划分，`Desc2MOF` Token 准确率达 `0.80`）。
- **H₂ 吸附基准（77 K, 5 bar, RASPA GCMC）**：**18,463** 个与预训练集完全不重叠的 PORMAKE MOF（均值 `15.87 g/L`，标准差 `7.49 g/L`，范围 `0–37.77 g/L`）；小数据消融覆盖 `1,000`、`2,200`、`5,000`、`10,000`、`18,463` 五个规模（对比 MOFFUSION/MOFDiff 所需的 `250k–290k` 样本）。
- **29 类多样化性质数据集**：横跨 PORMAKE、hMOF（137,652）、CoRE MOF（10,143）、QMOF（20,373）及文本挖掘实验数据库，涵盖气体吸附/扩散/选择性、带隙（bandgap）、CBM/VBM、实验密度与热稳定性等。

#### 6.2 核心实验结果汇总

| 基准任务 | 关键指标与对比结果 |
| :--- | :--- |
| **H₂ 吸附（77 K, 5 bar）** | • 平均结构有效率 **94%**（摘要报告 >94%），$\varepsilon = 1\sigma$ 条件命中率 **91%**，全面超越 MOFDiff、MOFFUSION 与 GA 基线<br>• 无条件生成均值 `17.36 g/L`（std `7.49 g/L`）；条件生成（10–30 g/L）平均偏差约 `2.93 g/L`<br>• **WMSE 引导解码**：相比无引导版本命中率提升 **+5.44%**<br>• **计算效率**：每 epoch 训练时间减少 **53%**，显存占用减少 **82%** |
| **29 类多样化性质** | • 跨 29 个数据集平均有效率 **87%**（全部 >62%，hMOF/PORMAKE >90%），平均命中率 **83%**（$\mu, \mu\pm\sigma$ 三目标） |
| **QMOF 带隙生成** | • MOFFUSION 与 GA 因受限于 PORMAKE 构筑库而失败；MOFDiff 丢弃了 >65% 数据（有效率 29%，命中率 64%）<br>• **EGMOF 成功处理 85% 数据，实现 73% 有效率与 78% 命中率** |
| **新构筑单元与可合成性** | • 发现 **20 个全新有机节点**与 **63 个全新有机边**（合成复杂度评分全部满足 `SCScore < 4`）<br>• 29 个数据集中共有 **120 个**生成的 MOF 同时通过 `MOFChecker + MOSAEC` 严格化学校验（H₂ 基准中占 10 个） |

#### 6.3 论文指出的四大局限性
1. **边界外推能力受限**：当目标设为极值边界（如 `0` 或 `37.77 g/L`）时，生成分布会明显向极值偏移，但难以稳定精确触及边界本身；
2. **高度依赖“描述符–性质”相关性**：条件命中率与 183 维描述符到目标性质的随机森林拟合优度 $R^2$ 呈正相关，若某性质无法被 RAC/Zeo++ 有效表征，生成效果会下降；
3. **实验晶体与理论假设域差距（Domain Gap）**：`Desc2MOF` 仅在理论 PORMAKE MOF 上预训练，其描述符空间与 CoRE/QMOF/文本挖掘实验 MOF 存在部分不重合，导致实验库上的结构有效率相对偏低；
4. **实验条件范围与代理模型评估**：文本挖掘数据集仅筛选了对合成/测试条件波动不敏感的性质；29 类数据集的大规模评估主要依赖 `PMTransformer` 代理模型（辅以部分 GCMC 抽样验证）。

---

### 7. 预置配置与代码模块职责总览

#### 预置配置文件 (`config/`)
- **数据效率消融 (`config/h2uptake/`)**：提供 `1000.yaml`、`2200.yaml`、`5000.yaml`、`10000.yaml`、`18463.yaml`；
- **29 类多性质基准 (`config/various_dataset/`)**：
  - **气体吸附**：`CO2`（298 K, 0.5/2.5 bar）、`CH4`（298 K, 0.5/0.9/2.5/4.5/35.0 bar）、`H2`（77 K, 2.0/100.0 bar）、`N2`（`N2uptake`, `Nitrogen_298_0.9`）、`O2`（`O2uptake`）、`Ar`（`Ar_uptake`）、`Kr`（273 K, 1.0/5.0/10.0 bar）、`Xe`（273 K, 1.0/5.0/10.0 bar）、`1bar`；
  - **热力学与传质**：`henry_co2`、`diffusivity_log`、`N2diffusivity_dilute_log`、`O2diffusivity_dilute_log`；
  - **电子与物理性质**：`bandgap`、`cbm`、`vbm`、`density`、`tsr`。

#### 代码模块职责表

| 模块 / 文件 | 核心职责 |
| :--- | :--- |
| [`src/egmof/egmof.py`](src/egmof/egmof.py) | 顶层 `EGMOF` 编排类：统一封装模型加载（`setup` / `load_*`）、训练（`train_*`）与端到端生成（`generate`） |
| [`src/egmof/train.py`](src/egmof/train.py) | `desc2mof` 与 `mof2desc` 的 DataLoader 构建与 PyTorch Lightning `Trainer` 训练入口 |
| [`src/egmof/generate.py`](src/egmof/generate.py) | 推理核心逻辑：`run_desc2mof`、`run_mof2desc_and_select`、`cal_wmse`、`sk_predict` |
| [`src/egmof/utils.py`](src/egmof/utils.py) / [`constants.py`](src/egmof/constants.py) | 配置加载、标准化 `Scaler` 构建、特征名读取及 Zenodo 权重下载工具 |
| [`src/egmof/data/`](src/egmof/data/) | 统一 `LightningDataModule` 与 `CSVDataset` / `TextSplitDataset` / `JsonSplitDataset` |
| [`src/egmof/prop2desc/`](src/egmof/prop2desc/) | 1D 条件扩散模型（`Prop2Desc`、`Unet1D`、`BetaScheduler`、采样与训练） |
| [`src/egmof/desc2mof/`](src/egmof/desc2mof/) | 描述符到 MOF Token 序列模型（`Desc2MOF`、1,885 词表、Beam Search 与 `is_valid` 校验） |
| [`src/egmof/mof2desc/`](src/egmof/mof2desc/) | MOF Token 到描述符反向预测模型（`MOF2Desc`、`MOFEncoder`） |
| [`src/egmof/descriptors/`](src/egmof/descriptors/) | 183 维 RAC（`molSimplify`）+ `Zeo++` 描述符一键提取工具 |
| [`src/egmof/builder/`](src/egmof/builder/) | SELFIES 转 3D 构筑单元（`RDKit` + `xTB`）与 `PORMAKE` MOF 晶体（`.cif`）组装工具 |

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
