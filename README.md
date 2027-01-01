# EGMOF: 高效金属有机框架混合扩散–Transformer 生成模型

[![arXiv](https://img.shields.io/badge/arXiv-2511.03122-b31b1b.svg)](https://arxiv.org/abs/2511.03122)
[![Nature Communications](https://img.shields.io/badge/Nature%20Communications-10.1038%2Fs41467--026--79640--0-006699.svg)](https://doi.org/10.1038/s41467-026-79640-0)
[![Zenodo](https://img.shields.io/badge/Zenodo-19362907-blue.svg)](https://zenodo.org/records/19362907)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch-Lightning-792EE5.svg)](https://lightning.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 🌐 **简体中文** | [English](README_en.md)

<a href="https://github.com/FelixJiashengFu/EGMOF#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="198" height="36" alt="给这个 Fork 点星 · EGMOF"></a>

> **项目说明**：本仓库 Fork 自 [`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF)（包版本 `0.2.0`） · 论文：*EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture*（*Nature Communications*, 2026）

**EGMOF** 是一个基于 PyTorch Lightning 的金属有机框架（Metal-Organic Frameworks, MOFs）条件逆向生成框架。它通过 **183 维物理化学/几何描述符中间表示** 将「性质到描述符生成（`Prop2Desc` 1D 条件扩散模型）」与「描述符到 MOF 构筑序列解码（`Desc2MOF` Seq2Seq Transformer）」解耦，并引入反向验证器（`MOF2Desc`）结合随机森林特征重要性进行加权均方误差（WMSE）引导筛选，最终利用 RDKit + xTB 与 PORMAKE 组装出供几何与性质验证的候选 3D 周期性 MOF 晶体结构（`.cif`）。

[**打开 EGMOF 交互学习网站**](https://felixjiashengfu.github.io/EGMOF/) · [模型推导与手算](docs/guide/model-derivations.md) · [晶体化学与吸附物理](docs/guide/structure-and-adsorption.md) · [全仓库文件树](docs/ARCHITECTURE.md)

<p align="center">
  <a id="paper-fig-1" href="docs/figures/fig1_framework.png"><img src="docs/figures/fig1_framework.png" alt="Figure 1: EGMOF 架构原理与混合扩散-Transformer 流程" width="92%"></a>
</p>

**图 1 从左往右读。** 例如把储氢目标定为 **25 g/L**：先在该条件下采样一组 183 维描述符，再从同一组描述符解码出若干种构筑方案。哪一种更接近这组数，可以用模型反算；它在 77 K、5 bar 下能吸附多少氢，则需要晶体结构和独立的性质验证。沿着这个例子读 [逐步推导](docs/guide/model-derivations.md) 和 [吸附物理](docs/guide/structure-and-adsorption.md)。本页论文图 1–7 的图号依 Han、Kang 等人的 [arXiv v3](https://arxiv.org/abs/2511.03122v3)，图片按 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 展示。

> 📚 **学习指南**：[`docs/guide/`](docs/guide/README.md) 用 7 章中英双语讲解，从化学、机器学习和工程三个角度一步步读懂 EGMOF。每个概念都对应到标准教材的具体章节（[教材对应总表](docs/guide/TEXTBOOKS.md)），并附推导、手算例子和习题。本 README 讲“是什么”，指南讲“为什么”和“怎么验证”。
>
> 🦀 **Rust 推理引擎**：[`egmof-rs/`](egmof-rs/README_zh.md) 在 Rust 中运行 ONNX 模型，支持分批推理、可选语法约束、DDPM 与可调随机性的 DDIM。默认束搜索与 PyTorch 逐 token 对拍。详见 [Rust 使用说明](egmof-rs/README_zh.md) 和 [第 7 章](docs/guide/zh/07-rust-engine.md)。
>
> 🌐 **相关工作与生态**：[`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) 把 EGMOF 放进 MOF 生成与逆向设计的全景：相关方法、指标口径、数据库、评测工具、工具链与储氢目标，每条都给出出处。

---

## 目录

- [1. 论文信息与核心突破](#1-论文信息与核心突破)
  - [1.1 文献元数据与研究团队](#11-文献元数据与研究团队)
  - [1.2 逆向设计痛点与模块化描述符解耦范式](#12-逆向设计痛点与模块化描述符解耦范式)
- [2. 端到端系统架构与张量数据流](#2-端到端系统架构与张量数据流)
  - [2.1 推理与闭环筛选流程图](#21-推理与闭环筛选流程图)
  - [2.2 源码级张量形状与调用链追踪](#22-源码级张量形状与调用链追踪)
- [3. 183 维描述符空间数学定义](#3-183-维描述符空间数学定义)
  - [3.1 修正自相关函数 RAC 与 D-RAC 数学定义](#31-修正自相关函数-rac-与-d-rac-数学定义)
  - [3.2 176 维 RAC 与 7 维 Zeo++ 几何特征全景分解](#32-176-维-rac-与-7-维-zeo-几何特征全景分解)
  - [3.3 特征提取四步工程流水线](#33-特征提取四步工程流水线)
- [4. 三大核心模型源码级深度解剖](#4-三大核心模型源码级深度解剖)
  - [4.1 Prop2Desc：1D 条件去噪扩散模型](#41-prop2desc1d-条件去噪扩散模型)
  - [4.2 Desc2MOF：Seq2Seq Transformer 与双模式解码](#42-desc2mofseq2seq-transformer-与双模式解码)
  - [4.3 MOF2Desc：反向验证器与 WMSE 引导筛选](#43-mof2desc反向验证器与-wmse-引导筛选)
  - [4.4 三大核心模型训练超参数全景对比矩阵](#44-三大核心模型训练超参数全景对比矩阵)
- [5. 3D 晶体构建与全新配体合成流水线](#5-3d-晶体构建与全新配体合成流水线)
  - [5.1 SELFIES 到 3D 构象生成与 xTB 半经验优化](#51-selfies-到-3d-构象生成与-xtb-半经验优化)
  - [5.2 有机节点与有机边的自动分类与命名](#52-有机节点与有机边的自动分类与命名)
  - [5.3 PORMAKE 拓扑组装与四重物理合理性过滤](#53-pormake-拓扑组装与四重物理合理性过滤)
- [6. 论文实验结果与全部配图逐图解读](#6-论文实验结果与全部配图逐图解读)
  - [6.1 Fig. 2：氢吸附条件生成分布与 GCMC 原子级验证](#61-fig-2氢吸附条件生成分布与-gcmc-原子级验证)
  - [6.2 Fig. 3：小数据效率、基线对比与训练开销优势](#62-fig-3小数据效率基线对比与训练开销优势)
  - [6.3 Fig. 4：跨 5 大数据库与 29 类多样化性质的泛化性能](#63-fig-4跨-5-大数据库与-29-类多样化性质的泛化性能)
  - [6.4 Fig. 5：描述符分布偏移与特征重要性–EMD 关联规律](#64-fig-5描述符分布偏移与特征重要性emd-关联规律)
  - [6.5 Fig. 6：WMSE 引导解码策略消融对比](#65-fig-6wmse-引导解码策略消融对比)
  - [6.6 Fig. 7：扩散去噪轨迹可视化与结构演化收敛过程](#66-fig-7扩散去噪轨迹可视化与结构演化收敛过程)
  - [6.7 论文指出的四大局限性与未来展望](#67-论文指出的四大局限性与未来展望)
- [7. 完整使用指南（中文版）](#7-完整使用指南中文版)
  - [7.1 环境安装与外部依赖配置](#71-环境安装与外部依赖配置)
  - [7.2 Zenodo 预训练权重下载与默认路径](#72-zenodo-预训练权重下载与默认路径)
  - [7.3 模型实例化、训练与端到端生成代码示例](#73-模型实例化训练与端到端生成代码示例)
  - [7.4 独立命令行工具（CLI）](#74-独立命令行工具cli)
  - [7.5 训练数据格式规范](#75-训练数据格式规范)
  - [7.6 38 个预置配置文件全景矩阵](#76-38-个预置配置文件全景矩阵)
  - [7.7 核心 API 参考（EGMOF 类与 generate 参数）](#77-核心-api-参考egmof-类与-generate-参数)
- [8. 项目目录结构与模块职责导图](#8-项目目录结构与模块职责导图)
- 📚 [学习指南：7 章讲解 + 教材对应](docs/guide/README.md) · 🦀 [egmof-rs 说明](egmof-rs/README_zh.md) · 🌐 [相关工作与生态](docs/RELATED_WORK.md)

---

## 1. 论文信息与核心突破

### 1.1 文献元数据与研究团队

- **论文题目**：*EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture*
- **作者团队**：Seunghee Han¹‡, Yeonghun Kang²,³,⁴‡, Taeun Bae¹, Junho Kim¹, Younghun Kim¹, Varinia Bernales⁵,⁶, Alán Aspuru-Guzik²,³,⁵,⁶,⁷,⁸,⁹,¹⁰,¹¹\*, Jihan Kim¹\*（‡ 共同第一作者；\* 通讯作者：`jihankim@kaist.ac.kr`, `alan@aspuru.com`）
- **所属机构**：
  1. 韩国科学技术院（KAIST）
  2. 多伦多大学化学系（Department of Chemistry, University of Toronto）
  3. Vector Institute
  4. 成均馆大学（Sungkyunkwan University）
  5. Acceleration Consortium
  6. 多伦多大学计算机科学系
  7. 多伦多大学材料科学与工程系
  8. 多伦多大学化学工程系
  9. 多伦多大学医学科学研究所
  10. 加拿大高等研究院（CIFAR）
  11. NVIDIA
- **发表与版本记录**：
  - **期刊发表**：*Nature Communications* (2026) · DOI: [`10.1038/s41467-026-79640-0`](https://doi.org/10.1038/s41467-026-79640-0)
  - **预印本**：[`arXiv:2511.03122`](https://arxiv.org/abs/2511.03122)（v1: 2025-11-05 · v2: 2026-04-10 · v3: 2026-04-19，正文 31 页）
  - **官方代码与权重仓库**：[`Yeonghun1675/EGMOF`](https://github.com/Yeonghun1675/EGMOF) · [`Zenodo 19362907`](https://zenodo.org/records/19362907)

### 1.2 逆向设计痛点与模块化描述符解耦范式

金属有机框架（MOFs）由金属节点（Metal Nodes）、金属边（Metal Edges）与有机连接体（Organic Linkers）按拓扑网络（Topology）周期性组装而成，其化学与几何组合空间极大。传统的端到端 MOF 生成模型（如 3D 坐标扩散模型 MOFDiff、体素/潜在扩散模型 MOFFUSION 或遗传算法 GA）在实际材料逆向设计中长期面临三大核心痛点：

1. **直接生成 3D 晶体结构极易失配**：直接在三维原子坐标或大晶胞空间中采样，常常导致化学价态错误、键长畸变或拓扑不闭合，结构有效率低下；
2. **高质量性质标注数据极度稀缺**：诸如高通量 GCMC 吸附、DFT 能带或实验热稳定性等性质通常仅有数千条样本（`1k–18k` 规模），而现有端到端扩散模型往往需要 `250k–290k` 级带标注样本才能收敛；
3. **跨性质任务迁移开销高昂**：每次切换新的目标性质（例如从储氢切换为带隙），都必须从头重新训练整个高维结构生成器，时间与 GPU 显存开销巨大。

**EGMOF 的四大核心突破：**

- **模块化描述符解耦范式（Modular Descriptor-Mediated Paradigm）**：将复杂的「目标性质 $\to$ 3D MOF 结构」分解为轻量的「目标性质 $\to$ 183 维描述符（`Prop2Desc`）」与通用的「183 维描述符 $\to$ MOF 构筑序列（`Desc2MOF`）」，并配合反向预测器 `MOF2Desc` 形成闭环校验与加权排序。
- **一次预训练、跨任务低成本复用**：`Desc2MOF` 与 `MOF2Desc` 仅学习与具体性质无关的「183 维描述符 $\leftrightarrow$ MOF 构筑序列」双向预测关系，在 **~500,000** 个 PORMAKE 理论 MOF 上预训练一次后即冻结复用；面对新性质任务时**仅需重新训练轻量的 1D 扩散模型 `Prop2Desc`**，使单 epoch 训练时间减少 **53%**，训练显存占用降低 **82%**。
- **极致小数据高效性**：在 `1,000`–`18,463` 条样本的储氢（77 K, 5 bar）基准上，EGMOF 取得了平均 **94% 结构有效率**与 **91% 条件命中率**（$\varepsilon = 1\sigma$），相比最优基线提升高达 **39% 有效率**与 **29% 命中率**，在仅 `1,000` 条训练样本下依然保持约 `91%` 有效率与接近 `89%` 命中率。
- **支持生成新有机配体候选**：`Desc2MOF` 词表融合预定义金属构筑单元与含连接位点标记 `[Lr]` 的 **SELFIES 子词**，可在 29 类多样化性质跨库测试中实现 **87% 平均有效率**与 **83% 平均命中率**，并成功发现 **20 个全新有机节点**与 **63 个全新有机边**（全部满足合成复杂度 `SCScore < 4`），产出 **120 个**同时通过 `MOFChecker + MOSAEC` 严格化学校验的全新 MOF。

[查看图 1 原图](docs/figures/fig1_framework.png)

> **图 1 | EGMOF 模型概念与系统架构示意图（Fig. 1）**
> **（a）基于描述符的逆向设计概念与模块化拆解**：在 MOF 描述符空间中通过比对物理/几何约束筛选匹配的 MOF 结构；将任务解耦为针对各下游性质独立训练的低开销 `Prop2Desc` 模块，以及在 ~50 万结构上一次预训练并冻结的高开销 `Desc2MOF` 模块。**（b）混合扩散–Transformer 详细计算流**：`Prop2Desc` 以目标性质为条件（`Ⓒ` 表示特征拼接）执行 $T=1{,}000$ 步反向去噪生成 183 维目标描述符；随后 `Desc2MOF` Transformer 以自回归方式逐 Token 预测拓扑、配位数、金属节点/边与含 `[Lr]` 连接位点的 SELFIES 序列，组装出用户期望的 MOF 结构。
>
> *Original Caption (Verbatim)*: "Figure 1. Schematic Illustration of the Efficient Generation Model for MOFs (EGMOF) and its Architecture. (a) Conceptualization of the descriptor-based inverse design process. (b) Detailed architecture showing the Prop2Desc diffusion model generating the descriptor and the Desc2MOF transformer predicting the MOF structure. The symbol “Ⓒ” denotes concatenate operation."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

## 2. 端到端系统架构与张量数据流

### 2.1 推理与闭环筛选流程图

EGMOF 的端到端推理与三维结构构建主要由 [`src/egmof/egmof.py`](src/egmof/egmof.py) 中的 `EGMOF` 类和 [`src/egmof/generate.py`](src/egmof/generate.py) 协同编排，数据流向如下：

```mermaid
flowchart LR
    T["目标性质 Target<br/>numeric / binary / class / null"] --> P2D["Prop2Desc (Unet1D)<br/>T=1000 步 1D 条件扩散采样"]
    P2D -->|"反归一化输出<br/>[B, 183]"| D2M["Desc2MOF (Seq2Seq Transformer)<br/>Beam Search (beam_width=topk)"]
    D2M -->|"[B, topk, 512]"| VAL["is_valid 计算语法掩码"]
    D2M -->|"全部候选"| M2D["MOF2Desc 预测 [B*topk, 183]"]
    VAL --> SEL["有权重时选最低 WMSE 的有效束并按阈值过滤<br/>无权重时按第 2.2 节选束"]
    M2D --> SEL
    SEL -->|"build_cif=True"| BB["selfies2bb / make_bb<br/>ETKDGv3 + xTB 优化生成 .xyz"]
    BB --> CIF["PORMAKE 组装与几何过滤<br/>name_to_mof -> .cif"]
```

### 2.2 源码级张量形状与调用链追踪

当调用 `egmof.generate(num_samples=B, target_value=v, topk=5, ...)` 时，系统内部严格经历以下张量变换与函数调用链：

| 阶段 | 代码入口 | 核心操作 | 输入形状 / 类型 | 输出形状 / 类型 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 条件编码与扩散初始化** | `Prop2Desc.sample()` ([`prop2desc/model.py`](src/egmof/prop2desc/model.py)) | 将 `target_value` 通过 `Scaler.encode_target()` 标准化；在 `dim_mults[-1]` 的整倍数长度（`184`）上直接采样高斯噪声 $x_T \sim \mathcal{N}(0, I)$ | `target`: 标量 / 张量 | `x_t`: `[B, 1, 184]` |
| **2. 1D 条件反向去噪** | `Unet1D.forward()` ([`prop2desc/unet.py`](src/egmof/prop2desc/unet.py)) | 从 $t = 1000 \dots 1$ 迭代拼接条件通道 `[B, 2, 184]` 预测噪声，切片 `[:, :, :183]` 后经 `Scaler.decode()` 还原物理量纲，调用方压缩通道轴 | `[B, 1, 184]` | `desc_tensor`: `[B, 183]` |
| **3. 描述符标准化与词元解码** | `run_desc2mof()` ([`generate.py`](src/egmof/generate.py)) | 经预训练 `Desc2MOF` 的 `Scaler` 标准化为 `[B, 183, 1]`，调用 `Desc2MOF.model.generate_beam(beam_width=topk, temperature=temperature)` | `[B, 183]` | `preds_output`: `[B, topk, 512]` |
| **4. 语法与配位校验** | `_parse_mof_output()` / `is_valid()` ([`desc2mof/utils.py`](src/egmof/desc2mof/utils.py)) | 剥离 `EOS`/`PAD`，执行拓扑首词元、段数、预定义 BB 配位数与 `[Lr]` 计数及 SELFIES 往返编码四步校验 | `[B * topk, 512]` | `valid_mask`: `[B * topk]` (`bool`) |
| **5. 反向描述符预测与 WMSE** | `run_mof2desc_and_select()` ([`generate.py`](src/egmof/generate.py)) | 由 `Desc2MOFOutputDataset` 剥离 `PAD/SOS/EOS` 构建 `attention_mask`，输入 `MOF2Desc` 预测归一化描述符，按权重计算 `cal_wmse()` | `[B * topk, 512]` | `wmse`: `[B, topk]`、`mof2desc_preds`: `[B * topk, 183]` |
| **6. 最优候选筛选与回归预测** | `run_mof2desc_and_select()` ([`generate.py`](src/egmof/generate.py)) | 有权重时屏蔽无效束，选最小 WMSE 并要求其严格低于阈值。无权重时选束 0，只检查组内是否有任一有效束 | `[B, topk]` | `DataFrame`（`filename`，有权重时附 `wmse`，有预测器及其缩放器时附 `pred_value`，可选 183 维特征） |
| **7. 3D 构筑块与晶体组装** | `EGMOF.generate(..., build_cif=True)` ([`egmof.py`](src/egmof/egmof.py)) | 若文件名包含 `[Lr]` SELFIES 片段，则调用 `make_bb()` 生成 `Gen_E*`/`Gen_N*.xyz`，再由 `name_to_mof()` 组装并执行物理过滤 | `filename: str` | `.cif` 文件及 `DataFrame["cif"]` 列 |

---

## 3. 183 维描述符空间数学定义

EGMOF 放弃了直接生成三维坐标的高维脆弱路径，转而采用 **183 维固定顺序物理化学与孔隙几何向量**（完整有序特征名见 [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json) 与 [`src/egmof/desc2mof/data/feature_name.txt`](src/egmof/desc2mof/data/feature_name.txt)）作为性质空间与晶体拓扑序列之间的通用桥梁。

### 3.1 修正自相关函数 RAC 与 D-RAC 数学定义

前 **176 维**采用基于晶体图拓扑距离的修正自相关函数（Revised Autocorrelations, RACs），由 `molSimplify` 计算，最大图路径深度为 $d \in \{0, 1, 2, 3\}$：

- **乘积型 RAC（Product RAC）**：捕捉局部化学环境内成对原子性质的协同强度：

$$P_{d}^{\text{scope}}(a) = \sum_{i \in S_{\text{start}}} \sum_{j \in S_{\text{scope}}} a_i \, a_j \cdot \delta(d_{ij}, d)$$

- **差分型 D-RAC（Difference RAC）**：捕捉跨配位界面或基团极性梯度的原子性质差异：

$$D_{d}^{\text{scope}}(a) = \sum_{i \in S_{\text{start}}} \sum_{j \in S_{\text{scope}}} (a_i - a_j) \cdot \delta(d_{ij}, d)$$

其中，$d_{ij}$ 为周期性配位图上原子 $i$ 与 $j$ 之间的最短键距跳数，$\delta(\cdot, \cdot)$ 为 Kronecker $\delta$ 函数，$S_{\text{start}}$ 与 $S_{\text{scope}}$ 定义了对应的起始与目标化学子域，原子属性 $a$ 涵盖以下 **6 种物理化学量**：

| 属性符号 | 物理含义 | 说明 |
| :---: | :--- | :--- |
| $\chi$ (`chi`) | Pauling 电负性 | 反映成键电子云偏向与极性 |
| $Z$ (`Z`) | 核电荷数（原子序数） | 反映元素周期数与电子壳层特征 |
| $I$ (`I`) | 恒等属性（$I_i \equiv 1$） | 等价于图深度 $d$ 处的配位邻居数统计 |
| $T$ (`T`) | 拓扑连接度（原子度数） | 刻画成键支化程度与局部配位饱和度 |
| $S$ (`S`) | 共价半径 | 反映原子空间尺寸与键长尺度 |
| $\alpha$ (`alpha`) | 原子极化率 | 仅用于连接区（`lc`）与官能团（`func`）RAC，刻画色散/静电响应 |

### 3.2 176 维 RAC 与 7 维 Zeo++ 几何特征全景分解

严格对照 [`src/egmof/data/descriptor_name.json`](src/egmof/data/descriptor_name.json) 中的特征顺序，183 维向量的精确构成如下表所示（$20 + 40 + 20 + 48 + 48 + 7 = 183$）：

| 作用域 / 类别 | 特征前缀 | 计算类型 | 包含原子属性 | 深度 $d$ | 维数 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **整个金属 SBU（Full SBU；逐个 SBU 计算后取平均，即 molSimplify 的 `f-sbu-*`）** | `f-*-all` | 乘积 RAC | $\chi, Z, I, T, S$（5 种） | $0, 1, 2, 3$ | $5 \times 4 = \mathbf{20}$ |
| **金属中心（Metal Center）** | `mc-*-all`、`D_mc-*-all` | 乘积 + 差分 D-RAC | $\chi, Z, I, T, S$（5 种） | $0, 1, 2, 3$ | $2 \times 5 \times 4 = \mathbf{40}$ |
| **完整配体（Full Linker）** | `f-lig-*` | 乘积 RAC | $\chi, Z, I, T, S$（5 种） | $0, 1, 2, 3$ | $5 \times 4 = \mathbf{20}$ |
| **配体连接区（Linker Connecting）** | `lc-*-all`、`D_lc-*-all` | 乘积 + 差分 D-RAC | $\chi, Z, I, T, S, \alpha$（6 种） | $0, 1, 2, 3$ | $2 \times 6 \times 4 = \mathbf{48}$ |
| **官能团（Functional Group）** | `func-*-all`、`D_func-*-all` | 乘积 + 差分 D-RAC | $\chi, Z, I, T, S, \alpha$（6 种） | $0, 1, 2, 3$ | $2 \times 6 \times 4 = \mathbf{48}$ |
| **Zeo++ 孔隙几何（Global Geometry）** | `sa, cv, density, vf, di, df, dif` | 几何探测与 MC 积分 | 探针半径 $1.2\text{ Å}$ | — | **7** |
| **合计** | — | — | — | — | **183** |

7 维 **Zeo++** 几何描述符的精确物理定义如下：
- `sa`（`ASA_m^2/cm^3`）：按体积计的可及比表面积（m²/cm³，与训练数据同单位；旧版代码曾误存每个晶胞的 `ASA_A^2`）；
- `cv`（`Unitcell_volume`）：晶胞体积；
- `density`（`Density`）：晶体骨架密度；
- `vf`（`AV_Volume_fraction`）：可及孔隙体积分数（Void Fraction）；
- `di`：最大包含球直径（Largest Included Sphere）；
- `df`：最大自由球直径（Largest Free Sphere）；
- `dif`：沿最优孔道路径的最大包含球直径（Largest Included Sphere Along Free Path）。

### 3.3 特征提取四步工程流水线

[`src/egmof/descriptors/get_all_descriptors.py`](src/egmof/descriptors/get_all_descriptors.py) 实现了从原始 `.cif` 到标准 183 维 `.csv` 的一键提取流水线：

1. **原胞标准化（`cif_to_rac`）**：调用 `pymatgen.io.cif.CifParser(cif_path).get_structures()[0].get_primitive_structure()` 转换为约化原胞，并通过 `CifWriter` 写出标准化临时晶体文件；
2. **RAC 计算与列名对齐**：调用 `molSimplify.Informatics.MOF.MOF_descriptors.get_MOF_descriptors(cif, 3, ...)` 提取深度至 `3` 的 176 维特征（若存在原子重叠等拓扑异常，molSimplify 返回 `[0]` 并跳过）；随后 `_rename_rac_columns` 将 `f-sbu-*` 重命名为 `f-*-all`、将 `f-link-*` 重命名为 `f-lig-*`，并为 `mc`/`lc`/`func`/`D_*` 统一补齐 `-all` 后缀；
3. **Zeo++ 高精度几何计算（`cif_to_zeo`）**：自动检测或从 GitHub 编译安装 `Zeo++` 的 `network` 二进制程序，固定探针半径 **`1.2 Å`** 并开启高精度模式 **`-ha`** 依次执行三条命令：
   - `network -ha -sa 1.2 1.2 5000 <cif>` $\to$ `5,000` 次蒙特卡洛（MC）采样提取 `sa`, `cv`, `density`；
   - `network -ha -vol 1.2 1.2 50000 <cif>` $\to$ `50,000` 次 MC 采样提取 `vf`；
   - `network -ha -res <cif>` $\to$ Voronoi 网络分析提取 `di`, `df`, `dif`；
4. **合并与导出**：按标准 183 维顺序拼接 RAC 与 Zeo++ 特征并导出为目标 `.csv`。

---

### 从两个真实晶体读懂孔腔和孔窗

仓库的 Zeo++ 输出中，`ecf+N331+Custom_E30` 和 `srs+N298+E0` 能容纳的最大内含球直径分别是 **17.61 Å** 和 **17.63 Å**。乍看之下孔腔几乎一样大。沿图中这两行看圆点：能沿周期连通路径穿过框架的最大自由球直径却分别只有 **9.15 Å** 和 **16.43 Å**。这解释了为什么描述符里需要同时保留 `di` 与 `df`。

![仓库八个晶体的最大自由球与最大内含球直径，按自由球直径排序](docs/illustrations/pore-windows.png)

每行取自一个结构的 `.res` 文件；圆点标记通行尺度，菱形标记容纳尺度，横轴单位为 Å。这是本仓库样例数据的重绘。要从孔隙几何走到平衡吸附量，还要给定气体、温度、逸度和主客体相互作用。[原始 Zeo++ 输出](src/egmof/descriptors/cif_opt) · [绘图脚本](docs/illustrations/plot_pore_windows.py) · [从晶胞体积推导储氢量](docs/guide/structure-and-adsorption.md)

## 4. 三大核心模型源码级深度解剖

### 4.1 Prop2Desc：1D 条件去噪扩散模型

`Prop2Desc`（[`src/egmof/prop2desc/`](src/egmof/prop2desc/)）在 183 维连续归一化描述符空间上建立条件去噪扩散概率模型（1D DDPM，$T = 1{,}000$）。

#### 数学公式与噪声调度

- **前向加噪过程（Forward Diffusion Chain）**：

$$q(X_{1:T} \mid X_0) = \prod_{t=1}^T q(X_t \mid X_{t-1}), \qquad q(X_t \mid X_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}\, X_{t-1},\; \beta_t I\right)$$

令 $\alpha_t = 1 - \beta_t$ 且 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$，由高斯叠加性可直接从 $X_0$ 闭式采样任意时刻 $t \sim \mathcal{U}\{1, \dots, 1000\}$：

$$q(X_t \mid X_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t}\, X_0,\; (1 - \bar{\alpha}_t) I\right), \qquad x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

- **反向去噪过程与训练损失（`Prop2Desc.diffusion_loss`）**：

$$p_\theta(X_{0:T} \mid c) = p(X_T)\prod_{t=1}^T p_\theta(X_{t-1} \mid X_t, c), \qquad p_\theta(X_{t-1} \mid X_t, c) = \mathcal{N}\left(\mu_\theta(x_t, t, c),\; \sigma_t^2 I\right)$$

实现采用 DDPM 的简化训练目标，对均匀抽取的时间步计算不带时间权重的噪声预测均方误差 `F.mse_loss(pred_noise, noise)`。在反向采样循环（`Prop2Desc.sample`，`t = 1000 ... 1`）中，均值与后验标准差由下式给出：

$$\mu_\theta(x_t, t, c) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t, c)\right), \qquad x_{t-1} = \mu_\theta(x_t, t, c) + \sigma_t z, \quad z \sim \mathcal{N}(0, I)$$

$$\tilde{\beta}_t = \sigma_t^2 = \beta_t \cdot \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}$$

- **`BetaScheduler` 实现细节（[`scheduler.py`](src/egmof/prop2desc/scheduler.py)）**：
  - **调度类型**：支持 `linear`（默认：`beta_start = 1e-4` $\to$ `beta_end = 2e-2`，共 $T=1000$ 步）与 `cosine`（$s = 0.008$，取 $f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\frac{\pi}{2}\right)$，用 $1-f(t)/f(t-1)$ 构造 $\beta_t$ 并裁剪至 $[0.0001, 0.9999]$）；
  - **前置零索引对齐（Zero-Prepend Indexing）**：`_get_betas()` 执行 `torch.cat([torch.zeros([1]), betas], dim=0)`，使缓冲数组长度变为 `T + 1 = 1001`，索引 `0` 处对应 $\beta_0 = 0, \alpha_0 = 1, \bar{\alpha}_0 = 1, \sigma_0 = 0$，从而保证离散时间步 $t \in \{1, \dots, 1000\}$ 可直接作为张量下标对齐 $\beta_t, \alpha_t, \bar{\alpha}_t, \bar{\alpha}_{t-1}$ 与 $\sigma_t$。

- **多模态条件注入机制（`get_cond_batch`）**：
  - `numeric` / `binary`：标量或 `[B, 1]` 目标值经 `Scaler.encode_target()` 归一化后沿特征轴广播为 `[B, 1, 184]`，与噪声描述符 `[B, 1, 184]` 拼接为 2 通道输入 `[B, 2, 184]`；
  - `class`：通过 `nn.Embedding(num_classes, cond_dim)` 将离散类别映射到 `cond_dim` 维特征并拼接；
  - `null`：无条件生成模式，`Unet1D` 仅接收 1 通道输入 `[B, 1, 184]`。

#### `Unet1D` 逐层张量形状表（[`unet.py`](src/egmof/prop2desc/unet.py)）

在默认配置（`in_channels=96, dim=183, dim_mults=[1, 2], condition="numeric"`）下，单步去噪网络 $\epsilon_\theta(x_t, t, c)$ 的精确张量演变如下：

| 网络层 / 模块 | 关键算子与超参数 | 输入张量形状 | 输出张量形状 |
| :--- | :--- | :--- | :--- |
| **`parse_descriptor`** | 零填充至 `dim_mults[-1]=2` 的倍数 | `[B, 183]` | `[B, 1, 184]` |
| **`get_cond_batch`** | 通道维拼接归一化条件向量 | `[B, 1, 184]` + `cond` | `[B, 2, 184]` |
| **`init_conv`** | `Conv1d(2, 96, kernel_size=7, padding=3)`，克隆保存残差 `r` | `[B, 2, 184]` | `[B, 96, 184]` |
| **`time_mlp`** | `SinusoidalPosEmb(96, theta=10000)` $\to$ `Linear(96, 384)` $\to$ `GELU` $\to$ `Linear(384, 384)` | `t: [B]` | `t_emb: [B, 384]` |
| **`downs[0]`** | `2 × ResnetBlock(96, 96)`（含 `Conv1d(k=3,p=1)` + `RMSNorm` + FiLM `x*(scale+1)+shift` + `SiLU` + `Dropout`）$\to$ `Residual(PreNorm(LinearAttention(heads=4, dim_head=32)))` $\to$ `Downsample: Conv1d(96, 96, k=4, s=2, p=1)`（压栈 2 个跳跃连接 `[B, 96, 184]`） | `[B, 96, 184]` | `[B, 96, 92]` |
| **`downs[1]`** | `2 × ResnetBlock(96, 96)` $\to$ `Residual(PreNorm(LinearAttention(96)))` $\to$ `Conv1d(96, 192, k=3, p=1)`（压栈 2 个跳跃连接 `[B, 96, 92]`） | `[B, 96, 92]` | `[B, 192, 92]` |
| **`mid` 瓶颈层** | `ResnetBlock(192, 192)` $\to$ `Residual(PreNorm(Attention(192, heads=4, dim_head=32)))`（标准缩放点积注意力）$\to$ `ResnetBlock(192, 192)` | `[B, 192, 92]` | `[B, 192, 92]` |
| **`ups[0]`** | 弹栈拼接（`192+96=288`）$\to$ `ResnetBlock(288, 192)` $\to$ 弹栈拼接（`192+96=288`）$\to$ `ResnetBlock(288, 192)` $\to$ `Residual(PreNorm(LinearAttention(192)))` $\to$ `Upsample(scale_factor=2, 'nearest') + Conv1d(192, 96, k=3, p=1)` | `[B, 192, 92]` | `[B, 96, 184]` |
| **`ups[1]`** | 弹栈拼接（`96+96=192`）$\to$ `ResnetBlock(192, 96)` $\to$ 弹栈拼接（`96+96=192`）$\to$ `ResnetBlock(192, 96)` $\to$ `Residual(PreNorm(LinearAttention(96)))` $\to$ `Conv1d(96, 96, k=3, p=1)` | `[B, 96, 184]` | `[B, 96, 184]` |
| **`final` 输出头** | 拼接初始残差 `r`（`96+96=192`）$\to$ `ResnetBlock(192, 96)` $\to$ `Conv1d(96, 1, k=1)` | `[B, 96, 184]` | `[B, 1, 184]` |
| **切片与反归一化** | 采样结束后截取 `[:, :, :183]`，经 `Scaler.decode()` 还原为原始尺度，调用方再 `squeeze(1)` | `[B, 1, 184]` | `[B, 1, 183]` → `[B, 183]` |

> 注：在部分下游任务（如 [`config/various_dataset/bandgap.yaml`](config/various_dataset/bandgap.yaml)）中配置了三尺度下采样 `dim_mults: [1, 2, 4]`（且 `lr: 0.001`），因填充后的序列长度 `184` 可被 `4` 整除，空间长度会依次经历 `184 → 92 → 46` 并对称上采样恢复。

---

### 4.2 Desc2MOF：Seq2Seq Transformer 与双模式解码

`Desc2MOF`（[`src/egmof/desc2mof/`](src/egmof/desc2mof/)）是一个 Encoder–Decoder Transformer，将 183 维连续描述符翻译为符合 MOF 拓扑配位语法的离散结构 Token 序列。

#### 1,885-Token 精确词表布局与形式语法

词表由 [`src/egmof/desc2mof/dataset.py`](src/egmof/desc2mof/dataset.py) 中的 `make_encode_dict` 按以下固定偏移量顺序拼接生成，总词表大小严格为 **`1,885`**：

| Token 类别 | Token ID 范围 | 词表数量 | 数据来源 / 内容示例 |
| :--- | :---: | :---: | :--- |
| **特殊控制符** | `0..3` | **4** | `PAD=0`, `SOS=1`, `EOS=2`, `SEP=3` |
| **拓扑网络（Topology）** | `4..1289` | **1,286** | [`topology.txt`](src/egmof/desc2mof/data/topology.txt)（如 `pcu`, `ilc`, `acs`, `ecf` 等 1,286 种 RCSR 拓扑） |
| **金属节点（Metal Node）** | `1290..1823` | **534** | [`metal_node.txt`](src/egmof/desc2mof/data/metal_node.txt)（如 `N331`, `N431`, `N179` 等 PORMAKE 金属团簇节点） |
| **金属边（Metal Edge）** | `1824..1843` | **20** | [`metal_edge.txt`](src/egmof/desc2mof/data/metal_edge.txt)（预定义含金属边单元） |
| **SELFIES 子词（Organic BB）** | `1844..1873` | **30** | [`selfies.txt`](src/egmof/desc2mof/data/selfies.txt)（如 `[C]`, `[=C]`, `[Ring1]`, `[Branch1]` 及连接位点占位符 `[Lr]` [ID `1865`]） |
| **配位数标记（Coordination No.）** | `1874..1884` | **11** | [`cn.txt`](src/egmof/desc2mof/data/cn.txt)（`[CN_2]`, `[CN_3]`, ..., `[CN_10]`, `[CN_12]`, `[CN_24]`） |
| **总计（`total_vocab_size`）** | `0..1884` | **1,885** | — |

**形式语法（Formal Sequence Grammar，`max_token_len = 512`）**：

```text
[SOS] + <topology> + ( [CN_k] + <BB_token 或 SELFIES_subwords...> + [SEP] )* + [EOS]
```

其中，每个构筑块段以配位数标记 `[CN_k]` 开头、以 `[SEP]` 结束（训练数据中最多包含 2 个节点段与 2 个边段）。对于预定义金属节点/边，直接输出单个构筑单元 Token；对于有机连接体或新型有机节点，则以多个 SELFIES 子词序列表示，并以 `[Lr]` 出现的次数精确编码其连接配位数 $k$。

#### Encoder–Decoder 架构细节（[`src/egmof/desc2mof/model.py`](src/egmof/desc2mof/model.py)）

- **Encoder（连续描述符编码）**：`EmbeddingWithPositionalEncoding` 先通过 `Linear(1, 256)` 将标准化后的 183 维标量序列 `[B, 183, 1]` 映射为特征向量，叠加正弦位置编码（`max_len=512`）并经 `Dropout(0.1)`，输入 **3 层 `nn.TransformerEncoder`**（`d_model=256`, `nhead=8`, `dim_feedforward=1024`, `dropout=0.1`），输出编码记忆张量 `memory: [B, 183, 256]`。
- **Decoder（离散序列自回归生成）**：右移目标序列经 `TokenEmbedding(1885, 256)` 与 `PositionalEncodingOnly(256, dropout=0.1)` 后，与上三角布尔因果掩码（`torch.triu(..., diagonal=1)`）及 `tgt_key_padding_mask`（`target_input == 0`）一起送入 **3 层 `nn.TransformerDecoder`**（`d_model=256`, `nhead=8`, `ff_dim=1024`, `dropout=0.1`），最后经共享线性头 `output_head: Linear(256, 1885)` 输出词表 logits `[B, T, 1885]`。

#### 训练损失与代码实现细节说明

论文中为 `Desc2MOF` 定义了标准交叉熵损失 $L_{CE}$ 与拓扑组合约束惩罚项 $L_{comb}$：

$$L_{CE} = -\frac{1}{N} \sum_{i=1}^B \sum_{t=1}^T \mathbf{1}[y_{i,t} \neq \text{PAD}] \log p_{i,t,y_{i,t}}, \qquad p_{i,t,v} = \text{softmax}(z_{i,t})_v$$

$$L_{comb} = \frac{1}{B} \sum_{i=1}^B \sum_{t=1}^T \sum_{v \notin V_{i,t}} p_{i,t,v}$$

其中 $N$ 为批次内的非 PAD 目标数。教师强制训练时，程序用**标签中的拓扑、当前位置的角色及该构筑段的期望连接数**构造 $V_{i,t}$。构筑块内容位允许匹配连接数的库中构筑块以及 SELFIES 子词，PAD 位使用全词表，贡献的惩罚为零。组合项对位置求和，再对样本取均值。[构造合法集合及损失](src/egmof/desc2mof/model.py#L105-L188)

当前 fork 在 `alpha > 0` 时优化 $L_{CE}+\alpha L_{comb}$，否则只用 $L_{CE}$。训练配置给出 `alpha: 0.1`。两个合法构筑块可以分担概率质量，而交叉熵仍会鼓励标签中的那一个。[训练循环](src/egmof/desc2mof/model.py#L338-L382) · [训练配置](config/desc2mof_training_config.yaml) · [数值例子](docs/guide/model-derivations.md)

#### 双模式解码策略对比

`Decoder` 在 [`src/egmof/desc2mof/model.py`](src/egmof/desc2mof/model.py) 中提供了两种集束解码方法：

| 解码方法 | 调用位置 | 核心机制 | 长度与终止控制 |
| :--- | :--- | :--- | :--- |
| **`generate_beam`**（默认推理） | `run_desc2mof()` 默认调用 | 标准全序列集束搜索（默认 `beam_width=5`, `temperature=1.0`），结合预计算浮点上三角因果掩码与 `PAD` 键屏蔽，在下标（非 `PAD` token 个数 − 1）处提取 logits | **EOS 锁定**（一旦某束以 `EOS` 结尾，将其余词元的 logits 设为 $-\infty$、仅允许 `EOS` 且停止长度递增）+ 可选 **GNMT 长度惩罚** $\text{lp}(L) = \left(\frac{5+L}{6}\right)^{0.6}$（`length_penalty_alpha=0.6`） |
| **`generate_beam_session_greedy`**（结构分段式解码） | `desc2mof/model.py` 可选方法（未在 `run_desc2mof` 中启用） | 先对首 Token 拓扑执行 `beam_expand`，再在最多 `max_blocks=4` 个构筑单元段中依次对 `[CN_k]` 与首内容词元做束扩展，随后在需要生成多词元 SELFIES 的束上调用 `greedy_until_sep()` 贪心解码直至 `[SEP]`/`[EOS]`/`[PAD]` | 通过 `last_valid_token()` 跨变长 `PAD` 动态定位最右侧真实 Token 索引与位置编号，段结束后再补一步预测 `[EOS]` |

#### `is_valid` 四步形式化校验规则（[`src/egmof/desc2mof/utils.py`](src/egmof/desc2mof/utils.py)）

对 `Desc2MOF` 输出的每一条候选序列，`is_valid` 按下列规则计算有效性掩码，用于后续选束：

1. **非空序列检验**：剔除 `EOS`（`2`）与 `PAD`（`0`）后序列长度必须大于 `0`；
2. **拓扑合法性与期望配位数构建**：首 Token `seq[0]` 必须存在于 `topo_cn_dict`，由此查表提取该拓扑要求的各节点配位数 `node_cns` 与边数 `edge_count`，构造有序期望配位数向量 `expected_cns = [int(x) for x in node_cns] + [2] * edge_count`；
3. **构筑段数对齐检验**：对 `seq[1:]` 按 `SEP_TOKEN`（`3`）切分并剔除所有 `CN_IDS` 及空段，要求有效构筑段数量 `len(clean_segments) == len(expected_cns)`；
4. **单段内容与化学一致性检验**：
   - 若某段为**单 Token**（预定义节点/边）：该 Token 必须存在于 `bb_cn_dict` 且满足 `bb_cn_dict[tok] == exp_cn`；
   - 若某段为**多 Token SELFIES**：片段内 `[Lr]` 连接位点出现次数必须严格等于 `exp_cn`，且拼合后的 SELFIES 字符串必须满足往返解码–重编码一致性 `selfies_str == selfies.encoder(selfies.decoder(selfies_str))`。

---

### 4.3 MOF2Desc：反向验证器与 WMSE 引导筛选

`MOF2Desc`（[`src/egmof/mof2desc/`](src/egmof/mof2desc/)）充当生成闭环中的「结构 $\to$ 描述符」快速代理评估器，与随机森林特征重要性共同构成 **WMSE 引导解码机制**。

#### `MOFEncoder` 网络结构（[`src/egmof/mof2desc/model/model.py`](src/egmof/mof2desc/model/model.py)）

| 层 / 组件 | 模块配置与参数 | 输出形状 | 说明 |
| :--- | :--- | :--- | :--- |
| **Token & `[CLS]` 嵌入** | `Embedding(1885, 256, padding_idx=0)` + 拼接可学习 `[CLS]`（`[1, 1, 256]`，std `0.02`）+ `pos_emb: Embedding(513, 256)` | `[N, T+1, 256]` | 剔除 `PAD/SOS/EOS` 后截断至 `max_len=512` |
| **Pre-Norm Transformer 编码器** | **3 层 `nn.TransformerEncoderLayer`**（`d_model=256, nhead=8, dim_feedforward=512, dropout=0.1, activation="gelu", norm_first=True`）+ `LayerNorm(256)` | `[N, T+1, 256]` | 使用 `src_key_padding_mask = (attention_mask == 0)` 屏蔽填充位 |
| **`[CLS]` 池化与残差 MLP** | 取 `h[:, 0, :]` $\to$ `pooled + MLP(pooled)`，其中 `MLP` 为 `Linear(256, 256) → GELU → Dropout(0.1) → Linear(256, 256)` | `[N, 256]` | 对齐全局结构语义表示 |
| **描述符回归输出头** | `regressor: Linear(256, 183)` | `[N, 183]` | 训练时复用 `Desc2MOF` 的 `Scaler`，以 `F.mse_loss(y_hat, y)` 监督 |

> **⚠️ 配置字段说明**：[`config/mof2desc_training_config.yaml#L4-L6`](config/mof2desc_training_config.yaml#L4-L6) 中保留了 `latent_dim: 128`, `hid_dim1: 64`, `hid_dim2: 32` 三个旧版字段，但在 `MOF2Desc.__init__` 源码中已被忽略（模型隐层维度固定为 `d_model=256, dim_feedforward=512`）。

#### 归一化 WMSE 引导筛选与 Random Forest 预测（[`src/egmof/generate.py`](src/egmof/generate.py)）

对每个样本经 `Desc2MOF` 生成的 `topk`（默认 `5`）条候选序列，在标准化描述符空间中计算 `MOF2Desc` 预测描述符 $\hat{x}$ 与目标描述符 $x$ 之间的**加权均方误差（WMSE）**：

$$\text{WMSE}(x, \hat{x}) = \frac{\sum_{d=1}^{183} w_d \left(x_d - \hat{x}_d\right)^2}{\sum_{d=1}^{183} w_d}$$

随机森林的特征重要性提供权重 $w_d$。有权重时，程序屏蔽无效候选，选最小 WMSE，并检查该组存在有效束且 `wmse < wmse_target`（默认阈值 0.5）。无权重时，当前 Python 实现直接选束 0，并以组内是否至少有一个有效束决定是否保留。若束 0 无效而后续束有效，结果可能包含束 0 的无效配方。加载随机森林及其缩放器时，`sk_predict()` 还会附上代理预测 `pred_value`。[筛选分支与结果列](src/egmof/generate.py#L149-L194)

---

### 4.4 三大核心模型训练超参数全景对比矩阵

| 维度 | `Prop2Desc` | `Desc2MOF` | `MOF2Desc` |
| :--- | :--- | :--- | :--- |
| **任务角色** | 目标性质 $\to$ 183 维连续描述符 | 183 维描述符 $\to$ MOF Token 序列 | MOF Token 序列 $\to$ 183 维描述符 |
| **主干架构** | `Unet1D`（1D 残差卷积 + `LinearAttention`/`Attention` + FiLM） | 3L Transformer Encoder + 3L Causal Transformer Decoder | 3L Pre-Norm `TransformerEncoder`（`MOFEncoder`） |
| **输入 / 输出形状** | 输入 `[B, 1, 184]` + 条件 `[B, 1, 184]` $\to$ 噪声 `[B, 1, 184]` | 输入 `[B, 183, 1]` $\to$ 输出 `[B, T, 1885]`（$T \le 512$） | 输入 `[B, T]`（$T \le 512$）$\to$ 输出 `[B, 183]` |
| **核心结构参数** | `in_channels=96`, `dim_mults=[1, 2]`（`bandgap` 为 `[1, 2, 4]`）, `timestep=1000`, `heads=4, dim_head=32` | `hid_dim=256`, `num_heads=8`, `ff_dim=1024`, `num_layers=3`, `dropout=0.1`, `vocab=1885` | `d_model=256`, `nhead=8`, `dim_feedforward=512`, `num_layers=3`, `activation="gelu"`, `dropout=0.1` |
| **训练损失函数** | `F.mse_loss(pred_noise, noise)` | 非 PAD 交叉熵 + `alpha` × 结构组合惩罚（配置 `0.1`） | `F.mse_loss(y_hat, y)` |
| **优化器与学习率** | `AdamW(lr=3e-4)`（`bandgap.yaml` 为 `1e-3`；预置 YAML 含 `warmup_step: 0.05`，源码 `configure_optimizers` 无调度器） | `AdamW(lr=1e-3)` + 余弦调度（前 10% 步数预热） | `AdamW(lr=1e-3)` + 余弦调度（前 5% 步数预热） |
| **Batch Size / Epochs** | `batch_size=64`, `max_epochs=1000`（`2000` in base config / `500` in `bandgap.yaml`） | `batch_size=256`, `max_epochs=200` | `batch_size=256`, `max_epochs=500` |
| **数值精度与归一化** | `precision=16`；`Scaler(mode='standard' \| 'minmax')` 对特征与目标均缩放 | FP32（DDP）；`Scaler`（`mean_all` / `std_all`）仅对 183 维描述符标准化 | FP32（DDP）；复用 `Desc2MOF` 的 `Scaler` |
| **训练数据规模** | 下游特定性质数据集（`1k–18.463k` 或 29 类下游任务） | ~500,000 PORMAKE 理论 MOF（70% / 15% / 15% 划分） | ~500,000 PORMAKE 理论 MOF（共享预训练语料） |

---

## 5. 3D 晶体构建与全新配体合成流水线

当调用 `egmof.generate(..., build_cif=True)` 时，[`src/egmof/builder/`](src/egmof/builder/) 会将抽象 Token 序列自动实体化为可用于 GCMC 或 DFT 计算的三维周期性晶体文件（`.cif`）。

### 5.1 SELFIES 到 3D 构象生成与 xTB 半经验优化

[`src/egmof/builder/selfies2bb.py`](src/egmof/builder/selfies2bb.py) 中的 `decode_selfies_to_xyz_opt` 针对含 `[Lr]` 连接位点的全新 SELFIES 字符串执行以下精确几何构象合成算法：

1. **化学图解码与连接位点暂替**：通过 `selfies.decoder()` 转为 SMILES，调用 `Chem.MolFromSmiles(smiles, sanitize=True)` 校验化学合法性；记录所有占位原子 `[Lr]` 的索引后，将其临时替换为氢原子 `H`（`SetAtomicNum(1)`）以防止力场与量子化学引擎因缺失重锕系参数而报错，随后执行 `Chem.AddHs(mol)`；
2. **3D 种子构象嵌入**：采用 `AllChem.ETKDGv3(randomSeed=seed)` 与 `AllChem.EmbedMolecule()` 生成初始三维构象；
3. **几何结构优化（三引擎可选，默认 `xtb`）**：
   - **`xtb`（默认推荐）**：导出 `seed.input.xyz`，调用 **`xtb seed.input.xyz --gfn 2 --opt tight --chrg 0 --uhf 0`** 执行 GFN2-xTB 紧收敛半经验量子化学结构优化（支持 `--gbsa`/`--alpb` 隐式溶剂，缺失二进制时可由 `make_bbs.py` 自动下载 `xtb v6.7.1`），再将 `xtbopt.xyz` 坐标回填至 RDKit 构象；
   - **`uff` / `mmff`（无外部依赖回退）**：调用 RDKit `UFF` 或 `MMFF94`/`MMFF94s` 力场执行最多 `maxIters=2000` 步能量最小化；
4. **虚拟连接原子 `X` 恢复与键长标准化**：调用 `restore_X()` 将原 `[Lr]` 位点恢复为原子序数 `0` 的虚拟连接原子 **`X`**；随后 `set_dummy_X_bond_length(..., target_len=0.75)` 固定其邻接锚点原子不动，沿连接键方向矢量缩放，将每个 `X–邻接原子` 距离精确标准化为 **`0.75 Å`**（PORMAKE 标准接驳键长），最终经 `mol_to_extended_xyz()` 写出包含原子坐标与键级（`S`/`D`/`T`/`A`）的扩展 `.xyz` 文件。

### 5.2 有机节点与有机边的自动分类与命名

[`src/egmof/builder/make_bbs.py`](src/egmof/builder/make_bbs.py) 中的 `make_bb()` 负责将生成的 SELFIES 构筑块自动分流管理：

- 若片段中 `[Lr]` 出现次数 `cn < 2`，直接打印 `[SKIP]` 并返回失败；
- 若 `cn == 2`（双连接位点）：自动编号保存为**全新有机边** **`Gen_E{n}.xyz`**；
- 若 `cn > 2`（多连接位点）：自动编号保存为**全新有机节点** **`Gen_N{n}.xyz`**。

### 5.3 PORMAKE 拓扑组装与四重物理合理性过滤

[`src/egmof/builder/build_MOFs.py`](src/egmof/builder/build_MOFs.py) 中的 `name_to_mof` 与 `build_materials`（以及 [`egmof.py#L570-L617`](src/egmof/egmof.py#L570-L617)）调用 `pormake.Builder().build_by_type(_topology, _node_bbs, _edge_bbs)` 将拓扑、预定义金属节点/边以及 `Gen_E*`/`Gen_N*` 自定义单元组装为周期性晶体，并执行**四重物理合理性过滤**（任一条件触发即放弃写出 `.cif`，在结果表中标记 `cif=None`）：

1. **原子数上限校验**：晶胞总原子数 `n_atoms > 5000` $\to$ 判定为 `"Many Atoms"` 并跳过；
2. **金属存在性校验**：所有构筑块均不含金属原子（`not has_metal`）$\to$ 判定为 `"COF"`（共价有机框架）而非 MOF 并跳过；
3. **最小晶胞边长下限**：`min(mof.atoms.cell.cellpar()[:3]) < 4.5 Å` $\to$ 判定为晶胞过小/折叠异常并跳过；
4. **最大晶胞边长上限**：在 `build_materials` CLI 中，若 `max(mof.atoms.cell.cellpar()[:3]) >= cutoff`（默认 `1e9`，可通过 `-co` 指定如 `60.0 Å`）$\to$ 跳过过大晶胞。

---

## 6. 论文实验结果与全部配图逐图解读

**带着问题查图**

[1. 两个模型之间传递什么？](#paper-fig-1) · [2. 分布是否随目标移动？](#paper-fig-2) · [3. 训练集缩小后会怎样？](#paper-fig-3) · [4. 换性质后表现如何？](#paper-fig-4) · [5. 哪些描述符的分布发生移动？](#paper-fig-5) · [6. 加权选束带来多少收益？](#paper-fig-6) · [7. 去噪过程中什么在变化？](#paper-fig-7)

### 6.1 Fig. 2：氢吸附条件生成分布与 GCMC 原子级验证

在 **18,463** 个与预训练集完全不重叠的 PORMAKE MOF 储氢基准（**77 K, 5 bar**，RASPA GCMC 模拟；训练集均值 `15.87 g/L`、标准差 `7.49 g/L`、范围 `0–37.77 g/L`）上，EGMOF 分别针对无条件生成以及 `10, 15, 20, 25, 30 g/L` 五个目标各采样 `1,000` 个结构：

- **吸附量分布**。无条件生成的均值为 17.36 g/L，训练集为 15.87 g/L，两者标准差均为 7.49 g/L。v3 正文在描述分布峰位置时报告平均偏差约 2.93 g/L，未给出用各组峰值独立重算该数的公式。[论文 v3 第 8 页](https://arxiv.org/pdf/2511.03122v3#page=8)
- **一个例子能代表整组结构吗？** 在 (a) 沿横轴比较白色中位线、四分位区间与目标的位置，再读 (b) 中一个晶体的 GCMC 结果。EGMOF-Gen5 的单例绝对误差为 0.03 g/L。批次平均绝对误差需要该批每个样本的模拟值。

| 展示结构编号 | 设定目标（77 K，5 bar） | RASPA GCMC 模拟的 H₂ 吸附量 | 绝对偏差 |
| :--- | :---: | :---: | :---: |
| **`EGMOF-Gen1`** | Unconditional（无条件） | `16.35 g/L` | — |
| **`EGMOF-Gen2`** | `10.00 g/L` | `9.97 g/L` | `0.03 g/L` |
| **`EGMOF-Gen3`** | `15.00 g/L` | `14.98 g/L` | `0.02 g/L` |
| **`EGMOF-Gen4`** | `20.00 g/L` | `20.04 g/L` | `0.04 g/L` |
| **`EGMOF-Gen5`** | `25.00 g/L` | `25.03 g/L` | `0.03 g/L` |
| **`EGMOF-Gen6`** | `30 g/L` | `29.98 g/L` | `0.02 g/L` |

<p align="center">
  <a id="paper-fig-2" href="docs/figures/fig2_h2_conditional_generation.png"><img src="docs/figures/fig2_h2_conditional_generation.png" alt="Figure 2: H2 吸附条件生成分布与 GCMC 验证实例" width="92%"></a>
</p>

> **图 2 | 77 K、5 bar 条件下 H₂ 吸附量的条件生成结果（Fig. 2）**
> **（a）** 纵向各行对应训练集、无条件生成和五个条件目标，横轴是 H₂ 吸附量。**（b）** 六个示例报告基于力场的分子模拟值。完整流程包括组装、几何优化和吸附模拟。
>
> *Original Caption (Verbatim)*: "Figure 2. Conditional Generation Results for H2 Uptake at 77 K and 5 bar. (a) Violin plots comparing H2 uptake distributions for the training data, unconditional generation, and conditional generation at various target values (10 - 30 g/L). The white line within each plot represents the median, and the inner box indicates the interquartile range (IQR), spanning from the 25th to the 75th percentile. (b) Representative examples of MOF structures generated for unconditional and conditional generation. The corresponding representations of MOF tokens are provided in Table S5."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.2 Fig. 3：小数据效率、基线对比与训练开销优势

**只用一千个带性质标签的结构，哪个指标先下降？** 在 (a,b) 固定横坐标，沿同色曲线分别读有效率与命中率。有效率要求周期框架能组装且几何优化成功；对能取得性质值的候选，命中条件为预测值与目标值的差不超过训练集标准差。报告复现结果时分别给出尝试数、完成评估数、命中数。小样本规模只涉及带标签的性质训练集，Desc2MOF 已单独预训练。[v3 基准定义](https://arxiv.org/pdf/2511.03122v3#page=10)

| 对比维度 | EGMOF（本文） | 对比基线（MOFDiff / MOFFUSION / GA） | 核心结论 |
| :--- | :---: | :---: | :--- |
| **结构有效率（Validity）** | v3 平均约 **94%** | GA 约 63–71%，MOFFUSION 约 50–58%，MOFDiff 在 10% 以下 | (a) 给出各样本规模的比较 |
| **条件命中率（Hit Rate）** | v3 平均约 **91%** | 随训练规模增长，GA 上升至约 84% | (b) 的窗口半宽为 1 个训练集标准差 |
| **单 epoch 耗时** | 约 29 秒 | MOFDiff 约 61 秒，MOFFUSION 约 165 秒 | (c) 是任务训练成本，未计通用预训练 |
| **训练显存** | 约 3.2 GiB | MOFFUSION 约 17.3 GiB，MOFDiff 约 27.5 GiB | (d) 为论文配置下的读图近似 |

<p align="center">
  <a id="paper-fig-3" href="docs/figures/fig3_benchmark_comparison.png"><img src="docs/figures/fig3_benchmark_comparison.png" alt="Figure 3: EGMOF 与现有基线模型在不同数据量下的性能与计算开销对比" width="90%"></a>
</p>

> **图 3 | EGMOF 与现有生成模型（MOFDiff、MOFFUSION、GA）的性能及计算效率对比（Fig. 3）**
> **（a,b）** 横轴为带标签训练集规模。**（c,d）** 柱高分别表示每轮训练时间和训练显存，仅展示三个神经网络模型。
>
> *Original Caption (Verbatim)*: "Figure 3. Performance and Computational Efficiency Comparison of EGMOF Against Existing Generative Models (MOFDiff, MOFFUSION, and GA). (a) Validity and (b) Hit rate (ε = 1σ) measured against varying training dataset sizes (1k - 18k). Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target proeprty (c) Training Time per Epoch and (d) Training Memory Usage (GiB) for each model, highlighting EGMOF's superior performance and computational efficiency."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.3 Fig. 4：跨 5 大数据库与 29 类多样化性质的泛化性能

作者将冻结的预训练 `Desc2MOF` 与 `MOF2Desc` 迁移至横跨 **5 大来源库** 的 **29 类多样化性质数据集**（每项性质均在 $\mu$ 与 $\mu \pm \sigma$ 三个目标点评估）：

- **跨任务平均值**。v3 报告的平均有效率为 **87%**，平均命中率为 **83%**。每个数据集先对三个目标求平均，生成结构的性质主要由微调后的 PMTransformer 评估，部分吸附任务另用 RASPA 验证。[v3 跨数据库评估](https://arxiv.org/pdf/2511.03122v3#page=12)
- **各数据源库构成**：
  - **PORMAKE**（2 项）：H₂ 吸附（77 K, 1 bar）、H₂ 扩散系数（77 K）；
  - **hMOF**（16 项，引自 137,652 结构库）：CO₂（298 K, 0.5/2.5 bar）、H₂（77 K, 2/100 bar）、Kr（Fig. 4a 标注为 283 K，仓库对应配置文件命名为 `Krypton_273_*.yaml`，1/5/10 bar）、Xe（273 K, 1/5/10 bar）、CH₄（298 K, 0.5/0.9/2.5/4.5/35 bar）、N₂（298 K, 0.9 bar）；
  - **CoREMOF**（6 项，引自 10,143 实验晶体库）：Ar 吸附、N₂ 吸附与稀扩散、O₂ 吸附与稀扩散、CO₂ Henry 系数；
  - **QMOF**（3 项，引自 20,373 量子化学晶体库）：带隙（Bandgap）、导带底（CBM）、价带顶（VBM）；
  - **Text-mined DB**（2 项实验文本挖掘性质）：实验密度（Experimental density）、热稳定性（Thermal stability）。
- **QMOF 带隙专项突破**：MOFFUSION 与 GA 受限于固定 PORMAKE 预定义积木库而无法处理 QMOF 带隙生成；MOFDiff 因结构过滤丢弃了 **>65%** 的数据（最终有效率仅 `29%`、命中率 `64%`）；而 **EGMOF 成功利用了 85% 的数据，取得 73% 有效率与 78% 命中率**；
- **哪些新结构通过了计算筛选？** 在跨数据集研究中，作者报告 120 个含新构筑块且通过 MOFChecker 和 MOSAEC 的结构；H₂ 基准另列 10 个示例。作者还统计了 20 个新有机节点、63 个新有机边，并用 SCScore 评价其合成复杂度。实际合成仍需实验验证。

<p align="center">
  <a id="paper-fig-4" href="docs/figures/fig4_diverse_databases.png"><img src="docs/figures/fig4_diverse_databases.png" alt="Figure 4: EGMOF 在 5 大数据库 29 类多样化性质上的泛化表现" width="90%"></a>
</p>

> **图 4 | EGMOF 在跨数据库多样化性质上的条件生成表现（Fig. 4）**
> **（a）** 先按颜色定位数据库，再按柱上的气体、温度和压力读取任务。**（b）** 横轴是随机森林性质预测的 $R^2$，纵轴是模型命中率，虚线表示跨任务趋势。**（c）** 每根柱为一个数据源的平均有效率，误差棒是该均值的 95% 置信区间。
>
> *Original Caption (Verbatim)*: "Figure 4. Performance of the EGMOF’s model Conditional Generation Across Diverse Databases. (a) Hit Rate comparison across 29 diverse properties, showing broad applicability. Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target proeprty. (b) Correlation between the Hit Rate of the EGMOF generative model and R2 score of the prediction model (Random Forest). The dashed line represents the trend line, and the shaded gray region indicates the area within one standard deviation of the trend. (c) Average Validity of generated structures for each source database: PORMAKE, hMOF, CoREMOF, QMOF, and Text-mined datasets. The error bars indicate the 95% confidence interval (CI) of the mean validity."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.4 Fig. 5：描述符分布偏移与特征重要性–EMD 关联规律

**改变条件目标时，哪些描述符随之改变？** 先在 (a,b) 的同一行比较三组分布，再到 (c,d) 查看相关特征的重要性（对数横轴）和分布移动的 EMD（纵轴）。EMD 衡量分布距离，移动方向需要从上方分布图读取。

- **H₂ 吸附（10、20、30 g/L）**。目标升高时，生成样本的孔隙率分布中心约从 0.7 降至 0.3，金属中心电负性 RAC `mc-chi-0-all` 的变化较小。(c) 的 Region 1 包含 `sa` 和 `vf`。对特征分布的观察依赖此任务的温压、体积单位与训练集。
- **带隙（0.96, 2.11, 3.25 eV）**：`Void Fraction` 高度聚集在 `0` 附近且随目标变化甚微，而金属中心化学特征 `mc-chi-0-all` 随带隙增大明显下移；**Region 1**（`Importance > 10⁻²`, `EMD > 0.4`）被金属中心电子局域描述符 **`mc-chi-0-all`、`mc-Z-0-all` 与 `D_mc-chi-1-all`** 占据。

<p align="center">
  <a id="paper-fig-5" href="docs/figures/fig5_descriptor_distributions_emd.png"><img src="docs/figures/fig5_descriptor_distributions_emd.png" alt="Figure 5: H2 吸附与带隙的描述符分布及特征重要性-EMD 关系" width="90%"></a>
</p>

> **图 5 | H₂ 吸附与带隙任务中的描述符分布偏移及其与特征重要性的关系（Fig. 5）**
> **（a,b）** 比较氢吸附与带隙目标下的孔隙率和金属中心 RAC。**（c,d）** Region 1 中的特征兼有高重要性和较大 EMD；Region 2 中部分特征与重要特征相关，也出现较大移动。检验其中的因果关系需要控制其他变量。
>
> *Original Caption (Verbatim)*: "Figure 5 Descriptor distributions and their relationship to feature importance for H2 uptake and bandgap. Distributions of void fraction and mc-chi-0-all for (a) H2 uptake (10, 20, and 30 g/L) and (b) bandgap at different target values (mean-std, mean, mean+std). Feature importance versus Earth Mover’s Distance (EMD) for (c) H₂ uptake and (d) bandgap. Region 1 denotes descriptors with both high feature importance and high EMD values, while Region 2 denotes descriptors with low feature importance but high EMD values."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.5 Fig. 6：WMSE 引导解码策略消融对比

**如何从五条候选序列选出一个结构？** (a) 中的权重来自随机森林在该任务上的特征重要性。实现先解码候选，再用 MOF2Desc 回推描述符，在通过语法检查的候选中选 WMSE 最小者；启用加权筛选时还要求分数低于阈值。论文采用五个候选、阈值 0.5。[候选筛选源码](src/egmof/generate.py)

<p align="center">
  <a id="paper-fig-6" href="docs/figures/fig6_guided_decoding.png"><img src="docs/figures/fig6_guided_decoding.png" alt="Figure 6: WMSE 引导解码策略原理及命中率提升" width="92%"></a>
</p>

> **图 6 | EGMOF 引导解码策略及其对命中率的影响（Fig. 6）**
> **（b）** GA、无引导、等权距离和加权距离对应四根柱。纵轴从 50% 起，比较时读取实际刻度。论文报告加权策略相对无引导的命中率提升为 5.44%；误差棒提示单看柱高无法判断差异的统计显著性。
>
> *Original Caption (Verbatim)*: "Figure 6 Guided decoding strategy and its impact on hit ratio in EGMOF. (a) Schematic illustration of guided decoding in Desc2MOF, where feature importance is used as weights in the weighted descriptor distance during MOF token generation. More information about the decoding strategy can be found in the Methods section. (b) Comparison of hit ratio with and without guided decoding, showing improved performance with guidance. Hit ratio (ε = 1σ) is defined as the proportion of generated structures whose properties fall within one standard deviation of the target property."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.6 Fig. 7：扩散去噪轨迹可视化与结构演化收敛过程

**图中的“时间”是什么？** 横坐标是从噪声走向描述符的逆扩散步数。各步解码出的晶体是对应描述符的候选，可以拥有不同拓扑和构筑块。原子没有沿这些画面做分子动力学运动。

- **描述符空间轨迹**。(a) 横轴为孔隙率，纵轴为单位晶体体积的可及表面积（m²/cm³）。灰点为训练集，红点为其中吸附量接近 30 g/L 的样本。经过早期波动，轨迹在训练数据覆盖的区域内趋于稳定。
- **一次 30 g/L 条件采样**。(c) 标注的吸附量依次为 16.78、22.25、34.71、28.14、26.65、25.31、28.65、28.65、28.65 g/L。最后一个候选与目标相差 **1.35 g/L**；从 75 步到 13 步的中途回升也清楚地出现在 (d) 的误差柱中。

<p align="center">
  <a id="paper-fig-7" href="docs/figures/fig7_denoising_trajectory.png"><img src="docs/figures/fig7_denoising_trajectory.png" alt="Figure 7: H2 吸附条件生成去噪轨迹与晶体结构演化过程" width="90%"></a>
</p>

> **图 7 | H₂ 吸附（77 K, 5 bar）条件生成去噪轨迹与结构演化可视化（Fig. 7）**
> **（b）** 不同颜色为不同条件目标下的性质预测。**（c–e）** 同一个目标下，对齐每个时间步的结构、吸附量误差和加权描述符距离。两个误差的单位和物理意义各异。
>
> *Original Caption (Verbatim)*: "Figure 7 Visualization of the Conditional Generation Process for H2 Uptake (77 K, 5 bar). (a) Trajectory and stabilization of the MOF in the Top two descriptor VF and SA space. (b) Convergence of H2 uptake values over denoising timesteps. (c) MOF structure evolution with (d) uptake error (mean absolute error, g/L) and (e) Weighted descriptor distance. Details of the weighted descriptor distance are provided in Method section. The corresponding representations of MOF Tokens are provided in Table S16."
> *Source: Han, Kang et al., Nature Communications 2026 / arXiv:2511.03122, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

---

### 6.7 论文指出的四大局限性与未来展望

1. **极值边界外推受限**：当条件目标设定在训练分布最极端边界（如 `0 g/L` 或 `37.77 g/L`）时，生成分布虽会明显向极值偏移，但难以稳定精确命中边界值本身；
2. **描述符的信息量**。图 4b 中，随机森林从 183 维描述符预测性质的 $R^2$ 与命中率呈正相关。特定任务中的表现还取决于数据覆盖范围和代理评估误差。
3. **理论假设库与实验晶体间的域差距（Domain Gap）**：`Desc2MOF` 仅在理论构建的 PORMAKE MOF 语料上预训练，其描述符流形与 CoRE MOF、QMOF 及文本挖掘实验晶体库存在一定分布偏移，导致实验数据集上的整体有效率相对偏低；
4. **实验条件范围与代理模型评估限制**：文本挖掘数据集仅筛选了对合成与测试条件波动不敏感的性质；29 类数据集的大规模评估主要依赖 `PMTransformer` 代理模型（辅以部分样本的 GCMC 验证）。作者指出，未来可将此「描述符介导的模块化混合架构」拓展至其他可描述符化的材料体系（如 COFs、沸石、聚合物等），实现通用、低数据依赖的材料逆向设计。

---

## 7. 完整使用指南（中文版）

### 7.1 环境安装与外部依赖配置

本项目要求 **Python `>=3.12`**，推荐使用 `uv` 进行依赖同步安装：

```bash
git clone https://github.com/FelixJiashengFu/EGMOF.git
cd EGMOF
uv sync
```

**可选外部科学计算软件（用于完整描述符计算与新配体 3D 优化）：**
- **Zeo++ (`network`)**：提取 7 维孔隙特征时需要。若系统未安装，首次运行 `get_all_descriptors` 将自动从 GitHub 拉取并编译至 `src/egmof/descriptors/zeopp/network`（Linux/macOS 环境需具备 `wget`、`make` 与 C++ 编译工具链），也可通过 `--zeopp_bin` 手动指定路径；
- **xTB (`xtb v6.7.1`)**：当 `build_cif=True` 且生成了含 `[Lr]` 的全新 SELFIES 配体时，`make_bb` 默认调用 `xtb --gfn 2 --opt tight` 优化 3D 构象（若未检测到 `xtb`，`make_bbs.py` 支持自动下载 Linux x86_64 发行版；亦可改用 `engine="mmff"` 或 `"uff"` 走纯 RDKit 力场无外部依赖路径）。

### 7.2 Zenodo 预训练权重下载与默认路径

如果只运行 H₂ 吸附任务，可以用 `scripts/download_task_ckpt.py` 下载该任务的权重并按 Rust 使用说明导出。已发布的 H₂ 随机森林对应 scikit-learn 1.6.1。 [Rust 使用说明](egmof-rs/README_zh.md)

所有官方预训练权重均托管于 [Zenodo 19362907](https://zenodo.org/records/19362907)（带 MD5 自动校验）：

```python
from egmof import (
    download_all,
    download_desc2mof,
    download_mof2desc,
    download_prop2desc,
    download_rf,
)

# 一键下载全部权重（约 11 GB，含解压后文件）
download_all()

# 或按模块单独下载
download_desc2mof()    # desc2mof_best.ckpt (79 MB)
download_mof2desc()     # mof2desc_best.ckpt (29 MB)
download_prop2desc()   # prop2desc_ckpt.zip (3.0 GB, 自动解压)
download_rf()          # rf_ckpt.zip (3.5 GB, 自动解压)
```

**默认路径映射表：**

| 权重 / 资源类型 | 默认本地路径 | Zenodo 文件与大小 |
| :--- | :--- | :--- |
| `desc2mof` 权重 | `checkpoints/desc2mof/desc2mof_best.ckpt` | `desc2mof_best.ckpt`（79 MB） |
| `desc2mof` 配置 | [`config/desc2mof_training_config.yaml`](config/desc2mof_training_config.yaml) | 仓库内置 |
| `desc2mof` 均值/标准差 | `src/egmof/desc2mof/data/mean_all.csv` / `std_all.csv` | 仓库内置 |
| `desc2mof` 特征名表 | [`src/egmof/desc2mof/data/feature_name.txt`](src/egmof/desc2mof/data/feature_name.txt) | 仓库内置 |
| `mof2desc` 权重 | `checkpoints/mof2desc/mof2desc_best.ckpt` | `mof2desc_best.ckpt`（29 MB） |
| `mof2desc` 配置 | [`config/mof2desc_training_config.yaml`](config/mof2desc_training_config.yaml) | 仓库内置 |
| `prop2desc` 各任务权重 | `checkpoints/prop2desc_ckpt/` | `prop2desc_ckpt.zip`（3.0 GB） |
| 随机森林代理模型 | `checkpoints/rf_ckpt/` | `rf_ckpt.zip`（3.5 GB） |

---

### 7.3 模型实例化、训练与端到端生成代码示例

#### 1) 创建 `EGMOF` 实例

```python
from egmof import EGMOF

# 方式 A：自动加载默认预训练的 desc2mof + mof2desc，并挂载特定任务的 prop2desc 与可选 RF 模型
egmof = EGMOF(
    load_pretrained_modules=True,
    prop2desc_ckpt_path="path/to/prop2desc.ckpt",
    prop2desc_config_path="config/h2uptake/18463.yaml",  # 内含 scaler_value 与 feature_importances
    skmodel_ckpt_dir="path/to/sk_model.pkl",            # 可选：用于输出 pred_value 列
    accelerator="cuda",
    devices=1,
)

# 方式 B：延后加载或手动指定各个模块路径
egmof = EGMOF(load_pretrained_modules=False)
egmof.setup()  # 加载默认 desc2mof 与 mof2desc

# 或手动加载自定义检查点（注意 mof2desc 复用 desc2mof 的 scaler）
egmof = EGMOF(load_pretrained_modules=False)
egmof.load_desc2mof(
    ckpt_path="checkpoints/desc2mof/desc2mof_best.ckpt",
    config_path="config/desc2mof_training_config.yaml",
    mean_path="src/egmof/desc2mof/data/mean_all.csv",
    std_path="src/egmof/desc2mof/data/std_all.csv",
    feature_name_path="src/egmof/desc2mof/data/feature_name.txt",
)
egmof.load_mof2desc(
    ckpt_path="checkpoints/mof2desc/mof2desc_best.ckpt",
    config_path="config/mof2desc_training_config.yaml",
    scaler=egmof._desc2mof_scaler,
)
```

> **提示**：当 `skmodel_ckpt_dir` 未提供时，只要 `prop2desc_config_path`（如 `config/h2uptake/*.yaml` 或 `config/various_dataset/*.yaml`）中已包含 `feature_importances` 与 `scaler_value`，**WMSE 引导过滤依然正常工作**，仅不输出 `pred_value` 列。

#### 2) 训练模块

```python
# 针对新性质仅需重新训练轻量的 Prop2Desc
egmof.train_prop2desc(
    data_path="/path/to/data/",
    task="target",
    prop2desc_config_path="config/prop2desc_training_config.yaml",
)

# 若需从头重训 Desc2MOF / MOF2Desc（若已加载 pretrained 模块，将自动复用 scaler）
egmof.train_desc2mof(accelerator="gpu", devices=1, max_epochs=200)
egmof.train_mof2desc(accelerator="gpu", devices=1, max_epochs=500)
```

#### 3) 端到端条件生成与 3D CIF 导出

```python
# 基础生成（仅返回排序筛选后的 MOF 名称与 WMSE）
df = egmof.generate(
    num_samples=100,
    target_value=25.0,  # 例如目标储氢量 25.0 g/L
)

# 一步生成 MOF 序列、构建全新有机 BB 并组装导出 3D CIF 晶体
df = egmof.generate(
    num_samples=100,
    target_value=25.0,
    topk=5,
    wmse_target=0.5,
    build_cif=True,
    cif_dir="./output/cifs",
    new_bb_dir="./output/new_bbs",  # 存放含 [Lr] 的全新 SELFIES 构筑块 .xyz
)

# 同时在返回 DataFrame 中附带 MOF2Desc 预测的 183 维描述符列
df_with_desc = egmof.generate(
    num_samples=100,
    target_value=25.0,
    return_descriptor=True,
)
```

**返回 `pd.DataFrame` 列说明：**
- `filename`：生成 MOF 名称（如 `ilc+N431+E173`；若含新型有机片段则对应 SELFIES 字符串）；
- `wmse`：与目标描述符的加权均方误差（需配置文件或随机森林提供 `feature_importances`）；
- `pred_value`：随机森林基于预测描述符给出的目标性质预估值（需传入 `skmodel_ckpt_dir`）；
- `cif`：保存到 `cif_dir` 下的 `.cif` 文件名（仅 `build_cif=True` 时包含；未通过细胞边长/原子数/含金属校验或优化失败时为 `None`）；
- 183 个描述符列：按 `descriptor_name.json` 顺序命名（仅 `return_descriptor=True` 时包含）。

---

### 7.4 独立命令行工具（CLI）

仓库各子模块均提供独立的命令行入口，方便进行数据准备、构筑块合成与单独训练：

```bash
# 1. 从 CIF 目录一键提取 183 维 RAC + Zeo++ 描述符
python -m egmof.descriptors.get_all_descriptors \
    --cif_dir ./my_cifs \
    --output ./descriptors.csv

# 单个结构可改用 --cif ./sample.cif。只计算 RAC 时加 --rac-only。

# 2. 训练 Prop2Desc（若缺少 total.csv 但存在 <data_path>/cifs，将自动计算描述符）
python -m egmof.prop2desc.train \
    --config config/prop2desc_training_config.yaml \
    --data_path ./my_dataset \
    --target target

# 3. 将单条含 [Lr] 的 SELFIES 转化为优化后的 3D 构筑块 .xyz（支持 xtb / mmff / uff）
python -m egmof.builder.make_bbs \
    "[H][C][=C][Branch1][C][H][CH0][Branch1][C][Lr][=C][C][=Branch1][Branch1][=CH0][Ring1][Branch2][Lr][C][Branch1][C][H][Branch1][C][H][C][Ring1][Branch2][Branch1][C][H][H]" \
    --run_dir ./new_bbs \
    --engine xtb

# 4. 批量从 MOF 名称列表组装 3D CIF 晶体（支持最大晶胞边长阈值过滤）
python -m egmof.builder.build_MOFs candidates.txt -s ./output_cifs -co 60.0 --new-bb-dir ./new_bbs
```

---

### 7.5 训练数据格式规范

`Prop2Desc`（[`src/egmof/data/dataset.py`](src/egmof/data/dataset.py)）支持三种数据集读取模式（通过配置中的 `dataset_cls` 或 `dataset` 指定）：

1. **`CSVDataset`**：目录中直接包含 `train.csv`、`val.csv`、`test.csv`（或当指定 `task` 时为 `train_<task>.csv` 等），列结构须严格包含目标列与 [`descriptor_name.json`](src/egmof/data/descriptor_name.json) 定义的全部 183 个特征列：
   ```csv
   target,f-chi-0-all,f-chi-1-all,...,dif
   25.3,193.41,377.42,...,8.12
   ```
2. **`TextSplitDataset`**：目录包含汇总特征表 `total.csv`（须含 `filename` 列与 183 个描述符列 + 目标列），以及列出划分样本 `filename` 的 `train[_<task>].txt`、`val[_<task>].txt`、`test[_<task>].txt`；
3. **`JsonSplitDataset`**：目录包含 `total.csv`（提供 `filename` 与 183 维描述符），以及以 `{filename: target_value}` 字典存储的 `train[_<task>].json`、`val[_<task>].json`、`test[_<task>].json`。

`Desc2MOF` 与 `MOF2Desc` 的 `CSVDataset` 要求包含 `filename` 列（如 `pcu+N179+E138`）及完整的 183 维描述符列。

---

### 7.6 38 个预置配置文件全景矩阵

[`config/`](config/) 目录下共提供 **38 个 YAML 配置文件**（全部下游任务配置均内置对应数据集的 `scaler_value` 与随机森林 `feature_importances`）：

- **基础模板配置（4 个）**：
  - [`config/prop2desc_model_config.yaml`](config/prop2desc_model_config.yaml)：`Prop2Desc` 默认模型结构配置（`in_channels=96, dim=183, dim_mults=[1,2], timestep=1000`）
  - [`config/prop2desc_training_config.yaml`](config/prop2desc_training_config.yaml)：`Prop2Desc` 完整训练模板（`JsonSplitDataset`, `max_epochs=2000`, `precision=16`）
  - [`config/desc2mof_training_config.yaml`](config/desc2mof_training_config.yaml)：`Desc2MOF` 预训练配置（`hid_dim=256, num_heads=8, num_layers=3, batch_size=256, max_epochs=200`）
  - [`config/mof2desc_training_config.yaml`](config/mof2desc_training_config.yaml)：`MOF2Desc` 预训练配置（`desc_dim=183, batch_size=256, max_epochs=500`）

- **H₂ 吸附小数据消融配置（`config/h2uptake/`，5 个）**：
  - [`1000.yaml`](config/h2uptake/1000.yaml)、[`2200.yaml`](config/h2uptake/2200.yaml)、[`5000.yaml`](config/h2uptake/5000.yaml)、[`10000.yaml`](config/h2uptake/10000.yaml)、[`18463.yaml`](config/h2uptake/18463.yaml)（均采用 `TextSplitDataset`, `lr=3e-4`, `max_epochs=1000`, `warmup_step=0.05`）

- **29 类跨数据库多样化性质配置（`config/various_dataset/`，29 个）**：

| 来源数据库 | 配置文件列表 | 数量 | 涵盖性质与条件 |
| :--- | :--- | :---: | :--- |
| **PORMAKE** | `1bar.yaml`, `diffusivity_log.yaml` | 2 | H₂ 吸附（77 K, 1 bar）、H₂ 扩散系数对数（77 K） |
| **hMOF**（Wilmer / XeKr） | `CarbonDioxide_298_0.5.yaml`, `CarbonDioxide_298_2.5.yaml`, `Hydrogen_77_2.0.yaml`, `Hydrogen_77_100.0.yaml`, `Krypton_273_1.0.yaml`, `Krypton_273_5.0.yaml`, `Krypton_273_10.0.yaml`, `Methane_298_0.5.yaml`, `Methane_298_0.9.yaml`, `Methane_298_2.5.yaml`, `Methane_298_4.5.yaml`, `Methane_298_35.0.yaml`, `Nitrogen_298_0.9.yaml`, `Xenon_273_1.0.yaml`, `Xenon_273_5.0.yaml`, `Xenon_273_10.0.yaml` | 16 | CO₂（298 K, 0.5/2.5 bar）、H₂（77 K, 2/100 bar）、Kr/Xe（273 K, 1/5/10 bar）、CH₄（298 K, 0.5/0.9/2.5/4.5/35 bar）、N₂（298 K, 0.9 bar） |
| **CoREMOF** | `Ar_uptake.yaml`, `henry_co2.yaml`, `N2diffusivity_dilute_log.yaml`, `N2uptake.yaml`, `O2diffusivity_dilute_log.yaml`, `O2uptake.yaml` | 6 | Ar/N₂/O₂ 吸附、N₂/O₂ 稀扩散系数对数、CO₂ Henry 系数 |
| **QMOF** | `bandgap.yaml`, `cbm.yaml`, `vbm.yaml` | 3 | 带隙（`bandgap`）、导带底（`cbm`）、价带顶（`vbm`）（`CSVDataset`） |
| **Text-mined DB** | `density.yaml`, `tsr.yaml` | 2 | 实验密度（`density`）、实验热稳定性（`tsr`） |

---

### 7.7 核心 API 参考（EGMOF 类与 generate 参数）

#### `EGMOF` 类构造函数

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

#### `EGMOF` 核心方法

| 方法签名 | 功能说明 |
| :--- | :--- |
| `setup()` | 自动按开关加载预训练 `desc2mof`/`mof2desc`、指定 `prop2desc` 以及可选 `sk_model` |
| `load_prop2desc(ckpt_path, config_path)` | 加载指定任务的 `Prop2Desc` 检查点与配置文件 |
| `load_desc2mof(ckpt_path, config_path, mean_path, std_path, feature_name_path)` | 加载 `Desc2MOF` 检查点并构建 183 维标准化 `Scaler` |
| `load_mof2desc(ckpt_path, config_path, scaler)` | 加载 `MOF2Desc` 反向预测器（复用 `Desc2MOF` 的 `Scaler`） |
| `train_prop2desc(data_path, task, prop2desc_config_path)` | 启动 `Prop2Desc` 条件扩散训练 |
| `train_desc2mof(config_path, train_data_dir, val_data_dir, test_data_dir, ...)` | 启动 `Desc2MOF` Seq2Seq 训练 |
| `train_mof2desc(config_path, train_data_dir, valid_data_dir, test_data_dir, ...)` | 启动 `MOF2Desc` 反向回归器训练 |
| `generate(num_samples, target_value, ...)` | 执行全流程推理，返回筛优结果并可选构建 3D `.cif` 晶体 |

#### `generate()` 全参数说明

```python
egmof.generate(
    num_samples: int = 100,                   # 目标采样数量 B
    target_value: float | int | None = None,  # 目标性质数值（None 用于无条件模型）
    topk: int = 5,                            # Desc2MOF 集束搜索宽度
    temperature: float = 1.0,                 # 解码采样温度
    wmse_target: float = 0.5,                 # WMSE 最大容忍阈值（超出则过滤）
    batch_size: int = 256,                    # Desc2MOF / MOF2Desc 推理批大小
    num_workers: int = 0,                     # DataLoader 工作进程数
    return_descriptor: bool = False,          # 是否在输出 DataFrame 中附加 183 维预测描述符
    build_cif: bool = False,                  # 是否执行 make_bb + PORMAKE 组装生成 .cif
    cif_dir: str | Path | None = None,        # .cif 保存目录（build_cif=True 时必填）
    new_bb_dir: str | Path | None = None,     # 新型 SELFIES 构筑块 .xyz 输出目录（默认 builder/new_bbs）
) -> pd.DataFrame
```

---

## 8. 项目目录结构与模块职责导图

[查看逐文件树、Python ↔ ONNX ↔ Rust 边界和验证入口](docs/ARCHITECTURE.md) · [网站阅读版](https://felixjiashengfu.github.io/EGMOF/read/ARCHITECTURE.html)

```text
EGMOF/
├── README.md                              # 简体中文完整版技术文档与使用指南（本文件）
├── README_en.md                           # 英文完整版文档（双语切换目标）
├── pyproject.toml                         # 包定义、Python >=3.12 与依赖声明
├── LICENSE                                # MIT 开源协议
├── docs/
│   ├── figures/                           # 论文全部 7 张高分辨率配图（Fig. 1–7, 240 DPI PNG）
│   ├── guide/                             # 学习指南：zh/ 与 en/ 各 7 章 + TEXTBOOKS.md 教材对应总表
│   ├── RELATED_WORK.md                    # 相关工作与生态（中文）：相关方法、指标口径、数据库、工具链、储氢目标
│   └── RELATED_WORK_en.md                 # Related work and ecosystem (English)
├── tests/                                 # pytest：扩散公式、语法校验金标准、WMSE 选束、Zeo++ sa 解析
├── scripts/
│   ├── download_task_ckpt.py              # 下载 H2 吸附（18463）任务的全部权重：Desc2MOF、MOF2Desc、Prop2Desc 与 RF
│   └── export_onnx.py                     # 导出 ONNX 图 + metadata.json，供 egmof-rs 使用
├── egmof-rs/                              # Rust ONNX 推理引擎（DDPM/DDIM、束搜索、校验、选束）与对拍测试
├── .github/workflows/                     # CI：egmof-rs 构建 + 对拍，Python 测试
├── config/
│   ├── prop2desc_model_config.yaml        # Prop2Desc 模型默认超参数
│   ├── prop2desc_training_config.yaml     # Prop2Desc 训练入口配置
│   ├── desc2mof_training_config.yaml      # Desc2MOF 训练与词表配置
│   ├── mof2desc_training_config.yaml      # MOF2Desc 训练配置
│   ├── h2uptake/                          # 5 个 H2 吸附数据规模消融配置（1000..18463）
│   └── various_dataset/                   # 29 个跨数据库多样化性质配置文件
├── checkpoints/                           # 预训练权重存放目录（由 download_* 自动填充）
└── src/egmof/
    ├── __init__.py                        # 顶层导出 EGMOF 与 download_* 下载接口
    ├── constants.py                       # 默认检查点与词表/均值路径常量
    ├── egmof.py                           # 顶层 EGMOF 编排类（加载、训练、generate 与 CIF 构建）
    ├── train.py                           # Desc2MOF 与 MOF2Desc 的 Lightning Trainer 封装
    ├── generate.py                        # run_desc2mof, run_mof2desc_and_select, cal_wmse, sk_predict
    ├── utils.py                           # Zenodo MD5 下载校验、配置加载与 Scaler 构建
    ├── data/
    │   ├── descriptor_name.json           # 标准 183 维描述符有序列表
    │   └── dataset.py                     # CSVDataset / TextSplitDataset / JsonSplitDataset
    ├── descriptors/
    │   └── get_all_descriptors.py         # 176 维 RAC (molSimplify) + 7 维 Zeo++ 一键计算工具
    ├── prop2desc/
    │   ├── model.py                       # Prop2Desc LightningModule（加噪、采样、条件拼接）
    │   ├── unet.py                        # Unet1D（SinusoidalPosEmb, RMSNorm, FiLM, LinearAttention）
    │   ├── scheduler.py                   # BetaScheduler（linear / cosine 与索引 0 零填充）
    │   ├── train.py                       # Prop2Desc 独立训练脚本（python -m egmof.prop2desc.train）
    │   └── utils.py                       # Scaler（standard / minmax）与工具函数
    ├── desc2mof/
    │   ├── model.py                       # Desc2MOF Seq2Seq Transformer 与双模式集束解码器
    │   ├── dataset.py                     # 1,885 词表构造、序列语法编码与 Scaler
    │   ├── utils.py                       # decode_token2mof 与 is_valid 四步校验器
    │   └── data/                          # topology.txt, metal_node.txt, metal_edge.txt, selfies.txt, cn.txt 等
    ├── mof2desc/
    │   └── model/
    │       ├── model.py                   # MOF2Desc & MOFEncoder（[CLS] + 3L Pre-Norm Transformer）
    │       └── dataset.py                 # Desc2MOFOutputDataset 与训练/推理数据集构建
    └── builder/
        ├── selfies2bb.py                  # SELFIES -> RDKit ETKDGv3 -> xTB/UFF/MMFF -> dummy X (0.75 Å)
        ├── make_bbs.py                    # 新型有机边 Gen_E* / 有机节点 Gen_N* 自动生成与 xTB 下载
        └── build_MOFs.py                  # PORMAKE 3D 晶体组装与四重物理过滤
```

---

## 引用（Citation）

如果本工作对您的研究有所帮助，请引用原论文：

```bibtex
@article{han2026egmof,
  title   = {EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture},
  author  = {Han, Seunghee and Kang, Yeonghun and Bae, Taeun and Kim, Junho and Kim, Younghun and Bernales, Varinia and Aspuru-Guzik, Al{\'a}n and Kim, Jihan},
  journal = {Nature Communications},
  year    = {2026},
  doi     = {10.1038/s41467-026-79640-0},
  url     = {https://arxiv.org/abs/2511.03122}
}
```
