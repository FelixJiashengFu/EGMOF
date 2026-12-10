# EGMOF 学习指南 · EGMOF Study Guide

从化学、机器学习和工程三个角度，一章一章读懂 EGMOF，并把每个概念对应到标准教材的章节。
A chapter-by-chapter guide to EGMOF from three angles (chemistry, machine learning, engineering), with every concept mapped to a standard textbook chapter.

> 本指南是对主 README（[中文](../../README.md) · [English](../../README_en.md)）的补充：README 讲“是什么”（架构、张量形状、论文结果），本指南讲“为什么”和“怎么验证”，附推导、手算例子和习题。
> This guide complements the main README: the README says *what* (architecture, tensor shapes, paper results); the guide explains *why* and *how to check it*, with derivations, worked examples and exercises.

## 章节 · Chapters

| # | 中文 | English | 你会学到 · You will learn | 主要代码 · Main code |
| --- | --- | --- | --- | --- |
| 1 | [MOF：带语法的乐高](zh/01-mof-chemistry.md) | [MOFs as LEGO with a grammar](en/01-mof-chemistry.md) | 拓扑、构筑块、配位数规则；读懂 `pcu+N101+E1` · topology, building blocks, the CN rule | `desc2mof/dataset.py`, `utils.py` |
| 2 | [183 个数代表一个晶体](zh/02-descriptors.md) | [183 numbers for a crystal](en/02-descriptors.md) | 手算 RAC、Zeo++ 孔道描述符、标准化与 27 个零方差列 · RACs by hand, pore descriptors, scaling | `descriptors/`, `Scaler` |
| 3 | [Prop2Desc：扩散模型](zh/03-diffusion-prop2desc.md) | [Prop2Desc: diffusion](en/03-diffusion-prop2desc.md) | DDPM 三个公式的推导与代码对应、条件注入、DDIM · DDPM derivation, conditioning, DDIM | `prop2desc/` |
| 4 | [Desc2MOF：把数字翻译成配方](zh/04-transformer-desc2mof.md) | [Desc2MOF: translation](en/04-transformer-desc2mof.md) | 编码器–解码器、SELFIES、手算束搜索与长度惩罚 · seq2seq, SELFIES, beam search by hand | `desc2mof/model.py` |
| 5 | [MOF2Desc、WMSE 与随机森林](zh/05-mof2desc-wmse-rf.md) | [MOF2Desc, WMSE, random forest](en/05-mof2desc-wmse-rf.md) | 反向验证、加权 MSE 选束、`pred_value` 的含义 · inverse model, selection, RF caveats | `generate.py`, `mof2desc/` |
| 6 | [评价：吸附、GCMC 与生成指标](zh/06-evaluation-adsorption.md) | [Evaluation: adsorption, GCMC, metrics](en/06-evaluation-adsorption.md) | 吸附与 GCMC、有效率/命中率/新颖性的陷阱、EMD · adsorption, GCMC, metric traps, EMD | paper Figs. 2–6 |
| 7 | [egmof-rs：忠实移植并证明它](zh/07-rust-engine.md) | [egmof-rs: porting faithfully](en/07-rust-engine.md) | Python↔Rust 对照、ONNX 边界、金标准对拍与变异测试 · Python↔Rust map, ONNX boundary, parity testing | `egmof-rs/` |

**教材对应总表 · Full textbook map: [TEXTBOOKS.md](TEXTBOOKS.md)**

**外部资料 · External context: [相关工作与生态](../RELATED_WORK.md) · [Related work and ecosystem](../RELATED_WORK_en.md)**

## 两个贯穿全流程的算例 · Two worked investigations

| 问题 · Question | 中文 | English |
| --- | --- | --- |
| 目标储氢量如何影响采样、词元概率与最终排序？ | [从目标到选束](model-derivations.md) | [From target to selected beam](model-derivations_en.md) |
| 如何从 CIF 读出配位、晶胞体积和每升吸附量？ | [晶体与吸附](structure-and-adsorption.md) | [Structure and adsorption](structure-and-adsorption_en.md) |

[交互网站 · Interactive site](https://felixjiashengfu.github.io/EGMOF/) · [架构与完整文件树 · Architecture and file tree](../ARCHITECTURE.md)

## 怎么读 · How to read

- **化学背景的读者**：1 → 2 → 6 精读，3–5 先看每章开头的“目标”和手算例子。
  *Chemists*: read 1, 2, 6 closely; skim 3–5 via the goals and worked examples.
- **机器学习背景的读者**：1 → 3 → 4 → 5，第 2 章看 2.4 节（标准化）即可。
  *ML readers*: 1, 3, 4, 5; from Chapter 2 read §2.4 on scaling.
- **想改代码 / 跑 Rust 的读者**：先读第 7 章，再按需回看。
  *Engineers*: start with Chapter 7 and follow its links back.

每章末尾有习题和提示。代码片段只需要 Python 标准库或 numpy；涉及模型的部分用 CPU 版 PyTorch 即可，不需要下载权重。
Each chapter ends with exercises and hints. Snippets need only the standard library or numpy; model-related ones run on CPU PyTorch without checkpoints.

## 先修 · Prerequisites

线性代数和概率的基础（高斯分布、期望）、Python；化学方面只需要知道配位键和电负性。
Basic linear algebra and probability (Gaussians, expectations), Python; for chemistry, just coordination bonds and electronegativity.

## 致谢与许可 · Credits and license

EGMOF 的模型与论文属于原作者（Han, Kang *et al.*, *Nat. Commun.* 2026; [arXiv:2511.03122](https://arxiv.org/abs/2511.03122)；上游仓库 [Yeonghun1675/EGMOF](https://github.com/Yeonghun1675/EGMOF)，MIT 许可）。论文配图为 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。本指南由 [@FelixJiashengFu](https://github.com/FelixJiashengFu) 的 fork 维护，随仓库以 MIT 许可发布。
EGMOF's models and paper belong to the original authors (Han, Kang *et al.*, *Nat. Commun.* 2026; [arXiv:2511.03122](https://arxiv.org/abs/2511.03122); upstream repository [Yeonghun1675/EGMOF](https://github.com/Yeonghun1675/EGMOF), MIT-licensed); the paper figures are [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). This guide is maintained in the fork by @FelixJiashengFu and released under the repository's MIT license.
