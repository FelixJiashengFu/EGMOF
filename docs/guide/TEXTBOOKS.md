# 教材对应表 · Textbook map

> 返回 / Back: [README.md](README.md)

每一行把 EGMOF 里的一个概念对应到：论文或代码中的位置、标准教材的章节、以及本指南的章节。章节号按表中注明的版本；没有把握的地方只写章节主题，不编造章节号。
Each row maps one EGMOF concept to where it lives in the paper/code, the textbook chapter that teaches it, and the chapter of this guide. Chapter numbers refer to the editions listed below; where an edition's numbering is uncertain or varies, only the chapter topic is given.

## 1. 概念 → 教材 · Concept → textbook

| 概念 Concept | 代码 / 论文位置 Code / paper | 教材章节 Textbook chapter | 本指南 Guide |
| --- | --- | --- | --- |
| MOF、次级构筑单元 SBU · MOFs, secondary building units | `builder/`, PORMAKE names | Yaghi–Kalmutzki–Diercks [R1], chapters on SBUs; Housecroft–Sharpe [R3], d-block coordination chapters | [Ch. 1](en/01-mof-chemistry.md) · [第 1 章](zh/01-mof-chemistry.md) |
| 网络拓扑与 RCSR 符号 · Nets, RCSR symbols | `topology.txt`, `mof_topo_cn_dict.pkl` | [R1] topology chapters; O'Keeffe *et al.* [P1], [P2]; Batten–Neville–Turner [R2] | Ch. 1 · 第 1 章 |
| 配位数规则 · Coordination-number rule | `is_valid` (`desc2mof/utils.py`), `validator.rs` | [R3] coordination numbers & geometries | Ch. 1 · 第 1 章 |
| 自相关描述符 RAC · Autocorrelation descriptors | `descriptors/get_all_descriptors.py` | Todeschini–Consonni [C1] “autocorrelation”; Leach–Gillet [C2] **Ch. 3**; Gasteiger–Engel [C3] descriptor chapter; Janet–Kulik [P3]; Moosavi *et al.* [P4] | [Ch. 2](en/02-descriptors.md) · [第 2 章](zh/02-descriptors.md) |
| 孔道几何（Zeo++）· Pore geometry | `cif_to_zeo` | Rouquerol *et al.* [A2] surface area & pore size chapters; Willems *et al.* [P5] | Ch. 2 · 第 2 章 |
| 标准化与 eps · Standardisation and eps | `Scaler` classes, `metadata.rs` | Goodfellow–Bengio–Courville [D3] **Ch. 8**; ISLR [S2] **Ch. 6, Ch. 12** | Ch. 2 · 第 2 章 |
| 前向加噪、重参数化 · Forward process, reparameterisation | `BetaScheduler.q_sample` | Prince [D1] **Ch. 18**; Bishop–Bishop [D2] **Ch. 20**; Murphy [D4] **Ch. 25** | [Ch. 3](en/03-diffusion-prop2desc.md) · [第 3 章](zh/03-diffusion-prop2desc.md) |
| 高斯条件分布（后验均值方差）· Gaussian conditioning | `sigmas` in `scheduler.py` | Bishop PRML [S3] **§2.3** | Ch. 3 · 第 3 章 |
| 变分下界、KL 散度 · ELBO, KL divergence | `diffusion_loss` | [D1] **Ch. 17–18**; Cover–Thomas [S4] **Ch. 2** | Ch. 3 · 第 3 章 |
| DDIM 确定性采样 · DDIM | `diffusion.rs::ddim_update` | [D1] **Ch. 18** (faster samplers); Song *et al.* [P8] | Ch. 3 · 第 3 章 |
| 1D U-Net、FiLM 条件 · 1-D U-Net, FiLM | `prop2desc/unet.py` | [D1] **Ch. 11** (residual nets), **Ch. 18**; [D2] **Ch. 20** | Ch. 3 · 第 3 章 |
| 编码器–解码器 Transformer · Encoder–decoder Transformer | `desc2mof/model.py` | [D1] **Ch. 12**; [D2] **Ch. 12**; D2L [D5] **Ch. 11**; Vaswani *et al.* [P10] | [Ch. 4](en/04-transformer-desc2mof.md) · [第 4 章](zh/04-transformer-desc2mof.md) |
| 教师强制、因果掩码 · Teacher forcing, causal mask | `make_target_data`, `training_step` | [D5] **§10.6–10.7**; [D3] **Ch. 10** | Ch. 4 · 第 4 章 |
| 束搜索、长度惩罚 · Beam search, length penalty | `generate_beam`, `beam.rs` | [D5] **§10.8**; Jurafsky–Martin [D6] machine-translation chapter; Wu *et al.* [P11] §7 | Ch. 4 · 第 4 章 |
| SMILES / SELFIES 分子字符串 · Molecular strings | `selfies.txt`, `bb2selfies.pkl` | [C2] **Ch. 1**; [C3] representation chapter; Weininger [P12]; Krenn *et al.* [P13] | Ch. 4 · 第 4 章 |
| 仅编码器回归、CLS 池化 · Encoder-only regression, CLS pooling | `mof2desc/model/model.py` | [D1] **Ch. 12**; [D2] **Ch. 12** | [Ch. 5](en/05-mof2desc-wmse-rf.md) · [第 5 章](zh/05-mof2desc-wmse-rf.md) |
| 循环一致性 / 重构误差 · Cycle consistency, reconstruction | WMSE selection | [D1] **Ch. 17**; [D2] **Ch. 19** | Ch. 5 · 第 5 章 |
| 随机森林与特征重要性 · Random forests, importance | `sk_model`, `feature_importances` | ESL [S1] **§9.2, Ch. 15 (§15.3.2)**; ISLR [S2] **Ch. 8**; 周志华 [Z1] **第 4、8 章**; Breiman [P14]; Strobl *et al.* [P15] | Ch. 5 · 第 5 章 |
| 吸附等温线 · Adsorption isotherms | H₂ labels | Atkins [A1] surface-processes chapter; [A2]; Ruthven [A3]; 天大《物理化学》[Z2] 界面现象 | [Ch. 6](en/06-evaluation-adsorption.md) · [第 6 章](zh/06-evaluation-adsorption.md) |
| 巨正则蒙特卡洛 GCMC | RASPA labels, paper Fig. 2 | Frenkel–Smit [A4] **Ch. 3, Ch. 5 (§5.6)**; [S3] **Ch. 11** | Ch. 6 · 第 6 章 |
| 推土机距离 EMD · Earth Mover's distance | paper Fig. 5 | Peyré–Cuturi [S5] Wasserstein chapters | Ch. 6 · 第 6 章 |
| 测试、并发 · Testing, concurrency | `egmof-rs/tests`, `rayon` | Rust Book [E1] **Ch. 11, Ch. 16**; Feathers [E2] characterisation tests | [Ch. 7](en/07-rust-engine.md) · [第 7 章](zh/07-rust-engine.md) |

## 2. 书目 · Bibliography

**Reticular & inorganic chemistry**
- [R1] O. M. Yaghi, M. J. Kalmutzki, C. S. Diercks, *Introduction to Reticular Chemistry: Metal-Organic Frameworks and Covalent Organic Frameworks*, Wiley-VCH, 2019.
- [R2] S. R. Batten, S. M. Neville, D. R. Turner, *Coordination Polymers: Design, Analysis and Application*, RSC Publishing, 2009.
- [R3] C. E. Housecroft, A. G. Sharpe, *Inorganic Chemistry*, 5th ed., Pearson, 2018.

**Chemoinformatics**
- [C1] R. Todeschini, V. Consonni, *Molecular Descriptors for Chemoinformatics*, 2nd ed., Wiley-VCH, 2009.
- [C2] A. R. Leach, V. J. Gillet, *An Introduction to Chemoinformatics*, rev. ed., Springer, 2007.
- [C3] J. Gasteiger, T. Engel (eds.), *Chemoinformatics: A Textbook*, Wiley-VCH, 2003.

**Deep learning**
- [D1] S. J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023 (free at udlbook.github.io).
- [D2] C. M. Bishop, H. Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024.
- [D3] I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016.
- [D4] K. P. Murphy, *Probabilistic Machine Learning: Advanced Topics*, MIT Press, 2023.
- [D5] A. Zhang, Z. C. Lipton, M. Li, A. J. Smola, *Dive into Deep Learning*, Cambridge University Press, 2023. Section numbers follow this print edition (free online at en-v2.d2l.ai; the current d2l.ai site is renumbered). 中文版《动手学深度学习》（第 2 版，zh.d2l.ai）章节号不同：§10.6–10.8 对应 §9.6–9.8，第 11 章对应第 10 章“注意力机制”。
- [D6] D. Jurafsky, J. H. Martin, *Speech and Language Processing*, 3rd ed. draft (chapter numbers vary between drafts).

**Statistics & information theory**
- [S1] T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009.
- [S2] G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed., Springer, 2021.
- [S3] C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006.
- [S4] T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006.
- [S5] G. Peyré, M. Cuturi, *Computational Optimal Transport*, Now Publishers, 2019.

**Adsorption & simulation**
- [A1] P. Atkins, J. de Paula, *Physical Chemistry* (any recent edition; adsorption is in the chapter on processes at solid surfaces).
- [A2] F. Rouquerol, J. Rouquerol, K. S. W. Sing, P. Llewellyn, G. Maurin, *Adsorption by Powders and Porous Solids*, 2nd ed., Academic Press, 2014.
- [A3] D. M. Ruthven, *Principles of Adsorption and Adsorption Processes*, Wiley, 1984.
- [A4] D. Frenkel, B. Smit, *Understanding Molecular Simulation*, 2nd ed., Academic Press, 2002.

**中文教材 · Chinese-language textbooks**
- [Z1] 周志华，《机器学习》，清华大学出版社，2016（第 4 章 决策树；第 8 章 集成学习，§8.3 Bagging 与随机森林）。
- [Z2] 天津大学物理化学教研室 编，《物理化学》，高等教育出版社（“界面现象”一章讲吸附与等温线；章号随版本不同）。
- 常用中译本 · Chinese translations: [D5]《动手学深度学习》（章节号与英文版不同，见 [D5] 条目）；[A1]《物理化学》（Atkins）；[A4]《分子模拟：从算法到应用》；[E1]《Rust 程序设计语言》（社区译本）；[E2]《修改代码的艺术》。

**Software engineering**
- [E1] S. Klabnik, C. Nichols, *The Rust Programming Language*, No Starch Press (doc.rust-lang.org/book).
- [E2] M. Feathers, *Working Effectively with Legacy Code*, Prentice Hall, 2004.

**Papers**
- [P0] S. Han, Y. Kang *et al.*, “EGMOF: Efficient Generation of Metal-Organic Frameworks Using a Hybrid Diffusion-Transformer Architecture”, *Nat. Commun.* (2026); arXiv:2511.03122.
- [P1] M. O'Keeffe, M. A. Peskov, S. J. Ramsden, O. M. Yaghi, *Acc. Chem. Res.* **41**, 1782 (2008) — RCSR.
- [P2] M. O'Keeffe, O. M. Yaghi, *Chem. Rev.* **112**, 675 (2012) — deconstructing MOFs into nets.
- [P3] J. P. Janet, H. J. Kulik, *J. Phys. Chem. A* **121**, 8939 (2017) — revised autocorrelations.
- [P4] S. M. Moosavi *et al.*, *Nat. Commun.* **11**, 4068 (2020) — RACs for MOFs.
- [P5] T. F. Willems *et al.*, *Microporous Mesoporous Mater.* **149**, 134 (2012) — Zeo++.
- [P6] S. Lee *et al.*, *ACS Appl. Mater. Interfaces* **13**, 23647 (2021) — PORMAKE.
- [P7] J. Ho, A. Jain, P. Abbeel, NeurIPS 2020 — DDPM.
- [P8] J. Song, C. Meng, S. Ermon, ICLR 2021 — DDIM.
- [P9] A. Nichol, P. Dhariwal, ICML 2021 — improved DDPM, cosine schedule.
- [P10] A. Vaswani *et al.*, NeurIPS 2017 — Transformer.
- [P11] Y. Wu *et al.*, arXiv:1609.08144 (2016) — GNMT, length penalty.
- [P12] D. Weininger, *J. Chem. Inf. Comput. Sci.* **28**, 31 (1988) — SMILES.
- [P13] M. Krenn *et al.*, *Mach. Learn.: Sci. Technol.* **1**, 045024 (2020) — SELFIES.
- [P14] L. Breiman, *Mach. Learn.* **45**, 5 (2001) — random forests.
- [P15] C. Strobl *et al.*, *BMC Bioinformatics* **8**, 25 (2007) — importance bias.
