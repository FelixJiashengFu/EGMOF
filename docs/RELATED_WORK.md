# EGMOF 相关工作与生态

> 本文档把 EGMOF 放进 MOF 生成与逆向设计的全景：相关方法、指标口径、数据库、评测工具、工具链和评价背景，每条都给出出处。核查日期 2026-12-06。
>
> 主 README 讲“EGMOF 是什么、怎么用”，[学习指南](guide/README.md) 讲“为什么”，本文档讲“它和谁比、数据从哪来、数字怎么读”。English: [RELATED_WORK_en.md](RELATED_WORK_en.md)

## 1. 论文、数据与版本

| 项目 | 内容 |
| --- | --- |
| 正式版 | Han, S., Kang, Y., Bae, T. *et al.* EGMOF: efficient generation of metal-organic frameworks using a hybrid diffusion-transformer architecture. *Nat. Commun.* (2026). [10.1038/s41467-026-79640-0](https://doi.org/10.1038/s41467-026-79640-0)。收稿 2026-06-23，接收 2026-10-23，发表 2026-11-28；开放获取，[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| 预印本 | [arXiv:2511.03122](https://arxiv.org/abs/2511.03122)（v1 2025-11-05，v2 2026-04-10，v3 2026-04-19），许可相同 |
| 数据与权重 | [Zenodo 19362907](https://zenodo.org/records/19362907)：各模块的训练数据与检查点、生成 MOF 的名称与性质 |
| 上游代码 | [Yeonghun1675/EGMOF](https://github.com/Yeonghun1675/EGMOF)（MIT） |

两个版本的摘要数字略有差别：arXiv v3 写“94% 有效率、91% 命中率”，正式版写“94% 结构有效率、90% 命中率”，并删去了“较已有方法提升 39%/29%”一句。正文（arXiv v3 第 10 页）的原话是 EGMOF 平均有效率 94%、命中率 91%，“compared with the best previous models, 39% validity and 29% hit rate for the genetic algorithm”。这句话有歧义：按图 3 的曲线读数，遗传算法（GA）的有效率约 63–71%、命中率约 51–84%，五个数据规模的平均约 67% 和 70%，于是 94/67 ≈ +39%、91/70 ≈ +29%。也就是说，39% 和 29% 更像是相对 GA 的相对提升，而不是百分点。这是我按图读数做的推算，论文没有给出算式。

## 2. 相关工作：MOF 的生成与逆向设计

| 方法 | 生成对象 | 出处 | 思路 | 条件化 | 训练数据 | 可对照指标（各自定义） | 代码 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MOFid / MOFkey | 字符串标识（非生成器） | Bucior *et al.* 2019, *Cryst. Growth Des.* 19, 6682, [10.1021/acs.cgd.9b01050](https://doi.org/10.1021/acs.cgd.9b01050) | 把 MOF 拆成节点 SMILES、连接体与拓扑 | — | — | — | [snurr-group/mofid](https://github.com/snurr-group/mofid) |
| hMOF | 枚举库 | Wilmer *et al.* 2012, *Nat. Chem.* 4, 83, [10.1038/nchem.1192](https://doi.org/10.1038/nchem.1192) | 构筑块在拓扑上枚举 | — | 137,953（MOFX-DB） | — | — |
| ToBaCCo | 模板枚举 | Colón, Gómez-Gualdrón & Snurr 2017, *Cryst. Growth Des.* 17, 5801, [10.1021/acs.cgd.7b00848](https://doi.org/10.1021/acs.cgd.7b00848) | 拓扑模板加构筑块自动组装 | 固定拓扑 | 13,512 | — | [tobacco_3.0](https://github.com/tobacco-mofs/tobacco_3.0) |
| SmVAE | 构筑块级字符串 | Yao *et al.* 2021, *Nat. Mach. Intell.* 3, 76 | 超分子 VAE，节点、边、拓扑两段编解码 | 潜空间加性质预测器（CO₂） | RFcode 库（规模未核实） | 61.5% 化学有效（相容性检查） | — |
| ChatMOF | MOFid 字符串 | Kang & Kim 2024, *Nat. Commun.* 15, 4705, [10.1038/s41467-024-48998-4](https://doi.org/10.1038/s41467-024-48998-4) | LLM 智能体加工具箱与评估器 | 自然语言 | CoRE MOF、QMOF | 87.5% 任务准确率（LLM 评判） | [yeonghun1675/chatmof](https://github.com/yeonghun1675/chatmof) |
| MOFDiff | 粗粒度 3D 图 | Fu, Xie, Rosen, Jaakkola & Smith, ICLR 2024, [arXiv:2310.10732](https://arxiv.org/abs/2310.10732) | 构筑块坐标与身份的 SE(3) 等变扩散 | 潜空间梯度优化（CO₂ 工作容量） | BW-DB ~325,000 | 约 30% 新颖且化学有效（综述口径） | [microsoft/MOFDiff](https://github.com/microsoft/MOFDiff) |
| MOFFlow / MOFFlow-2 | 结构预测 / 构筑块加 3D 框架 | Kim *et al.*, NeurIPS 2024, [arXiv:2410.17270](https://arxiv.org/abs/2410.17270)；NeurIPS 2025, [arXiv:2505.17914](https://arxiv.org/abs/2505.17914) | 黎曼流匹配（刚体 SE(3) 与晶格）；二代加自回归 SMILES | 给定构筑块 / 无条件 | — | 匹配率、RMSD（非有效率） | [nayoung10/MOFFlow](https://github.com/nayoung10/MOFFlow) |
| MOFFUSION | 全原子（经 SDF 解码） | Park, Lee & Kim, *Nat. Commun.* 16, 34 (2025), [10.1038/s41467-024-55390-9](https://doi.org/10.1038/s41467-024-55390-9) | VQ-VAE 加 3D U-Net 的体素潜扩散 | 无分类器引导：数值、类别、文本 | “数千” | 81.7% 结构有效率（自有定义） | [parkjunkil/MOFFUSION](https://github.com/parkjunkil/MOFFUSION) |
| GHP-MOFassemble | 连接体到 MOF | Park *et al.* 2024, *Commun. Chem.*, [10.1038/s42004-023-01090-2](https://doi.org/10.1038/s42004-023-01090-2) | DiffLinker 微调加规则组装 | 高性能 MOF 的片段；按 CO₂ 筛选 | 540 片段 → 12,305 连接体 → ~120,000 MOF | 无可比有效率 | — |
| DiffLinker | 连接体 | Igashov *et al.* 2024, *Nat. Mach. Intell.* 6, 417, [10.1038/s42256-024-00815-9](https://doi.org/10.1038/s42256-024-00815-9) | E(3) 等变条件扩散 | 输入片段点云 | — | — | [igashov/DiffLinker](https://github.com/igashov/DiffLinker) |
| BBA MOF Diffusion | 全原子构筑块加拓扑 | Duan, Nandy *et al.* 2025, [arXiv:2505.08531](https://arxiv.org/abs/2505.08531) | 面向对象的 SE(3) 等变扩散 | 内置拓扑条件 | CoRE MOF | 几何有效率与新颖性高（摘要未给百分比） | — |
| MOFGen | 组成到结构 | Inizan *et al.* 2025, [arXiv:2504.14110](https://arxiv.org/abs/2504.14110)；*Nat. Comput. Sci.* 2026, [10.1038/s43588-026-01058-x](https://doi.org/10.1038/s43588-026-01058-x) | 多智能体：LLM 提组成，扩散建结构，量子化学筛选 | 组成加可合成性规则 | 全部实验 MOF 与计算库 | 合成出 5 个 MOF | [tjaffrel/mofgen](https://github.com/tjaffrel/mofgen) |
| MOFA | 连接体加流程 | Yan *et al.* 2025, [arXiv:2501.10651](https://arxiv.org/abs/2501.10651) | MOFLinker、自动组装、高通量筛选与在线重训 | CO₂ 吸附奖励 | hMOF（137,652） | 前 10% 的 CO₂ 吸附量 | — |
| MOFGPT | MOFid 字符串 | Badrinarayanan *et al.* 2025, *J. Chem. Inf. Model.* 65, 9049, [10.1021/acs.jcim.5c01625](https://doi.org/10.1021/acs.jcim.5c01625) | GPT 式语言模型加强化学习 | 性质奖励 | hMOF 与 CoRE 派生 | 未核实 | [srivathsanb14/MOFGPT](https://github.com/srivathsanb14/MOFGPT) |
| Mofasa | 全原子 | Šimkus *et al.* 2025-12, [arXiv:2512.01756](https://arxiv.org/abs/2512.01756) | 全原子潜扩散（坐标、原子类型、晶格） | 无条件 | QMOF | 52.9% 有效率（QMOF，MOFChecker） | — |
| AtomMOF | 全原子（含吸附质） | Kim *et al.* 2026, [arXiv:2602.07351](https://arxiv.org/abs/2602.07351) | 全原子扩散 Transformer | 构筑块图加吸附质 | BW-DB | 匹配率 +35%、RMSD −32.6% | [nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF) |
| PRO-MOF | 粗粒度加 3D | Liu, Fei & Huang, ICLR 2026 | 分层强化学习：高层选构筑块，低层用流匹配组装 | CO₂ 工作容量、孔径 | — | 成功率（对照扩散与 GA） | — |
| LEGO-MOF | 连接体潜空间加框架 | [arXiv:2604.13520](https://arxiv.org/abs/2604.13520) | SE(3) 等变 LinkerVAE 加潜扩散与刚体组装 | 目标驱动的潜空间操作 | — | 连接体有效性指标 | — |
| LEMO Agent | MOFid 字符串 | Hu *et al.* 2026-07, [arXiv:2607.10559](https://arxiv.org/abs/2607.10559) | LLM 智能体：生成、校验、评估、记忆 | CH₄/N₂、CO₂/N₂ 分离 | CoRE、QMOF | 高性能候选的富集度 | — |
| GLASS | 全原子 | [arXiv:2609.37158](https://arxiv.org/abs/2609.37158) | 置换不变的全局潜变量加槽位解码与流匹配 | 无条件 | QMOF150 | 接近训练数据的原始结构有效率 | — |
| AnchorPose | 介观位姿 | [arXiv:2610.05843](https://arxiv.org/abs/2610.05843) | 贝叶斯流网络 | 结构预测条件 | AtomMOF 基准（199,406 训练） | 匹配率 | — |
| CoFi-MOF | SDF 潜空间加框架 | [arXiv:2611.35743](https://arxiv.org/abs/2611.35743) | 孔径条件的周期性 U-DiT 加拓扑实现与连接体编辑 | 孔径 | 混合语料 | 未核实 | — |
| MOFreinforce | SELFIES 连接体加拓扑 | Kang 组 2023 | 强化学习加 PORMAKE 组装 | CO₂ 吸附热、选择性 | ~650,000 PORMAKE MOF | 预测器给出的成功率 | [hspark1212/MOFreinforce](https://github.com/hspark1212/MOFreinforce) |
| SymmCD（非 MOF 专用） | 无机晶体 | Levy *et al.*, ICLR 2025, [arXiv:2502.03638](https://arxiv.org/abs/2502.03638) | 保持对称性的晶体扩散 | 无条件 | MP-20 | 晶体有效率 | [sibasmarak/SymmCD](https://github.com/sibasmarak/SymmCD) |
| MatInvent（非 MOF 专用） | 无机晶体 | Chen, Guo, Fako & Schwaller 2026, *Nat. Mach. Intell.* 8, 1812, [10.1038/s42256-026-01334-5](https://doi.org/10.1038/s42256-026-01334-5) | 用强化学习微调扩散模型 | 性质奖励 | — | 带隙候选 43 对 11（MatterGen） | Zenodo 检查点 |

读完这张表，有三点值得记住。

第一，路线大致分三条：字符串或构筑块序列（SmVAE、ChatMOF、MOFGPT、MOFreinforce、LEMO Agent，以及 EGMOF）；粗粒度或体素的 3D 生成（MOFDiff、MOFFUSION、PRO-MOF、MOFFlow-2）；全原子（BBA、Mofasa、AtomMOF、GLASS、CoFi-MOF，连接体层面还有 DiffLinker）。EGMOF 属于第一条，但把“性质到描述符”单独交给一个扩散模型，所以换性质时只重训 `Prop2Desc`。

第二，EGMOF 的对照范围有限。正文只比较了 MOFDiff、MOFFUSION 和基于 MOFNET 的遗传算法；BBA、Mofasa、PRO-MOF、MOFGen、MOFGPT、LEGO-MOF、LEMO Agent 都不在对照里。读“state-of-the-art”之类的表述时，要把范围限定在这三个基线。

第三，实验合成是另一条线。BBA 和 MOFGen 都报告了合成出新 MOF，EGMOF 没有。MOFFUSION 是性质条件生成里最接近的先例（数值、类别、文本三种条件，81.7% 有效率）；EGMOF 的差异在小数据（1,000 条）与 29 个性质任务的广度，而不是绝对有效率。

## 3. 指标口径

| 指标 | 出处 | 定义 |
| --- | --- | --- |
| EGMOF 结构有效率 | 论文正文 | 能被 PORMAKE 组装且几何优化成功的比例 |
| EGMOF 命中率（ε = 1σ） | 论文正文 | 预测性质落在目标 ±1σ 内的比例，σ 取训练集目标性质的标准差 |
| MOFDiff 有效率 | [arXiv:2310.10732](https://arxiv.org/abs/2310.10732) | 连接点匹配、力场松弛收敛、MOFChecker 通过三项都满足；另有 Match 与 VNU |
| 新颖性 / 唯一性 | [10.1021/acs.cgd.9b01050](https://doi.org/10.1021/acs.cgd.9b01050) | MOFid 不在训练集里即新颖；按 MOFid 去重即唯一 |
| MOFFUSION 81.7% | [10.1038/s41467-024-55390-9](https://doi.org/10.1038/s41467-024-55390-9) | 该文自有的“结构有效率” |
| ChatMOF 87.5% | [10.1038/s41467-024-48998-4](https://doi.org/10.1038/s41467-024-48998-4) | LLM 评判的任务准确率 |
| SmVAE 61.5% | *Nat. Mach. Intell.* 3, 76 (2021) | 构筑块相容性检查 |
| Mofasa 52.9% | [arXiv:2512.01756](https://arxiv.org/abs/2512.01756) | MOFChecker 判定 |

这些数字不能直接排成一张“谁更高”的表。EGMOF 的有效率只要求“能组装并优化”，不含 MOFChecker 或 MOSAEC 的化学检查；论文另外用这两个工具报告了化学与结构有效性。

## 4. 数据库

| 数据集 | 内容 | 规模 | 许可 | 入口 |
| --- | --- | --- | --- | --- |
| CoRE MOF 2019 | 实验 CIF（溶剂处理，ASR/FSR） | 当前 v2.0.1：CR 10,367、NCR 8,714；v1 的 ASR 10,143 是 EGMOF 所用数字 | CC BY 4.0（CSD 来源的 CIF 仍受 CSD 条款约束） | [Zenodo 14184621](https://zenodo.org/records/14184621)；[10.1021/acs.jced.9b00835](https://doi.org/10.1021/acs.jced.9b00835) |
| CoRE MOF 2024 | 实验 CIF（SI、CSD 修改版、CSD 未修改版） | 全库 40,837；SI 子集 8,300 | CC BY 4.0；CSD 子集需 CCDC 账号或许可 | [Zenodo 15055758](https://zenodo.org/records/15055758)；[10.1016/j.matt.2025.102140](https://doi.org/10.1016/j.matt.2025.102140) |
| CoRE MOF 2025 | 实验 CIF（含 2024-01 至 2025-02 的报道） | 全库 43,439；SI 子集 9,256 | CC BY 4.0 | [Zenodo 15621349](https://zenodo.org/records/15621349) |
| QMOF | DFT 弛豫的 MOF 与配位聚合物 | v1 14,204；现称 20,000 以上；EGMOF 用 20,373 | CC BY 4.0 | [Figshare](https://figshare.com/articles/dataset/QMOF_Database/13147324)；[10.1016/j.matt.2021.02.015](https://doi.org/10.1016/j.matt.2021.02.015) |
| hMOF | 理论 MOF | 137,953（MOFX-DB）；EGMOF 写 137,652 | 批量复用许可未核实 | [MOFX-DB](https://mof.tech.northwestern.edu/databases)；[10.1038/nchem.1192](https://doi.org/10.1038/nchem.1192) |
| ToBaCCo | 模板生成的理论 MOF | 13,512（原文）；13,511（MOFX-DB） | 未核实 | [tobacco_3.0](https://github.com/tobacco-mofs/tobacco_3.0)；[10.1021/acs.cgd.7b00848](https://doi.org/10.1021/acs.cgd.7b00848) |
| L2M3 文本挖掘集 | 从 4 万余篇论文抽取的实验合成条件与性质 | 39,476 篇；32 项性质、21 类合成条件 | 代码 MIT；数据条款未核实 | [Yeonghun1675/L2M3](https://github.com/Yeonghun1675/L2M3)；[10.1021/jacs.4c11085](https://doi.org/10.1021/jacs.4c11085) |
| MOFSimplify | 文献挖掘的稳定性标签 | 2,179 条溶剂脱除稳定性、3,132 条热稳定性 | 数据条款未核实 | [Zenodo 5737968](https://zenodo.org/records/5737968)；[10.1038/s41597-022-01181-0](https://doi.org/10.1038/s41597-022-01181-0) |
| MOFX-DB / mofdb | 计算吸附等温线与结构性质 | 160,000 以上 MOF、286 个沸石、7 种吸附质、300 万以上吸附点 | 代码 MIT | [mof.tech.northwestern.edu](https://mof.tech.northwestern.edu)；[10.1021/acs.jced.2c00583](https://doi.org/10.1021/acs.jced.2c00583) |
| PORMAKE 库 | 拓扑与构筑块库；EGMOF 用它生成约 50 万理论 MOF 预训练 `Desc2MOF` | — | MIT | [Sangwon91/PORMAKE](https://github.com/Sangwon91/PORMAKE)；[10.1021/acsami.1c02471](https://doi.org/10.1021/acsami.1c02471) |

EGMOF 的 29 个性质数据集来自五个来源：PORMAKE 2 项（H₂ 77 K、1 bar 吸附，H₂ 扩散系数）；hMOF 16 项（CO₂ 298 K、0.5–2.5 bar；H₂ 77 K、2–100 bar；Kr 与 Xe 273 K、1–10 bar；CH₄ 298 K、0.5–35 bar；N₂ 298 K、0.9 bar）；CoRE MOF 6 项（Ar、N₂、O₂ 吸附，N₂ 与 O₂ 稀扩散，CO₂ Henry 系数）；QMOF 3 项（带隙、导带底、价带顶）；文本挖掘 2 项（实验密度、热稳定性）。同一个数据集在不同来源里规模不同（表中并列的数字），引用时要说明版本。

## 5. 评测工具与基准

| 工具 / 基准 | 作用 | 出处 |
| --- | --- | --- |
| MOFChecker | 重复检测、几何与电荷错误检查、结构修复 | *Digital Discovery* 2025, [10.1039/D5DD00109A](https://doi.org/10.1039/D5DD00109A) |
| MOSAEC | 基于金属氧化态的错误检查；在 14,796 个 CoRE 结构上 96% 标记准确率 | *J. Am. Chem. Soc.* 2025, [10.1021/jacs.5c04914](https://doi.org/10.1021/jacs.5c04914) |
| MOFClassifier | 区分“可直接计算”与“不可计算”的结构 | *J. Am. Chem. Soc.* 2025 |
| Chen & Manz | CoRE MOF 中 CR 与 NCR 的几何与配位检查 | *RSC Adv.* 2020, [10.1039/D0RA02498H](https://doi.org/10.1039/D0RA02498H) |
| SCScore | 合成复杂度评分；EGMOF 要求新构筑块 SCScore < 4 | *J. Chem. Inf. Model.* 2018, [10.1021/acs.jcim.7b00622](https://doi.org/10.1021/acs.jcim.7b00622) |
| LeMat-GenBench | 晶体生成模型的统一评测（稳定、唯一、新颖、有效、多样性、分布对齐、可合成性、效率） | *npj Comput. Mater.* 2026, [10.1038/s41524-026-02342-0](https://doi.org/10.1038/s41524-026-02342-0)；[GitHub](https://github.com/LeMaterial/lemat-genbench) |
| MatBench-Discovery | 热力学稳定性 F1 与发现加速因子 | *Nat. Mach. Intell.* 2025, [10.1038/s42256-025-01055-1](https://doi.org/10.1038/s42256-025-01055-1) |

后两个是无机晶体基准，不是 MOF 专用的条件生成基准。MOF 生成论文目前各自定义指标，EGMOF 的 29 个任务也各自设定目标点（μ 与 μ ± σ）。

## 6. 工具链

| 工具 | 在 EGMOF 中的角色 | 版本（2026-12） | 许可 | 入口 |
| --- | --- | --- | --- | --- |
| pymatgen | CIF 与结构对象 | 2026.10.24 | MIT | [pymatgen.org](https://pymatgen.org/) |
| ASE | 原子模拟环境与文件 I/O | 3.30.0 | LGPL-2.1 | [ase-lib.org](https://ase-lib.org/) |
| Zeo++ | 孔径、可及表面积、孔隙率；仓库调用外部 `zeo` 可执行文件并解析其输出 | 0.3（2017） | BSD 风格 | [zeoplusplus.org](http://www.zeoplusplus.org/) |
| pyzeo | Zeo++ 的 Python 绑定（仓库未直接依赖） | 0.2.0 | Apache-2.0 | [FAIRmat-NFDI/pyzeo](https://github.com/FAIRmat-NFDI/pyzeo) |
| molSimplify | RAC 描述符与金属氧簇识别 | 2.0.0 | GPL-3.0 | [hjkgrp/molSimplify](https://github.com/hjkgrp/molSimplify) |
| RDKit | SELFIES 与 SMILES 解析、3D 构象 | 2026.9.3 | BSD-3-Clause | [rdkit.org](https://www.rdkit.org/) |
| selfies | SELFIES 字符串 | 2.2.0 | Apache-2.0 | [aspuru-guzik-group/selfies](https://github.com/aspuru-guzik-group/selfies) |
| PORMAKE | 拓扑加构筑块到 CIF | 0.2.3 | MIT | [Sangwon91/PORMAKE](https://github.com/Sangwon91/PORMAKE) |
| xTB | 新构筑块的半经验优化；`make_bbs.py` 按需下载 | 6.7.1 | 未核实 | [grimme-lab/xtb](https://github.com/grimme-lab/xtb) |
| PyTorch | 扩散模型与 Transformer | 2.15.0 | BSD-3-Clause | [pytorch.org](https://pytorch.org/) |
| Lightning | 训练循环 | 2.6.6 | Apache-2.0 | [lightning.ai](https://lightning.ai/) |
| Transformers | Transformer 组件 | 5.26.0 | Apache-2.0 | [huggingface.co](https://huggingface.co/docs/transformers/index) |
| scikit-learn | 随机森林性质预测与指标 | 1.9.1 | BSD-3-Clause | [scikit-learn.org](https://scikit-learn.org/) |
| skl2onnx | 随机森林导出为 ONNX | 1.20.0 | Apache-2.0 | [onnx.ai/sklearn-onnx](https://onnx.ai/sklearn-onnx/) |
| ONNX Runtime / ort | `egmof-rs` 的推理运行时（Rust `ort` 2.0.0-rc.10，Windows 用 DirectML） | 1.32.0 | MIT | [onnxruntime.ai](https://onnxruntime.ai/) |
| RASPA2 / RASPA3 | 论文里的 GCMC 模拟；仓库本身不含 GCMC 模块 | 2.0.47 / 3.1.0 | MIT | [iRASPA](https://github.com/iRASPA) |

版本号取自各项目的发布页或 PyPI（2026-12 核查）。

仓库里没有 RASPA 或 GCMC 代码：吸附性质在仓库内由随机森林代理模型评估，RASPA 是论文和外部验证用的“真值”引擎。许可上有几处要注意：molSimplify 是 GPL-3.0，mofid 是 GPL-2.0，OpenBabel 是 GPL-2.0，ASE 是 LGPL-2.1；CCDC 的 CSD 数据（尤其 CSD-Materials）需要付费订阅，ToposPro 是付费软件。仓库以 MIT 发布，调用这些工具不改变仓库代码的许可，但分发包含它们的二进制产物时会带上 copyleft 义务。拓扑分析方面可用的有 RCSR（约 3,100 个命名周期网络）、CrystalNets.jl（1.2.0，MIT）、Systre（随 Gavrog 发布，2019 年后未更新）和 TopCryst（免费网页服务）。

## 7. 评价背景：储氢目标、容量定义与模拟

美国能源部（DOE）的车载储氢目标针对轻型车，按整套系统、可用容量计：

| 目标年份 | 质量容量（wt% H₂） | 体积容量（g H₂/L） |
| --- | --- | --- |
| 2020 | 4.5（1.5 kWh/kg） | 30（1.0 kWh/L） |
| 2025 | 5.5（1.8 kWh/kg） | 40（1.3 kWh/L） |
| 终极（约 2050） | 6.5（2.2 kWh/kg） | 50（1.7 kWh/L） |

来源：[DOE Technical Targets for Onboard Hydrogen Storage for Light-Duty Vehicles](https://www.energy.gov/cmei/fuels/doe-technical-targets-onboard-hydrogen-storage-light-duty-vehicles)（页面标注最后更新 2019-12-26）。

这些数值包含储罐、阀门、管路、保温和所有附件，并且要在寿命末期满足。2017 年修订时把终极目标从 7.5 wt% 与 70 g/L 下调，旧表仍在流传。EGMOF 报告的 77 K、5 bar 体积吸附量（g/L）是材料级数值，不能直接与上表对照；论文自己说明这个条件对应车载储氢的工作容量区间（5–100 bar）。

容量的几种定义要分清：excess（表面过量，仪器直接测得）、absolute（过量加上吸附相体积内的气体）、total（含孔体积内的全部气体）、usable 或 working（充装态与放出态之间可放出的量，吸附剂常用 100 bar 充、5 bar 放）。DOE 目标指的是系统级的 usable 容量。来源：Roy & Kondo, *Sci. Technol. Adv. Mater.* 27(1), 2722037 (2026)，[PMC13757822](https://pmc.ncbi.nlm.nih.gov/articles/PMC13757822/)。

GCMC 是 MOF 吸附模拟的常规做法，事实上的标准程序是 RASPA。骨架的 Lennard-Jones 参数常用 UFF 或 DREIDING，H₂ 常用伪 Feynman–Hibbs 修正。已知局限包括：电荷分配是主要的不确定性来源，对开放金属位点的描述较差，骨架柔性常被忽略。来源：Rahbari *et al.*, *Chem. Rev.* 125, 11878 (2025)，[PMC12746421](https://pmc.ncbi.nlm.nih.gov/articles/PMC12746421/)；*Energy Environ. Sci.* 2023, [d3ee00858d](https://pubs.rsc.org/en/content/articlehtml/2023/ee/d3ee00858d)。

MOF 逆向设计论文常用的其他应用指标：CO₂ 工作容量（烟气 CO₂/N₂ = 0.15/0.85，298 K、1 bar；常见门槛是 >2 mmol/g 且 CO₂/N₂ 选择性 >50，对照 13X 分子筛）、大气集水（MOF-801）、CH₄ 吸附（35 或 65 bar 充、5 bar 放）。可合成性方面，MOFSimplify 给出 0–1 的稳定性分数，EGMOF 要求新构筑块 SCScore < 4；综述指出“可合成性”目前没有公认定义（[10.1038/s41467-025-59952-3](https://doi.org/10.1038/s41467-025-59952-3)）。

## 8. 延伸阅读

- Duan, C. *et al.* The rise of generative AI for metal-organic framework design and synthesis. *Matter* 9(5), 102748 (2026). [10.1016/j.matt.2026.102748](https://doi.org/10.1016/j.matt.2026.102748)；[arXiv:2508.13197](https://arxiv.org/abs/2508.13197)
- Machine learning to design metal–organic frameworks: progress and challenges from a data efficiency perspective. *Mater. Horiz.* 13, 1694–1715 (2026). [10.1039/D5MH01467K](https://doi.org/10.1039/D5MH01467K)
- Xie *et al.* *Digital Discovery* (2025). [10.1039/D5DD00221D](https://doi.org/10.1039/D5DD00221D)（按方法列出训练集规模与指标）
- Cleeton, C. & Sarkisov, L. *Nat. Commun.* 16, 4806 (2025). [10.1038/s41467-025-59952-3](https://doi.org/10.1038/s41467-025-59952-3)（有效率与唯一性指标的局限，以及可合成性问题）
- Moosavi, S. M. *et al.* *Nat. Commun.* 11, 4068 (2020). [10.1038/s41467-020-17701-0](https://doi.org/10.1038/s41467-020-17701-0)（RACs 与 MOF 描述符）
- Roy & Kondo, Counting hydrogen in porous adsorbents. *Sci. Technol. Adv. Mater.* 27(1), 2722037 (2026). [PMC13757822](https://pmc.ncbi.nlm.nih.gov/articles/PMC13757822/)
- Rahbari *et al.*, Molecular Simulation of Hydrogen Systems. *Chem. Rev.* 125, 11878 (2025). [PMC12746421](https://pmc.ncbi.nlm.nih.gov/articles/PMC12746421/)
