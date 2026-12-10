# 第 1 章 · MOF：带语法的乐高

> English: [../en/01-mof-chemistry.md](../en/01-mof-chemistry.md) · 目录：[../README.md](../README.md)

**读完本章你能做到**

1. 看懂 EGMOF 输出的名字，比如 `pcu+N123+E10`，说出它描述的是什么晶体。
2. 解释为什么 EGMOF 能把一个三维晶体当成一句*短句子*，而不是几千个原子。
3. 手工判断一个生成的“配方”在化学上是否自洽（也就是 `is_valid` 检查的配位数规则）。

---

## 1.1 什么是金属有机框架

金属有机框架（MOF）是由两类零件搭成的晶体：

| 零件 | 化学本质 | 典型例子 |
| --- | --- | --- |
| **无机节点**（次级构筑单元，SBU） | 金属离子或金属–氧簇，向外伸出固定数目的连接点 | MOF-5 中的 Zn₄O(CO₂)₆ 八面体（6 个连接点） |
| **有机连接体**（linker） | 带两个或多个配位基团的刚性有机分子 | 对苯二甲酸根（2 个连接点） |

节点和连接体靠配位键连接，在三维空间周期性重复，得到内比表面积可达每克几千平方米的多孔骨架。这就是 MOF 被用于储气（H₂、CH₄）、分离（CO₂/N₂、Xe/Kr）和催化的原因。

> 📖 **教材对应**：用*有方向的*构筑单元搭晶体，正是**网格化学**（reticular chemistry）的核心思想。见 Yaghi、Kalmutzki、Diercks《Introduction to Reticular Chemistry》（Wiley-VCH, 2019）讲次级构筑单元和拓扑的章节。金属中心的配位数与几何构型，任何一本无机化学教材都有，例如 Housecroft & Sharpe《Inorganic Chemistry》中 d 区配合物的章节。

## 1.2 拓扑：设计蓝图

把 MOF 简化到“哪个零件连着哪个零件”，就得到一张**网**（net）：顶点是节点，边是连接体。化学家用三字母的 **RCSR 符号**给网命名：

| 符号 | 顶点连接数 | 著名 MOF |
| --- | --- | --- |
| `pcu` | 6 连接，简单立方 | MOF-5 / IRMOF 系列 |
| `dia` | 4 连接，金刚石型 | 许多四面体 Zn/Cu MOF |
| `srs` | 3 连接，手性 | SrSi₂ 网 |
| `acs` | 6 连接，三棱柱 | MIL-88 家族 |

拓扑规定了蓝图中每个*槽位*上的零件必须有几个连接点，这个数就是该槽位的**配位数（CN）**。

EGMOF 的词表里有 **1,286 种拓扑**（`src/egmof/desc2mof/data/topology.txt`）。每种拓扑的节点槽位 CN 和边槽位个数存在 `mof_topo_cn_dict.pkl` 里，可以自己看：

```python
import pickle
t = pickle.load(open("src/egmof/desc2mof/data/mof_topo_cn_dict.pkl", "rb"))
print(t["pcu"])   # (array([6]), 1)  -> 一个 6 连接节点槽位，一个边槽位
print(t["srs"])   # (array([3]), 1)  -> 一个 3 连接节点槽位，一个边槽位
```

边总是连接两个节点，所以每个边槽位的 CN 都是 2。一个拓扑要求的 CN 列表就是

```
expected_cns = node_cns + [2] * edge_count        # 例如 pcu -> [6, 2]
```

这一行（来自 `src/egmof/desc2mof/utils.py` 的 `is_valid`，以及 Rust 端 `metadata.json` 里的 `topo_cn_dict`）就是 EGMOF 检查的全部化学“语法”。

> 📖 **教材对应**：O'Keeffe、Peskov、Ramsden、Yaghi，RCSR 数据库与晶体网络符号，*Acc. Chem. Res.* **41**, 1782 (2008)；O'Keeffe & Yaghi，把 MOF 晶体结构拆解成底层网络，*Chem. Rev.* **112**, 675 (2012)。Batten、Neville、Turner《Coordination Polymers: Design, Analysis and Application》（RSC, 2009）有一整章入门级的网络拓扑介绍。

## 1.3 PORMAKE：从配方到晶体

[PORMAKE](https://github.com/Sangwon91/PORMAKE)（Lee 等，*ACS Appl. Mater. Interfaces* 2021）用三样东西组装三维晶体：

1. 一个拓扑（`pcu`）；
2. 每个节点槽位一个构筑块（`N123`，库里的 6 连接金属簇）；
3. 每个边槽位一个构筑块（`E10`，2 连接的有机连接体）。

于是 MOF 的名字就是 `拓扑+节点+边`，例如 **`pcu+N123+E10`**。EGMOF 的数据集是约 50 万个这样生成的假想 MOF，所以 MOF *就是*这样一个名字，生成 MOF 就是生成名字。`src/egmof/builder/build_MOFs.py` 再把名字变回 `.cif` 文件。

## 1.4 把名字写成 token 句子

Desc2MOF 不直接写名字，而是写 **token**（`src/egmof/desc2mof/dataset.py` 的 `bb2tkn`）：

```text
[SOS]  pcu  [CN_6] N123 [SEP]  [CN_2] [H] [C] [=C] … [#CH0] [Lr] [SEP]  [EOS]
        │    └─ 节点槽位 ──┘    └──── 边槽位：E10 写成 48 个 SELFIES token ────┘
       拓扑
```

每个构筑块前面是它的 CN token，后面用 `[SEP]` 收尾。534 个金属节点（如 `N123`）和 `metal_edge.txt` 中的 20 个边标识符分别编码为单个 token。列表中有一个特殊值 `E0`，代表直接连接两端，组装器为该边传入 `None`。所有有机构筑块都用 SELFIES 字符串（第 4 章）逐原子写出来：`bb2selfies.pkl` 里的 156 个库内边和 92 个有机库内节点（`E10` 也在其中），以及模型新发明的任何配体。接到框架上的原子用假原子 `[Lr]`（铹，真实配体里永远不会出现）标记，所以 SELFIES 构筑块的“CN”就是其中 `[Lr]` 的个数。这些字符串很长：`bb2selfies.pkl` 全部 248 条的中位数是 **44 个 SELFIES token**，最长的（有机节点 `N704`）有 **298 个**；只看 156 个二连接的边连接体（`E*`），中位数 **36**、最长 92；92 个多连接的有机节点（`N*`，各带 3–8 个 `[Lr]`）更长。记住这些数，它们解释了我们在 Rust 引擎里修掉的一个真实 bug（第 7 章）。

## 1.5 有效性规则：手算一遍

`is_valid` 接受一个 token 句子，当且仅当：

1. 非空，且第一个 token 是已知拓扑；
2. 按 `[SEP]` 切开、去掉 CN token 后，片段数等于 `len(expected_cns)`；
3. 每个**单 token** 片段都是库内构筑块，且其 CN 等于槽位 CN；
4. 每个**多 token**（SELFIES）片段恰好含 CN 个 `[Lr]`，并且经得起 SELFIES 往返：`encoder(decoder(s)) == s`。

**例子**：拓扑 `pcu` 要求 `[6, 2]`。

| 候选 | 结论 | 原因 |
| --- | --- | --- |
| `pcu [CN_6] N123 [SEP] [CN_2] E0 [SEP]` | ✅ 有效 | `N123` 匹配六连接节点，`E0` 匹配二连接边槽 |
| `pcu [CN_6] N123 [SEP]` | ❌ | 只有 1 个片段，需要 2 个 |
| `pcu [CN_6] E0 [SEP] [CN_2] N123 [SEP]` | ❌ | 节点槽要 CN 6，`E0` 对应二连接边槽（先节点后边） |
| `pcu [CN_6] N123 [SEP] [CN_2] [C][=C][Lr] [SEP]` | ❌ | SELFIES 边只有 1 个 `[Lr]`，需要 2 个 |

用 Rust 命令行可以复现这些判定，它打印的失败原因与 Python 的 `log_list` 一字不差：

```bash
egmof-rs validate --models-dir models --input my_tokens.json
```

（`my_tokens.json` 里是若干个 token id 列表。像 Rust 的束一样，每个列表以 `[SOS]` = 1 开头；Python `generate_beam` 的输出已经去掉了 `[SOS]`，需要自己在开头补上 1。）

示例 CIF 把这种直接连接逐边标为 `None`。同一个结构还可以用来区分拓扑连接数和铜原子的化学配位数。[晶胞算例](../structure-and-adsorption.md) · [组装代码](../../../src/egmof/builder/build_MOFs.py)

## 1.6 这种表示妙在哪（以及它做不到什么）

* **有效性几乎白送**：直接生成三维结构要学会键长、键角和周期性；生成名字只需满足上面的 CN 规则，几何交给 PORMAKE。
* **词表小**：1,885 个 token 描述 10⁵–10⁶ 个 MOF。
* **局限**：只有能写成*一个拓扑 + PORMAKE 式构筑块*的 MOF 才存在于这个世界里；穿插、缺陷、无序、柔性框架都看不见。通过 `is_valid` 的配方在组装时仍可能几何失败（`builder/build_MOFs.py` 和 `egmof.py` 里的原子数上限、无金属（`COF`）检查和 4.5 Å 最短晶胞边长能拦下一部分）。

## 习题

1. 用 `mof_topo_cn_dict.pkl` 找三个 `expected_cns` 长度为 4 的拓扑。这样的 MOF 需要几个构筑块？
2. 为什么 EGMOF 把节点片段放在边片段前面？如果模型反过来输出，`is_valid` 哪里会出错？
3. 数一数 `E1` 的 SELFIES（`bb2selfies.pkl`）里有几个 `[Lr]`。它能当边用吗？
4. *（化学）* MOF-5 通常被描述为 `pcu`。哪部分是 6 连接节点，哪部分是边？

<details><summary>提示</summary>

1. `[k for k, v in t.items() if len(v[0]) + int(v[1]) == 4][:3]`；四个（两个节点两个边，或三个节点一个边……）。
2. `expected_cns` 按“先节点 CN、后边 CN”构造，并逐位置比较。
3. 两个 `[Lr]`，CN 为 2，可以当边。
4. Zn₄O(CO₂)₆ 簇是 6 连接节点；对苯二甲酸根是边。
</details>
