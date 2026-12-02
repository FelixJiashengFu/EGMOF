# 第 2 章 · 183 个数代表一个晶体

> English: [../en/02-descriptors.md](../en/02-descriptors.md) · 目录：[../README.md](../README.md)

**目标**

1. 手算一个修正自相关描述符（RAC），说出它衡量的是什么。
2. 从物理上解释 7 个 Zeo++ 孔道描述符。
3. 理解*标准化*（z 分数）和那个不起眼的 `eps = 1e-6` 为什么要紧，包括标准差恰好为 0 的 27 列。

EGMOF 从不让神经网络看原子。每个 MOF 都被概括成一个固定顺序的 **183 维描述符向量**（`src/egmof/desc2mof/data/feature_name.txt`）：**176 个 RAC** 编码化学信息，**7 个 Zeo++ 特征**编码孔道几何。这个向量是性质模型（第 3 章）和结构模型（第 4 章）之间的“中间语”。

---

## 2.1 分子图上的自相关

把晶体看成一张图：原子是顶点，化学键是边，`d_ij` 是原子 `i` 与 `j` 之间最短路径上的键数。给每个原子一个标量性质 `p_i`（电负性、核电荷……）。经典的 **Moreau–Broto 自相关**在深度 `d` 上定义为

```
P_d = Σ_i Σ_j  p_i · p_j · δ(d_ij, d)
```

也就是“把所有恰好相隔 `d` 根键的原子对的性质乘积加起来”。深度 0 是每个原子和自己，深度 1 是成键原子对，以此类推。

**修正**自相关（Janet & Kulik, *J. Phys. Chem. A* **121**, 8939 (2017)）做了两处改动，更适合过渡金属化学：

* 外层求和只在一个**起始范围** `S` 上进行（比如金属中心），让描述符聚焦在化学上重要的部分；
* 增加**差值**版本，衡量反差而不是乘积：

```
P_d(S, p) = Σ_{i∈S} Σ_{j}  p_i · p_j      · δ(d_ij, d)
D_d(S, p) = Σ_{i∈S} Σ_{j} (p_i − p_j)    · δ(d_ij, d)
```

（对 MOF，molSimplify 会把 `mc` 的求和除以金属原子数，其他范围则在配体或 SBU 上取平均。所以 `mc-I-0-all` 对每个 MOF 都恰好是 1，见 §2.4。）

### 手算例子

取片段 Zn–O–C，鲍林电负性 χ(Zn) = 1.65、χ(O) = 3.44、χ(C) = 2.55，起始范围 S = {Zn}：

| 深度 `d` | 原子对 `(i∈S, j)` | `P_d(S, χ)` | `D_d(S, χ)` |
| --- | --- | --- | --- |
| 0 | (Zn, Zn) | 1.65² = **2.72** | 1.65 − 1.65 = **0** |
| 1 | (Zn, O) | 1.65 × 3.44 = **5.68** | 1.65 − 3.44 = **−1.79** |
| 2 | (Zn, C) | 1.65 × 2.55 = **4.21** | 1.65 − 2.55 = **−0.90** |

两点体会：(i) `D_0` 对任何分子都恒为 0，不携带信息；(ii) 负的 `D_1` 说的是“金属连着一个电负性大得多的原子”，翻译成化学语言就是“Zn 与氧配位”。

```python
# 自己验证（纯 Python）
chi = {"Zn": 1.65, "O": 3.44, "C": 2.55}
path = ["Zn", "O", "C"]               # d(Zn, path[k]) = k
P = [chi["Zn"] * chi[a] for a in path]
D = [chi["Zn"] - chi[a] for a in path]
print([round(x, 2) for x in P], [round(x, 2) for x in D])
```

> 📖 **教材对应**：自相关描述符见 Todeschini & Consonni《Molecular Descriptors for Chemoinformatics》（Wiley-VCH, 2009）“autocorrelation descriptors”词条；Leach & Gillet《An Introduction to Chemoinformatics》（Springer, 2007 修订版）**第 3 章 “Molecular Descriptors”**；Gasteiger & Engel 编《Chemoinformatics: A Textbook》（Wiley-VCH, 2003）中计算结构描述符的章节。MOF 专用 RAC：Moosavi 等，*Nat. Commun.* **11**, 4068 (2020)。

## 2.2 EGMOF 里的 176 个 RAC

列名格式为 `{范围}-{性质}-{深度}-all`，例如 `mc-chi-1-all`、`D_lc-Z-2-all`；只有 20 个配体列是 `f-lig-{性质}-{深度}`（如 `f-lig-chi-0`），没有 `-all` 后缀：

| 范围前缀 | 含义 | 乘积 / 差值 | 性质 | 深度 | 个数 |
| --- | --- | --- | --- | --- | --- |
| `f-*-all` | 整个金属 SBU（在每个 SBU 图上算全范围 RAC，再对 SBU 取平均；即 molSimplify 的 `f-sbu-*`） | P | χ, Z, I, T, S | 0–3 | 20 |
| `mc`, `D_mc` | 金属中心 | P + D | χ, Z, I, T, S | 0–3 | 40 |
| `f-lig-*` | 整个配体（对配体取平均；即 molSimplify 的 `f-link-*`） | P | χ, Z, I, T, S | 0–3 | 20 |
| `lc`, `D_lc` | 与金属成键的配体原子 | P + D | χ, Z, I, T, S, α | 0–3 | 48 |
| `func`, `D_func` | 官能团 | P + D | χ, Z, I, T, S, α | 0–3 | 48 |

性质：χ 电负性，Z 核电荷，I 恒等（`p = 1`，此时 `P_d` 就是数原子对），T 拓扑（原子的配位数），S 共价半径，α 极化率。20 + 40 + 20 + 48 + 48 = 176。它们由 `src/egmof/descriptors/get_all_descriptors.py` 调用 `molSimplify` 计算。

## 2.3 7 个孔道描述符（Zeo++）

Zeo++（Willems 等，*Microporous Mesoporous Mater.* **149**, 134 (2012)）用半径 1.2 Å 的球形探针做蒙特卡洛采样，算出 `sa` 和 `vf`（`-sa` / `-vol 1.2 1.2 N`）；`cv` 和 `density` 直接由晶胞得到；`di`、`df`、`dif` 来自孔道空间的 Voronoi 网络（`-res`，不用探针）：

| 列 | 含义 | 化学家为什么关心 |
| --- | --- | --- |
| `sa` | 体积可及比表面积（m² cm⁻³，Zeo++ 的 `ASA_m^2/cm^3`） | 表面越多，吸附位点越多 |
| `cv` | 晶胞体积（Å³） | 其他量的归一化基准 |
| `density` | 晶体密度（g cm⁻³） | 质量吸附量 ↔ 体积吸附量的换算 |
| `vf` | 空隙率 | 晶体有多“空” |
| `di` | 最大内含球直径（Å） | 最大空腔的尺寸 |
| `df` | 最大自由球直径（Å） | 能*穿过*孔道扩散的最大分子 |
| `dif` | 沿自由路径的最大内含球（Å） | 这条路径上的空腔尺寸 |

**单位也是描述符的一部分。** Zeo++ 在同一行里用三种单位打印表面积（每个晶胞的 `ASA_A^2`、`ASA_m^2/cm^3`、`ASA_m^2/g`）。训练数据用的是 m² cm⁻³：`mean_all.csv` 里 `sa` 是 1769 ± 783，是一个强度量；如果是每个晶胞的面积，它的离散程度应当和 `cv`（20568 ± 20991 Å³）差不多。在本指南配套的 PR 之前，`get_all_descriptors.py` 存的是每个晶胞的值，差了一个因子 `cv / 10⁴ Å³`，而且每个晶胞都不一样。从新的 CIF 算出的描述符（比如用自己的数据训练 Prop2Desc 时）就会以错误的单位进入模型。

对 77 K、5 bar 下的体积 H₂ 吸附量（g/L），论文 Fig. 5c 显示 `vf` 和 `sa` 是扩散模型移动得最多的描述符（Region 1：特征重要性高、EMD 也高）。Fig. 5a 给出了方向，而且和很多人的直觉相反：目标值越高，生成的空隙率越*低*（中位数 10 g/L 时约 0.73，20 g/L 约 0.49，30 g/L 约 0.28）。体积吸附量数的是每升晶体里的分子数，所以模型走向更致密、孔更小的骨架，而不是最空的那些。

> 📖 **教材对应**：孔径与比表面积的概念见 Rouquerol、Rouquerol、Sing、Llewellyn、Maurin《Adsorption by Powders and Porous Solids》（Academic Press, 第 2 版 2014）中讲比表面积和孔径的章节。

## 2.4 标准化，以及 27 个常数列

描述符的量级差别极大（`cv` 约 10⁴ Å³，`vf` 在 [0, 1]）。送进任何网络之前，每一列都用训练集的均值和标准差做 z 分数：

```
x_scaled = (x − mean) / (std + eps),     eps = 1e-6
```

打开 `src/egmof/desc2mof/data/std_all.csv` 会发现有 **27 列描述符的标准差恰好为 0**：全部深度 0 的差值 RAC（`D_*-*-0-all`，按定义为零，见 §2.1）、全部恒等性质的差值 RAC（`D_*-I-*`，因为 `1 − 1 = 0`），以及 `mc-I-0-all`（因为 §2.1 提到的平均，它恒等于 1）。对这些列，公式变成 `(x − mean) / 1e-6`：只要偏离 10⁻⁶，z 分数就等于 1。由此：

* `eps` 不是装饰。没有它这些列就是 `0/0 = NaN`。
* 任何重写都必须用*同一个*公式。最初的 Rust 引擎把 `std ≈ 0` 换成 1，又丢掉了 `eps`，于是在这 27 列上送给 Desc2MOF 的数和 Python 不同。修复见第 7 章；`egmof-rs/src/metadata.rs` 现在逐行注明每个公式对应 Python 的哪个 scaler。（Python 自己的 scaler 也不对称：`desc2mof.dataset.Scaler.decode` 乘的是不带 `eps` 的 `std`，而 `prop2desc.utils.Scaler.decode` 乘的是 `std + eps`。）

> 📖 **教材对应**：特征缩放为何有助于优化：Goodfellow、Bengio、Courville《Deep Learning》（MIT Press, 2016）**第 8 章 “Optimization for Training Deep Models”**；James 等《An Introduction to Statistical Learning》（第 2 版, 2021）**第 6 章、第 12 章**关于标准化预测变量的讨论。

## 2.5 描述符看不见什么

不同的 MOF 可以有几乎相同的 183 维向量（多对一映射），所以 Desc2MOF 会返回好几条束，再由 MOF2Desc 挑出映射回来最接近的那条（第 5 章）。RAC 基于图，看不见三维构象细节，孔道描述符只能部分弥补。

## 习题

1. 在例子里给碳加一个氢（χ(H) = 2.20），算 `P_3(S={Zn}, χ)` 和 `D_3`。
2. 证明 `P_d(S, I)`（恒等性质）就是到范围 `S` 距离为 `d` 的原子数。八面体金属的 `mc-I-1-all` 是多少？
3. 用 `std_all.csv` 列出零方差列，验证每一列都属于 `D_*-0`、`D_*-I-*` 或 `mc-I-0`。
4. *（数值）* 某个生成的描述符在 `D_mc-chi-0-all` 上比训练均值大 3×10⁻⁶。Python 送给 Desc2MOF 的 z 分数是多少？旧 Rust 代码送的是多少？

<details><summary>答案</summary>

1. `P_3 = 1.65 × 2.20 = 3.63`，`D_3 = 1.65 − 2.20 = −0.55`。
2. `p = 1` 时 `P_d` 就是距离为 `d` 的原子对数；一个金属连六个原子，`mc-I-1-all = 6`。
4. Python：`3e-6 / 1e-6 = 3.0`；旧 Rust：`3e-6 / 1 = 3e-6`。
</details>
