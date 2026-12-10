# 从一个真实晶胞读懂 25 g/L

[English](structure-and-adsorption_en.md) · [学习指南](README.md) · [项目首页](../../README.md)

图 2b 的 EGMOF-Gen5 以 25 g/L 为目标，作者用 GCMC 得到 25.03 g/L。要读懂这个数，需要知道晶胞里数了什么、用什么体积作分母，以及哪一步引入了模型误差。本章用仓库中另一个晶胞 `srs+N298+E0` 演算单位换算，最后再回到图 2 和图 5。[论文 v3](https://arxiv.org/pdf/2511.03122v3) · [示例 CIF](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

## 同一个晶体，两种“配位数”

打开示例 CIF 的前 25 行，8 个节点均采用三连接构筑块 N298。每条边由两个端点共享，所以每个周期晶胞有 $8\times3/2=12$ 条拓扑边。文件依次列出边 8 至 19，全部标作 `None`。名字中的 `E0` 表示这些边上没有另外插入构筑块。这里的“三”回答的是**每个构筑块与多少个相邻构筑块连接**。[CIF 构筑信息](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

翻到同一文件的 `_geom_bond_distance` 表，Cu0 有五条配位键。三个 N 配位原子距 Cu 分别为 2.119、2.025、2.031 Å，两个 Cl 为 2.306、2.465 Å。这次计数回答的是**这个铜原子周围直接连着几个原子**。从晶体图中把整个构筑块收缩成顶点时，内部原子和配位键被折叠了。因而生成器判定一个槽位满足三连接，还需结合原子坐标才能讨论 Cu 的配位几何或某个吸附位点是否暴露。[槽位检查 `is_valid`](../../src/egmof/desc2mof/utils.py) · [周期组装 `name_to_mof`](../../src/egmof/builder/build_MOFs.py)

## 从斜晶胞算出分母

晶胞基矢组成矩阵 $A=[\mathbf a,\mathbf b,\mathbf c]$。边长和夹角组成度量矩阵 $G=A^\mathsf{T}A$，例如 $G_{12}=ab\cos\gamma$。于是 $V=|\det A|=\sqrt{\det G}$。展开得

$$
V=abc\sqrt{1+2\cos\alpha\cos\beta\cos\gamma-\cos^2\alpha-\cos^2\beta-\cos^2\gamma}.
$$

CIF 给出边长 32.021、33.577、23.700 Å 和夹角 115.253°、89.980°、90.143°，算得 **23,046.23 Å³**。直接相乘会得到 25,481.51 Å³，使体积吸附量被低估约 9.6%。此文件采用 P1 对称性，列出的原子构成整个晶胞。按 120 C、96 H、24 N、16 Cl、8 Cu 及常用平均原子量相加，每摩尔晶胞质量为 2,949.824 g。按晶胞质量除以晶胞体积，框架密度为 0.2125 g/cm³。[晶格与原子表](../../src/egmof/builder/examples/cifs/srs+N298+E0.cif)

若 $\langle N\rangle$ 为**平均每晶胞**的氢分子数，$M$ 为 H₂ 摩尔质量，$N_A$ 为阿伏伽德罗常数。每个分子的质量为 $M/N_A$，且 $1$ Å³ 等于 $10^{-27}$ L，故绝对体积负载为

$$
q_V=\frac{\langle N\rangle M}{N_A\,V_{\mathrm{cell}}\,10^{-27}}
\quad(\mathrm{g/L}), \qquad V_{\mathrm{cell}}\ \text{以 Å³ 计}.
$$

对这个晶胞，每个平均占据的 H₂ 分子贡献 0.14526 g/L。假设目标绝对负载为 25.00 g/L，就需要平均 **172.11 个 H₂/晶胞**。这个数是给定几何下的目标换算，该晶体在 77 K、5 bar 能否达到它，需要独立吸附计算。超胞含 $m$ 个原胞时，先将全盒平均粒子数除以 $m$，或直接除以全盒体积。单点的 $q_V$、一高一低两个状态间的可交付容量、相对于体相气体参考的过量吸附各自需要相应的数据和定义。

下列片段只用 Python 标准库，从仓库根目录运行即可核对两个结果。

```python
from math import cos, prod, radians, sqrt
from pathlib import Path

cif = Path("src/egmof/builder/examples/cifs/srs+N298+E0.cif")
fields = dict(line.split() for line in cif.read_text().splitlines()
              if line.startswith(("_cell_length_", "_cell_angle_")))
edges = [float(fields["_cell_length_" + k]) for k in "abc"]
angles = [float(fields["_cell_angle_" + k]) for k in ("alpha", "beta", "gamma")]
u, v, w = (cos(radians(angle)) for angle in angles)
volume = prod(edges) * sqrt(1 + 2*u*v*w - u*u - v*v - w*w)
hydrogen_per_cell = 25.0 * volume * 1e-27 * 6.02214076e23 / 2.016
print(f"{volume:.2f} Å³, {hydrogen_per_cell:.2f} H₂/cell")
```

## 从孔几何到巨正则平均

对于同一晶体，`vf` 是指定探针可及的体积分数，`sa` 是每 cm³ 晶体的可及表面积（m²/cm³）。提取器用 1.2 Å 探针求这两项。`di` 描述最大内含球直径，`df` 描述沿贯通路径能通过的最大球直径。一个大腔室可以被很窄的孔窗包围，因而 `di` 很大与 `df` 很小可以同时出现。[几何提取](../../src/egmof/descriptors/get_all_descriptors.py) · [`sa` 的字段与单位](../../src/egmof/descriptors/zeo_output.py)

![八个 Zeo++ 示例的自由球直径与内含球直径](../illustrations/pore-windows.png)

**比较两列数据时，先核对它们来自哪一个晶胞。** 这张图直接读取 `descriptors/cif_opt/` 的八份 `.res` 文件。以 `srs+N298+E0` 为例，该目录的表面积记录给出体积 **17,704.8 Å³**，前面构筑器示例中的同名 CIF 则为 **23,046.23 Å³**。配方名称相同，坐标和晶胞参数可以不同。换算单位体积负载时，应取产生该粒子数的那套几何参数。[孔隙分析使用的 CIF](../../src/egmof/descriptors/cif_opt/srs+N298+E0.cif) · [Zeo++ 体积记录](../../src/egmof/descriptors/cif_opt/srs+N298+E0.sa)

几何告诉我们哪里有空间。热力学还问分子愿意在那里待多久。考虑足够低密度、近似刚性框架中的独立客体粒子，设其在位置 $\mathbf r$ 的框架势能为 $U(\mathbf r)$，$\beta=1/(k_BT)$，则单粒子构型积分为 $Q_1=\int_V e^{-\beta U(\mathbf r)}\,d\mathbf r$（忽略取向自由度的简化模型）。令活度密度 $z$ 的单位为体积的倒数，巨配分函数由粒子数 $N$ 求和，

$$
\Xi=\sum_{N=0}^{\infty}\frac{(zQ_1)^N}{N!}=e^{zQ_1},
\qquad
\langle N\rangle=z\,\frac{\partial\ln\Xi}{\partial z}=zQ_1 .
$$

硬排斥区域对积分贡献近零；在孔壁吸引区 $U<0$，相同体积贡献更大。相同 `vf` 的两个孔，仍可能因金属位点、配体或相对孔壁的位置不同而给出不同的低压吸附。升高负载后客体之间相互作用，不能继续将多粒子积分拆成独立粒子的乘积。

论文 v3 的 H₂ 验证在周期框架中用 RASPA 进行 GCMC，固定温度、体积和气体储库化学势，通过粒子数涨落得到平均负载。作者先用 UFF 优化组装框架，在 77 K、5 bar 下使用含低温量子修正的 H₂ 模型，经过 5,000 个初始化循环和 10,000 个生产循环。仓库中 `sk_predict` 根据描述符给出代理预测，验证报告应注明吸附值具体来自哪种方法。[论文 v3 · Molecular simulation details](https://arxiv.org/pdf/2511.03122v3#page=26) · [属性预测代码](../../src/egmof/generate.py)

## 图 2 怎么区分典型误差与分布宽度

![论文图 2。左侧为不同目标下的氢吸附量分布，右侧给出六个周期结构与对应的 GCMC 结果。](../figures/fig2_h2_conditional_generation.png)

*图 2，Han、Kang 等，EGMOF。沿用仓库原图。[预印本 v3](https://arxiv.org/abs/2511.03122v3) · [期刊论文](https://doi.org/10.1038/s41467-026-79640-0) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

先在 (a) 选一行目标，沿**横轴**找中位数相对目标的偏移，再看黑色区间覆盖的中间 50% 样本。目标提高时，分布中心右移；每一行保留了散布。在 (b) 读取一个具体结果可以算单例误差，例如 Gen5 的绝对误差为 $|25.03-25.00|=0.03$ g/L。估算整个生成批次的平均绝对误差则需要该批每个样本的数值。[图 2 与实验说明](https://arxiv.org/pdf/2511.03122v3#page=9)

报告命中率时，列出尝试数、可评价数、落入指定目标窗口的数量，并注明窗口半宽和性质评估方法。举一个**教学用**的批次，100 次生成得到 80 个可评价结构，60 个命中，则条件命中率为 60/80 = 75%，按全部尝试计算的命中产率为 60/100 = 60%。这两个比例满足 $P(\text{可评价且命中})=P(\text{可评价})P(\text{命中}\mid\text{可评价})$。如果只送精选结构去 GCMC，额外记录送检准则，才能判断统计量对应的是哪群候选。

## 图 5 中哪个量随目标移动

![论文图 5。上排比较氢吸附和带隙任务中的孔隙率与金属中心描述符，下排比较特征重要性与分布移动。](../figures/fig5_descriptor_distributions_emd.png)

*图 5，Han、Kang 等，EGMOF。沿用仓库原图。[预印本 v3](https://arxiv.org/abs/2511.03122v3) · [期刊论文](https://doi.org/10.1038/s41467-026-79640-0) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)*

(a) 中，10、20、30 g/L 三个目标对应的 `vf` 分布中心依次降低，金属中心电负性 RAC `mc-chi-0-all` 变化较小。(b) 换到带隙任务时，金属局部环境描述符的分布差异更明显。低温氢吸附涉及可达空间和孔壁势，带隙则涉及占据态与未占据态的能量差；金属与配体贡献的电子态会随化学环境改变。RAC 把图邻域的原子属性化为统计量，可帮助预测这类变化；求实际电子能级通常需要另行选取电子结构方法。[183 项特征名](../../src/egmof/data/descriptor_name.json) · [第 2 章](zh/02-descriptors.md)

读 (c,d) 时，先看对数横轴的特征重要性，再看纵轴的 EMD。两个统计量分别衡量预测器对特征的依赖和不同目标下的分布位移。与重要特征相关的变量也会随目标移动。要检验“缩小孔隙是否提高吸附”这种因果问题，可以在相同温压、相同框架化学组成下设计受控的结构系列，再比较计算的吸附量。图中的跨候选相关性本身只提供提出这种检验的依据。[论文图 5](https://arxiv.org/pdf/2511.03122v3#page=17)
