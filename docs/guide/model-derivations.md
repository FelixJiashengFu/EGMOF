# 把一个氢吸附目标送进 EGMOF

[English](model-derivations_en.md) · [学习指南](README.md) · [中文 README](../../README.md)

给模型一个 5 bar 氢吸附目标 25 g/L。这个数怎样进入网络？一条概率较低的生成序列，为什么最后反而会入选？下面沿着一次计算回答这两个问题。**训练统计量、权重、张量布局均取自本 fork；噪声、候选和预测误差是为手算设定的。** 这段算例没有使用模型权重生成新材料。[H₂ 任务配置](../../config/h2uptake/18463.yaml) · [生成入口](../../src/egmof/egmof.py#L491-L542)

## 1. 一个性质对应多少种配方？

令 $y$ 表示给定条件下的吸附量，$x$ 表示 183 维描述符，$s$ 表示构筑配方的词元序列。把两段学习到的条件分布串联，可写出候选生成模型

$$
p(s\mid y)=\int p_\phi(s\mid x)\,p_\theta(x\mid y)\,\mathrm{d}x .
$$

这个分解在模型中把 $x$ 当作两阶段之间传递的全部信息。即使 $y$ 固定，仍可以抽到不同的 $x$；同一组汇总描述符也可能对应多个配方。实际程序对每个采出的 $x$ 做有限宽度的束搜索，再按语法和回归误差选束，因此最终显示的配方频率还取决于搜索宽度和筛选阈值。[Fig. 1 及论文](https://arxiv.org/abs/2511.03122) · [搜索与复核的调用顺序](../../src/egmof/generate.py)

### 标量怎样变成第二个输入通道

配置记录了 $\mu_y=15.8729038$、$\sigma_y=7.4924782$。令 $\delta=10^{-6}$，标准化目标为

$$
c=\frac{25-\mu_y}{\sigma_y+\delta}\approx 1.21817 .
$$

也就是说，材料的目标吸附量在训练目标均值上方约 1.22 个标准差。对本配置，U-Net 要求末轴长度能被 2 整除，训练时先把 183 个描述符补到 184，再加噪。标量 $c$ 沿末轴复制，与带噪描述符按通道拼接，形成形状为 $(B,2,184)$ 的输入。每个坐标均能访问同一个性质请求，时间步 $t$ 则通过单独的参数传入。这个长度为 184 的轴按**描述符名称顺序**排列，卷积的邻近位置不代表晶体中的相邻原子。[补齐与条件拼接](../../src/egmof/prop2desc/model.py#L93-L152) · [描述符顺序](../../src/egmof/desc2mof/data/feature_name.txt)

## 2. 在第 500 步追踪一个孔隙率坐标

令 $x_0=0.5$ 表示扩散模型标准化后的一个 $vf$（空隙体积分数）坐标。用同一符号 $x_t$ 表示该坐标在时刻 $t$ 的值。一步扩散用独立标准正态噪声 $z_t$ 更新它：

$$
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,z_t,\qquad \alpha_t=1-\beta_t .
$$

反复代入后，$x_0$ 的系数变成 $\sqrt{\bar\alpha_t}$，其中 $\bar\alpha_t=\prod_{j=1}^t\alpha_j$。独立高斯项的方差满足 $v_t=\alpha_t v_{t-1}+1-\alpha_t$，从 $v_0=0$ 得到 $v_t=1-\bar\alpha_t$。所以训练时一次就能得到任意步的样本：

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,1).
$$

本配置的 1000 个 $\beta$ 从 0.0001 线性增长至 0.02。在 $t=500$，$\bar\alpha_t\approx0.07859$。设这次有效噪声为 $\epsilon=0.25$，则 $x_t\approx0.38014$。网络学到的是给定 $(x_t,t,c)$ 的噪声预测。平方损失的最优解是条件均值 $\mathbb E[\epsilon\mid x_t,t,c]$，因为给定输入时，期望平方误差等于条件方差加上预测值与条件均值之差的平方。[调度表与加噪](../../src/egmof/prop2desc/scheduler.py#L29-L102) · [DDPM 原论文](https://arxiv.org/abs/2006.11239)

假设网络预测 $\hat\epsilon=0.20$。反解前向式得到的干净坐标估计为

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}\approx 0.67121 .
$$

噪声仅低估了 0.05，却把干净坐标高估约 0.171。放大倍数为 $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$。采样器会继续做小步更新，本步反向均值与方差为

$$
m_t=\frac{x_t-\beta_t\hat\epsilon/\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}},\qquad
\tilde\beta_t=\beta_t\,\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
$$

代入得到 $x_{499}\approx0.37996+0.10016z$，$z$ 为新标准正态抽样。到了 $t=1$，$\bar\alpha_0=1$ 使末步方差为零。[实际反向循环](../../src/egmof/prop2desc/model.py#L190-L212) · [调度表测试](../../tests/test_diffusion_math.py)

### 同一个孔隙率为什么换了数值？

假定采样最终给出扩散坐标 $0.5$。任务内的 $vf$ 均值与标准差分别约为 0.56573 与 0.20784。先反标准化为物理分数，再用通用 Desc2MOF 的训练统计量输入解码器：

$$
v=0.56572647+0.5(0.20784460+\delta)\approx0.66965,\qquad
x_{\mathrm{dec}}=\frac{v-0.46596188}{0.25822191+\delta}\approx0.78880 .
$$

约 67% 是这个坐标描述的孔隙体积分数。0.5 和 0.78880 分别记录了同一物理量在两个训练集中的相对位置。直接把扩散坐标喂给解码器会改变模型接收到的孔隙率条件。[扩散缩放器](../../src/egmof/prop2desc/utils.py#L94-L122) · [解码器均值](../../src/egmof/desc2mof/data/mean_all.csv) · [解码器标准差](../../src/egmof/desc2mof/data/std_all.csv)

## 3. 词元既要跟得上语料，也要符合配位要求

给定编码后的描述符，解码器把序列概率分解成 $\prod_j p_\phi(s_j\mid s_{<j},x)$。训练时提供真实前缀，因果掩码挡住未来词元。假定某位置只考虑三类选项：正确的六连接构筑块、另一个合规构筑块、不符合本位置连接数的构筑块，其预测概率为 $(0.6,0.1,0.3)$。这一位置的交叉熵为 $-\log(0.6)\approx0.511$；落到不合规集合的概率质量为 0.3。

令 $V_{ij}$ 是样本 $i$ 第 $j$ 个位置允许的词表子集。**当前 fork** 的训练目标可写为

$$
\mathcal L=-\frac{1}{N}\sum_{(i,j)\in I}\log p_{ij}(s_{ij})
+\frac{\lambda}{B}\sum_i\sum_j\sum_{v\notin V_{ij}}p_{ij}(v).
$$

其中 $I$ 收录非 PAD 目标，$N=|I|$，$B$ 是批大小。掩码从真实拓扑、节点连接数和边的二连接要求构建。默认训练 YAML 给出 $\lambda=0.1$。在只有一个样本、一个受监督位置的例子里，总损失约为 $0.511+0.030=0.541$。若把 0.2 概率从不合规选项移给另一个合规选项，正确词元仍为 0.6，交叉熵不变，总损失降至 0.521。实际训练中辅助项对每条序列按位置**求和**，交叉熵则按整个批次的非 PAD 位置**取均值**，长序列因此能产生更大的辅助项。[掩码和聚合](../../src/egmof/desc2mof/model.py#L105-L188) · [训练分支](../../src/egmof/desc2mof/model.py#L338-L382) · [配置](../../config/desc2mof_training_config.yaml)

### 一次束搜索在计算机中怎样执行

对批大小 $B$、束宽 $K$、词表大小 $V$，每个活跃前缀得到 $V$ 个 logits。候选分数为父束累计对数概率加上本步的 `log_softmax(logits / temperature)`。程序将 $(B,K,V)$ 摊为 $(B,KV)$ 后逐行取 top-$K$。若 $V=4$，某个入选的扁平索引为 6，那么 `6 // 4 = 1` 给出父束下标，`6 % 4 = 2` 给出新词元下标，均从零开始。这样一次 `gather` 就能找回整条父序列。已结束的束只允许继续写 EOS，本步对数概率增量为零。默认按原始累积分数排序。[束搜索实现](../../src/egmof/desc2mof/model.py#L1677-L1843)

编码器对这批描述符运行一次。每个生成步的 `next_logits` 都重新处理当前长度为 $\ell$ 的前缀，且每层自注意力、跨注意力分别形成 $\ell\times\ell$ 与 $\ell\times183$ 的位置配对。更宽的束增加并行前缀数，更长的序列增加重复计算；用实际的 EOS 长度与束宽解释耗时，比只比较参数量更贴近这条路径。[前缀解码与编码器记忆](../../src/egmof/desc2mof/model.py#L1692-L1796)

## 4. 一个概率较低的配方怎样入选

取真实 H₂ 配置的权重 $w_{vf}=0.8028444$、$w_{sa}=0.0812072$。所有 183 个权重合计约为 1。设三个候选的其余 181 项误差均为零，下表的残差用 **Desc2MOF 标准化坐标** 表示。较大的序列对数概率排在前面。

| 束 | 累计对数概率 | 通过语法检查 | $vf$ 残差 | $sa$ 残差 | WMSE |
| --- | ---: | :---: | ---: | ---: | ---: |
| A | −1.2 | 是 | 0.60 | 0.10 | 0.28984 |
| B | −1.7 | 是 | 0.15 | 0.70 | 0.05786 |
| C | −2.2 | 否 | 0.00 | 0.00 | 0.00000 |

这里的距离函数是归一化加权平方误差，也就是对角矩阵 $W$ 所定义的二次型：

$$
D=\frac{(\hat x-x)^\mathsf{T} W(\hat x-x)}{\operatorname{tr}W},\qquad
W=\operatorname{diag}(w_1,\ldots,w_{183}).
$$

即使 C 的 WMSE 最小，语法掩码也会将其排除。B 的表面积残差更大，但主导权重的孔隙率残差更小，故 B 胜出。在同一尺度下，这个 0.15 的 $vf$ 残差约等于物理空隙体积分数相差 $0.15\times0.25822=0.0387$，即 3.87 个百分点。阈值设为 0.1 时 B 通过；阈值恰等于其未四舍五入的分数时，严格小于比较会将它过滤。若所有维度等权，A、B 的平方误差和分别为 0.37、0.5125，排序就会翻转。[WMSE](../../src/egmof/generate.py#L9-L17) · [选束与阈值](../../src/egmof/generate.py#L149-L185)

**阅读结果表时先看配置。** 有权重时，程序在语法有效的束中选择 WMSE 最小者；当前 Python 的无权重分支直接取束 0，并按同组是否有任一有效束保留样本。因此遇到「束 0 无效而其他束有效」时，该分支可能返回束 0 的名称。`return_descriptor=True` 返回所选配方经 MOF2Desc 回归后再转换至物理尺度的描述符。`pred_value` 则在配置了预测器和缩放器时来自随机森林；确认实际吸附量还需要给组装后的晶体做独立评价。[生成结果表](../../src/egmof/generate.py#L158-L194) · [吸附与评价](zh/06-evaluation-adsorption.md)

## 5. 三十秒复算

下面的 Python 代码只用标准库，按同一日程表和权重复算第 2、4 节。输出依次为带噪坐标、干净坐标估计和两个有效候选的分数。

```python
from math import prod, sqrt

betas = [0.0001 + i * (0.02 - 0.0001) / 999 for i in range(1000)]
alpha_bar = prod(1 - beta for beta in betas[:500])
x_t = sqrt(alpha_bar) * 0.5 + sqrt(1 - alpha_bar) * 0.25
x0_est = (x_t - sqrt(1 - alpha_bar) * 0.20) / sqrt(alpha_bar)
print(round(x_t, 5), round(x0_est, 5))  # 0.38014 0.67121
for vf_error, sa_error in [(0.60, 0.10), (0.15, 0.70)]:
    score = 0.8028444268 * vf_error**2 + 0.0812071614 * sa_error**2
    print(round(score, 5))  # 0.28984, 0.05786
```

再对照三组仓库测试，分别检查首步后验方差、组合损失的梯度、以及边界上恰好等于阈值的候选。[扩散公式测试](../../tests/test_diffusion_math.py) · [组合损失测试](../../tests/test_research_features.py#L215-L263) · [选束测试](../../tests/test_selection.py)
