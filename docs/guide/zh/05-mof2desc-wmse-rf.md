# 第 5 章 · MOF2Desc、WMSE 与随机森林：在多条束里挑一条

> English: [../en/05-mof2desc-wmse-rf.md](../en/05-mof2desc-wmse-rf.md) · 目录：[../README.md](../README.md)

**目标**

1. 解释为什么生成器需要一个检查自己作业的*逆向*模型。
2. 推导选束用的加权 MSE，并说出权重从哪来。
3. 弄清随机森林给出的 `pred_value` 是什么（估计值，不是测量值）以及它的局限。

---

## 5.1 问题：多个配方，同一个描述符

对每个目标描述符，Desc2MOF 返回 `k = 5` 条束。其中可能有好几条都符合语法，却描述不同的 MOF，因为 MOF → 描述符是多对一映射（第 2 章）。该留哪一条？

EGMOF 的答案是：*把每条束重新编码回描述符空间，留下离目标最近的那条*。这需要一个反方向的模型，从 MOF token 到描述符：**MOF2Desc**。

## 5.2 一张表讲完 MOF2Desc

| 部件 | 作用 | 代码 |
| --- | --- | --- |
| 输入清洗 | 去掉 `[PAD] [SOS] [EOS]`，右侧补齐，生成注意力掩码 | `Desc2MOFOutputDataset`（Python）、`run_mof2desc`（Rust） |
| 嵌入 | token 嵌入 + 可学习位置嵌入，最前面放一个可学习的 `[CLS]` 向量 | `MOFEncoder` |
| 编码器 | 3 层 pre-norm Transformer（GELU，前馈 512） | `MOFEncoder.encoder` |
| 池化 | 取 `[CLS]` 输出，加一个残差 MLP | `pooled + mlp(pooled)` |
| 输出头 | `Linear(256, 183)` → 预测的*缩放后*描述符 | `regressor` |

它是一个用 MSE 训练的回归 Transformer，训练数据与 Desc2MOF 相同（约 50 万个 PORMAKE MOF）。`[CLS]` 池化是 BERT 的做法：用一个向量概括整条序列。

> 📖 **教材对应**：仅编码器的 Transformer 与 `[CLS]` 池化：Prince《Understanding Deep Learning》**第 12 章**（BERT 式编码器）；Bishop & Bishop **第 12 章**。用学到的逆模型当验证器，是一种*循环一致性*；同样的思想在自编码器里表现为重构误差（Prince **第 17 章**，Bishop & Bishop **第 19 章**）。

## 5.3 加权 MSE

设目标描述符为 `x`，某条束重新编码得到的描述符为 `x̂`（都在 desc2mof 的缩放空间里）：

```
WMSE(x, x̂) = Σ_d w_d (x̂_d − x_d)² / Σ_d w_d
```

权重 `w_d` 是一个**随机森林的特征重要性**，这个森林用描述符预测目标性质。所以这个距离最在乎的是对*当前*性质要紧的描述符。H₂ 任务（`config/h2uptake/18463.yaml`）里，空隙率 `vf` 一项就占总权重的 **0.80**，体积可及比表面积 `sa` 再占 **0.08**；第 2 章的 27 个常数 RAC 列权重恰好为 0，`lc-I-0-all` 在这个任务的训练集里也是常数，同样为 0（共 28 个零）。所以在 H₂ 任务里，WMSE 实际上问的是“这条束的孔隙率对不对”。除以 `Σ w_d` 让不同任务之间的数值可比；默认接受阈值是 `wmse < 0.5`（单位是标准差的平方）。

**选择规则**（`generate.py` 的 `run_mof2desc_and_select`，`egmof-rs/src/wmse.rs` 的 `select_beam`）：

1. 在*有效*的束里取 WMSE 最小的；
2. 如果一条有效的都没有，报告第 0 条束（Python 对全是 `inf` 的行做 `argmin` 返回 0），但把这个样本标记为失败；
3. 一个样本*通过*，当且仅当存在有效束**并且**选中的 WMSE `< wmse_target`。

`tests/test_selection.py` 里的 Python 测试用一个替身 MOF2Desc 检查全部三条规则，其中包括 WMSE 恰好等于阈值的有效束（它不通过，因为比较是严格小于）。Rust 一侧，`selection_prefers_lowest_wmse_among_valid` 检查规则 1–2，连 numpy 的并列处理（取第一个下标）也一样；`pass_rule_needs_a_valid_beam_and_wmse_strictly_below_target` 检查规则 3。

## 5.4 随机森林：`pred_value` 从哪来

随机森林（Breiman, *Mach. Learn.* **45**, 5 (2001)）是许多决策树的平均，每棵树在一个自助（bootstrap）样本上生长，每次分裂只考虑随机抽取的一部分特征。EGMOF 用它两次：

* **权重**：`feature_importances_`（不纯度平均下降量）就是上面的 `w_d`；
* **预测**：选中束的重编码描述符先解码回物理单位，再用随机森林自己的 scaler 缩放，送进森林 → `pred_value`。

要准确理解 `pred_value`：它是代理模型对*由生成配方预测出的描述符*所对应性质的估计。误差会叠加（MOF2Desc 误差 + 随机森林误差）。论文用搭出来的结构做 GCMC 模拟来验证命中（第 6 章）；`pred_value` 只是快速筛选，不是结果。另外，基于不纯度的重要性已知偏爱连续、高方差的特征（Strobl 等，*BMC Bioinformatics* **8**, 25 (2007)），置换重要性会更稳妥。

> 📖 **教材对应**：Hastie、Tibshirani、Friedman《The Elements of Statistical Learning》（第 2 版, 2009）**§9.2 “Tree-Based Methods”** 和**第 15 章 “Random Forests”**（含 §15.3.2 变量重要性）；James 等《An Introduction to Statistical Learning》（第 2 版, 2021）**第 8 章 “Tree-Based Methods”**；中文读者可参考周志华《机器学习》（清华大学出版社, 2016）**第 4 章 决策树**、**第 8 章 集成学习**（§8.3 Bagging 与随机森林）。

## 5.5 缩放要精确（一个真实的对拍 bug）

C 阶段的 scaler 链条很容易写错：

```
MOF2Desc 输出（desc2mof 缩放空间）
   │  desc2mof Scaler.decode:  x · std + mean            （没有 eps！）
   ▼
物理单位的描述符
   │  随机森林 Scaler.encode:  (x − mean_rf) / (std_rf + 1e-6)
   ▼
随机森林输入 ──RF──▶ 缩放后的性质 ── decode_target: y · target_std + target_mean ──▶ pred_value
```

`egmof-rs/src/metadata.rs` 现在给每个箭头都注明了它对应的 Python 函数；最初的 Rust 移植在 encode 步骤里用的是 `/ std`（还把 `std ≈ 0` 换成 1）。

## 习题

1. 两条束的 WMSE 分别是 0.12（无效）和 0.31（有效）。选哪条？`wmse_target = 0.5` 时样本通过吗？`0.3` 呢？
2. 为什么在*缩放*空间而不是物理单位里算 WMSE？
3. 提出一个便宜的办法，估计 `pred_value` 的误差有多少来自 MOF2Desc、多少来自随机森林。（提示：用描述符已知的训练 MOF。）

<details><summary>答案</summary>

1. 选有效的那条（0.31）。阈值 0.5 时通过，0.3 时不通过。
2. 物理单位相差好几个数量级（`cv` 对 `vf`）；不缩放的 MSE 会被单位最大的特征主导，权重形同虚设。
3. 在留出的 MOF 上比较 RF(真实描述符) 与 RF(MOF2Desc(同一 MOF 的 token))。
</details>
