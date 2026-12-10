# 第 4 章 · Desc2MOF：把数字翻译成 MOF 配方

> English: [../en/04-transformer-desc2mof.md](../en/04-transformer-desc2mof.md) · 目录：[../README.md](../README.md)

**目标**

1. 把 Desc2MOF 看成机器翻译：源“句子”是 183 个描述符数值，目标句子是 MOF token。
2. 理解教师强制、因果掩码，以及模型为什么需要 SELFIES 来写新配体。
3. 手算一遍束搜索（带和不带 GNMT 长度惩罚），并清楚 EGMOF 实际用的是哪一种。

---

## 4.1 把架构看成翻译

| 机器翻译 | Desc2MOF | 代码 |
| --- | --- | --- |
| 源 token | 183 个标量，每个经 `Linear(1, 256)` 嵌入 + 正弦位置编码 | `EmbeddingWithPositionalEncoding` |
| 编码器 | 3 层 Transformer 编码器，8 头 | `Encoder` → 记忆 `[B, 183, 256]` |
| 目标 token | `[SOS] topo [CN] bb [SEP] … [EOS]`，词表 1,885 | `TokenEmbedding`、`PositionalEncodingOnly` |
| 解码器 | 3 层解码器：因果自注意力 + 对记忆的交叉注意力 | `TransformerDecoder` |
| 输出 | `Linear(256, 1885)` → logits | `output_head` |

把每个描述符当成一个“词”，交叉注意力就能学到哪个 token 该看哪些描述符：比如拓扑看孔径描述符，金属节点看金属中心 RAC。

**训练（教师强制）**：解码器输入是右移一位的真实序列（`[SOS] + seq`），标签是 `seq + [EOS]`（`CSVDataset.make_target_data`）。因果掩码（`torch.triu(..., diagonal=1)`）不让位置 `t` 偷看 `t+1…`。交叉熵只对非 PAD 标签取均值。训练配置的 `alpha: 0.1` 还启用结构组合项。由真实拓扑、标签位置的角色和预期连接数查出允许词元，对禁配词元的预测概率按位置求和、按样本取均值，再乘以 `alpha` 加入交叉熵。[训练循环](../../../src/egmof/desc2mof/model.py#L338-L382) · [手算例子](../model-derivations.md)

> 📖 **教材对应**：Prince《Understanding Deep Learning》**第 12 章 “Transformers”**（自注意力与交叉注意力、编码器–解码器、掩码）；Bishop & Bishop《Deep Learning》**第 12 章 “Transformers”**；Zhang、Lipton、Li、Smola《Dive into Deep Learning》（CUP 2023 印刷版，在线版 en-v2.d2l.ai）**第 10 章**（编码器–解码器、seq2seq、§10.8 束搜索）和**第 11 章 “Attention Mechanisms and Transformers”**；中文版《动手学深度学习》（第 2 版，zh.d2l.ai）章节号不同，对应**第 9 章 “现代循环神经网络”**（§9.6–9.7 编码器-解码器与 seq2seq，§9.8 束搜索）和**第 10 章 “注意力机制”**（§10.7 Transformer）；Jurafsky & Martin《Speech and Language Processing》（第 3 版草稿）机器翻译与编码器–解码器一章（各版草稿章号不同）。原始论文：Vaswani 等，NeurIPS 2017。

## 4.2 为什么用 SELFIES

库内构筑块是一个 token（`N101`）。*新的*有机配体必须逐原子写出来，这就需要一种分子字符串语言。SMILES（Weininger 1988）紧凑但脆弱：随机的 SMILES 串通常无效（括号不配对、环没闭合）。**SELFIES**（Krenn 等，*Mach. Learn.: Sci. Technol.* **1**, 045024 (2020)）的设计保证*任何*字符串都能解码成某个合法分子：环闭合和支链用“后面几个符号”来计数，价态在解码时强制满足。

EGMOF 的 SELFIES 字母表有 30 个符号（`selfies.txt`），包括表示连接点的 `[Lr]`。即使有了 SELFIES，仍需两项检查：

* `[Lr]` 的个数必须等于槽位 CN（分子合法但“手臂”数不对也不行）；
* 字符串必须是*规范*的：`encoder(decoder(s)) == s`。解码太“宽容”，随手写的串可能被解码成另一个分子，往返检查能抓住这种情况。

## 4.3 手算束搜索

推理时解码器从左到右生成。贪心解码每步只留最好的一个 token；**束搜索**保留按累计对数概率排名的前 `k` 条部分序列。EGMOF 用 `k = topk = 5`，再让 MOF2Desc 在 5 条结束的束里挑（第 5 章）。

有权重时，复核器按 WMSE 在有效束中选择。无权重时，当前 Python 分支取束 0，只要同组有任一有效束就保留，因此束 0 自身可能无效。[选束实现](../../../src/egmof/generate.py#L149-L185)

**玩具例子**：词表 {A, B, EOS}，`k = 2`。模型给出的对数概率（每一行都是一个分布：概率之和在四舍五入误差内等于 1）：

| 步 | 前缀 | log p(A) | log p(B) | log p(EOS) |
| --- | --- | --- | --- | --- |
| 1 | `SOS` | −0.4 | −1.2 | −3.5 |
| 2 | `SOS A` | −2.3 | −0.9 | −0.7 |
| 2 | `SOS B` | −2.3 | −2.6 | −0.2 |
| 3 | `SOS A B` | −2.2 | −1.9 | −0.3 |

* 第 1 步保留 `A`（−0.4）和 `B`（−1.2）。
* 第 2 步候选：`A·EOS` −1.1、`A·B` −1.3、`B·EOS` −1.4、`A·A` −2.7……保留 `A·EOS`（已结束）和 `A·B`。
* 第 3 步：`A·EOS` 被**冻结**，分数保持 −1.1、不再扩展（EOS 锁定）。`A·B` 扩展成 `A·B·EOS`，−1.6。两条都留下；所有束都结束了，停止。

按原始分数排名：`A·EOS`（−1.1）> `A·B·EOS`（−1.6）。

**长度惩罚**：原始对数概率偏爱短序列（每多一个 token 就多扣概率）。GNMT（Wu 等，2016）除以 `lp(L) = ((5 + L)/6)^α`，`L` 是生成的 token 数（含 EOS）。α = 0.6 时：`A·EOS` → −1.1 / 1.097 = −1.003；`A·B·EOS` → −1.6 / 1.188 = −1.346。这里顺序不变，但在很长的 MOF 序列里（一个典型的二连接库内连接体约 36 个 SELFIES token），惩罚可能改变哪些束活下来。

**EGMOF 实际用的是哪种**：`Decoder.generate_beam` *支持* GNMT 惩罚（`use_gnmt_length_penalty=True`），但 `run_desc2mof` 调用时用的是默认值 **`False`**，`temperature = 1`，`max_token_len = 512`。第一版 `egmof-rs` 写死了 α = 0.6，`--max-len` 默认只有 64 个 token；本指南配套的 PR 恢复了 Python 的默认值（`--length-penalty 0`、`--max-len 512`），并用逐 token 测试证明两边相等（第 7 章）。

**温度**：搜索按 `log_softmax(logits / T)` 排名。`T > 1` 让下一词元的分布变平，`T < 1` 让分布更尖。对束搜索（不同于随机采样）而言，`T` 只改变各步分数怎么累加，所以影响比想象中温和。

> 📖 **教材对应**：束搜索与长度归一化见中文版《动手学深度学习》**§9.8 “束搜索”**（英文 CUP 2023 版为 §10.8 “Beam Search”）；Jurafsky & Martin 机器翻译一章（束搜索、长度归一化）。GNMT：Wu 等，arXiv:1609.08144（2016），第 7 节。

## 4.4 两个值得知道的实现细节

1. **为什么每条束取 top-k 就够了**：Python 在全部 `束数 × 词表` 个候选上做一次 `topk`；Rust 先取每条束的 top-k token，再取全局 top-k。结果相同：同一条束的候选长度相同（惩罚相同），不在本束 top-k 里的候选不可能进全局 top-k。
2. **冻结的束**：Python 用 EOS（对数概率 0，长度不变）继续延长已结束的束；Rust 补 PAD。两者在校验和 MOF2Desc 之前都会被去掉，输出完全一样。

## 习题

1. 用 `k = 1`（贪心）重做玩具例子，得到哪条序列？
2. α = 2 时，`A·EOS` 和 `A·B·EOS` 的惩罚后分数是多少？顺序变了吗？
3. 为什么 `max_len = 64` 对 EGMOF 太小？（提示：第 1 章的边连接体长度中位数；拓扑 token、两个中位长度的边连接体（各带 CN 和 SEP）和 EOS 已经需要 `1 + 2·(1 + 36 + 1) + 1 = 78` 个 token，还没算节点。）
4. *（读代码）* 在 `egmof-rs/src/beam.rs` 里找到处理冻结束的地方，以及用 `lens[b] + 1` 实现“EOS 计入长度、SOS 不计入”的地方。

<details><summary>答案</summary>

1. 先 `A` 后 `EOS`（−0.7 胜过 −0.9）：`A·EOS`。
2. `lp(2) = (7/6)² = 1.361` → −0.808；`lp(3) = (8/6)² = 1.778` → −0.900。顺序不变，差距缩小。
3. 不算节点就要 78 个 token；旧上限会截断这类序列，产生无效束。
</details>
