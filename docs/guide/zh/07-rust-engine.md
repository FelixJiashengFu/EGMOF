# 第 7 章 · egmof-rs：忠实地移植一个模型，并证明它

> English: [../en/07-rust-engine.md](../en/07-rust-engine.md) · 目录：[../README.md](../README.md) · 引擎 README：[../../../egmof-rs/README_zh.md](../../../egmof-rs/README_zh.md)

**目标**

1. 把 Python 推理的每一步对应到 Rust 的实现。
2. 理解 ONNX 边界：哪些部分导出成图，哪些部分重新实现。
3. 学会这里用的测试方法：*由原始代码生成的金标准文件*，再加上证明测试真的会失败的变异检查。

---

## 7.1 对照表

| 阶段 | Python（`src/egmof/`） | Rust（`egmof-rs/src/`） | 导出为 ONNX？ |
| --- | --- | --- | --- |
| 目标值缩放 | `prop2desc.utils.Scaler.standard_encode_target` | `ScalerConfig::encode_target` | 否（算术） |
| UNet 预测 ε | `prop2desc.unet.Unet1D` | `prop2desc_unet.onnx` | **是** |
| DDPM 循环 | `Prop2Desc.sample` | `diffusion::sample_descriptors`（`Ddpm`） | 否 |
| DDIM 循环 | （无） | `diffusion::ddim_update` | 否 |
| 描述符换算 | `prop2desc` decode → `desc2mof` encode | `ScalerConfig::decode(.., true)` → `Metadata::encode_desc2mof` | 否 |
| 编码器 | `Decoder.pos_encoder` + `Encoder` | `desc2mof_encoder.onnx` | **是** |
| 解码一步 | `Decoder.next_logits`（在 `generate_beam` 内） | `desc2mof_decoder.onnx`，经 `beam::OnnxStepModel` 调用 | **是** |
| 束搜索 | `Decoder.generate_beam` | `beam::beam_search` | 否 |
| 语法与命名 | `desc2mof.utils.is_valid`、`decode_token2mof` | `validator::check`、`decode_token2mof` | 否 |
| 重新编码 | `MOF2Desc` / `MOFEncoder` | `mof2desc_encoder.onnx` | **是** |
| WMSE 与选束 | `generate.run_mof2desc_and_select` | `wmse::run_mof2desc_and_select`、`select_beam` | 否 |
| 性质估计 | sklearn 随机森林 | `rf_model.onnx`（经 `skl2onnx`） | **是** |

经验法则：**神经网络以 ONNX 图的形式跨过边界；控制流和簿记逻辑重新实现。** 导出时会对神经网络图做数值检查（`scripts/export_onnx.py`，`max |diff| ≤ 1e-2`；解码器实际约 10⁻⁶）；RF 图与 scikit-learn 的差值只打印、不设阈值。重新实现的部分才是 bug 藏身之处，所以测试都放在那里。

两个导出细节。解码器包装层用普通矩阵乘法重写了多头注意力（`_mha_forward`），这样导出的图里没有在不同运行时语义可能不同的融合算子。另外解码器导出时**没有 KV 缓存**：每一步都把整个前缀重算一遍，所以长度为 `T` 的序列要做 `O(T²)` 的工作（第 `t` 步要把投影、前馈层和输出头在全部 `t` 个位置上再算一遍）。自注意力还带来一个 `O(T³)` 项，但在这个模型规模下（`d = 256`，3 层），即使 `T = 512` 也只占约 12% 的工作量。缓存 key/value 后，每一步只需处理一个新位置。把缓存的 key/value 作为额外的 ONNX 输入输出，是下一个显而易见的提速点。

## 7.2 那些 bug，以及各自是怎么抓到的

第一版移植能跑、也很快，但它在一些肉眼检查发现不了的地方和 Python 不一致：

| Bug | 症状 | 怎么发现的 |
| --- | --- | --- |
| `max_len = 64` | 束在配体中间被截断 → 无效 | 构筑块库统计（全部 248 个有机构筑块 SELFIES 中位数 44 个 token、最长 298；只看二连接的边：中位数 36、最长 92）；40 个金标准库 MOF 里有 7 个超过 64 个 token |
| GNMT α = 0.6 始终开启；长度把 SOS 也算进去 | 束的排名与 Python 不同 | 读 `run_desc2mof`；如果把 SOS 计入长度（整体加 1），对拍测试的 `gnmt_strong_k5` 会失败 |
| scaler 丢了 `eps`，还把 `std≈0` 换成 1 | 27 列上送给 Desc2MOF 的输入不同 | `std_all.csv` 有 27 个精确的 0（第 2 章） |
| SELFIES 没有映射回名字 | `filename` 里是原始 SELFIES | 语法金标准测试会和 Python 比较名字 |
| DDIM 调用网络 `steps + 1` 次 | `--steps 50` 实际跑了 51 步 | 单元测试断言 `len == steps` |
| 存活的束输出了 `[PAD]` | Python 屏蔽 `[PAD]` 键，并在下标（非 `[PAD]` token 个数 − 1）处读输出（行里没有 `[PAD]` 时就是最后一个位置；存活束在 `[PAD]` 之后继续生成时，它并不是最右边的非 `[PAD]` 位置）；Rust 读的是最后一个位置，导出的解码器也不屏蔽任何东西，所以出现 `[PAD]` 之后束就分叉了 | 本 PR 的独立复审；现在由一个偏向 `[PAD]` 的测试解码器覆盖 |

其他情况（`topk ≥ 1`、`max_len ≤ 512`、scaler 模式、元数据长度）现在都会报出可读的错误，而不是悄悄输出胡话。

## 7.3 测试方法

**由原始代码生成的金标准文件。** 拿重写的代码和它自己比，什么也证明不了。`egmof-rs/tests/parity/make_fixtures.py` 导入*原始*的 Python 函数并记录它们的输出：

* `grammar` → `tests/data/grammar_golden.json`：433 条序列（用真实的 `bb2tkn` 搭出的 40 个随机库 MOF，加上 11 种破坏方式：删掉一个片段、重复 `[SEP]`、换错构筑块、首个 token 不是拓扑、在 64 处截断、少一个 `[Lr]`、改掉一个 SELFIES 符号、CN token 标错、构筑块位置放了 SELFIES 符号、配体里混进节点 token、序列中间多出一个 `[SOS]`；另有空序列和只有拓扑两个边界情况）。文件保存了 Python 的判定、*一字不差的失败原因字符串*和名字；`tests/grammar.rs` 必须全部复现。唯一例外是配体里混进非 SELFIES token：Rust 会指出是哪个 token，Python 只看到 SELFIES 检查失败（通常是解码器报错；解码器碰巧接受它时（例如它充当 `[Branch]` 或 `[Ring]` 符号的长度索引，或位于配体开头），失败的是往返检查），所以这类用例只比较判定。CI 会重新生成这个文件，内容一变就失败；`tests/test_grammar.py` 从 Python 一侧再检查一遍。
* `onnx` → 一个很小的随机 `Desc2MOF`（真实的类，`hid_dim = 32`），用真实的包装层导出，再加上 PyTorch 的 `generate_beam` 在 8 种配置下返回的序列。有两处设计让测试数据不至于“放水”：把交叉注意力的权重放大，让不同描述符解码出不同的束（否则把样本弄混的 bug 根本看不出来）；再导出第二个解码器，除了偏向 `[PAD]` 以外完全相同，让存活的束真的会输出 `[PAD]`。如果没有束结束、没有存活束输出 `[PAD]`，或者某组束搜索配置里所有样本解码出同样的束，`make_fixtures.py` 会拒绝生成测试数据。`tests/parity.rs` 用 ONNX Runtime 全部重放：**155/155 条束完全相同**。同一个目录还能当 `--models-dir`，做一次 `generate` 冒烟测试，它只检查每个阶段都能跑通（随机权重生成不出语法有效的 MOF）。

**变异检查：测试会失败吗？** 不会失败的测试只是装饰品。下面每个 bug 都被故意植入过，而且必须让对拍测试失败：把 SOS 计入长度；长度每步加 2；冻结的束长度还在增长；按原始分数而不是惩罚后的分数排名；忽略温度；只跑 `max_len − 1` 步；所有行都读第 0 个样本的编码器记忆；记忆缓存按存活行的个数而不是集合来判断；在最后一个位置而不是下标（非 `[PAD]` token 个数 − 1）处读输出（改成在最右边的非 `[PAD]` 位置读也会失败）；导出解码器时漏掉 `[PAD]` 掩码。十个全部被抓到。第一版测试数据漏掉了其中三个（SOS 计入长度、缓存判断、`[PAD]` 位置读取），所以现在才放大交叉注意力、加上偏向 `[PAD]` 的解码器，并检查样本之间确有差异。配置列表看起来有点怪（α = 2 配温度 1.3、一组截断在 5 个 token），也是同样的原因。

**一处坦白的缺口。** Python 会用往返检查 `encoder(decoder(s)) == s` 拒掉一些 SELFIES 片段。Rust 没有 SELFIES 实现，做不到这一点。我们没有把它藏起来：`validator.rs` 把这类配体标记为*新配体*，`generate` 打印通过的 MOF 里有多少含新配体，语法测试还在 433 条序列上检查：Rust 接受而 Python 拒绝的每一条都含有这样的配体。（这一点普遍成立：库里 248 个 SELFIES 全都能通过 Python 的往返检查，所以没通过的不可能是库内配体。）

> 📖 **教材对应**：Klabnik & Nichols《The Rust Programming Language》（中文社区译本《Rust 程序设计语言》）**第 11 章 “编写自动化测试”**（单元测试与集成测试、`tests/` 目录）和**第 16 章 “无畏并发”**（为什么 `rayon` 在只读元数据上做 `par_iter` 不会有数据竞争）。金标准（特征）测试：Feathers《Working Effectively with Legacy Code》（Prentice Hall, 2004；中译本《修改代码的艺术》）中讲特征测试的一章。

## 7.4 自己复现一遍

```bash
# Python 一侧（CPU 就够）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install lightning transformers "pandas<3" scikit-learn selfies omegaconf einops pyyaml tqdm requests "numpy<2" pytest onnx onnxscript onnxruntime
python -m pytest -q tests                                              # 21 个 Python 测试

# Rust 一侧
python egmof-rs/tests/parity/make_fixtures.py onnx /tmp/egmof-parity
cd egmof-rs
EGMOF_PARITY_DIR=/tmp/egmof-parity cargo test --release                 # 单元 + 语法 + 束搜索对拍
cargo run --release -- generate --models-dir /tmp/egmof-parity --num-samples 4 --steps 5 --max-len 48
```

换成真实权重：

```bash
pip install skl2onnx                      # 不装的话 RF 导出会被跳过，也就没有 pred_value
python scripts/download_task_ckpt.py      # 从 Zenodo 下载 H2 吸附任务的权重
python scripts/export_onnx.py             # 写入 egmof-rs/models/
cd egmof-rs && cargo run --release -- generate --models-dir models --target 25.0
```

请保留默认参数（`--max-len 512`，DDIM 50 步）。**不要**照搬冒烟测试里的 `--max-len 48 --steps 5`：40 个金标准库 MOF 里有 21 个超过 48 个 token。用新的默认参数重新测一遍基准表留作习题，而且是一道真正有用的习题。

## 习题

1. 给解码器导出加上 KV 缓存：每层需要哪些 ONNX 输入和输出？每一步的开销怎么变？
2. 写一个 Rust 测试，证明 `validate_batch` 的判定与顺序循环相同。为什么这一点由构造本身就能保证？
3. 给定初始噪声，DDIM 采样器是确定性的。设计一个实验，测量 DDIM-50 的样本在描述符空间里偏离 DDPM-1000 的样本有多远。（提示：第 6 章的一维 EMD，逐个描述符计算，再按特征重要性加权。）

<details><summary>提示</summary>

1. 每个解码器层：把已生成位置的自注意力 key 和 value（`past_key`、`past_value`，形状 `[rows, heads, t, head_dim]`）作为输入，输出多一个位置（`t + 1`）的同样张量。编码器记忆的交叉注意力 key/value 在各步之间不变，算一次即可。这样每一步只处理一个新位置：投影 `O(1)`、注意力 `O(t)`，而不是 `O(t)` 和 `O(t²)`。缓存的位置仍要套上 `[PAD]` 键掩码；另外每一步之后束会重新排序，缓存也必须按同样的束下标重排。
2. `check` 和 `decode_token2mof` 都是 `(seq, &meta)` 的纯函数，没有共享的可变状态，所以计算顺序无关紧要；rayon 的有序 `par_iter().map().unzip()` 会把每个结果写在对应输入的位置上。测试写法：在金标准序列上比较 `validate_batch(&seqs, &meta)` 与 `seqs.iter().map(...)` 的结果。
3. 固定目标值，抽 `N` 个初始噪声；从同样的噪声出发分别跑 DDIM-50 和 DDPM-1000；对 183 个描述符逐个计算两组 `N` 个值（在标准化空间里）的一维 EMD，再按重要性加权平均。再拿两次不同随机种子的 DDPM-1000 算同一个数作对照：那是噪声本底，DDIM 真正的“漂移”只是超出本底的部分。
</details>
