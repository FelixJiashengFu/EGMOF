# `egmof-rs`：EGMOF 的纯 Rust ONNX 推理引擎

> English: [README.md](README.md) · 教程章节：[docs/guide/zh/07-rust-engine.md](../docs/guide/zh/07-rust-engine.md)

`egmof-rs` 是一个不依赖 Python 运行时的命令行推理引擎，也可以作为 Rust 库调用，基于 **ONNX Runtime（`ort`）** 和 **`rayon`**。它在 Rust 里完整跑通 EGMOF 的“性质 → MOF”流水线（`Prop2Desc` → `Desc2MOF` → `MOF2Desc` + `is_valid` + `WMSE` + 可选随机森林），并且和原版 Python 代码做了逐 token 的对拍测试。

## 功能

- **零 Python 运行时**：一个编译好的二进制，读取导出的 ONNX 图和 `metadata.json`。
- **DDPM 与 DDIM 采样**读取检查点的 beta 调度。DDPM 执行全部时间步。DDIM 通过 `--steps` 减少步数，可用 `--ddim-eta` 调节随机性。
- **分批推理**复用同一组 ONNX 会话。用 `--batch-size` 限制同时进入模型的样本数，用 `--threads` 配置单个会话的算子线程。Rust 应用可通过 `egmof_rs::engine::Engine` 加载一次模型并反复调用 `generate`。
- **与 Python 一致的束搜索**：每批只跑一次编码器，解码器只喂还没结束的束；EOS 锁定；GNMT 长度惩罚可选（`--length-penalty`，默认关闭，与 Python 相同）。启用 `--constrain-grammar` 可在解码时限制拓扑、配位数、构筑块边界和 EOS。
- **并行语法检查**：`rayon` 加速的 `is_valid`，失败原因字符串与 Python 相同（`egmof-rs validate` 可直接打印；唯一例外是配体片段里混入非 SELFIES token，Python 报的是 SELFIES 错误：通常是解码器报错；解码器碰巧接受该 token 时（例如它充当分支或成环符号的长度索引，或位于配体开头），失败的是往返检查），并标记“库外新配体”。
- **硬件加速**：Windows 上可用 **DirectML GPU**（`--device dml` / `--device auto`），失败自动回落 CPU；macOS 与 Linux 编译期关闭 DirectML。
- **工作台集成**：可作为 `zao-workbench` 的子进程后端，输出 CSV 仍是 `filename,wmse,pred_value` 三列。

## 1. 从 EGMOF 权重导出 ONNX

从仓库根目录运行。发布的 H₂ 随机森林使用 scikit-learn 1.6.1 序列化，导出该模型时使用同一版本。

```bash
uv sync
uv pip install onnx "onnxruntime>=1.31" "scikit-learn==1.6.1"
uv run --no-sync python scripts/download_task_ckpt.py
uv run --no-sync python scripts/export_onnx.py
```

通过 `scripts/export_onnx.py --help` 查看任务配置、权重和输出路径选项。使用 `--no-rf` 可只导出神经网络与元数据。WMSE 优先使用随机森林权重，其次使用任务配置的权重，两者都缺失时使用等权。发布导出文件前会与 PyTorch 或 scikit-learn 核对每张图的输出。

导出结果写在 `egmof-rs/models/`（后面命令里的 `--models-dir models` 就指它）：`prop2desc_unet.onnx`、`desc2mof_encoder.onnx`、`desc2mof_decoder.onnx`、`mof2desc_encoder.onnx`、`rf_model.onnx`（可选的随机森林性质预测器）和 `metadata.json`（词表、`topo_cn_dict`、`bb_cn_dict`、`selfies2bb`、含 `eps` 的 scaler、特征重要性、解码器容量、检查点 beta 调度、性质名称与单位）。文件大小见英文版第 1 节。

旧版导出脚本生成的 `metadata.json` 仍可读取：缺失的 `eps` 默认 `1e-6`，`selfies2bb` 由 `bb2selfies` 反推。库里有两个 SELFIES 各被两个构筑块共用（E12/E36、E23/E24）；按排序反转会保留排在后面的名字（E36、E24），与 Python 的 `selfies2bb.pkl` 完全一致。

## 2. 编译、测试、运行

使用 Rust 1.92 或更新的稳定版。锁定版本的 `ort` 需要 ONNX Runtime C API 31。

```bash
cd egmof-rs
cargo test --release --locked      # 单元测试 + 与 Python 金标准的语法对拍
cargo build --release --locked
./target/release/egmof-rs generate --models-dir models --target 25.0 --num-samples 64 \
    --batch-size 16 --sampler ddim --steps 50 --topk 5 --constrain-grammar \
    --output ../output/rs.csv
./target/release/egmof-rs inspect  --models-dir models               # 查看 metadata 内容
./target/release/egmof-rs validate --models-dir models --input t.json  # 只做语法检查，不跑模型
```

`validate` 按 egmof-rs 束的格式读序列：开头的 `[SOS]`（id 1）会被去掉。Python `generate_beam` 的输出已经去掉了它，检查前请在这些序列开头补上 `1`。

| `generate` 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--batch-size` | 全部样本 | 单次推理批次的最大样本数 |
| `--ddim-eta` | 0.0 | DDIM 随机噪声强度，范围 0 到 1 |
| `--max-len` | 导出的解码器容量，旧模型为 512 | 最大生成 token 数，含 EOS |
| `--constrain-grammar` | 关闭 | 解码时限制候选满足标准 MOF token 语法 |
| `--threads` | 4 | ONNX Runtime 的会话内算子线程数 |
| `--length-penalty` | **0.0** | GNMT 指数 α，0 表示关闭（Python 默认） |
| `--hit-window` | prop2desc 的 `target_std` | 汇总里命中率窗口的半宽 |
| 其余 | 同英文版表格 | `--target`、`--num-samples`、`--sampler/--steps`、`--topk`、`--temperature`、`--wmse-target`、`--device`、`--seed` |

复现带种子的运行时，请保持采样器、批大小、模型文件和执行后端一致。修改批大小可能改变随机数的消耗顺序。新导出的解码器每条活跃束只输出当前一步的词表分数，已有的全序列输出格式仍可使用。

**连不上 ONNX Runtime 下载源时**：用 Python 包 `onnxruntime`（需 ≥ 1.31）自带的动态库链接，命令见英文版第 2 节。三个环境变量（`ORT_LIB_LOCATION`、`ORT_PREFER_DYNAMIC_LINK=1`、`LD_LIBRARY_PATH`）要 `export`，之后每次 `cargo` 命令和运行 `./target/release/egmof-rs` 时都要在；只有设置了 `EGMOF_PARITY_DIR` 时 `cargo test` 才会启动 ONNX Runtime（`--help` / `inspect` 从不启动），所以请用一次简短的 `generate` 检查环境：ONNX Runtime 低于 1.31 时会在这一步报错 “The requested API version [31] is not available”。

## 3. 怎样保证与 Python 一致

| 测试 | 比较内容 | 位置 |
| --- | --- | --- |
| 语法 | Rust `check` / `decode_token2mof` 与 Python `is_valid` / `decode_token2mof`，433 条序列（40 个用真实拓扑与构筑块库随机组装的 MOF、对它们的 11 类人为破坏共 391 条，以及空序列和只有拓扑两个边界情况），连失败原因字符串都要一致（配体片段里混入非 SELFIES token 时只比较判定） | `tests/grammar.rs` |
| 束搜索 | Rust 经 ONNX Runtime 的束搜索 vs PyTorch `Decoder.generate_beam`（随机初始化的小模型）：**8 种配置共 155 条束**逐 token 一致（束宽 1–5、温度 1.0–1.7、α = 0 / 0.6 / 2.0、被 `max_len` 截断的情形，以及一个偏向 `[PAD]`、让存活束输出 `[PAD]` 的解码器）；故意植入的 10 种 bug（长度、记忆、缓存、`[PAD]` 处理等）每一种都会让它失败 | `tests/parity.rs` |
| 端到端 | 运行 DDPM 和分批随机 DDIM，验证会话复用，并在语法有效的测试样例上检查 CSV 的 MOF 名和 RF 预测值 | `tests/engine.rs` 与 CI 的 `parity` 任务 |
| 单元测试 | 噪声调度（含 DDIM 用真实噪声还原 `x0`）、scaler 的 `eps` 位置（含 desc2mof 编码/解码两步）、GNMT 公式、选束与通过规则 | `src/*.rs` |

金标准全部由**原版 Python 函数**生成，不是重写一遍再自己跟自己比。CI 会重新生成语法金标准，和仓库里的文件不一致就失败。

**唯一已知差异**：对多 token 的 SELFIES 片段，Python 还要求 `selfies.encoder(selfies.decoder(s)) == s`。Rust 没有 SELFIES 实现，改为要求片段里每个 token 都是 SELFIES 符号，并把库外配体标为 *novel*。库里 248 个 SELFIES 全都能通过 Python 的往返检查，所以 Rust 接受而 Python 拒绝的序列一定含有新配体；语法测试在 433 条金标准序列上检查了这一点。

## 4. 早期 Python 对齐修复

| 项目 | 之前 | 现在 | 影响 |
| --- | --- | --- | --- |
| `--max-len` 默认值 | 64 | 512 | 库内有机构筑块很长：248 个的 SELFIES 中位数 44 个 token（只看二连接的边：中位数 36、最长 92；六连接有机节点 N704 有 298 个）；金标准 40 个库内 MOF 里有 7 个超过 64，会被截断成无效束 |
| 长度惩罚 | 恒为 α = 0.6，长度把 SOS 也算进去 | 默认关闭，长度不含 SOS | Python 的 `run_desc2mof` 调 `generate_beam` 时没开惩罚 |
| scaler 的 `eps` | 丢掉了，`std≈0` 时改成除以 1 | 与 Python 逐处一致：`(x − mean)/(std + 1e-6)` | 有 27 列描述符标准差恰为 0，这些列送进 Desc2MOF 的数完全不同 |
| MOF 名称 | 库内配体直接打印 SELFIES | 经 `selfies2bb` 还原为 `pcu+N101+E1` | 40 个金标准库内 MOF 里 36 个含 SELFIES 配体 |
| DDIM 步数 | 实际调用网络 `steps + 1` 次 | 恰好 `steps` 次 | `--steps 50` 就是 50 步 |
| 存活束输出 `[PAD]` | 在最后一个位置读解码器输出；导出的解码器不屏蔽 `[PAD]` 键 | 与 Python 的 `next_logits` 一样：在下标（非 `[PAD]` token 个数 − 1）处读输出，并屏蔽 `[PAD]` 键（行内出现 `[PAD]` 后，这个下标并不是最右边的非 `[PAD]` 位置） | 训练好的模型很少遇到，但一旦出现，束就和 Python 分叉。**请用新的 `scripts/export_onnx.py` 重新导出解码器** |
| 束搜索开销 | 每步对所有束跑解码器并复制记忆张量 | 只跑存活束，存活集合不变就不重新拷贝 | 结束的束不再浪费算力 |
| 健壮性 | 输入异常时静默出错 | 检查空运行、`topk` 过大、`max_len > 512`、非 standard scaler、metadata 长度不匹配 | 报清楚的错误 |
| 命令行 | 只有 `generate` | 新增 `inspect`、`validate`、`--hit-window`；汇总显示语法有效的束与新配体数；性质名称/单位取自 metadata | |

## 5. H₂ 发布权重端到端验证

在 Linux CPU 上用 18463 发布权重运行，目标为 25 g/L，采样 12 个描述符，批大小为 4，束宽为 3，DDIM 为 20 步，种子为 42。默认搜索有 35/36 条束通过语法。开启 `--constrain-grammar` 后有 36/36 条通过。两次均输出相同的 12 个 WMSE 低于 0.5 的结果，RF 预测均值为 24.90 g/L。

## 6. 历史基准

表格见英文版第 6 节。注意：那些数字是**修复之前**测的：当时 `max_len = 64`、GNMT α = 0.6 且长度计入 SOS、scaler 在 `std≈0` 时除以 1（不加 eps）、DDIM 多跑一步（`--steps 50` 实际调用 51 次）。只有前两项能用参数近似（`--max-len 64 --length-penalty 0.6`，而且现在长度不含 SOS），所以现版本无法复现这些数字。Rust 在“有效且 WMSE < 0.5”一列偏低（84–86% vs 97%）与 64 token 截断吻合；用新默认值重新测量尚未完成。

## 许可证

MIT，与 EGMOF 仓库相同（见 [`../LICENSE`](../LICENSE)，© 2026 Yeonghun Kang）。`docs/figures` 中的论文配图为 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)（Han、Kang 等，*Nat. Commun.* 2026）。
