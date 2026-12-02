# 第 3 章 · Prop2Desc：从一个数扩散出一个描述符

> English: [../en/03-diffusion-prop2desc.md](../en/03-diffusion-prop2desc.md) · 目录：[../README.md](../README.md)

**目标**

1. 推导 `src/egmof/prop2desc/` 实现的三个 DDPM 公式，并指出每个公式对应哪一行代码。
2. 理解目标性质是怎么进入网络的（它只是第二个输入通道）。
3. 理解 DDIM：只存在于 `egmof-rs` 的 50 步采样器，以及它为什么可以直接复用训练好的网络。

Prop2Desc 回答的问题是：*“给我一些 H₂ 吸附量约 25 g/L 的 MOF 的 183 维描述符”*。它是一个一维**去噪扩散概率模型**（DDPM），输入是补齐后的描述符（183 → 184 个值），条件是缩放后的目标值。

---

## 3.1 前向过程：故意把数据毁掉

固定方差序列 `β_1 … β_T`（`T = 1000`，从 1e-4 线性增到 0.02，见 `scheduler.py`），每一步加一点噪声：

```
q(x_t | x_{t-1}) = N( sqrt(1-β_t) · x_{t-1},  β_t · I )
```

记 `α_t = 1 − β_t`、`ᾱ_t = Π_{s≤t} α_s`。高斯的复合仍是高斯，所以可以从数据一步跳到任意时刻：

```
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0,  (1 − ᾱ_t) · I )
x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε,   ε ~ N(0, I)          (1)
```

*代码*：`BetaScheduler.q_sample` 就是 (1)。由于 `ᾱ_1000 ≈ 4·10⁻⁵`，`x_1000` 基本是纯噪声，所以采样从 `torch.randn` 开始。

**下标约定**：`_get_betas` 在最前面补了一个 `β_0 = 0`，缓冲区长度为 1001，`ᾱ_0 = 1`。第 `t` 步直接用下标 `t`，`t = 0` 表示“干净数据”。Rust 的 `BetaScheduler` 沿用这个约定，单元测试 `sigma_one_is_zero_and_matches_posterior_variance` 专门检查它。

## 3.2 反向过程与训练损失

如果知道 `x_0`，往回走一步的分布有闭式解（两个高斯的贝叶斯公式）：

```
q(x_{t-1} | x_t, x_0) = N( μ̃_t, β̃_t I ),
β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t)                                   (2)
```

用 (1) 把 `x_0` 写成 `x_t` 和 `ε` 的函数代进去，得到

```
μ̃_t = ( x_t − (1−α_t)/sqrt(1−ᾱ_t) · ε ) / sqrt(α_t)                  (3)
```

我们不知道 `ε`，于是让网络 `ε_θ(x_t, t, c)` 去预测它。Ho 等（2020）证明，重新加权后的变分下界化简为普通回归：

```
L = E_{x_0, t, ε} || ε − ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1−ᾱ_t) ε, t, c ) ||²     (4)
```

*代码*：`Prop2Desc.diffusion_loss` 采样 `t ~ U{1..T}`（`uniform_sample_t`），用 (1) 加噪，返回 `F.mse_loss(pred_noise, noise)`，正是 (4)。

## 3.3 采样（`EGMOF.generate` 实际运行的部分）

从 `x_T ~ N(0, I)` 出发，对 `t = T … 1`：

```
x_{t−1} = ( x_t − (1−α_t)/sqrt(1−ᾱ_t) · ε_θ(x_t, t, c) ) / sqrt(α_t)  +  σ_t z,   σ_t² = β̃_t    (5)
```

*代码*：Python 的 `Prop2Desc.sample`，Rust 的 `diffusion.rs` 中 `SamplerKind::Ddpm`。注意 `ᾱ_0 = 1` 使得 `σ_1 = 0`，最后一步不加噪声。每批要调用网络 1,000 次：在 `egmof-rs` README 基准表的 Python 一行里，它占 25.4 s 中的 12.3 s，约为一半，与 Desc2MOF 束搜索（12.7 s）相当。

## 3.4 条件注入：性质就是第二个通道

`get_cond_batch` 把缩放后的目标值广播成 `[B, 1, 184]` 的张量，与 `x_t` 拼接，得到 `[B, 2, 184]` 送进 `Unet1D`。没有分类器引导，也没有无分类器引导。训练时网络看到的是每个训练 MOF 的真实性质；采样时填入你*想要*的值。Rust 引擎在 `fill_cond_input` 里构造同样的双通道张量。

目标值用该性质的训练均值和标准差做 z 分数（H₂ 任务 `config/h2uptake/18463.yaml` 中 `target_mean = 15.87`、`target_std = 7.49` g/L）。要 25 g/L 就是要 `z ≈ 1.2`；要 80 g/L（`z ≈ 8.6`）就是让网络远远外推到它从没见过的区域，别指望奇迹。`egmof-rs` 默认的命中窗口是 ±`target_std`，也就是训练分布的 ±1σ。

## 3.5 一段话讲完一维 U-Net

`unet.py` 是图像扩散里 U-Net 的一维版本：下采样路径（ResNet 块 + 线性注意力，长度 184 → 92）、带完整注意力的瓶颈层、带跳连的上采样路径（回到 184），正弦时间步嵌入通过 FiLM（`x · (scale + 1) + shift`）注入每个 ResNet 块。主 README 第 4.1 节的逐层表格列出了所有张量形状。为什么补到 184？下采样卷积把长度减半，长度必须能被 `dim_mults[-1] = 2` 整除。

## 3.6 DDIM：50 步代替 1,000 步（仅 Rust）

Song、Meng、Ermon（2021）注意到，训练损失 (4) 只约束了边缘分布 `q(x_t | x_0)`，并没有约束一步步的马尔可夫链。很多非马尔可夫过程共享同样的边缘分布，其中一个是**确定性**的。用网络对干净样本的估计

```
x̂_0 = ( x_t − sqrt(1−ᾱ_t) · ε_θ ) / sqrt(ᾱ_t)                             (6)
x_{t'} = sqrt(ᾱ_{t'}) · x̂_0 + sqrt(1−ᾱ_{t'}) · ε_θ        对任意 t' < t       (7)
```

就可以沿着一条短的子序列 `T = τ_1 > τ_2 > … > τ_S = 1 → 0` 跳着走。*代码*：`diffusion.rs` 的 `ddim_update`；`ddim_timesteps(S)` 恰好返回 `S` 个均匀分布的时间步。单元测试 `ddim_with_oracle_noise_recovers_x0` 检查关键恒等式：如果 `ε_θ` 就是真实噪声，一步跳到 `t' = 0` 恰好还原 `x_0`。

因为复用同一个 `ε_θ`，DDIM 不需要重新训练；代价是样本分布会有（通常很小的）变化。`egmof-rs` README 的基准表显示，UNet 调用次数少约 20 倍（51 次而不是 1,000 次；第 7 章修复之前 `--steps 50` 实际调用 51 次）时，随机森林预测的命中率相近（96.4% 对 100%），不过那张表测于对拍修复之前。请把 DDIM 结果理解为“同一个模型、换了采样器”，而不是论文的方法本身。

> 📖 **教材对应**
> * Prince《Understanding Deep Learning》（MIT Press, 2023）**第 18 章 “Diffusion models”**：前向过程、重参数化 (1)、后验 (2)–(3)、ε 损失 (4)，并讨论了 DDIM 等更快的采样器。
> * Bishop & Bishop《Deep Learning: Foundations and Concepts》（Springer, 2024）**第 20 章 “Diffusion Models”**。
> * Murphy《Probabilistic Machine Learning: Advanced Topics》（MIT Press, 2023）**第 25 章 “Diffusion models”**（也讲了基于 score 的视角）。
> * (2) 用到的高斯条件分布：Bishop《Pattern Recognition and Machine Learning》（2006）**§2.3**；变分下界里的 KL 散度：Cover & Thomas《Elements of Information Theory》**第 2 章**。
> * 原始论文：Sohl-Dickstein 等 ICML 2015；Ho、Jain、Abbeel NeurIPS 2020（DDPM）；Song、Meng、Ermon ICLR 2021（DDIM）；Nichol & Dhariwal ICML 2021（余弦调度，`scheduler.py` 也实现了）。

## 习题

1. 证明若 `x_0` 方差为 1，则对每个 `t` 都有 `Var[x_t] = 1`。为什么这是扩散前要先对描述符做 z 分数的理由（第 2 章）？
2. 用 `BetaScheduler(1000)` 打印 `t = 1, 250, 500, 750, 1000` 时的 `sqrt(ᾱ_t)`。信噪比 `ᾱ_t / (1 − ᾱ_t)` 在哪个 `t` 等于 1？
3. 在 (5) 中令 `σ_t = 0`，结果和 1,000 步全走的 DDIM 一样吗？（把 (5) 与 `t' = t − 1` 时的 (6)–(7) 比较。）
4. *（读代码）* `Prop2Desc.sample` 在哪里去掉补齐的那一列？`egmof-rs` 又在哪里？

<details><summary>提示</summary>

1. `ᾱ_t · 1 + (1 − ᾱ_t) = 1`。没缩放的描述符（例如 `cv` 约 10⁴）根本不会被单位方差的噪声“毁掉”。
2. `sqrt(ᾱ_t)` ≈ 1.000、0.724、0.280、0.058、0.006；信噪比在 `t ≈ 259` 处穿过 1。
3. 不一样。两者对 `x_t` 的系数都是 `1/sqrt(α_t)`，但 DDIM 一步中 `ε_θ` 的系数约为 σ = 0 DDPM 的一半（≈ `−β_t / (2·sqrt(α_t)·sqrt(1−ᾱ_t))` 对 `−β_t / (sqrt(α_t)·sqrt(1−ᾱ_t))`；在本仓库的调度下，`t ≥ 10` 时比值都在 0.50–0.52 之间；只有最后几步不同，`t = 1` 时两者给出同一步），所以在 `β_t` 的一阶就已经不同：σ = 0 的 DDPM 是去掉噪声的反向 SDE 漂移，DDIM 对应概率流 ODE，其中 score 项只有一半。
4. Python：`decode(x_t[:, :, : self.dim])`；Rust：`sample_descriptors` 末尾的拷贝循环。
</details>
