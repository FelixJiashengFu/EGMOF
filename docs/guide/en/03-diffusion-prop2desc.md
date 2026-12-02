# Chapter 3 · Prop2Desc: diffusion from a number to a descriptor

> 中文版: [../zh/03-diffusion-prop2desc.md](../zh/03-diffusion-prop2desc.md) · Index: [../README.md](../README.md)

**Goals**

1. Derive the three DDPM formulas that `src/egmof/prop2desc/` implements, and point to the line that implements each.
2. Understand how the target property enters the network (it is just a second input channel).
3. Understand DDIM, the 50-step sampler that exists only in `egmof-rs`, and why it may reuse the same trained network.

Prop2Desc answers: *"give me 183-D descriptors of MOFs whose H₂ uptake is about 25 g/L"*. It is a 1-D **denoising diffusion probabilistic model** (DDPM) whose input is the padded descriptor (183 → 184 values) and whose condition is the scaled target value.

---

## 3.1 The forward process: destroying data on purpose

Fix a variance schedule `β_1 … β_T` (`T = 1000`, linear from 1e-4 to 0.02, `scheduler.py`). Noise the data a little at a time:

```
q(x_t | x_{t-1}) = N( sqrt(1-β_t) · x_{t-1},  β_t · I )
```

With `α_t = 1 − β_t` and `ᾱ_t = Π_{s≤t} α_s`, a product of Gaussians is Gaussian, so we can jump straight from data to any step:

```
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0,  (1 − ᾱ_t) · I )
x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε,   ε ~ N(0, I)          (1)
```

*Code:* `BetaScheduler.q_sample` is exactly (1). Since `ᾱ_1000 ≈ 4·10⁻⁵`, `x_1000` is essentially pure noise; that is why sampling starts from `torch.randn`.

**Index convention.** `_get_betas` prepends `β_0 = 0`, so the buffers have length 1001 and `ᾱ_0 = 1`. Step `t` uses index `t` directly; `t = 0` means "clean data". The Rust `BetaScheduler` copies this convention; its unit test `sigma_one_is_zero_and_matches_posterior_variance` checks it.

## 3.2 The reverse process and the training loss

If we knew `x_0`, the step back would be Gaussian with closed form (Bayes on two Gaussians):

```
q(x_{t-1} | x_t, x_0) = N( μ̃_t, β̃_t I ),
β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t)                                   (2)
```

Substituting `x_0` from (1) in terms of `x_t` and `ε` gives

```
μ̃_t = ( x_t − (1−α_t)/sqrt(1−ᾱ_t) · ε ) / sqrt(α_t)                  (3)
```

We do not know `ε`, so a network `ε_θ(x_t, t, c)` predicts it. Ho *et al.* (2020) showed that a reweighted variational bound reduces to the plain regression

```
L = E_{x_0, t, ε} || ε − ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1−ᾱ_t) ε, t, c ) ||²     (4)
```

*Code:* `Prop2Desc.diffusion_loss` samples `t ~ U{1..T}` (`uniform_sample_t`), noises with (1), and returns `F.mse_loss(pred_noise, noise)`, which is (4).

## 3.3 Sampling (what `EGMOF.generate` runs)

Start from `x_T ~ N(0, I)`; for `t = T … 1`:

```
x_{t−1} = ( x_t − (1−α_t)/sqrt(1−ᾱ_t) · ε_θ(x_t, t, c) ) / sqrt(α_t)  +  σ_t z,   σ_t² = β̃_t    (5)
```

*Code:* `Prop2Desc.sample` (Python) and `diffusion.rs`, `SamplerKind::Ddpm` (Rust). Note `σ_1 = 0` because `ᾱ_0 = 1`, so the last step adds no noise. 1,000 network calls per batch: in the Python row of the `egmof-rs` README benchmark this takes 12.3 s of 25.4 s, about half the run and on a par with Desc2MOF beam search (12.7 s).

## 3.4 Conditioning: the property is a second channel

`get_cond_batch` broadcasts the scaled target to a `[B, 1, 184]` tensor and concatenates it to `x_t`, giving a `[B, 2, 184]` input to `Unet1D`. Nothing fancier, no classifier or classifier-free guidance. During training the network sees the real property of each training MOF; at sampling time you put in the value you *want*. The Rust engine builds the same 2-channel tensor in `fill_cond_input`.

The target is z-scored with the training mean and std of the property (`target_mean = 15.87`, `target_std = 7.49` g/L for H₂ in `config/h2uptake/18463.yaml`). Asking for 25 g/L means asking for `z ≈ 1.2`; asking for 80 g/L (`z ≈ 8.6`) is asking the network to extrapolate far outside anything it has seen, so do not expect miracles. The default hit window in `egmof-rs` is ±`target_std`, i.e. ±1σ of the training distribution.

## 3.5 The 1-D U-Net in one paragraph

`unet.py` is a 1-D version of the U-Net used in image diffusion: a down path (ResNet blocks + linear attention, length 184 → 92), a bottleneck with full attention, an up path with skip connections back to length 184, and a sinusoidal timestep embedding injected into every ResNet block via FiLM (`x · (scale + 1) + shift`). The README's layer table (section 4.1) lists every tensor shape. Why padding to 184? The down-sampling convolution halves the length, so the length must be divisible by `dim_mults[-1] = 2`.

## 3.6 DDIM: 50 steps instead of 1,000 (Rust only)

Song, Meng & Ermon (2021) observed that the training loss (4) only constrains the marginals `q(x_t | x_0)`, not the step-to-step chain. Many non-Markovian processes share those marginals, and one of them is **deterministic**. Using the network's estimate of the clean sample,

```
x̂_0 = ( x_t − sqrt(1−ᾱ_t) · ε_θ ) / sqrt(ᾱ_t)                             (6)
x_{t'} = sqrt(ᾱ_{t'}) · x̂_0 + sqrt(1−ᾱ_{t'}) · ε_θ        for any t' < t    (7)
```

so we can jump along a short sub-sequence `T = τ_1 > τ_2 > … > τ_S = 1 → 0`. *Code:* `ddim_update` in `diffusion.rs`; `ddim_timesteps(S)` returns exactly `S` evenly spaced steps. The unit test `ddim_with_oracle_noise_recovers_x0` checks the key identity: if `ε_θ` were the true noise, one jump to `t' = 0` returns `x_0` exactly.

Because the same `ε_θ` is reused, DDIM needs no retraining. The cost is a (usually small) change in the sample distribution; the `egmof-rs` README benchmark measured a comparable RF-predicted hit rate (96.4 % vs. 100 %) with about 20× fewer UNet calls (51 instead of 1,000: before the Chapter 7 fix, `--steps 50` made 51 calls), though that table predates the parity fixes. Treat DDIM results as "same model, different sampler", not as the paper's method.

> 📖 **Textbook link.**
> * Prince, *Understanding Deep Learning* (MIT Press, 2023), **Ch. 18 "Diffusion models"**: forward process, reparameterisation (1), the posterior (2)–(3), the ε-loss (4), plus a discussion of faster samplers such as DDIM.
> * Bishop & Bishop, *Deep Learning: Foundations and Concepts* (Springer, 2024), **Ch. 20 "Diffusion Models"**.
> * Murphy, *Probabilistic Machine Learning: Advanced Topics* (MIT Press, 2023), **Ch. 25 "Diffusion models"** (also covers the score-based view).
> * Gaussian conditioning used in (2): Bishop, *Pattern Recognition and Machine Learning* (2006), **§2.3**. KL divergence in the variational bound: Cover & Thomas, *Elements of Information Theory*, **Ch. 2**.
> * Original papers: Sohl-Dickstein *et al.*, ICML 2015; Ho, Jain & Abbeel, NeurIPS 2020 (DDPM); Song, Meng & Ermon, ICLR 2021 (DDIM); Nichol & Dhariwal, ICML 2021 (cosine schedule, also implemented in `scheduler.py`).

## Exercises

1. Show that `Var[x_t] = 1` for every `t` if `x_0` has unit variance. Why is this a reason to z-score descriptors before diffusion (Chapter 2)?
2. Using `BetaScheduler(1000)`, print `sqrt(ᾱ_t)` at `t = 1, 250, 500, 750, 1000`. At which `t` is the signal-to-noise ratio `ᾱ_t / (1 − ᾱ_t)` equal to 1?
3. In (5), set `σ_t = 0`. Is the result the same as DDIM with all 1,000 steps? (Compare (5) with (6)–(7) for `t' = t − 1`.)
4. *(Code reading)* Where does `Prop2Desc.sample` remove the padding column, and where does `egmof-rs` do it?

<details><summary>Hints</summary>

1. `ᾱ_t · 1 + (1 − ᾱ_t) = 1`. Unscaled descriptors (e.g. `cv` ~ 10⁴) would not be "destroyed" by unit noise.
2. `sqrt(ᾱ_t)` ≈ 1.000, 0.724, 0.280, 0.058, 0.006; the SNR crosses 1 at `t ≈ 259`.
3. No. Both multiply `x_t` by `1/sqrt(α_t)`, but the `ε_θ` coefficient of the DDIM step is about half that of σ = 0 DDPM (≈ `−β_t / (2·sqrt(α_t)·sqrt(1−ᾱ_t))` vs. `−β_t / (sqrt(α_t)·sqrt(1−ᾱ_t))`; on this schedule the ratio is 0.50–0.52 for every `t ≥ 10`; only the very last steps differ, and at `t = 1` both give the same step). So they already differ at first order in `β_t`: σ = 0 DDPM is the reverse-SDE drift without its noise, DDIM the probability-flow ODE, whose score term is half as large.
4. Python: `decode(x_t[:, :, : self.dim])`; Rust: the final copy loop in `sample_descriptors`.
</details>
