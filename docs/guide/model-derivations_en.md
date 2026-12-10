# Following a hydrogen uptake target through EGMOF

[中文](model-derivations.md) · [Study guide](README.md) · [English README](../../README_en.md)

Request a hydrogen uptake of 25 g/L at 5 bar. How does that number reach the neural network? Why might a lower-probability recipe win? This worked example follows both questions through the Python implementation. **The scaler statistics, weights and tensor layouts come from the fork. The noise, candidate sequences and their errors are illustrative.** The numbers below can be checked without model checkpoints. [H₂ task configuration](../../config/h2uptake/18463.yaml) · [Generation entry point](../../src/egmof/egmof.py#L491-L542)

## 1. How many recipes fit one property?

Let $y$ denote uptake under the given conditions, $x$ the 183 descriptors, and $s$ a sequence of tokens describing a building recipe. Combining the two learned conditional distributions gives the proposal model

$$
p(s\mid y)=\int p_\phi(s\mid x)\,p_\theta(x\mid y)\,\mathrm{d}x .
$$

The model passes all information between these stages through $x$. A fixed $y$ can yield different descriptor vectors, and several recipes can share the same summary descriptors. The program searches a finite beam for each sampled $x$ and applies grammar and regression checks. Recipe frequencies in its final output consequently depend on the beam width and acceptance threshold. [Paper and Fig. 1](https://arxiv.org/abs/2511.03122) · [Search and selection](../../src/egmof/generate.py)

### From a scalar to a second input channel

The task configuration records $\mu_y=15.8729038$ and $\sigma_y=7.4924782$. With $\delta=10^{-6}$, the standardized target is

$$
c=\frac{25-\mu_y}{\sigma_y+\delta}\approx 1.21817 .
$$

The request lies about 1.22 standard deviations above the training mean. In this configuration the U-Net needs a length divisible by two. During training the code pads 183 clean coordinates to length 184 before adding noise. It broadcasts $c$ along that axis and concatenates it with the noisy descriptor to form an input of shape $(B,2,184)$. Every coordinate receives the same property request. The timestep $t$ enters separately. Proximity along the convolution axis reflects the **order of descriptor names**. Neighboring positions can refer to different, spatially distant parts of the crystal. [Padding and conditioning](../../src/egmof/prop2desc/model.py#L93-L152) · [Feature order](../../src/egmof/desc2mof/data/feature_name.txt)

## 2. Follow one void-fraction coordinate at step 500

Take $x_0=0.5$ in the diffusion model's standardized coordinate for $vf$, the void fraction. One forward step adds independent standard normal noise $z_t$:

$$
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,z_t,\qquad \alpha_t=1-\beta_t .
$$

Substituting successive steps gives $x_0$ the coefficient $\sqrt{\bar\alpha_t}$, with $\bar\alpha_t=\prod_{j=1}^t\alpha_j$. The accumulated independent Gaussians have variance $v_t=\alpha_t v_{t-1}+1-\alpha_t$. Starting from $v_0=0$ yields $v_t=1-\bar\alpha_t$. Training can therefore sample any step in one operation:

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,1).
$$

The schedule increases $\beta$ linearly from 0.0001 to 0.02 in 1000 steps. At step 500, $\bar\alpha_t\approx0.07859$. Choosing effective noise $\epsilon=0.25$ gives $x_t\approx0.38014$. The network learns a noise prediction from $(x_t,t,c)$. The optimum for square loss is the conditional mean $\mathbb E[\epsilon\mid x_t,t,c]$, since the conditional expected squared error decomposes into the conditional variance plus the squared deviation from that mean. [Schedule and forward sample](../../src/egmof/prop2desc/scheduler.py#L29-L102) · [DDPM paper](https://arxiv.org/abs/2006.11239)

Suppose the network predicts $\hat\epsilon=0.20$. Rearranging the forward equation gives the implied clean-coordinate estimate

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}\approx 0.67121 .
$$

Underestimating the noise by 0.05 overestimates the clean coordinate by about 0.171. The amplification factor is $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$. The sampler takes a smaller step with reverse mean and variance

$$
m_t=\frac{x_t-\beta_t\hat\epsilon/\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}},\qquad
\tilde\beta_t=\beta_t\,\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
$$

This gives $x_{499}\approx0.37996+0.10016z$ with a fresh standard normal draw $z$. At $t=1$, $\bar\alpha_0=1$ makes the final variance zero. [Reverse loop](../../src/egmof/prop2desc/model.py#L190-L212) · [Schedule tests](../../tests/test_diffusion_math.py)

### Why does the same void fraction acquire a different value?

Suppose sampling ends at diffusion coordinate $0.5$. The task-specific $vf$ has mean 0.56573 and standard deviation 0.20784. Convert it to physical units, then express it using the general Desc2MOF training statistics:

$$
v=0.56572647+0.5(0.20784460+\delta)\approx0.66965,\qquad
x_{\mathrm{dec}}=\frac{v-0.46596188}{0.25822191+\delta}\approx0.78880 .
$$

The physical void fraction is about 67%. The values 0.5 and 0.78880 locate that same fraction in the distributions of two training sets. Passing the diffusion coordinate straight to the decoder would silently change the porosity requested. [Diffusion scaler](../../src/egmof/prop2desc/utils.py#L94-L122) · [Decoder means](../../src/egmof/desc2mof/data/mean_all.csv) · [Decoder standard deviations](../../src/egmof/desc2mof/data/std_all.csv)

## 3. Learning token frequencies and coordination constraints

The decoder factors the sequence probability as $\prod_j p_\phi(s_j\mid s_{<j},x)$. Training supplies the reference prefix and a causal mask hides future tokens. Consider a position with three options: the correct six-connected block, another compatible block, and a block with the wrong connectivity. Give them probabilities $(0.6,0.1,0.3)$. The position contributes $-\log(0.6)\approx0.511$ to the sum of cross-entropies, and the probability mass on incompatible choices is 0.3.

Let $V_{ij}$ contain the vocabulary entries compatible with position $j$ of sample $i$. **This fork** trains with

$$
\mathcal L=-\frac{1}{N}\sum_{(i,j)\in I}\log p_{ij}(s_{ij})
+\frac{\lambda}{B}\sum_i\sum_j\sum_{v\notin V_{ij}}p_{ij}(v).
$$

Here $I$ contains the non-PAD targets, $N=|I|$, and $B$ is the batch size. Masks use the reference topology, node connectivities and the two connections expected for each edge block. The training YAML specifies $\lambda=0.1$. For one sample and one supervised position, the loss is approximately $0.511+0.030=0.541$. Move 0.2 probability mass from the incompatible block to the alternative compatible block. The correct token still has probability 0.6, yet the loss falls to 0.521. In a real batch the auxiliary term **sums** over positions per sequence, while cross-entropy **averages** over non-PAD targets in the batch. Longer sequences can therefore contribute more auxiliary loss. [Mask construction and reduction](../../src/egmof/desc2mof/model.py#L105-L188) · [Training branch](../../src/egmof/desc2mof/model.py#L338-L382) · [Configuration](../../config/desc2mof_training_config.yaml)

### Computing one beam-search step

For batch size $B$, beam width $K$ and vocabulary size $V$, each active prefix produces $V$ logits. The candidate score adds `log_softmax(logits / temperature)` to the parent beam's cumulative log probability. The code reshapes $(B,K,V)$ to $(B,KV)$ and selects the largest $K$ entries in each row. If $V=4$ and the selected flat index is 6, `6 // 4 = 1` is the parent beam and `6 % 4 = 2` is its new token, both indexed from zero. A batched `gather` recovers the full parent sequences. A completed beam can append only EOS, with zero incremental log probability. The default ranks candidates by raw cumulative log probability. [Beam search](../../src/egmof/desc2mof/model.py#L1677-L1843)

The encoder runs once for the descriptor batch. At each generation step, `next_logits` processes the current prefix of length $\ell$ again. Each layer's self-attention and cross-attention compare $\ell\times\ell$ and $\ell\times183$ pairs of positions, respectively. Wider beams create more parallel prefixes, while longer sequences incur repeated computation. Actual lengths at EOS and beam width help explain runtime differences between requests using the same weights. [Prefix decoder and encoder memory](../../src/egmof/desc2mof/model.py#L1692-L1796)

## 4. Why a less probable recipe wins

Use the H₂ configuration's weights $w_{vf}=0.8028444$ and $w_{sa}=0.0812072$. All 183 weights sum to approximately one. Suppose the other 181 residuals vanish for all three illustrative candidates. Residuals below are in **Desc2MOF-standardized coordinates**. Higher cumulative log probabilities rank first during search.

| Beam | Cumulative log probability | Grammar passes | $vf$ residual | $sa$ residual | WMSE |
| --- | ---: | :---: | ---: | ---: | ---: |
| A | −1.2 | yes | 0.60 | 0.10 | 0.28984 |
| B | −1.7 | yes | 0.15 | 0.70 | 0.05786 |
| C | −2.2 | no | 0.00 | 0.00 | 0.00000 |

The normalized weighted square error is a quadratic form with a diagonal weight matrix:

$$
D=\frac{(\hat x-x)^\mathsf{T} W(\hat x-x)}{\operatorname{tr}W},\qquad
W=\operatorname{diag}(w_1,\ldots,w_{183}).
$$

The grammar mask excludes C even though its distance is zero. B wins because its smaller void-fraction error outweighs its larger surface-area error. The $vf$ residual of 0.15 corresponds to a physical difference of about $0.15\times0.25822=0.0387$, or 3.87 percentage points. B passes a threshold of 0.1. A threshold exactly equal to its unrounded score rejects it under the strict comparison. Assigning equal weights to all coordinates would reverse the ranking: the sums of squared errors for A and B are 0.37 and 0.5125. [WMSE](../../src/egmof/generate.py#L9-L17) · [Selection and threshold](../../src/egmof/generate.py#L149-L185)

**Check the configuration when interpreting output rows.** With weights, the program picks the valid beam with the smallest WMSE. The current unweighted Python branch picks beam 0 and retains the group if *any* beam is valid. It can therefore return an invalid first beam when a later one passes. With `return_descriptor=True`, output columns contain the selected recipe's MOF2Desc regression converted to physical units. If a predictor and scaler are loaded, `pred_value` gives a random-forest estimate. Confirming uptake requires independent evaluation of the assembled crystal. [Output table](../../src/egmof/generate.py#L158-L194) · [Adsorption and evaluation](en/06-evaluation-adsorption.md)

## 5. Recompute the example

This standard-library Python snippet checks the step-500 noisy coordinate, the implied clean estimate and the two valid beam scores.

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

Three repository tests probe the reverse variance at the first step, the gradient of the combination loss, and a candidate exactly at the threshold. [Diffusion tests](../../tests/test_diffusion_math.py) · [Combination-loss tests](../../tests/test_research_features.py#L215-L263) · [Selection tests](../../tests/test_selection.py)
