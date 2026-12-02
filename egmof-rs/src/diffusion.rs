use anyhow::Result;
use ort::session::Session;
use ort::value::TensorRef;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    Ddpm,
    Ddim,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BetaScheduler {
    pub timestep: usize,
    pub betas: Vec<f32>,
    pub alphas: Vec<f32>,
    pub alphas_cumprod: Vec<f32>,
    pub sigmas: Vec<f32>,
}

impl BetaScheduler {
    pub fn new(timestep: usize, mode: &str, beta_start: f32, beta_end: f32) -> Result<Self> {
        let raw_betas: Vec<f32> = match mode {
            "linear" => (0..timestep)
                .map(|i| {
                    if timestep <= 1 {
                        beta_start
                    } else {
                        beta_start + (beta_end - beta_start) * (i as f32) / ((timestep - 1) as f32)
                    }
                })
                .collect(),
            "cosine" => {
                let s = 0.008f64;
                let steps = timestep + 1;
                let mut ac = Vec::with_capacity(steps);
                for i in 0..steps {
                    let x = (i as f64) / (timestep as f64);
                    let v = (((x + s) / (1.0 + s)) * std::f64::consts::FRAC_PI_2)
                        .cos()
                        .powi(2);
                    ac.push(v);
                }
                let ac0 = ac[0];
                for v in &mut ac {
                    *v /= ac0;
                }
                (1..steps)
                    .map(|i| {
                        let b = 1.0 - (ac[i] / ac[i - 1]);
                        b.clamp(0.0001, 0.9999) as f32
                    })
                    .collect()
            }
            other => anyhow::bail!("Unknown beta schedule: {other}"),
        };

        let mut betas = Vec::with_capacity(timestep + 1);
        betas.push(0.0);
        betas.extend(raw_betas);

        let alphas: Vec<f32> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alphas_cumprod = Vec::with_capacity(timestep + 1);
        let mut prod = 1.0f32;
        for &a in &alphas {
            prod *= a;
            alphas_cumprod.push(prod);
        }

        let mut sigmas = vec![0.0f32; timestep + 1];
        for i in 1..=timestep {
            let var = betas[i] * (1.0 - alphas_cumprod[i - 1]) / (1.0 - alphas_cumprod[i]);
            sigmas[i] = var.max(0.0).sqrt();
        }

        Ok(Self {
            timestep,
            betas,
            alphas,
            alphas_cumprod,
            sigmas,
        })
    }

    /// `steps` timesteps evenly spaced over `[1, T]`, in descending order, starting at `T`
    /// and ending at `1` (the DDIM "uniform" skip schedule). `steps` is clamped to `[1, T]`.
    pub fn ddim_timesteps(&self, steps: usize) -> Vec<usize> {
        let t_max = self.timestep;
        let steps = steps.clamp(1, t_max.max(1));
        if steps == 1 {
            return vec![t_max];
        }
        let span = (t_max - 1) as f64;
        let mut ts: Vec<usize> = (0..steps)
            .map(|i| 1 + ((i as f64) * span / ((steps - 1) as f64)).round() as usize)
            .collect();
        ts.dedup();
        ts.reverse();
        ts
    }
}

/// Reverse diffusion in the scaled descriptor space.
///
/// * `Ddpm`: ancestral sampling over all `T` steps, the same update as
///   `Prop2Desc.sample` in Python:
///   `x_{t-1} = (x_t - (1-a_t)/sqrt(1-abar_t) * eps) / sqrt(a_t) + sigma_t z`.
/// * `Ddim`: deterministic DDIM (eta = 0) on a sub-sampled schedule. Not in the Python
///   package; it reuses the same trained noise predictor (Song et al., 2021).
///
/// Returns row-major `[num_samples, dim]` (the zero-padding columns are cut off).
#[allow(clippy::too_many_arguments)]
pub fn sample_descriptors(
    session: &mut Session,
    scheduler: &BetaScheduler,
    num_samples: usize,
    dim: usize,
    padded_dim: usize,
    cond_scaled: f32,
    sampler: SamplerKind,
    steps: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = vec![0.0f32; num_samples * padded_dim];
    for v in &mut x {
        *v = StandardNormal.sample(&mut rng);
    }

    let mut model_in = vec![0.0f32; num_samples * 2 * padded_dim];

    match sampler {
        SamplerKind::Ddpm => {
            for t in (1..=scheduler.timestep).rev() {
                fill_cond_input(&x, cond_scaled, num_samples, padded_dim, &mut model_in);
                let pred_noise = run_unet(session, &model_in, num_samples, padded_dim, t as i64)?;

                let alpha_t = scheduler.alphas[t];
                let alpha_bar_t = scheduler.alphas_cumprod[t];
                let inv_sqrt_alpha = 1.0 / alpha_t.sqrt();
                let coef = (1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt();
                let sigma_t = scheduler.sigmas[t];

                for idx in 0..(num_samples * padded_dim) {
                    let mean = inv_sqrt_alpha * (x[idx] - coef * pred_noise[idx]);
                    let z: f32 = if t > 1 {
                        StandardNormal.sample(&mut rng)
                    } else {
                        0.0
                    };
                    x[idx] = mean + sigma_t * z;
                }
            }
        }
        SamplerKind::Ddim => {
            let schedule = scheduler.ddim_timesteps(steps);
            for (i, &t) in schedule.iter().enumerate() {
                fill_cond_input(&x, cond_scaled, num_samples, padded_dim, &mut model_in);
                let pred_noise = run_unet(session, &model_in, num_samples, padded_dim, t as i64)?;

                let t_prev = schedule.get(i + 1).copied().unwrap_or(0);
                ddim_update(
                    &mut x,
                    &pred_noise,
                    scheduler.alphas_cumprod[t],
                    scheduler.alphas_cumprod[t_prev],
                );
            }
        }
    }

    // Slice [B, 184] -> [B, 183]
    let mut out = vec![0.0f32; num_samples * dim];
    for b in 0..num_samples {
        out[b * dim..(b + 1) * dim].copy_from_slice(&x[b * padded_dim..b * padded_dim + dim]);
    }
    Ok(out)
}

/// One deterministic DDIM step (eta = 0), in place:
/// `x0 = (x_t - sqrt(1-abar_t) eps) / sqrt(abar_t)`, then
/// `x_prev = sqrt(abar_prev) x0 + sqrt(1-abar_prev) eps`.
pub fn ddim_update(x: &mut [f32], eps: &[f32], abar_t: f32, abar_prev: f32) {
    let (sa_t, s1_t) = (abar_t.sqrt(), (1.0 - abar_t).sqrt());
    let (sa_p, s1_p) = (abar_prev.sqrt(), (1.0 - abar_prev).sqrt());
    for (xi, &e) in x.iter_mut().zip(eps) {
        let x0 = (*xi - s1_t * e) / sa_t;
        *xi = sa_p * x0 + s1_p * e;
    }
}

fn fill_cond_input(
    x: &[f32],
    cond_scaled: f32,
    num_samples: usize,
    pad_dim: usize,
    out: &mut [f32],
) {
    for b in 0..num_samples {
        let x_row = &x[b * pad_dim..(b + 1) * pad_dim];
        let ch0 = &mut out[b * 2 * pad_dim..b * 2 * pad_dim + pad_dim];
        ch0.copy_from_slice(x_row);
        let ch1 = &mut out[b * 2 * pad_dim + pad_dim..(b + 1) * 2 * pad_dim];
        ch1.fill(cond_scaled);
    }
}

fn run_unet(
    session: &mut Session,
    model_in: &[f32],
    num_samples: usize,
    pad_dim: usize,
    t: i64,
) -> Result<Vec<f32>> {
    let x_tensor = TensorRef::from_array_view(([num_samples, 2, pad_dim], model_in))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t_vec = vec![t; num_samples];
    let t_tensor = TensorRef::from_array_view(([num_samples], t_vec.as_slice()))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let outputs = session
        .run(ort::inputs!["x" => x_tensor, "t" => t_tensor])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beta_scheduler_linear() {
        let sched = BetaScheduler::new(1000, "linear", 0.0001, 0.02).unwrap();
        assert_eq!(sched.betas.len(), 1001);
        assert_eq!(sched.betas[0], 0.0);
        assert!((sched.betas[1] - 0.0001).abs() < 1e-7);
        assert!((sched.betas[1000] - 0.02).abs() < 1e-6);
        assert!(sched.alphas_cumprod[1000] > 0.0 && sched.alphas_cumprod[1000] < 1e-3);
    }

    #[test]
    fn test_ddim_schedule_descending() {
        let sched = BetaScheduler::new(1000, "linear", 0.0001, 0.02).unwrap();
        for steps in [1usize, 2, 10, 50, 999, 1000, 5000] {
            let ts = sched.ddim_timesteps(steps);
            assert_eq!(ts.len(), steps.min(1000), "exactly `steps` network calls");
            assert_eq!(*ts.first().unwrap(), 1000);
            if steps > 1 {
                assert_eq!(*ts.last().unwrap(), 1);
            }
            assert!(ts.windows(2).all(|w| w[0] > w[1]));
        }
    }

    #[test]
    fn sigma_one_is_zero_and_matches_posterior_variance() {
        // beta_0 = 0 is prepended, so abar_0 = 1 and the t = 1 step adds no noise,
        // exactly as in the Python BetaScheduler.
        let s = BetaScheduler::new(1000, "linear", 0.0001, 0.02).unwrap();
        assert_eq!(s.sigmas[1], 0.0);
        let t = 500;
        let var = s.betas[t] * (1.0 - s.alphas_cumprod[t - 1]) / (1.0 - s.alphas_cumprod[t]);
        assert!((s.sigmas[t] - var.sqrt()).abs() < 1e-7);
        assert!(
            s.sigmas[t] * s.sigmas[t] <= s.betas[t] + 1e-9,
            "posterior var <= beta_t"
        );
    }

    #[test]
    fn ddim_with_oracle_noise_recovers_x0() {
        // If the network predicted the true noise, x_t = sqrt(abar) x0 + sqrt(1-abar) eps,
        // a single DDIM jump to abar_prev = 1 (t = 0) must return x0 exactly.
        let s = BetaScheduler::new(1000, "linear", 0.0001, 0.02).unwrap();
        let x0 = [0.3f32, -1.2, 2.0];
        let eps = [0.5f32, -0.1, 1.3];
        let abar = s.alphas_cumprod[700];
        let mut x: Vec<f32> = x0
            .iter()
            .zip(eps)
            .map(|(&a, e)| abar.sqrt() * a + (1.0 - abar).sqrt() * e)
            .collect();
        ddim_update(&mut x, &eps, abar, s.alphas_cumprod[0]);
        for (a, b) in x.iter().zip(x0) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn cosine_schedule_is_clipped() {
        let s = BetaScheduler::new(100, "cosine", 0.0, 0.0).unwrap();
        assert!(s.betas[1..].iter().all(|&b| (0.0001..=0.9999).contains(&b)));
        assert!(BetaScheduler::new(10, "quadratic", 0.0, 0.0).is_err());
    }
}
