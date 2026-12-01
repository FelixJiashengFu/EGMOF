use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;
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
                    let v = (((x + s) / (1.0 + s)) * std::f64::consts::FRAC_PI_2).cos().powi(2);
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

    pub fn ddim_timesteps(&self, steps: usize) -> Vec<usize> {
        let steps = steps.max(1).min(self.timestep);
        let mut ts = Vec::with_capacity(steps);
        for i in 0..steps {
            let t = 1 + (i * (self.timestep - 1)) / steps.max(1);
            ts.push(t);
        }
        ts.sort_unstable();
        ts.dedup();
        if *ts.last().unwrap_or(&1) != self.timestep {
            ts.push(self.timestep);
        }
        ts.reverse();
        ts
    }
}

pub fn sample_descriptors(
    session: &mut Session,
    scheduler: &BetaScheduler,
    num_samples: usize,
    cond_scaled: f32,
    sampler: SamplerKind,
    steps: usize,
    seed: u64,
) -> Result<Vec<f32>> {
    const DIM: usize = 183;
    const PAD_DIM: usize = 184;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = vec![0.0f32; num_samples * PAD_DIM];
    for v in &mut x {
        *v = StandardNormal.sample(&mut rng);
    }

    let mut model_in = vec![0.0f32; num_samples * 2 * PAD_DIM];

    match sampler {
        SamplerKind::Ddpm => {
            for t in (1..=scheduler.timestep).rev() {
                fill_cond_input(&x, cond_scaled, num_samples, PAD_DIM, &mut model_in);
                let pred_noise = run_unet(session, &model_in, num_samples, PAD_DIM, t as i64)?;

                let alpha_t = scheduler.alphas[t];
                let alpha_bar_t = scheduler.alphas_cumprod[t];
                let inv_sqrt_alpha = 1.0 / alpha_t.sqrt();
                let coef = (1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt();
                let sigma_t = scheduler.sigmas[t];

                for idx in 0..(num_samples * PAD_DIM) {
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
                fill_cond_input(&x, cond_scaled, num_samples, PAD_DIM, &mut model_in);
                let pred_noise = run_unet(session, &model_in, num_samples, PAD_DIM, t as i64)?;

                let alpha_bar_t = scheduler.alphas_cumprod[t];
                let sqrt_alpha_bar_t = alpha_bar_t.sqrt();
                let sqrt_one_minus_t = (1.0 - alpha_bar_t).sqrt();

                let t_prev = if i + 1 < schedule.len() {
                    schedule[i + 1]
                } else {
                    0
                };
                let alpha_bar_prev = scheduler.alphas_cumprod[t_prev];
                let sqrt_alpha_bar_prev = alpha_bar_prev.sqrt();
                let sqrt_one_minus_prev = (1.0 - alpha_bar_prev).sqrt();

                for idx in 0..(num_samples * PAD_DIM) {
                    let x0_pred = (x[idx] - sqrt_one_minus_t * pred_noise[idx]) / sqrt_alpha_bar_t;
                    x[idx] = sqrt_alpha_bar_prev * x0_pred + sqrt_one_minus_prev * pred_noise[idx];
                }
            }
        }
    }

    // Slice [B, 184] -> [B, 183]
    let mut out = vec![0.0f32; num_samples * DIM];
    for b in 0..num_samples {
        out[b * DIM..(b + 1) * DIM].copy_from_slice(&x[b * PAD_DIM..b * PAD_DIM + DIM]);
    }
    Ok(out)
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
    let x_tensor = Tensor::from_array((vec![num_samples, 2, pad_dim], model_in.to_vec()))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let t_tensor = Tensor::from_array((vec![num_samples], vec![t; num_samples]))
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
        let ts = sched.ddim_timesteps(50);
        assert_eq!(*ts.first().unwrap(), 1000);
        assert!(ts.windows(2).all(|w| w[0] > w[1]));
    }
}
