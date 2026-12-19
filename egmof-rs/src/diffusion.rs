use anyhow::{bail, ensure, Context, Result};
use ort::session::Session;
use ort::value::TensorRef;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Maximum supported diffusion schedule length. Limits scheduler buffers to ~2 MB
/// while comfortably supporting standard diffusion schedules (e.g. 1,000 steps).
pub const MAX_TIMESTEP: usize = 100_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    Ddpm,
    Ddim,
}

/// Reverse diffusion settings. DDIM uses `steps` from the training schedule and
/// `ddim_eta` in [0, 1] (0 gives deterministic updates; 1 gives full DDIM variance).
#[derive(Debug, Clone, Copy)]
pub struct DiffusionOptions {
    pub sampler: SamplerKind,
    pub steps: usize,
    pub ddim_eta: f32,
}

impl DiffusionOptions {
    pub fn check(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.ddim_eta),
            "DDIM eta must be finite and between 0 and 1"
        );
        match self.sampler {
            SamplerKind::Ddpm => ensure!(self.ddim_eta == 0.0, "DDIM eta requires DDIM sampling"),
            SamplerKind::Ddim => ensure!(self.steps > 0, "DDIM requires at least one step"),
        }
        Ok(())
    }
}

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
        Self::check_parameters(timestep, mode, beta_start, beta_end)?;
        let raw_betas: Vec<f32> = match mode {
            "linear" if timestep == 1 => vec![beta_start],
            "linear" => (0..timestep)
                .map(|i| {
                    beta_start + (beta_end - beta_start) * (i as f32) / ((timestep - 1) as f32)
                })
                .collect(),
            "cosine" => {
                let s = 0.008f64;
                let mut previous = ((s / (1.0 + s)) * std::f64::consts::FRAC_PI_2)
                    .cos()
                    .powi(2);
                (1..=timestep)
                    .map(|i| {
                        let x = (i as f64) / (timestep as f64);
                        let next = (((x + s) / (1.0 + s)) * std::f64::consts::FRAC_PI_2)
                            .cos()
                            .powi(2);
                        let beta = (1.0 - next / previous).clamp(0.0001, 0.9999) as f32;
                        previous = next;
                        beta
                    })
                    .collect()
            }
            _ => unreachable!("schedule type was checked"),
        };
        Self::from_betas(&raw_betas)
    }

    /// Rebuild scheduler buffers from the checkpoint's beta coefficients for timesteps 1..=T.
    pub fn from_betas(raw_betas: &[f32]) -> Result<Self> {
        Self::check_betas(raw_betas)?;
        let timestep = raw_betas.len();
        let mut betas = Vec::with_capacity(timestep + 1);
        betas.push(0.0);
        betas.extend_from_slice(raw_betas);

        let alphas: Vec<f32> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alphas_cumprod = Vec::with_capacity(timestep + 1);
        let mut prod = 1.0f32;
        for &a in &alphas {
            prod *= a;
            alphas_cumprod.push(prod);
        }
        ensure!(
            prod.is_normal(),
            "Diffusion cumulative alpha underflows at timestep {timestep}"
        );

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

    pub(crate) fn check_parameters(
        timestep: usize,
        mode: &str,
        start: f32,
        end: f32,
    ) -> Result<()> {
        check_timestep(timestep)?;
        match mode {
            "linear" => {
                check_beta(start).context("Invalid diffusion beta_start")?;
                check_beta(end).context("Invalid diffusion beta_end")?;
            }
            "cosine" => {}
            other => bail!("Unknown beta schedule: {other}"),
        }
        Ok(())
    }

    pub(crate) fn check_betas(betas: &[f32]) -> Result<()> {
        check_timestep(betas.len())?;
        for (idx, &b) in betas.iter().enumerate() {
            check_beta(b)
                .with_context(|| format!("Invalid diffusion beta at timestep {}", idx + 1))?;
        }
        Ok(())
    }

    /// `steps` timesteps evenly spaced over `[1, T]`, in descending order, starting at `T`
    /// and ending at `1` (the DDIM "uniform" skip schedule). `steps` is clamped to `[1, T]`.
    pub fn ddim_timesteps(&self, steps: usize) -> Vec<usize> {
        let t_max = self.timestep;
        let steps = steps.clamp(1, t_max);
        if steps == 1 {
            return vec![t_max];
        }
        let span = (t_max - 1) as f64;
        (0..steps)
            .rev()
            .map(|i| 1 + ((i as f64) * span / ((steps - 1) as f64)).round() as usize)
            .collect()
    }
}

fn check_timestep(timestep: usize) -> Result<()> {
    ensure!(
        (1..=MAX_TIMESTEP).contains(&timestep),
        "Diffusion timestep must be in 1..={MAX_TIMESTEP}, got {timestep}"
    );
    Ok(())
}

fn check_beta(beta: f32) -> Result<()> {
    let alpha = 1.0 - beta;
    ensure!(
        beta > 0.0 && alpha > 0.0 && alpha < 1.0,
        "beta must be in (0, 1) and produce an alpha distinguishable from 1, got {beta}"
    );
    Ok(())
}

/// Reverse diffusion in the scaled descriptor space. Uses one seeded random stream.
/// DDPM follows `Prop2Desc.sample` in Python; DDIM uses deterministic (eta = 0) updates.
/// Returns row-major `[num_samples, dim]` after discarding the padded columns.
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
    sample_descriptors_with_rng(
        session,
        scheduler,
        num_samples,
        dim,
        padded_dim,
        cond_scaled,
        DiffusionOptions {
            sampler,
            steps: steps.max(1),
            ddim_eta: 0.0,
        },
        &mut StdRng::seed_from_u64(seed),
    )
}

/// Like [`sample_descriptors`], with configurable DDIM variance and a caller-owned RNG.
/// Callers can reuse the RNG across batches. Reproducibility assumes the same batch sizes.
#[allow(clippy::too_many_arguments)]
pub fn sample_descriptors_with_rng(
    session: &mut Session,
    scheduler: &BetaScheduler,
    num_samples: usize,
    dim: usize,
    padded_dim: usize,
    cond_scaled: f32,
    options: DiffusionOptions,
    rng: &mut impl Rng,
) -> Result<Vec<f32>> {
    options.check()?;
    ensure!(
        num_samples > 0,
        "Diffusion batch must contain at least one sample"
    );
    ensure!(
        0 < dim && dim <= padded_dim,
        "Invalid diffusion dimensions: {dim} -> {padded_dim}"
    );
    ensure!(
        cond_scaled.is_finite(),
        "Scaled conditioning value must be finite"
    );
    let model_input_len = num_samples
        .checked_mul(padded_dim)
        .and_then(|n| n.checked_mul(2))
        .context("Diffusion input dimensions overflow")?;
    let mut x: Vec<f32> = (0..model_input_len / 2)
        .map(|_| StandardNormal.sample(rng))
        .collect();
    let mut model_input = vec![cond_scaled; model_input_len];
    let mut times = vec![0i64; num_samples];
    let schedule = match options.sampler {
        SamplerKind::Ddpm => (1..=scheduler.timestep).rev().collect(),
        SamplerKind::Ddim => scheduler.ddim_timesteps(options.steps),
    };
    let expected_output_shape = [num_samples as i64, 1, padded_dim as i64];
    for (i, &t) in schedule.iter().enumerate() {
        for (noisy, input) in x
            .chunks_exact(padded_dim)
            .zip(model_input.chunks_exact_mut(2 * padded_dim))
        {
            input[..padded_dim].copy_from_slice(noisy);
        }
        times.fill(t as i64);
        let x_tensor =
            TensorRef::from_array_view(([num_samples, 2, padded_dim], model_input.as_slice()))?;
        let t_tensor = TensorRef::from_array_view(([num_samples], times.as_slice()))?;
        let outputs = session
            .run(ort::inputs!["x" => x_tensor, "t" => t_tensor])
            .with_context(|| format!("Prop2Desc inference failed at timestep {t}"))?;
        let (shape, noise) = outputs
            .get("noise_pred")
            .context("Prop2Desc output 'noise_pred' is missing")?
            .try_extract_tensor::<f32>()
            .context("Prop2Desc output 'noise_pred' must be a float32 tensor")?;
        ensure!(
            **shape == expected_output_shape,
            "Prop2Desc output shape at timestep {t}: got {shape:?}, expected {expected_output_shape:?}"
        );
        ensure!(
            noise.iter().all(|v| v.is_finite()),
            "Prop2Desc returned non-finite noise at timestep {t}"
        );
        let abar = scheduler.alphas_cumprod[t];
        match options.sampler {
            SamplerKind::Ddpm => {
                let alpha = scheduler.alphas[t];
                let inv_sqrt_alpha = 1.0 / alpha.sqrt();
                let coef = (1.0 - alpha) / (1.0 - abar).sqrt();
                let sigma = scheduler.sigmas[t];
                for (xi, &e) in x.iter_mut().zip(noise) {
                    let z = if t > 1 {
                        StandardNormal.sample(rng)
                    } else {
                        0.0f32
                    };
                    *xi = inv_sqrt_alpha * (*xi - coef * e) + sigma * z;
                }
            }
            SamplerKind::Ddim => {
                let prev = schedule.get(i + 1).copied().unwrap_or(0);
                let abar_prev = scheduler.alphas_cumprod[prev];
                if options.ddim_eta == 0.0 || prev == 0 {
                    ddim_update(&mut x, noise, abar, abar_prev);
                } else {
                    ddim_stochastic_update(&mut x, noise, abar, abar_prev, options.ddim_eta, rng);
                }
            }
        }
    }
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "Diffusion returned non-finite descriptors"
    );

    if dim == padded_dim {
        return Ok(x);
    }
    Ok(x.chunks_exact(padded_dim)
        .flat_map(|row| row[..dim].iter().copied())
        .collect())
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

/// DDIM's variance for a jump to a previous timestep (Song et al., 2021, Eq. 16).
fn ddim_sigma(abar_t: f32, abar_prev: f32, eta: f32) -> f32 {
    eta * (((1.0 - abar_prev) / (1.0 - abar_t)) * (1.0 - abar_t / abar_prev)).sqrt()
}

fn ddim_stochastic_update(
    x: &mut [f32],
    eps: &[f32],
    abar_t: f32,
    abar_prev: f32,
    eta: f32,
    rng: &mut impl Rng,
) {
    let sigma = ddim_sigma(abar_t, abar_prev, eta);
    let (sa_t, s1_t) = (abar_t.sqrt(), (1.0 - abar_t).sqrt());
    let sa_p = abar_prev.sqrt();
    let direction = (1.0 - abar_prev - sigma * sigma).max(0.0).sqrt();
    for (xi, &e) in x.iter_mut().zip(eps) {
        let x0 = (*xi - s1_t * e) / sa_t;
        let z: f32 = StandardNormal.sample(rng);
        *xi = sa_p * x0 + direction * e + sigma * z;
    }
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

    #[test]
    fn exact_beta_schedule_preserves_checkpoint_coefficients() {
        let s = BetaScheduler::from_betas(&[0.05, 0.2, 0.1]).unwrap();
        assert_eq!(s.betas, [0.0, 0.05, 0.2, 0.1]);
        assert!((s.alphas_cumprod[3] - 0.684).abs() < 1e-6);

        assert!(BetaScheduler::from_betas(&[]).is_err());
        for beta in [0.0, -0.01, 1.0, f32::EPSILON / 8.0, f32::NAN] {
            assert!(BetaScheduler::from_betas(&[beta]).is_err());
        }
        assert!(BetaScheduler::from_betas(&[0.99; 100]).is_err());
        assert!(BetaScheduler::new(0, "cosine", 0.0, 0.0).is_err());
    }

    #[test]
    fn stochastic_ddim_uses_the_scheduled_variance() {
        let schedule = BetaScheduler::from_betas(&[0.05, 0.2]).unwrap();
        let last = schedule.alphas_cumprod[2];
        let prev = schedule.alphas_cumprod[1];
        // With eta=1 and consecutive timesteps, the DDIM sigma is the DDPM posterior sigma.
        let sigma = ddim_sigma(last, prev, 1.0);
        assert!((sigma - schedule.sigmas[2]).abs() < 1e-6);
        assert_eq!(ddim_sigma(last, 1.0, 1.0), 0.0);

        let mut rng = StdRng::seed_from_u64(25);
        let z: f32 = StandardNormal.sample(&mut rng);
        let mut x = [0.0];
        ddim_stochastic_update(
            &mut x,
            &[0.0],
            last,
            prev,
            1.0,
            &mut StdRng::seed_from_u64(25),
        );
        assert_eq!(x, [sigma * z]);
    }

    #[test]
    fn sampler_options_reject_invalid_eta_and_step_count() {
        let mut options = DiffusionOptions {
            sampler: SamplerKind::Ddim,
            steps: 10,
            ddim_eta: 0.5,
        };
        assert!(options.check().is_ok());
        options.sampler = SamplerKind::Ddpm;
        assert!(options.check().is_err());
        options.sampler = SamplerKind::Ddim;
        options.ddim_eta = f32::NAN;
        assert!(options.check().is_err());
        options.ddim_eta = 0.0;
        options.steps = 0;
        assert!(options.check().is_err());
    }

    #[test]
    fn timestep_upper_bound_is_enforced_before_allocation() {
        let err = BetaScheduler::new(MAX_TIMESTEP + 1, "linear", 1e-4, 0.02).unwrap_err();
        assert!(
            err.to_string().contains("timestep"),
            "unexpected error: {err}"
        );

        let err = BetaScheduler::new(MAX_TIMESTEP + 1, "cosine", 0.0, 0.0).unwrap_err();
        assert!(
            err.to_string().contains("timestep"),
            "unexpected error: {err}"
        );

        let err = BetaScheduler::new(1_000_000_000_000, "linear", 1e-4, 0.02).unwrap_err();
        assert!(
            err.to_string().contains("timestep"),
            "unexpected error: {err}"
        );

        let oversized_betas = vec![1e-5; MAX_TIMESTEP + 1];
        let err = BetaScheduler::from_betas(&oversized_betas).unwrap_err();
        assert!(
            err.to_string().contains("timestep"),
            "unexpected error: {err}"
        );

        let at_bound = BetaScheduler::new(MAX_TIMESTEP, "linear", 1e-6, 1e-6).unwrap();
        assert_eq!(at_bound.timestep, MAX_TIMESTEP);
        assert_eq!(at_bound.betas.len(), MAX_TIMESTEP + 1);
    }
}
