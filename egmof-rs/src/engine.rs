//! Reusable, batched property-to-MOF inference with one set of model sessions.

use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use ort::environment::Environment;
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use rand::{rngs::StdRng, SeedableRng};

use crate::beam::{
    detect_encoder_cross_kv_layers, detect_kv_cache_layers, generate_beam_with_options, BeamConfig,
    DECODER_MAX_POSITIONS,
};
use crate::diffusion::{sample_descriptors_with_rng, BetaScheduler, DiffusionOptions, SamplerKind};
use crate::metadata::Metadata;
use crate::validator::validate_batch;
use crate::wmse::{run_mof2desc_and_select, SelectionResult};

#[derive(Debug, Clone, Copy, Default)]
pub enum Device {
    Auto,
    #[default]
    Cpu,
    Dml,
}

#[derive(Debug, Clone, Copy)]
pub struct EngineOptions {
    pub device: Device,
    pub threads: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            threads: 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateConfig {
    pub target: f32,
    pub num_samples: usize,
    /// Sample limit per batch. None runs all samples together.
    pub batch_size: Option<usize>,
    pub diffusion: DiffusionOptions,
    pub beam: BeamConfig,
    pub constrain_grammar: bool,
    pub wmse_target: f32,
    pub seed: u64,
}

impl GenerateConfig {
    pub fn validate(&self, meta: &Metadata) -> Result<()> {
        if !self.target.is_finite() {
            bail!("--target must be finite");
        }
        if self.num_samples == 0 || self.batch_size == Some(0) {
            bail!("--num-samples and --batch-size must be at least 1");
        }
        if self.beam.beam_width == 0 || self.beam.beam_width > meta.vocab_size {
            bail!("--topk must be in 1..={}", meta.vocab_size);
        }
        if !(self.beam.temperature.is_finite() && self.beam.temperature > 0.0) {
            bail!("--temperature must be finite and positive");
        }
        let max_positions = meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS);
        if self.beam.max_len == 0 || self.beam.max_len > max_positions {
            bail!("--max-len must be in 1..={max_positions} (decoder position table)");
        }
        if !(self.beam.length_penalty_alpha.is_finite() && self.beam.length_penalty_alpha >= 0.0) {
            bail!("--length-penalty must be finite and nonnegative");
        }
        if !(self.wmse_target.is_finite() && self.wmse_target >= 0.0) {
            bail!("--wmse-target must be finite and nonnegative");
        }
        self.diffusion.check()?;
        self.num_samples
            .checked_mul(self.beam.beam_width)
            .context("number of beams overflows usize")?;
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct StageTimings {
    pub prop2desc: Duration,
    pub desc2mof: Duration,
    pub selection: Duration,
}

pub struct GenerationReport {
    /// One selected result per sample, in sample order.
    pub results: Vec<SelectionResult>,
    pub grammar_valid_beams: usize,
    pub total_beams: usize,
    pub denoising_steps: usize,
    pub batches: usize,
    pub timings: StageTimings,
}

pub struct Engine {
    metadata: Metadata,
    scheduler: BetaScheduler,
    unet: Session,
    encoder: Session,
    decoder: Session,
    mof2desc: Session,
    rf: Option<Session>,
}

impl Engine {
    /// Load and validate the metadata and the four neural networks. The RF graph is optional.
    pub fn load(models_dir: &Path, options: EngineOptions) -> Result<Self> {
        Self::load_with_metadata(
            models_dir,
            Metadata::load(&models_dir.join("metadata.json"))?,
            options,
        )
    }

    pub fn load_with_metadata(
        models_dir: &Path,
        metadata: Metadata,
        options: EngineOptions,
    ) -> Result<Self> {
        if options.threads == 0 || options.threads > i32::MAX as usize {
            bail!("--threads must be in 1..={}", i32::MAX);
        }
        #[cfg(not(target_os = "windows"))]
        if matches!(options.device, Device::Dml) {
            eprintln!("[WARN] DirectML is Windows-only; falling back to CPU");
        }
        metadata.check()?;
        let scheduler = metadata.diffusion.scheduler()?;
        let env = shared_ort_env()?;
        let load = |file, inputs, output| {
            build_session(env, &models_dir.join(file), options, inputs, output)
        };
        let unet = load("prop2desc_unet.onnx", &["x", "t"][..], "noise_pred")?;
        let encoder = load_session(env, &models_dir.join("desc2mof_encoder.onnx"), options)?;
        let enc_layers = detect_encoder_cross_kv_layers(&encoder)?;
        let decoder = load_session(env, &models_dir.join("desc2mof_decoder.onnx"), options)?;
        if let Some(dec_layers) = detect_kv_cache_layers(&decoder)? {
            if enc_layers != dec_layers {
                bail!(
                    "desc2mof_decoder.onnx expects {dec_layers} precomputed cross-attention layers, \
                     but desc2mof_encoder.onnx provides {enc_layers}"
                );
            }
        }
        let mof2desc = load(
            "mof2desc_encoder.onnx",
            &["input_ids", "attention_mask"][..],
            "desc_pred",
        )?;
        let rf_path = models_dir.join("rf_model.onnx");
        let rf = if rf_path
            .try_exists()
            .with_context(|| format!("checking {}", rf_path.display()))?
        {
            Some(build_session(
                env,
                &rf_path,
                EngineOptions {
                    device: Device::Cpu,
                    ..options
                },
                &["features"],
                "", // skl2onnx may use a version-dependent output name.
            )?)
        } else {
            None
        };
        Ok(Self {
            metadata,
            scheduler,
            unet,
            encoder,
            decoder,
            mof2desc,
            rf,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    pub fn generate(&mut self, config: &GenerateConfig) -> Result<GenerationReport> {
        config.validate(&self.metadata)?;
        let denoising_steps = match config.diffusion.sampler {
            SamplerKind::Ddpm => self.scheduler.timestep,
            SamplerKind::Ddim => self.scheduler.ddim_timesteps(config.diffusion.steps).len(),
        };
        let mut report = GenerationReport {
            results: Vec::new(),
            grammar_valid_beams: 0,
            total_beams: 0,
            denoising_steps,
            batches: 0,
            timings: StageTimings::default(),
        };
        let batch_size = config.batch_size.unwrap_or(config.num_samples);
        let mut rng = StdRng::seed_from_u64(config.seed);
        for start in (0..config.num_samples).step_by(batch_size) {
            let count = (config.num_samples - start).min(batch_size);
            self.generate_batch(config, count, &mut rng, &mut report)
                .with_context(|| format!("generating samples {start}..{}", start + count))?;
            report.batches += 1;
        }
        Ok(report)
    }

    fn generate_batch(
        &mut self,
        config: &GenerateConfig,
        count: usize,
        rng: &mut StdRng,
        report: &mut GenerationReport,
    ) -> Result<()> {
        let meta = &self.metadata;
        let dim = meta.desc_dim();

        let start = Instant::now();
        let scaled = sample_descriptors_with_rng(
            &mut self.unet,
            &self.scheduler,
            count,
            dim,
            meta.diffusion.padded_dim,
            meta.prop2desc_scaler.encode_target(config.target),
            config.diffusion,
            rng,
        )
        .context("Prop2Desc diffusion")?;
        let raw = meta.prop2desc_scaler.decode(&scaled, count, dim, true);
        let descriptors = meta.encode_desc2mof(&raw, count);
        if descriptors.iter().any(|value| !value.is_finite()) {
            bail!("Prop2Desc scaling produced non-finite descriptors");
        }
        report.timings.prop2desc += start.elapsed();

        let start = Instant::now();
        let beams = generate_beam_with_options(
            &mut self.encoder,
            &mut self.decoder,
            &descriptors,
            count,
            &config.beam,
            meta,
            config.constrain_grammar,
        )
        .context("Desc2MOF beam search")?;
        report.timings.desc2mof += start.elapsed();

        let start = Instant::now();
        let (valid_flags, names) = validate_batch(&beams, meta);
        let results = run_mof2desc_and_select(
            &mut self.mof2desc,
            self.rf.as_mut(),
            &beams,
            &valid_flags,
            &names,
            &descriptors,
            meta,
            config.beam.beam_width,
            config.wmse_target,
        )
        .context("MOF2Desc re-encoding, WMSE selection and property prediction")?;
        report.timings.selection += start.elapsed();
        report.total_beams += beams.len();
        report.grammar_valid_beams += valid_flags.iter().filter(|&&valid| valid).count();
        report.results.extend(results);
        Ok(())
    }
}

fn shared_ort_env() -> Result<&'static Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init().with_name("egmof-rs").build()?;
    let _ = ENV.set(env);
    Ok(ENV.get().expect("ort environment initialized"))
}

fn load_session(env: &Environment, path: &Path, options: EngineOptions) -> Result<Session> {
    (|| -> Result<Session> {
        let builder = Session::builder(env)
            .map_err(|error| anyhow::anyhow!("{error}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!("{error}"))?
            .with_intra_threads(options.threads)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        #[cfg(target_os = "windows")]
        if matches!(options.device, Device::Auto | Device::Dml) {
            return builder
                // DirectML requires sequential execution and disabled memory patterns.
                .with_parallel_execution(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?
                .with_memory_pattern(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?
                .with_execution_providers([
                    ep::DirectML::default().build(),
                    ep::CPU::default().build(),
                ])
                .map_err(|error| anyhow::anyhow!("{error}"))?
                .commit_from_file(path)
                .map_err(Into::into);
        }
        builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|error| anyhow::anyhow!("{error}"))?
            .commit_from_file(path)
            .map_err(Into::into)
    })()
    .with_context(|| format!("loading ONNX model {}", path.display()))
}

fn build_session(
    env: &Environment,
    path: &Path,
    options: EngineOptions,
    inputs: &[&str],
    output: &str,
) -> Result<Session> {
    let session = load_session(env, path, options)?;

    if session.inputs().len() != inputs.len()
        || inputs
            .iter()
            .any(|name| !session.inputs().iter().any(|input| input.name() == *name))
    {
        bail!("{} must have ONNX inputs {inputs:?}", path.display());
    }
    if session.outputs().len() != 1 || (!output.is_empty() && session.outputs()[0].name() != output)
    {
        bail!(
            "{} must have one ONNX output{}",
            path.display(),
            if output.is_empty() {
                String::new()
            } else {
                format!(" named {output}")
            }
        );
    }
    Ok(session)
}
