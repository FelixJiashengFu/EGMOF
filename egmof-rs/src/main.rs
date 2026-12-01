mod beam;
mod diffusion;
mod metadata;
mod validator;
mod wmse;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

use crate::beam::generate_beam;
use crate::diffusion::{sample_descriptors, BetaScheduler, SamplerKind};
use crate::metadata::Metadata;
use crate::validator::validate_batch;
use crate::wmse::run_mof2desc_and_select;

#[derive(Parser)]
#[command(name = "egmof-rs", version, about = "Pure Rust ONNX inference engine for EGMOF")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum SamplerArg {
    Ddpm,
    Ddim,
}

#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    Auto,
    Cpu,
    Dml,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate MOFs conditioned on a target property value
    Generate {
        /// Directory containing exported ONNX models and metadata.json
        #[arg(long, default_value = "models")]
        models_dir: PathBuf,
        /// Target property value (e.g. 25.0 for H2 uptake in g/L)
        #[arg(long, default_value_t = 25.0)]
        target: f32,
        /// Number of descriptor samples to generate
        #[arg(long, default_value_t = 64)]
        num_samples: usize,
        /// Diffusion sampler (ddpm=1000 steps, ddim=fast sub-sampled steps)
        #[arg(long, value_enum, default_value_t = SamplerArg::Ddim)]
        sampler: SamplerArg,
        /// Number of denoising steps (used by ddim; ddpm uses full schedule)
        #[arg(long, default_value_t = 50)]
        steps: usize,
        /// Beam search width
        #[arg(long, default_value_t = 5)]
        topk: usize,
        /// Sampling temperature for Desc2MOF beam search
        #[arg(long, default_value_t = 1.0)]
        temperature: f32,
        /// Maximum decoded token length
        #[arg(long, default_value_t = 64)]
        max_len: usize,
        /// WMSE threshold for filtering generated MOFs
        #[arg(long, default_value_t = 0.5)]
        wmse_target: f32,
        /// Execution provider preference
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// RNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional CSV output path
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn build_session(env: &Environment, path: &PathBuf, device: DeviceArg) -> Result<Session> {
    let builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(4)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let session = match device {
        DeviceArg::Cpu => builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        #[cfg(target_os = "windows")]
        DeviceArg::Auto | DeviceArg::Dml => builder
            .with_execution_providers([
                ep::DirectML::default().build(),
                ep::CPU::default().build(),
            ])
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        #[cfg(not(target_os = "windows"))]
        DeviceArg::Auto => builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        #[cfg(not(target_os = "windows"))]
        DeviceArg::Dml => {
            static DML_WARN_ONCE: std::sync::Once = std::sync::Once::new();
            DML_WARN_ONCE.call_once(|| {
                eprintln!("[WARN] DirectML is Windows-only; falling back to CPU");
            });
            builder
                .with_execution_providers([ep::CPU::default().build()])
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .commit_from_file(path)
                .map_err(|e| anyhow::anyhow!("{e}"))?
        }
    };
    Ok(session)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Generate {
            models_dir,
            target,
            num_samples,
            sampler,
            steps,
            topk,
            temperature,
            max_len,
            wmse_target,
            device,
            seed,
            output,
        } => {
            let t_load0 = Instant::now();
            let env = ort::init()
                .with_name("egmof-rs")
                .build()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let meta = Metadata::load(&models_dir.join("metadata.json"))?;
            let mut p2d_sess = build_session(&env, &models_dir.join("prop2desc_unet.onnx"), device)?;
            let mut d2m_enc_sess =
                build_session(&env, &models_dir.join("desc2mof_encoder.onnx"), device)?;
            let mut d2m_dec_sess =
                build_session(&env, &models_dir.join("desc2mof_decoder.onnx"), device)?;
            let mut m2d_sess = build_session(&env, &models_dir.join("mof2desc_encoder.onnx"), device)?;
            let rf_path = models_dir.join("rf_model.onnx");
            let mut rf_sess = if rf_path.exists() {
                Some(build_session(&env, &rf_path, DeviceArg::Cpu)?)
            } else {
                None
            };
            let t_load = t_load0.elapsed().as_secs_f64();

            let sampler_kind = match sampler {
                SamplerArg::Ddpm => SamplerKind::Ddpm,
                SamplerArg::Ddim => SamplerKind::Ddim,
            };
            let scheduler = BetaScheduler::new(
                meta.diffusion.timestep,
                &meta.diffusion.scheduler_mode,
                meta.diffusion.beta_start,
                meta.diffusion.beta_end,
            )?;

            // Stage A: Prop2Desc
            let t0 = Instant::now();
            let cond_scaled = meta.prop2desc_scaler.encode_target(target);
            let desc_p2d_scaled = sample_descriptors(
                &mut p2d_sess,
                &scheduler,
                num_samples,
                cond_scaled,
                sampler_kind,
                steps,
                seed,
            )?;
            let desc_raw = meta
                .prop2desc_scaler
                .decode_descriptors(&desc_p2d_scaled, num_samples, 183);
            let desc_d2m_scaled = meta.encode_desc2mof(&desc_raw, num_samples, 183);
            let t_prop2desc = t0.elapsed().as_secs_f64();

            // Stage B: Desc2MOF Beam Search
            let t1 = Instant::now();
            let beams = generate_beam(
                &mut d2m_enc_sess,
                &mut d2m_dec_sess,
                &desc_d2m_scaled,
                num_samples,
                topk,
                temperature,
                max_len,
                0.6,
                &meta,
            )?;
            let t_desc2mof = t1.elapsed().as_secs_f64();

            // Stage C: Parallel Validation + MOF2Desc + WMSE + RF
            let t2 = Instant::now();
            let (valid_flags, decoded_names) = validate_batch(&beams, &meta);
            let results = run_mof2desc_and_select(
                &mut m2d_sess,
                rf_sess.as_mut(),
                &beams,
                &valid_flags,
                &decoded_names,
                &desc_d2m_scaled,
                &meta,
                topk,
                wmse_target,
            )?;
            let t_mof2desc = t2.elapsed().as_secs_f64();
            let t_total = t_prop2desc + t_desc2mof + t_mof2desc;

            println!("[TIME] Model loading              : {t_load:.3} s");
            println!(
                "=== Rust egmof-rs ({:?}, steps={}) Timing ===",
                match sampler_kind {
                    SamplerKind::Ddpm => "DDPM",
                    SamplerKind::Ddim => "DDIM",
                },
                if sampler_kind == SamplerKind::Ddpm {
                    meta.diffusion.timestep
                } else {
                    steps
                }
            );
            println!("Prop2Desc (diffusion)     : {t_prop2desc:.3} s");
            println!("Desc2MOF  (Beam k={topk})     : {t_desc2mof:.3} s");
            println!("MOF2Desc  (+Valid+WMSE+RF): {t_mof2desc:.3} s");
            println!("Total Generation Time     : {t_total:.3} s");

            let passed: Vec<_> = results.iter().filter(|r| r.valid).collect();
            let pass_pct = 100.0 * (passed.len() as f64) / (results.len().max(1) as f64);
            println!(
                "\n=== Generation Summary (Target = {target:.1}) ===\nPassed WMSE < {wmse_target} & valid: {} / {} ({pass_pct:.1}%)",
                passed.len(),
                results.len()
            );

            let vals: Vec<f32> = passed.iter().filter_map(|r| r.pred_value).collect();
            if !vals.is_empty() {
                let mean = vals.iter().sum::<f32>() / (vals.len() as f32);
                let var = vals
                    .iter()
                    .map(|v| (v - mean).powi(2))
                    .sum::<f32>()
                    / (vals.len() as f32);
                let hit = 100.0
                    * (vals.iter().filter(|&&v| (v - target).abs() <= 7.49).count() as f64)
                    / (vals.len() as f64);
                println!(
                    "Predicted H2 uptake: mean={mean:.2} g/L, std={:.2} g/L, hit_rate(+-1sigma=7.49)={hit:.1}%",
                    var.sqrt()
                );
            }

            let mut sorted = passed;
            sorted.sort_by(|a, b| a.wmse.total_cmp(&b.wmse));
            println!("\nTop 10 generated MOFs (sorted by lowest WMSE):");
            for r in sorted.iter().take(10) {
                match r.pred_value {
                    Some(v) => println!("  {:42} wmse={:.4}  pred={:.2} g/L", r.filename, r.wmse, v),
                    None => println!("  {:42} wmse={:.4}", r.filename, r.wmse),
                }
            }

            if let Some(out_path) = output {
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut w = BufWriter::new(File::create(&out_path)?);
                writeln!(w, "filename,wmse,pred_value")?;
                for r in &sorted {
                    let pv = r.pred_value.map(|v| format!("{v:.6}")).unwrap_or_default();
                    writeln!(w, "{},{:.6},{}", r.filename, r.wmse, pv)?;
                }
                println!("\nSaved valid results to {}", out_path.display());
            }
        }
    }

    Ok(())
}
