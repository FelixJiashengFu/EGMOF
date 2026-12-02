use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

use egmof_rs::beam::{generate_beam, BeamConfig, DECODER_MAX_POSITIONS};
use egmof_rs::diffusion::{sample_descriptors, BetaScheduler, SamplerKind};
use egmof_rs::metadata::Metadata;
use egmof_rs::validator::{check, decode_token2mof, novel_linker_count, validate_batch};
use egmof_rs::wmse::run_mof2desc_and_select;

#[derive(Parser)]
#[command(
    name = "egmof-rs",
    version,
    about = "Pure Rust ONNX inference engine for EGMOF"
)]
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
        /// Maximum number of generated tokens (Python default 512; the longest library
        /// SELFIES block alone has 298 tokens, and 7 of 40 golden library MOFs exceed 64)
        #[arg(long, default_value_t = 512)]
        max_len: usize,
        /// GNMT length-penalty exponent for ranking beams; 0 = off (Python default).
        /// The pre-parity egmof-rs used 0.6.
        #[arg(long, default_value_t = 0.0)]
        length_penalty: f32,
        /// WMSE threshold for filtering generated MOFs
        #[arg(long, default_value_t = 0.5)]
        wmse_target: f32,
        /// Execution provider preference
        #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
        device: DeviceArg,
        /// RNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Half-width of the hit window around --target used in the summary
        /// (default: the property's training-set std, i.e. prop2desc target_std)
        #[arg(long)]
        hit_window: Option<f32>,
        /// Optional CSV output path
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Print a summary of metadata.json (vocabulary, scalers, property, diffusion schedule)
    Inspect {
        /// Directory containing metadata.json
        #[arg(long, default_value = "models")]
        models_dir: PathBuf,
    },
    /// Check token sequences against the MOF grammar, without running any model.
    /// Input: a JSON array of integer arrays in egmof-rs beam format, e.g. [[1, 5, 1880, 40, 3, 2], ...].
    /// A leading [SOS]=1 is dropped; Python's generate_beam output has it removed already,
    /// so prepend 1 to such sequences (else a generated [SOS] in front would be dropped too).
    Validate {
        /// Directory containing metadata.json
        #[arg(long, default_value = "models")]
        models_dir: PathBuf,
        /// JSON file with the token sequences
        #[arg(long)]
        input: PathBuf,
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
            .with_execution_providers([ep::DirectML::default().build(), ep::CPU::default().build()])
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

fn load_meta(models_dir: &Path) -> Result<Metadata> {
    Metadata::load(&models_dir.join("metadata.json"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { models_dir } => inspect(&load_meta(&models_dir)?),
        Commands::Validate { models_dir, input } => validate(&load_meta(&models_dir)?, &input),
        Commands::Generate {
            models_dir,
            target,
            num_samples,
            sampler,
            steps,
            topk,
            temperature,
            max_len,
            length_penalty,
            wmse_target,
            device,
            seed,
            hit_window,
            output,
        } => {
            if num_samples == 0 {
                bail!("--num-samples must be at least 1");
            }
            if steps == 0 {
                bail!("--steps must be at least 1");
            }
            if !(temperature.is_finite() && temperature > 0.0) {
                bail!("--temperature must be a positive number");
            }
            if max_len == 0 || max_len > DECODER_MAX_POSITIONS {
                bail!("--max-len must be in 1..={DECODER_MAX_POSITIONS} (decoder position table)");
            }
            if !(length_penalty.is_finite() && length_penalty >= 0.0) {
                bail!("--length-penalty must be >= 0");
            }

            let t_load0 = Instant::now();
            let env = ort::init()
                .with_name("egmof-rs")
                .build()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let meta = load_meta(&models_dir)?;
            if topk == 0 || topk > meta.vocab_size {
                bail!("--topk must be in 1..={}", meta.vocab_size);
            }
            let dim = meta.desc_dim();
            let mut p2d_sess =
                build_session(&env, &models_dir.join("prop2desc_unet.onnx"), device)?;
            let mut d2m_enc_sess =
                build_session(&env, &models_dir.join("desc2mof_encoder.onnx"), device)?;
            let mut d2m_dec_sess =
                build_session(&env, &models_dir.join("desc2mof_decoder.onnx"), device)?;
            let mut m2d_sess =
                build_session(&env, &models_dir.join("mof2desc_encoder.onnx"), device)?;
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
            let n_steps = match sampler_kind {
                SamplerKind::Ddpm => meta.diffusion.timestep,
                SamplerKind::Ddim => scheduler.ddim_timesteps(steps).len(),
            };

            // Stage A: Prop2Desc (scaled target -> scaled descriptor -> raw -> desc2mof space)
            let t0 = Instant::now();
            let cond_scaled = meta.prop2desc_scaler.encode_target(target);
            let desc_p2d_scaled = sample_descriptors(
                &mut p2d_sess,
                &scheduler,
                num_samples,
                dim,
                meta.diffusion.padded_dim,
                cond_scaled,
                sampler_kind,
                steps,
                seed,
            )?;
            let desc_raw = meta
                .prop2desc_scaler
                .decode(&desc_p2d_scaled, num_samples, dim, true);
            let desc_d2m_scaled = meta.encode_desc2mof(&desc_raw, num_samples);
            let t_prop2desc = t0.elapsed().as_secs_f64();

            // Stage B: Desc2MOF beam search
            let t1 = Instant::now();
            let beam_cfg = BeamConfig {
                beam_width: topk,
                temperature,
                max_len,
                length_penalty_alpha: length_penalty,
            };
            let beams = generate_beam(
                &mut d2m_enc_sess,
                &mut d2m_dec_sess,
                &desc_d2m_scaled,
                num_samples,
                &beam_cfg,
                &meta,
            )?;
            let t_desc2mof = t1.elapsed().as_secs_f64();

            // Stage C: grammar check + MOF2Desc + WMSE selection + RF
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

            let label = match sampler_kind {
                SamplerKind::Ddpm => "DDPM",
                SamplerKind::Ddim => "DDIM",
            };
            println!("[TIME] Model loading              : {t_load:.3} s");
            println!("=== Rust egmof-rs ({label}, steps={n_steps}, max_len={max_len}, length_penalty={length_penalty}) Timing ===");
            println!("Prop2Desc (diffusion)     : {t_prop2desc:.3} s");
            println!("Desc2MOF  (Beam k={topk})     : {t_desc2mof:.3} s");
            println!("MOF2Desc  (+Valid+WMSE+RF): {t_mof2desc:.3} s");
            println!("Total Generation Time     : {t_total:.3} s");

            let n_valid_beams = valid_flags.iter().filter(|&&v| v).count();
            println!(
                "\nGrammar-valid beams: {n_valid_beams} / {} ({:.1}%)",
                valid_flags.len(),
                100.0 * n_valid_beams as f64 / valid_flags.len().max(1) as f64
            );

            let passed: Vec<_> = results.iter().filter(|r| r.valid).collect();
            let pass_pct = 100.0 * (passed.len() as f64) / (results.len().max(1) as f64);
            println!(
                "\n=== Generation Summary (Target = {target:.2}) ===\nPassed WMSE < {wmse_target} & valid: {} / {} ({pass_pct:.1}%)",
                passed.len(),
                results.len()
            );
            let novel = passed.iter().filter(|r| r.novel_linkers > 0).count();
            if novel > 0 {
                println!(
                    "  of which {novel} contain a SELFIES linker not in the library \
                     (Python additionally checks the SELFIES round trip for these)"
                );
            }

            let (name, unit) = (meta.property_name(), meta.property_unit());
            let window = hit_window.unwrap_or(meta.prop2desc_scaler.target_std);
            let vals: Vec<f32> = passed.iter().filter_map(|r| r.pred_value).collect();
            if !vals.is_empty() {
                let (mean, std) = mean_std(&vals);
                let hit = 100.0
                    * (vals
                        .iter()
                        .filter(|&&v| (v - target).abs() <= window)
                        .count() as f64)
                    / (vals.len() as f64);
                println!(
                    "Predicted {name} (RF): mean={mean:.2} {unit}, std={std:.2} {unit}, hit_rate(|pred-target|<={window:.2})={hit:.1}%"
                );
            }

            let mut sorted = passed;
            sorted.sort_by(|a, b| a.wmse.total_cmp(&b.wmse));
            println!("\nTop 10 generated MOFs (sorted by lowest WMSE):");
            for r in sorted.iter().take(10) {
                match r.pred_value {
                    Some(v) => println!(
                        "  {:42} wmse={:.4}  pred={:.2} {unit}",
                        r.filename, r.wmse, v
                    ),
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
                    writeln!(w, "{},{:.6},{}", csv_field(&r.filename), r.wmse, pv)?;
                }
                println!("\nSaved valid results to {}", out_path.display());
            }
            Ok(())
        }
    }
}

fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
    (mean, var.sqrt())
}

/// Quote a CSV field only when it needs it (SELFIES never contain commas, but be safe).
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn inspect(meta: &Metadata) -> Result<()> {
    let r = &meta.ranges;
    println!(
        "descriptor dim      : {} (padded to {} for the UNet)",
        meta.desc_dim(),
        meta.diffusion.padded_dim
    );
    println!("vocabulary          : {} tokens", meta.vocab_size);
    println!(
        "  topologies        : [{}, {})  {} ids",
        r.topo_start,
        r.topo_end,
        r.topo_end - r.topo_start
    );
    println!(
        "  metal nodes       : [{}, {})  {} ids",
        r.node_start,
        r.node_end,
        r.node_end - r.node_start
    );
    println!(
        "  metal edges       : [{}, {})  {} ids",
        r.edge_start,
        r.edge_end,
        r.edge_end - r.edge_start
    );
    println!(
        "  SELFIES symbols   : [{}, {})  {} ids",
        r.selfies_start,
        r.selfies_end,
        r.selfies_end - r.selfies_start
    );
    println!(
        "  CN tokens         : [{}, {})  {} ids",
        r.cn_start,
        r.cn_end,
        r.cn_end - r.cn_start
    );
    println!("topologies with CNs : {}", meta.topo_cn_dict.len());
    println!("single-token BBs    : {}", meta.bb_cn_dict.len());
    println!("library SELFIES     : {}", meta.selfies2bb.len());
    println!(
        "diffusion           : T={} {} beta=[{}, {}]",
        meta.diffusion.timestep,
        meta.diffusion.scheduler_mode,
        meta.diffusion.beta_start,
        meta.diffusion.beta_end
    );
    let p = &meta.prop2desc_scaler;
    println!(
        "property            : {} [{}]  train mean={:.4} std={:.4}",
        meta.property_name(),
        meta.property_unit(),
        p.target_mean,
        p.target_std
    );
    let mut fi: Vec<(usize, f32)> = meta
        .feature_importances
        .iter()
        .copied()
        .enumerate()
        .collect();
    fi.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top: Vec<String> = fi
        .iter()
        .take(5)
        .map(|(i, w)| format!("#{i}={w:.4}"))
        .collect();
    println!("top RF importances  : {}", top.join(", "));
    Ok(())
}

fn validate(meta: &Metadata, input: &Path) -> Result<()> {
    let raw =
        std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let seqs: Vec<Vec<i64>> =
        serde_json::from_str(&raw).context("input must be a JSON array of integer arrays")?;
    // Python's decode_token2mof raises KeyError on an unknown id; refuse such input up front
    // rather than print a name that silently skips the bad token.
    for (i, s) in seqs.iter().enumerate() {
        if let Some(&t) = s.iter().find(|&&t| t < 0 || t as usize >= meta.vocab_size) {
            bail!(
                "sequence {i} contains token id {t}, outside the vocabulary (0..{})",
                meta.vocab_size
            );
        }
    }
    println!("index\tvalid\tnovel_linkers\tname\treason");
    for (i, s) in seqs.iter().enumerate() {
        let (ok, reason) = match check(s, meta) {
            Ok(()) => (true, String::new()),
            Err(e) => (false, e.to_string()),
        };
        println!(
            "{i}\t{ok}\t{}\t{}\t{reason}",
            novel_linker_count(s, meta),
            decode_token2mof(s, meta)
        );
    }
    Ok(())
}
