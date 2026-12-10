use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use egmof_rs::beam::{BeamConfig, DECODER_MAX_POSITIONS};
use egmof_rs::diffusion::{DiffusionOptions, SamplerKind};
use egmof_rs::engine::{Device, Engine, EngineOptions, GenerateConfig};
use egmof_rs::metadata::Metadata;
use egmof_rs::validator::{check, decode_token2mof, novel_linker_count};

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
        /// Maximum samples processed together (defaults to all samples)
        #[arg(long)]
        batch_size: Option<usize>,
        /// Diffusion sampler (ddpm=full schedule, ddim=fast sub-sampled steps)
        #[arg(long, value_enum, default_value_t = SamplerArg::Ddim)]
        sampler: SamplerArg,
        /// Number of denoising steps (used by ddim; ddpm uses full schedule)
        #[arg(long, default_value_t = 50)]
        steps: usize,
        /// DDIM noise scale in [0, 1]. Zero uses deterministic updates.
        #[arg(long, default_value_t = 0.0)]
        ddim_eta: f32,
        /// Beam search width
        #[arg(long, default_value_t = 5)]
        topk: usize,
        /// Restrict beam continuations to the canonical MOF token grammar
        #[arg(long)]
        constrain_grammar: bool,
        /// Sampling temperature for Desc2MOF beam search
        #[arg(long, default_value_t = 1.0)]
        temperature: f32,
        /// Maximum generated tokens (defaults to the exported decoder capacity, legacy 512)
        #[arg(long)]
        max_len: Option<usize>,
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
        /// ONNX Runtime intra-op threads per session
        #[arg(long, default_value_t = 4)]
        threads: usize,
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
            batch_size,
            sampler,
            steps,
            ddim_eta,
            topk,
            constrain_grammar,
            temperature,
            max_len,
            length_penalty,
            wmse_target,
            device,
            threads,
            seed,
            hit_window,
            output,
        } => {
            if hit_window.is_some_and(|window| !window.is_finite() || window < 0.0) {
                bail!("--hit-window must be finite and nonnegative");
            }
            let t_load0 = Instant::now();
            let meta = load_meta(&models_dir)?;
            let max_len =
                max_len.unwrap_or(meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS));
            let config = GenerateConfig {
                target,
                num_samples,
                batch_size,
                diffusion: DiffusionOptions {
                    sampler: match sampler {
                        SamplerArg::Ddpm => SamplerKind::Ddpm,
                        SamplerArg::Ddim => SamplerKind::Ddim,
                    },
                    steps,
                    ddim_eta,
                },
                beam: BeamConfig {
                    beam_width: topk,
                    temperature,
                    max_len,
                    length_penalty_alpha: length_penalty,
                },
                constrain_grammar,
                wmse_target,
                seed,
            };
            config.validate(&meta)?;
            let mut engine = Engine::load_with_metadata(
                &models_dir,
                meta,
                EngineOptions {
                    device: match device {
                        DeviceArg::Auto => Device::Auto,
                        DeviceArg::Cpu => Device::Cpu,
                        DeviceArg::Dml => Device::Dml,
                    },
                    threads,
                },
            )?;
            let t_load = t_load0.elapsed().as_secs_f64();
            let report = engine.generate(&config)?;
            let meta = engine.metadata();
            let results = report.results;
            let n_steps = report.denoising_steps;
            let n_batches = report.batches;
            let t_prop2desc = report.timings.prop2desc.as_secs_f64();
            let t_desc2mof = report.timings.desc2mof.as_secs_f64();
            let t_mof2desc = report.timings.selection.as_secs_f64();
            let t_total = t_prop2desc + t_desc2mof + t_mof2desc;
            let label = match sampler {
                SamplerArg::Ddpm => "DDPM",
                SamplerArg::Ddim => "DDIM",
            };
            println!("[TIME] Model loading              : {t_load:.3} s");
            println!("=== Rust egmof-rs ({label}, steps={n_steps}, batches={n_batches}, max_len={max_len}, length_penalty={length_penalty}) Timing ===");
            println!("Prop2Desc (diffusion)     : {t_prop2desc:.3} s");
            println!("Desc2MOF  (Beam k={topk})     : {t_desc2mof:.3} s");
            println!("MOF2Desc  (+Valid+WMSE+RF): {t_mof2desc:.3} s");
            println!("Total Generation Time     : {t_total:.3} s");

            let n_valid_beams = report.grammar_valid_beams;
            println!(
                "\nGrammar-valid beams: {n_valid_beams} / {} ({:.1}%)",
                report.total_beams,
                100.0 * n_valid_beams as f64 / report.total_beams.max(1) as f64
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
                if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                let mut w = BufWriter::new(
                    File::create(&out_path)
                        .with_context(|| format!("creating {}", out_path.display()))?,
                );
                writeln!(w, "filename,wmse,pred_value")?;
                for r in &sorted {
                    let pv = r.pred_value.map(|v| format!("{v:.6}")).unwrap_or_default();
                    writeln!(w, "{},{:.6},{}", csv_field(&r.filename), r.wmse, pv)?;
                }
                w.flush()
                    .with_context(|| format!("writing {}", out_path.display()))?;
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
    if s.contains([',', '"', '\n', '\r']) {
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
        "decoder positions   : {}",
        meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS)
    );
    let schedule_source = if meta.diffusion.betas.is_some() {
        "checkpoint"
    } else {
        "parameters"
    };
    println!(
        "diffusion           : T={} {} ({schedule_source}, first beta={}, last beta={})",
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
    let source = meta
        .feature_importances_source
        .as_deref()
        .unwrap_or("legacy");
    println!("top WMSE importances: {} ({source})", top.join(", "));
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
