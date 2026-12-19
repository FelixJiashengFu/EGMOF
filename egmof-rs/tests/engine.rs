use std::path::PathBuf;

use egmof_rs::beam::BeamConfig;
use egmof_rs::diffusion::{DiffusionOptions, SamplerKind};
use egmof_rs::engine::{Engine, EngineOptions, GenerateConfig};

#[test]
fn engine_reuses_sessions_and_repeats_a_seeded_batched_run() {
    let Some(dir) = std::env::var_os("EGMOF_PARITY_DIR").map(PathBuf::from) else {
        eprintln!("EGMOF_PARITY_DIR not set; skipping ONNX engine integration");
        return;
    };
    let mut engine = Engine::load(&dir, EngineOptions::default()).expect("load ONNX fixtures");
    let has_rf = dir.join("rf_model.onnx").exists();
    let config = GenerateConfig {
        target: 25.0,
        num_samples: 5,
        batch_size: Some(2),
        diffusion: DiffusionOptions {
            sampler: SamplerKind::Ddim,
            steps: 3,
            ddim_eta: 0.4,
        },
        beam: BeamConfig {
            beam_width: 2,
            temperature: 1.0,
            max_len: 32,
            length_penalty_alpha: 0.0,
        },
        constrain_grammar: true,
        wmse_target: 0.5,
        seed: 17,
    };
    let first = engine.generate(&config).expect("generate three batches");
    assert_eq!(first.results.len(), 5);
    assert_eq!(first.batches, 3);
    assert_eq!(first.total_beams, 10);
    assert_eq!(first.denoising_steps, 3);
    assert!(first
        .results
        .iter()
        .all(|row| row.pred_value.is_some() == has_rf));

    let repeated = engine.generate(&config).expect("reuse the sessions");
    assert_eq!(first.grammar_valid_beams, repeated.grammar_valid_beams);
    assert_eq!(first.results, repeated.results);
    drop(engine);

    // Verify legacy stateless encoder + decoder bundles still load and produce identical results.
    let legacy_dir = dir.join("legacy");
    if legacy_dir.exists() {
        let mut legacy_engine =
            Engine::load(&legacy_dir, EngineOptions::default()).expect("load legacy ONNX bundle");
        let legacy_report = legacy_engine
            .generate(&config)
            .expect("generate with legacy stateless bundle");
        assert_eq!(first.grammar_valid_beams, legacy_report.grammar_valid_beams);
        assert_eq!(first.results, legacy_report.results);
    }
}
