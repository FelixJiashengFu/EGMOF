//! Beam-search parity: Rust `beam_search` through ONNX Runtime vs. the original
//! `Decoder.generate_beam` in PyTorch, on a tiny randomly initialised Desc2MOF.
//!
//! Fixtures are generated, not committed (they contain ONNX graphs):
//!
//! ```bash
//! python egmof-rs/tests/parity/make_fixtures.py onnx /tmp/egmof-parity   # from the repo root
//! cd egmof-rs
//! EGMOF_PARITY_DIR=/tmp/egmof-parity cargo test --release --test parity
//! ```
//!
//! Without `EGMOF_PARITY_DIR` the test prints a note and passes, so a plain
//! `cargo test` needs no Python. CI sets it (see `.github/workflows/egmof-rs.yml`).

use std::path::PathBuf;

use egmof_rs::beam::{generate_beam, BeamConfig, OnnxStepModel};
use egmof_rs::metadata::Metadata;
use ort::session::Session;
use serde_json::Value;

#[test]
fn beam_search_matches_pytorch_generate_beam() {
    let Some(dir) = std::env::var_os("EGMOF_PARITY_DIR").map(PathBuf::from) else {
        eprintln!("EGMOF_PARITY_DIR not set; skipping beam parity (see tests/parity.rs)");
        return;
    };
    let meta = Metadata::load(&dir.join("metadata.json")).unwrap();
    let runs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("beam_runs.json")).unwrap())
            .unwrap();
    let env = ort::init().with_name("egmof-rs-parity").build().unwrap();
    let mut enc = Session::builder(&env)
        .unwrap()
        .commit_from_file(dir.join("desc2mof_encoder.onnx"))
        .unwrap();
    // Runs name their decoder: the main one, or a copy biased towards [PAD] (see
    // make_fixtures.py). Sessions are opened once per file.
    let mut decoders: std::collections::HashMap<String, Session> = Default::default();

    let (sos, eos, pad) = (
        meta.special_tokens.sos,
        meta.special_tokens.eos,
        meta.special_tokens.pad,
    );
    let mut total = 0;
    for run in &runs {
        let name = run["name"].as_str().unwrap();
        let n = run["num_samples"].as_u64().unwrap() as usize;
        let cfg = BeamConfig {
            beam_width: run["beam_width"].as_u64().unwrap() as usize,
            temperature: run["temperature"].as_f64().unwrap() as f32,
            max_len: run["max_len"].as_u64().unwrap() as usize,
            length_penalty_alpha: run["length_penalty_alpha"].as_f64().unwrap() as f32,
        };
        let desc: Vec<f32> = run["desc"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let dec_file = run["decoder"]
            .as_str()
            .unwrap_or("desc2mof_decoder.onnx")
            .to_string();
        let dec = decoders.entry(dec_file.clone()).or_insert_with(|| {
            Session::builder(&env)
                .unwrap()
                .commit_from_file(dir.join(&dec_file))
                .unwrap()
        });
        let got = generate_beam(&mut enc, dec, &desc, n, &cfg, &meta).unwrap();
        let expected = run["expected"].as_array().unwrap();
        assert_eq!(got.len(), expected.len(), "{name}: number of beams");

        for (i, (g, e)) in got.iter().zip(expected).enumerate() {
            // Python: SOS stripped, frozen beams repeat EOS, right-padded with PAD to max_len.
            // Rust:   SOS kept,     frozen beams append PAD, no right padding.
            // Compare the generated content up to and including the first EOS; a beam that
            // never emitted EOS is compared without its trailing PADs. A [PAD] emitted by a
            // live beam (inside the body) is kept, so that path is compared too.
            let norm = |s: &[i64]| -> Vec<i64> {
                let mut out: Vec<i64> = match s.iter().position(|&t| t == eos) {
                    Some(p) => s[..=p].to_vec(),
                    None => s.to_vec(),
                };
                if out.last() != Some(&eos) {
                    while out.last() == Some(&pad) {
                        out.pop();
                    }
                }
                out
            };
            assert_eq!(
                g.first(),
                Some(&sos),
                "{name}: Rust beam {i} must start with SOS"
            );
            let e: Vec<i64> = e
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(
                norm(&g[1..]),
                norm(&e),
                "{name}: beam {i} (sample {}, rank {})",
                i / cfg.beam_width,
                i % cfg.beam_width
            );
        }
        total += got.len();
        eprintln!("{name:12}: {} beams identical to PyTorch", got.len());
    }
    assert!(total > 0);

    // Verify OnnxStepModel detects KV-cached vs legacy stateless bundles and that
    // both produce identical beams, including when live beams emit [PAD].
    let first_run = &runs[0];
    let first_n = first_run["num_samples"].as_u64().unwrap() as usize;
    let first_desc: Vec<f32> = first_run["desc"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let first_cfg = BeamConfig {
        beam_width: first_run["beam_width"].as_u64().unwrap() as usize,
        temperature: first_run["temperature"].as_f64().unwrap() as f32,
        max_len: first_run["max_len"].as_u64().unwrap() as usize,
        length_penalty_alpha: first_run["length_penalty_alpha"].as_f64().unwrap() as f32,
    };
    let main_dec = decoders.get_mut("desc2mof_decoder.onnx").unwrap();
    let kv_model = OnnxStepModel::new(
        &mut enc,
        main_dec,
        &first_desc,
        first_n,
        first_cfg.beam_width,
        &meta,
    )
    .unwrap();
    assert!(
        kv_model.is_kv_cached(),
        "desc2mof_decoder.onnx should use KV-cached mode"
    );
    drop(kv_model);

    let legacy_dir = dir.join("legacy");
    if legacy_dir.exists() {
        let mut legacy_enc = Session::builder(&env)
            .unwrap()
            .commit_from_file(legacy_dir.join("desc2mof_encoder.onnx"))
            .unwrap();
        let mut legacy_dec = Session::builder(&env)
            .unwrap()
            .commit_from_file(legacy_dir.join("desc2mof_decoder.onnx"))
            .unwrap();
        let legacy_model = OnnxStepModel::new(
            &mut legacy_enc,
            &mut legacy_dec,
            &first_desc,
            first_n,
            first_cfg.beam_width,
            &meta,
        )
        .unwrap();
        assert!(
            !legacy_model.is_kv_cached(),
            "legacy stateless bundle should fall back to stateless mode"
        );
        drop(legacy_model);
        let kv_beams =
            generate_beam(&mut enc, main_dec, &first_desc, first_n, &first_cfg, &meta).unwrap();
        let legacy_beams = generate_beam(
            &mut legacy_enc,
            &mut legacy_dec,
            &first_desc,
            first_n,
            &first_cfg,
            &meta,
        )
        .unwrap();
        assert_eq!(
            kv_beams, legacy_beams,
            "KV-cached and legacy stateless bundles must produce identical beams"
        );
    }

    let pad_kv_path = dir.join("desc2mof_decoder_pad_kv.onnx");
    if pad_kv_path.exists() {
        let mut pad_kv_dec = Session::builder(&env)
            .unwrap()
            .commit_from_file(&pad_kv_path)
            .unwrap();
        for run in runs
            .iter()
            .filter(|r| r["decoder"].as_str() == Some("desc2mof_decoder_pad.onnx"))
        {
            let name = run["name"].as_str().unwrap();
            let n = run["num_samples"].as_u64().unwrap() as usize;
            let cfg = BeamConfig {
                beam_width: run["beam_width"].as_u64().unwrap() as usize,
                temperature: run["temperature"].as_f64().unwrap() as f32,
                max_len: run["max_len"].as_u64().unwrap() as usize,
                length_penalty_alpha: run["length_penalty_alpha"].as_f64().unwrap() as f32,
            };
            let desc: Vec<f32> = run["desc"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let got_kv = generate_beam(&mut enc, &mut pad_kv_dec, &desc, n, &cfg, &meta).unwrap();
            let pad_legacy_dec = decoders.get_mut("desc2mof_decoder_pad.onnx").unwrap();
            let got_legacy =
                generate_beam(&mut enc, pad_legacy_dec, &desc, n, &cfg, &meta).unwrap();
            assert_eq!(
                got_kv, got_legacy,
                "{name}: KV-cached PAD decoder must match legacy PAD decoder"
            );
        }
    }
}
