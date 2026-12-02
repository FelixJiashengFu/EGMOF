//! Beam-search parity: Rust `beam_search` through ONNX Runtime vs. the original
//! `Decoder.generate_beam` in PyTorch, on a tiny randomly initialised Desc2MOF.
//!
//! Fixtures are generated, not committed (they contain ONNX graphs):
//!
//! ```bash
//! python egmof-rs/tests/parity/make_fixtures.py onnx /tmp/egmof-parity
//! EGMOF_PARITY_DIR=/tmp/egmof-parity cargo test --release --test parity
//! ```
//!
//! Without `EGMOF_PARITY_DIR` the test prints a note and passes, so a plain
//! `cargo test` needs no Python. CI sets it (see `.github/workflows/egmof-rs.yml`).

use std::path::PathBuf;

use egmof_rs::beam::{generate_beam, BeamConfig};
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
    let mut dec = Session::builder(&env)
        .unwrap()
        .commit_from_file(dir.join("desc2mof_decoder.onnx"))
        .unwrap();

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
        let got = generate_beam(&mut enc, &mut dec, &desc, n, &cfg, &meta).unwrap();
        let expected = run["expected"].as_array().unwrap();
        assert_eq!(got.len(), expected.len(), "{name}: number of beams");

        for (i, (g, e)) in got.iter().zip(expected).enumerate() {
            // Python: SOS stripped, frozen beams repeat EOS, right-padded to max_len.
            // Rust:   SOS kept,     frozen beams pad,        no right padding.
            // Compare the generated content up to and including the first EOS.
            let norm = |s: Vec<i64>| -> Vec<i64> {
                let mut out = Vec::new();
                for t in s {
                    if t == sos || t == pad {
                        continue;
                    }
                    out.push(t);
                    if t == eos {
                        break;
                    }
                }
                out
            };
            let e: Vec<i64> = e
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(
                norm(g.clone()),
                norm(e),
                "{name}: beam {i} (sample {}, rank {})",
                i / cfg.beam_width,
                i % cfg.beam_width
            );
        }
        total += got.len();
        eprintln!("{name:12}: {} beams identical to PyTorch", got.len());
    }
    assert!(total > 0);
}
