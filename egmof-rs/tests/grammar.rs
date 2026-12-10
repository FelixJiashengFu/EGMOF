//! Grammar parity: Rust `validator` vs. the original Python `is_valid` / `decode_token2mof`.
//!
//! `tests/data/grammar_golden.json` is produced by `tests/parity/make_fixtures.py grammar`
//! from the real vocabulary and building-block library; every expected verdict, failure
//! reason and name in it was returned by the Python functions themselves.

use egmof_rs::beam::{beam_search, beam_search_with_options, BeamConfig, StepModel};
use egmof_rs::metadata::Metadata;
use egmof_rs::validator::{check, decode_token2mof, is_valid, novel_linker_count, Invalid};
use serde_json::Value;

fn load() -> (Metadata, Vec<Value>) {
    let raw = include_str!("data/grammar_golden.json");
    let v: Value = serde_json::from_str(raw).unwrap();
    let meta = Metadata::from_json(&v["metadata"].to_string()).unwrap();
    (meta, v["cases"].as_array().unwrap().clone())
}

fn tokens(c: &Value) -> Vec<i64> {
    c["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect()
}

/// Python rejects these only through the SELFIES round trip, which Rust does not implement.
fn is_roundtrip_only(reason: &str) -> bool {
    reason.starts_with("New SELFIES but Invalid SELFIES") || reason.starts_with("SELFIES ERROR")
}

#[test]
fn names_match_python_exactly() {
    let (meta, cases) = load();
    for c in &cases {
        let seq = tokens(c);
        let expect = c["name"].as_str().unwrap();
        assert_eq!(
            decode_token2mof(&seq, &meta),
            expect,
            "case {:?}",
            c["kind"]
        );
        // Rust beams still carry the leading [SOS]; it must not change the name.
        let mut with_sos = vec![meta.special_tokens.sos];
        with_sos.extend(&seq);
        assert_eq!(decode_token2mof(&with_sos, &meta), expect);
    }
}

#[test]
fn verdicts_and_reasons_match_python() {
    let (meta, cases) = load();
    let mut roundtrip_only = 0;
    let mut non_selfies = 0;
    for c in &cases {
        let seq = tokens(c);
        let kind = c["kind"].as_str().unwrap();
        let py_valid = c["valid"].as_bool().unwrap();
        let py_reason = c["reason"].as_str().unwrap();
        let mut with_sos = vec![meta.special_tokens.sos];
        with_sos.extend(&seq);
        assert_eq!(is_valid(&seq, &meta), is_valid(&with_sos, &meta));

        match check(&seq, &meta) {
            Ok(()) if py_valid => {}
            Ok(()) => {
                assert!(
                    is_roundtrip_only(py_reason),
                    "{kind}: Rust accepts, Python rejects with {py_reason:?}"
                );
                assert!(
                    novel_linker_count(&seq, &meta) > 0,
                    "{kind}: round-trip-only rejections must be flagged as novel linkers"
                );
                roundtrip_only += 1;
            }
            // Python has no separate message for this: its SELFIES round trip fails instead.
            Err(e @ Invalid::NonSelfiesToken { .. }) => {
                assert!(
                    !py_valid,
                    "{kind}: Rust rejects ({e}) a sequence Python accepts"
                );
                non_selfies += 1;
            }
            Err(e) => {
                assert!(
                    !py_valid,
                    "{kind}: Rust rejects ({e}) a sequence Python accepts"
                );
                assert_eq!(e.to_string(), py_reason, "{kind}: different failure reason");
            }
        }
    }
    // The fixture must actually exercise both documented differences.
    assert!(roundtrip_only > 0);
    assert!(non_selfies > 0);
}

#[test]
fn library_mofs_are_valid_and_not_novel() {
    let (meta, cases) = load();
    let lib: Vec<_> = cases.iter().filter(|c| c["kind"] == "library").collect();
    assert!(!lib.is_empty());
    for c in lib {
        let seq = tokens(c);
        assert!(is_valid(&seq, &meta));
        assert_eq!(novel_linker_count(&seq, &meta), 0, "{}", c["name"]);
    }
}

struct ScriptedDecoder {
    vocab: usize,
    // At every step the second token is preferred to the first.
    steps: Vec<(i64, i64)>,
}

impl StepModel for ScriptedDecoder {
    fn next_logits(
        &mut self,
        rows: &[usize],
        _tgt: &[i64],
        cur_len: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let mut logits = vec![f32::NEG_INFINITY; rows.len() * self.vocab];
        let (expected, preferred) = self.steps[cur_len - 1];
        for row in logits.chunks_exact_mut(self.vocab) {
            row[expected as usize] = 0.0;
            row[preferred as usize] = 10.0;
        }
        Ok(logits)
    }
}

#[test]
fn constrained_search_keeps_valid_library_beams_grouped_with_placeholders() {
    let (meta, cases) = load();
    let st = &meta.special_tokens;
    let expected = cases
        .iter()
        .filter(|case| case["kind"] == "library")
        .map(|case| {
            tokens(case)
                .into_iter()
                .take_while(|&tok| tok != st.pad)
                .collect::<Vec<_>>()
        })
        .min_by_key(Vec::len)
        .unwrap();
    assert_eq!(expected.last(), Some(&st.eos));
    let cfg = BeamConfig {
        beam_width: 2,
        temperature: 1.0,
        max_len: expected.len(),
        length_penalty_alpha: 0.0,
    };
    let mut model = ScriptedDecoder {
        vocab: meta.vocab_size,
        steps: expected.iter().map(|&token| (token, st.sos)).collect(),
    };
    let unconstrained = beam_search(&mut model, 2, &cfg, &meta).unwrap();
    assert!(!is_valid(&unconstrained[0], &meta));
    let constrained = beam_search_with_options(&mut model, 2, &cfg, &meta, true).unwrap();
    assert_eq!(constrained.len(), 4);
    let expected: Vec<_> = std::iter::once(st.sos).chain(expected).collect();
    for sample in constrained.as_chunks::<2>().0 {
        assert_eq!(sample[0], expected);
        assert!(is_valid(&sample[0], &meta));
        assert!(!is_valid(&sample[1], &meta));
    }
}

#[test]
fn constrained_search_reserves_space_for_linker_connections_and_eos() {
    let (mut meta, _) = load();
    let topo = meta.ranges.topo_start;
    let cn2 = meta.ranges.cn_start;
    let lr = meta.lr_token_id;
    let carbon = meta.vocab_decode.iter().position(|s| s == "[C]").unwrap() as i64;
    let st = &meta.special_tokens;
    meta.topo_cn_dict.clear();
    meta.topo_cn_dict.insert(topo.to_string(), vec![2]);
    meta.bb_cn_dict.clear();
    let mut model = ScriptedDecoder {
        vocab: meta.vocab_size,
        steps: vec![
            (topo, st.sos),
            (cn2, st.eos),
            (carbon, st.sep),
            (lr, carbon),
            (lr, carbon),
            (st.sep, carbon),
            (st.eos, st.sep),
        ],
    };
    let mut cfg = BeamConfig {
        beam_width: 1,
        temperature: 1.0,
        max_len: model.steps.len(),
        length_penalty_alpha: 0.6,
    };
    let seqs = beam_search_with_options(&mut model, 1, &cfg, &meta, true).unwrap();
    assert_eq!(seqs[0], [st.sos, topo, cn2, carbon, lr, lr, st.sep, st.eos]);
    assert!(is_valid(&seqs[0], &meta));
    assert_eq!(novel_linker_count(&seqs[0], &meta), 1);

    // With too little budget to finish this branch, layer 3 cannot start it.
    cfg.max_len -= 1;
    assert!(beam_search_with_options(&mut model, 1, &cfg, &meta, true)
        .unwrap_err()
        .to_string()
        .contains("no usable continuation"));
}
