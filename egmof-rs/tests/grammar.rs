//! Grammar parity: Rust `validator` vs. the original Python `is_valid` / `decode_token2mof`.
//!
//! `tests/data/grammar_golden.json` is produced by `tests/parity/make_fixtures.py grammar`
//! from the real vocabulary and building-block library; every expected verdict, failure
//! reason and name in it was returned by the Python functions themselves.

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
