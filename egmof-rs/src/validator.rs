//! Grammar check and name decoding for Desc2MOF token sequences.
//!
//! Python reference: `is_valid` and `decode_token2mof` in `src/egmof/desc2mof/utils.py`.
//!
//! A sequence looks like (see `bb2tkn` in `desc2mof/dataset.py`):
//!
//! ```text
//! [SOS] topo  [CN_a] bb_1 [SEP]  [CN_b] bb_2 [SEP]  ...  [EOS] [PAD] ...
//! ```
//!
//! where each `bb_i` is either one building-block token (a metal node / edge from the
//! library) or a run of SELFIES tokens describing a new organic linker whose connection
//! points are marked with `[Lr]`.
//!
//! **One documented difference from Python:** Python additionally requires a multi-token
//! SELFIES segment `s` to satisfy `selfies.encoder(selfies.decoder(s)) == s`. Doing that in
//! Rust would need a full SELFIES/SMILES implementation, so Rust instead requires every token
//! of such a segment to lie in the SELFIES id range, and reports segments whose SELFIES string
//! is not in the training library as *novel linkers* (see [`novel_linker_count`]). Every
//! library SELFIES passes Python's round trip, so a sequence that Rust accepts and Python
//! rejects always contains a novel linker; the grammar golden test checks this on its cases.

use std::fmt;

use rayon::prelude::*;

use crate::metadata::Metadata;

/// Why a sequence failed [`check`]. Mirrors the `log_list` reasons of the Python `is_valid`,
/// except [`Invalid::NonSelfiesToken`], which Python reports as a SELFIES error: usually a
/// decoding error, or a failed round trip where the decoder accepts the token (for example as
/// the length index of a branch or ring symbol, or as the first token of a linker).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Invalid {
    Empty,
    UnknownTopology(i64),
    SegmentCount {
        expected: usize,
        got: usize,
    },
    UnknownBuildingBlock {
        idx: usize,
        token: i64,
    },
    CnMismatch {
        idx: usize,
        token_cn: usize,
        expected: usize,
    },
    LrCount {
        idx: usize,
        count: usize,
        expected: usize,
    },
    NonSelfiesToken {
        idx: usize,
        token: i64,
    },
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Invalid::Empty => write!(f, "Not sequence"),
            Invalid::UnknownTopology(t) => write!(f, "Invalid Topology ID: {t}"),
            Invalid::SegmentCount { expected, got } => {
                write!(f, "Segment count mismatch. (Expected: {expected}, Got: {got})")
            }
            Invalid::UnknownBuildingBlock { idx, token } => {
                write!(f, "Unknown Single Token at idx {idx}: {token}")
            }
            Invalid::CnMismatch { idx, token_cn, expected } => write!(
                f,
                "Single Token CN mismatch at idx {idx}. (Token CN: {token_cn}, Expected: {expected})"
            ),
            Invalid::LrCount { idx, count, expected } => write!(
                f,
                "Lr count mismatch at idx {idx}. (Count: {count}, Expected: {expected})"
            ),
            Invalid::NonSelfiesToken { idx, token } => {
                write!(f, "Non-SELFIES token {token} inside multi-token segment {idx}")
            }
        }
    }
}

/// Drop `[EOS]` and `[PAD]` wherever they occur, like Python. Rust beams also carry a leading
/// `[SOS]`, which Python's `generate_beam` strips before `is_valid`; only that one is dropped.
/// A later `[SOS]` (a beam can emit it) is an ordinary token and fails the grammar, as in Python.
fn body_tokens<'a>(seq: &'a [i64], meta: &'a Metadata) -> impl Iterator<Item = i64> + 'a {
    let st = &meta.special_tokens;
    let seq = seq.strip_prefix(&[st.sos][..]).unwrap_or(seq);
    seq.iter()
        .copied()
        .filter(move |&t| t != st.eos && t != st.pad)
}

/// Split the post-topology body at `[SEP]`, remove CN tokens, drop empty segments.
fn segments(body: &[i64], meta: &Metadata) -> Vec<Vec<i64>> {
    body.split(|&t| t == meta.special_tokens.sep)
        .map(|seg| {
            seg.iter()
                .copied()
                .filter(|&t| !meta.ranges.is_cn(t))
                .collect::<Vec<_>>()
        })
        .filter(|seg| !seg.is_empty())
        .collect()
}

/// Full grammar check. `Ok(())` means the sequence is a valid MOF recipe.
pub fn check(seq: &[i64], meta: &Metadata) -> Result<(), Invalid> {
    let trimmed: Vec<i64> = body_tokens(seq, meta).collect();
    let Some(&topo_id) = trimmed.first() else {
        return Err(Invalid::Empty);
    };
    let expected_cns = meta
        .topo_cn_dict
        .get(&topo_id.to_string())
        .ok_or(Invalid::UnknownTopology(topo_id))?;

    let segs = segments(&trimmed[1..], meta);
    if segs.len() != expected_cns.len() {
        return Err(Invalid::SegmentCount {
            expected: expected_cns.len(),
            got: segs.len(),
        });
    }

    for (idx, (seg, &exp_cn)) in segs.iter().zip(expected_cns.iter()).enumerate() {
        if let [token] = seg.as_slice() {
            let token = *token;
            match meta.bb_cn_dict.get(&token.to_string()) {
                None => return Err(Invalid::UnknownBuildingBlock { idx, token }),
                Some(&cn) if cn != exp_cn => {
                    return Err(Invalid::CnMismatch {
                        idx,
                        token_cn: cn,
                        expected: exp_cn,
                    })
                }
                Some(_) => {}
            }
        } else {
            let count = seg.iter().filter(|&&t| t == meta.lr_token_id).count();
            if count != exp_cn {
                return Err(Invalid::LrCount {
                    idx,
                    count,
                    expected: exp_cn,
                });
            }
            if let Some(&token) = seg.iter().find(|&&t| !meta.ranges.is_selfies(t)) {
                return Err(Invalid::NonSelfiesToken { idx, token });
            }
        }
    }
    Ok(())
}

pub fn is_valid(seq: &[i64], meta: &Metadata) -> bool {
    check(seq, meta).is_ok()
}

/// Token ids → MOF name such as `pcu+N12+E34`, exactly like the Python
/// `decode_token2mof`: drop SEP/EOS/PAD, turn every CN token into `+`, concatenate,
/// split on `+`, and map any SELFIES string that is in the library back to its
/// building-block name.
pub fn decode_token2mof(seq: &[i64], meta: &Metadata) -> String {
    let st = &meta.special_tokens;
    // As in `body_tokens`: only the leading [SOS] of a Rust beam is not part of the name.
    let seq = seq.strip_prefix(&[st.sos][..]).unwrap_or(seq);
    let mut joined = String::new();
    for &tok in seq {
        if tok == st.sep || tok == st.eos || tok == st.pad {
            continue;
        }
        if meta.ranges.is_cn(tok) {
            joined.push('+');
            continue;
        }
        if let Some(s) = usize::try_from(tok)
            .ok()
            .and_then(|i| meta.vocab_decode.get(i))
        {
            joined.push_str(s);
        }
    }
    joined
        .split('+')
        .map(|part| {
            meta.selfies2bb
                .get(part)
                .map(String::as_str)
                .unwrap_or(part)
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Number of multi-token (SELFIES) segments whose string is not in the building-block
/// library, i.e. linkers the model invented.
pub fn novel_linker_count(seq: &[i64], meta: &Metadata) -> usize {
    let trimmed: Vec<i64> = body_tokens(seq, meta).collect();
    if trimmed.is_empty() {
        return 0;
    }
    segments(&trimmed[1..], meta)
        .iter()
        .filter(|seg| seg.len() > 1)
        .filter(|seg| {
            let s: String = seg
                .iter()
                .filter_map(|&t| {
                    usize::try_from(t)
                        .ok()
                        .and_then(|i| meta.vocab_decode.get(i))
                })
                .map(String::as_str)
                .collect();
            !meta.selfies2bb.contains_key(&s)
        })
        .count()
}

pub fn validate_batch(seqs: &[Vec<i64>], meta: &Metadata) -> (Vec<bool>, Vec<String>) {
    seqs.par_iter()
        .map(|s| (is_valid(s, meta), decode_token2mof(s, meta)))
        .unzip()
}
