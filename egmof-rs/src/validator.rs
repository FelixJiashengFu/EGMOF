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
    let validate = |s: &Vec<i64>| (is_valid(s, meta), decode_token2mof(s, meta));
    if seqs.len() < 32 {
        seqs.iter().map(validate).unzip()
    } else {
        seqs.par_iter().map(validate).unzip()
    }
}

/// State of a prefix that follows the dataset's canonical token layout.
#[derive(Clone, Copy)]
pub(crate) enum Prefix {
    Topology,
    Cn {
        topology: usize,
        slot: usize,
    },
    Block {
        topology: usize,
        slot: usize,
    },
    Selfies {
        topology: usize,
        slot: usize,
        len: usize,
        lr: usize,
    },
    Separator {
        topology: usize,
        slot: usize,
    },
    Eos,
    Done,
}

struct Slot {
    cn: usize,
    marker: usize,
    min_block_tokens: usize,
    // Tokens after this block and its separator, including the final EOS.
    suffix_tokens: usize,
}

/// Precomputed topology and block data for constrained search. The public validator keeps
/// Python's permissive layout so existing sequences continue to pass or fail as before.
pub(crate) struct Grammar<'m> {
    meta: &'m Metadata,
    topologies: Vec<Option<Vec<Slot>>>,
    bb_cn: Vec<Option<usize>>,
    lr_is_selfies: bool,
}

impl<'m> Grammar<'m> {
    pub(crate) fn new(meta: &'m Metadata) -> Self {
        let mut markers = std::collections::HashMap::new();
        for (id, token) in meta.vocab_decode.iter().enumerate() {
            if meta.ranges.is_cn(id as i64) {
                if let Some(cn) = token
                    .strip_prefix("[CN_")
                    .and_then(|value| value.strip_suffix(']'))
                    .and_then(|value| value.parse::<usize>().ok())
                {
                    markers.insert(cn, id);
                }
            }
        }
        let bb_cn: Vec<_> = (0..meta.vocab_size)
            .map(|id| meta.bb_cn_dict.get(&id.to_string()).copied())
            .collect();
        let library_cns: std::collections::HashSet<_> = bb_cn.iter().flatten().copied().collect();
        let lr_is_selfies = meta.ranges.is_selfies(meta.lr_token_id);
        let selfies_available = meta.ranges.selfies_start < meta.ranges.selfies_end;
        let topologies = (0..meta.vocab_size)
            .map(|id| {
                if !meta.ranges.is_topology(id as i64) {
                    return None;
                }
                let cns = meta.topo_cn_dict.get(&id.to_string())?;
                let mut suffix_tokens = 1usize;
                let mut slots = Vec::with_capacity(cns.len());
                for &cn in cns.iter().rev() {
                    let marker = *markers.get(&cn)?;
                    let min_block_tokens = if library_cns.contains(&cn) {
                        1
                    } else if (cn == 0 && selfies_available) || (cn >= 2 && lr_is_selfies) {
                        cn.max(2)
                    } else if cn == 1
                        && lr_is_selfies
                        && meta.ranges.selfies_end - meta.ranges.selfies_start >= 2
                    {
                        2
                    } else {
                        return None;
                    };
                    slots.push(Slot {
                        cn,
                        marker,
                        min_block_tokens,
                        suffix_tokens,
                    });
                    suffix_tokens = suffix_tokens
                        .checked_add(min_block_tokens)?
                        .checked_add(2)?;
                }
                slots.reverse();
                Some(slots)
            })
            .collect();
        Self {
            meta,
            topologies,
            bb_cn,
            lr_is_selfies,
        }
    }

    pub(crate) fn advance(&self, prefix: Prefix, token: usize, remaining: usize) -> Option<Prefix> {
        use Prefix::*;
        let st = &self.meta.special_tokens;
        let token_id = token as i64;
        let next = match prefix {
            Topology => {
                let slots = self.topologies.get(token)?.as_ref()?;
                if slots.is_empty() {
                    Eos
                } else {
                    Cn {
                        topology: token,
                        slot: 0,
                    }
                }
            }
            Cn { topology, slot } if token == self.slot(topology, slot).marker => {
                Block { topology, slot }
            }
            Block { topology, slot } => {
                let cn = self.slot(topology, slot).cn;
                if self.bb_cn.get(token).copied().flatten() == Some(cn) {
                    Separator { topology, slot }
                } else if self.meta.ranges.is_selfies(token_id) && (cn == 0 || self.lr_is_selfies) {
                    Selfies {
                        topology,
                        slot,
                        len: 1,
                        lr: usize::from(token_id == self.meta.lr_token_id),
                    }
                } else {
                    return None;
                }
            }
            Selfies {
                topology,
                slot,
                len,
                lr,
            } => {
                if token_id == st.sep && len >= 2 && lr == self.slot(topology, slot).cn {
                    self.after_separator(topology, slot)
                } else if self.meta.ranges.is_selfies(token_id) {
                    Selfies {
                        topology,
                        slot,
                        len: len + 1,
                        lr: lr + usize::from(token_id == self.meta.lr_token_id),
                    }
                } else {
                    return None;
                }
            }
            Separator { topology, slot } if token_id == st.sep => {
                self.after_separator(topology, slot)
            }
            Eos if token_id == st.eos => Done,
            _ => return None,
        };
        match next {
            Cn { topology, slot } => {
                let slot = self.slot(topology, slot);
                (remaining >= slot.min_block_tokens + 2 + slot.suffix_tokens).then_some(next)
            }
            Block { topology, slot } => {
                let slot = self.slot(topology, slot);
                (remaining >= slot.min_block_tokens + 1 + slot.suffix_tokens).then_some(next)
            }
            Selfies {
                topology,
                slot,
                len,
                lr,
            } => {
                let slot = self.slot(topology, slot);
                let missing_lr = slot.cn.checked_sub(lr)?;
                let missing_len = 2usize.saturating_sub(len);
                if missing_len > missing_lr
                    && self.meta.ranges.selfies_end - self.meta.ranges.selfies_start
                        <= i64::from(self.lr_is_selfies)
                {
                    return None;
                }
                let min = missing_lr
                    .max(missing_len)
                    .checked_add(1)?
                    .checked_add(slot.suffix_tokens)?;
                (remaining >= min).then_some(next)
            }
            Separator { topology, slot } => {
                (remaining > self.slot(topology, slot).suffix_tokens).then_some(next)
            }
            Eos => (remaining > 0).then_some(next),
            Done => Some(next),
            Topology => unreachable!("consuming a token always leaves the topology state"),
        }
    }

    fn slot(&self, topology: usize, slot: usize) -> &Slot {
        &self.topologies[topology].as_ref().expect("valid topology")[slot]
    }

    fn after_separator(&self, topology: usize, slot: usize) -> Prefix {
        if slot + 1
            < self.topologies[topology]
                .as_ref()
                .expect("valid topology")
                .len()
        {
            Prefix::Cn {
                topology,
                slot: slot + 1,
            }
        } else {
            Prefix::Eos
        }
    }
}
