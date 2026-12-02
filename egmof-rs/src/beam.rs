//! Desc2MOF beam search.
//!
//! Python reference: `Decoder.generate_beam` in `src/egmof/desc2mof/model.py`
//! (the path used by `EGMOF.generate` → `run_desc2mof`). The algorithm is the same:
//!
//! * every live beam proposes its continuations, scored by the running sum of
//!   `log_softmax(logits / temperature)`;
//! * a beam that emitted `[EOS]` is frozen: it keeps its score and its length, and only
//!   pads itself (Python appends further EOS tokens; both are stripped later);
//! * the best `beam_width` candidates per sample survive, ranked either by the raw score
//!   (Python default, `use_gnmt_length_penalty=False`) or by the GNMT-normalised score
//!   `score / ((5 + L) / 6)^alpha`, where `L` counts generated tokens (SOS excluded,
//!   EOS included);
//! * decoding stops when every beam is frozen, or after `max_len` generated tokens.
//!
//! Taking the per-beam top-`k` tokens and then the global top-`k` gives the same survivors as
//! Python's single `topk` over `beam × vocab`, because all candidates of one beam share the
//! same length (hence the same penalty) and differ only in their last log-probability.
//!
//! The decoder is abstracted behind [`StepModel`] so the search itself can be unit-tested
//! without ONNX Runtime.

use anyhow::{bail, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::metadata::Metadata;

/// Highest absolute position the exported decoder supports (size of its positional
/// table and causal mask).
pub const DECODER_MAX_POSITIONS: usize = 512;

#[derive(Debug, Clone, Copy)]
pub struct BeamConfig {
    pub beam_width: usize,
    pub temperature: f32,
    /// Maximum number of generated tokens (SOS excluded). Python default: 512.
    pub max_len: usize,
    /// GNMT length-penalty exponent; `0.0` disables the penalty (Python default).
    pub length_penalty_alpha: f32,
}

/// Something that maps target prefixes to next-token logits.
pub trait StepModel {
    /// `rows[i]` is the flat beam index (`sample * beam_width + k`) of prefix `i`;
    /// `tgt` holds the prefixes row-major as `[rows.len(), cur_len]`.
    /// Returns, for each row, the logits at index (number of non-`[PAD]` tokens − 1), as
    /// Python's `next_logits` does; row-major `[rows.len(), vocab]`.
    fn next_logits(&mut self, rows: &[usize], tgt: &[i64], cur_len: usize) -> Result<Vec<f32>>;
}

/// ONNX implementation: `desc2mof_encoder.onnx` once, then `desc2mof_decoder.onnx` per step,
/// fed only the beams that are still alive.
pub struct OnnxStepModel<'s> {
    decoder: &'s mut Session,
    memory: Vec<f32>,
    mem_stride: usize,
    seq_len: usize,
    hidden: usize,
    beam_width: usize,
    vocab: usize,
    pad: i64,
    cached_rows: Vec<usize>,
    cached_memory: Vec<f32>,
}

impl<'s> OnnxStepModel<'s> {
    pub fn new(
        encoder: &mut Session,
        decoder: &'s mut Session,
        desc_scaled: &[f32],
        num_samples: usize,
        beam_width: usize,
        meta: &Metadata,
    ) -> Result<Self> {
        let (dim, vocab, pad) = (meta.desc_dim(), meta.vocab_size, meta.special_tokens.pad);
        let enc_in = TensorRef::from_array_view(([num_samples, dim, 1usize], desc_scaled))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let enc_out = encoder
            .run(ort::inputs!["desc" => enc_in])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (shape, mem) = enc_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if shape.len() != 3 || shape[0] as usize != num_samples {
            bail!("desc2mof encoder returned shape {shape:?}, expected [{num_samples}, S, H]");
        }
        let (seq_len, hidden) = (shape[1] as usize, shape[2] as usize);
        Ok(Self {
            decoder,
            memory: mem.to_vec(),
            mem_stride: seq_len * hidden,
            seq_len,
            hidden,
            beam_width,
            vocab,
            pad,
            cached_rows: Vec::new(),
            cached_memory: Vec::new(),
        })
    }
}

impl StepModel for OnnxStepModel<'_> {
    fn next_logits(&mut self, rows: &[usize], tgt: &[i64], cur_len: usize) -> Result<Vec<f32>> {
        // Re-gather encoder memory only when the set of live beams changes.
        if self.cached_rows != rows {
            self.cached_memory.clear();
            self.cached_memory.reserve(rows.len() * self.mem_stride);
            for &r in rows {
                let s = r / self.beam_width;
                self.cached_memory.extend_from_slice(
                    &self.memory[s * self.mem_stride..(s + 1) * self.mem_stride],
                );
            }
            self.cached_rows = rows.to_vec();
        }
        let n = rows.len();
        let mem = TensorRef::from_array_view((
            [n, self.seq_len, self.hidden],
            self.cached_memory.as_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = tgt;
        let tgt =
            TensorRef::from_array_view(([n, cur_len], tgt)).map_err(|e| anyhow::anyhow!("{e}"))?;
        let out = self
            .decoder
            .run(ort::inputs!["memory" => mem, "target_input" => tgt])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (shape, logits) = out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let vocab = *shape.last().unwrap_or(&0) as usize;
        if vocab != self.vocab {
            bail!(
                "decoder vocabulary is {vocab}, metadata says {}",
                self.vocab
            );
        }
        // [n, cur_len, vocab] → one position per row. Like Python's `next_logits`, read the
        // output at index (number of non-[PAD] tokens − 1). Without a [PAD] in the row this is
        // the last position; the exported decoder also masks [PAD] keys, as Python does.
        let mut last = Vec::with_capacity(n * vocab);
        for i in 0..n {
            let row = &ids[i * cur_len..(i + 1) * cur_len];
            let pos = row.iter().filter(|&&t| t != self.pad).count().max(1) - 1;
            let off = (i * cur_len + pos) * vocab;
            last.extend_from_slice(&logits[off..off + vocab]);
        }
        Ok(last)
    }
}

/// GNMT length normaliser: `score / ((5 + len) / 6)^alpha` (identity when `alpha <= 0`).
pub fn penalized_score(score: f32, len: usize, alpha: f32) -> f32 {
    if alpha <= 0.0 {
        score
    } else {
        score / ((5.0 + len as f32) / 6.0).powf(alpha)
    }
}

/// Numerically stable `log_softmax(logits / temp)`.
pub fn log_softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    let max_v = logits
        .iter()
        .fold(f32::NEG_INFINITY, |m, &v| m.max(v / temp));
    let mut out: Vec<f32> = logits.iter().map(|&v| v / temp - max_v).collect();
    let log_z = out.iter().map(|s| s.exp()).sum::<f32>().ln();
    for s in &mut out {
        *s -= log_z;
    }
    out
}

/// Indices of the `k` largest values, best first.
fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    let k = k.min(idx.len());
    if k == 0 {
        return Vec::new();
    }
    let cmp = |a: &usize, b: &usize| values[*b].total_cmp(&values[*a]).then(a.cmp(b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    idx
}

#[derive(Clone)]
struct Candidate {
    select: f32,
    raw: f32,
    parent: usize,
    token: i64,
    finished: bool,
    len: usize,
}

/// Run beam search. Returns `num_samples * beam_width` sequences (leading `[SOS]` kept,
/// frozen beams padded with `[PAD]`), grouped by sample, best beam first.
pub fn beam_search<M: StepModel>(
    model: &mut M,
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
) -> Result<Vec<Vec<i64>>> {
    let k = cfg.beam_width;
    let vocab = meta.vocab_size;
    if k == 0 || k > vocab {
        bail!("beam width must be in 1..={vocab}, got {k}");
    }
    if cfg.max_len == 0 || cfg.max_len > DECODER_MAX_POSITIONS {
        bail!(
            "max_len must be in 1..={DECODER_MAX_POSITIONS}, got {}",
            cfg.max_len
        );
    }
    let temp = cfg.temperature.max(1e-5);
    let (sos, eos, pad) = (
        meta.special_tokens.sos,
        meta.special_tokens.eos,
        meta.special_tokens.pad,
    );
    let n_beams = num_samples * k;

    // Flat state, index = sample * k + beam. Only beam 0 is alive at the start, which is
    // the same as Python starting from a single beam.
    let mut seqs: Vec<Vec<i64>> = vec![vec![sos]; n_beams];
    let mut raw: Vec<f32> = (0..n_beams)
        .map(|i| if i % k == 0 { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    let mut lens = vec![0usize; n_beams];
    let mut finished = vec![false; n_beams];

    for step in 0..cfg.max_len {
        let cur_len = step + 1;
        // Beams with -inf score are placeholders at step 0; treat them as frozen.
        let rows: Vec<usize> = (0..n_beams)
            .filter(|&i| !finished[i] && raw[i].is_finite())
            .collect();
        if rows.is_empty() {
            break;
        }
        let mut tgt = Vec::with_capacity(rows.len() * cur_len);
        for &r in &rows {
            tgt.extend_from_slice(&seqs[r]);
        }
        let logits = model.next_logits(&rows, &tgt, cur_len)?;
        if logits.len() != rows.len() * vocab {
            bail!(
                "step model returned {} logits, expected {}",
                logits.len(),
                rows.len() * vocab
            );
        }

        let mut row_of = vec![usize::MAX; n_beams];
        for (i, &r) in rows.iter().enumerate() {
            row_of[r] = i;
        }

        let mut new_seqs = Vec::with_capacity(n_beams);
        let mut new_raw = Vec::with_capacity(n_beams);
        let mut new_lens = Vec::with_capacity(n_beams);
        let mut new_fin = Vec::with_capacity(n_beams);

        for s in 0..num_samples {
            let mut cands: Vec<Candidate> = Vec::with_capacity(k * k);
            for b in s * k..(s + 1) * k {
                if !raw[b].is_finite() {
                    continue;
                }
                if finished[b] {
                    cands.push(Candidate {
                        select: penalized_score(raw[b], lens[b], cfg.length_penalty_alpha),
                        raw: raw[b],
                        parent: b,
                        token: pad,
                        finished: true,
                        len: lens[b],
                    });
                    continue;
                }
                let i = row_of[b];
                let lp = log_softmax(&logits[i * vocab..(i + 1) * vocab], temp);
                let len = lens[b] + 1;
                for tok in top_k(&lp, k) {
                    let r = raw[b] + lp[tok];
                    cands.push(Candidate {
                        select: penalized_score(r, len, cfg.length_penalty_alpha),
                        raw: r,
                        parent: b,
                        token: tok as i64,
                        finished: tok as i64 == eos,
                        len,
                    });
                }
            }
            cands.sort_by(|a, b| b.select.total_cmp(&a.select));
            for slot in 0..k {
                match cands.get(slot) {
                    Some(c) => {
                        let mut sq = seqs[c.parent].clone();
                        sq.push(c.token);
                        new_seqs.push(sq);
                        new_raw.push(c.raw);
                        new_lens.push(c.len);
                        new_fin.push(c.finished);
                    }
                    None => {
                        // Fewer live candidates than beams (only possible with a tiny vocab).
                        let mut sq = vec![sos];
                        sq.resize(cur_len + 1, pad);
                        new_seqs.push(sq);
                        new_raw.push(f32::NEG_INFINITY);
                        new_lens.push(0);
                        new_fin.push(true);
                    }
                }
            }
        }
        seqs = new_seqs;
        raw = new_raw;
        lens = new_lens;
        finished = new_fin;
    }
    Ok(seqs)
}

/// Convenience wrapper used by the CLI: encoder + decoder ONNX sessions → beams.
#[allow(clippy::too_many_arguments)]
pub fn generate_beam(
    encoder_sess: &mut Session,
    decoder_sess: &mut Session,
    desc_scaled: &[f32],
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
) -> Result<Vec<Vec<i64>>> {
    let mut model = OnnxStepModel::new(
        encoder_sess,
        decoder_sess,
        desc_scaled,
        num_samples,
        cfg.beam_width,
        meta,
    )?;
    beam_search(&mut model, num_samples, cfg, meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_normalises() {
        let lp = log_softmax(&[1.0, 2.0, 3.0], 1.0);
        let s: f32 = lp.iter().map(|v| v.exp()).sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(lp[2] > lp[1] && lp[1] > lp[0]);
        // Higher temperature flattens the distribution.
        let hot = log_softmax(&[1.0, 2.0, 3.0], 10.0);
        assert!(hot[2] - hot[0] < lp[2] - lp[0]);
    }

    #[test]
    fn top_k_is_sorted_and_stable() {
        assert_eq!(top_k(&[0.1, 0.9, 0.5, 0.9], 3), vec![1, 3, 2]);
        assert_eq!(top_k(&[0.1], 5), vec![0]);
    }

    #[test]
    fn gnmt_penalty_matches_formula() {
        assert_eq!(penalized_score(-3.0, 4, 0.0), -3.0);
        let expect = -3.0 / (9.0f32 / 6.0).powf(0.6);
        assert!((penalized_score(-3.0, 4, 0.6) - expect).abs() < 1e-6);
    }
}
