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

use std::cmp::Ordering;

use anyhow::{bail, Context, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::metadata::Metadata;
use crate::validator::{Grammar, Prefix};

/// Positional table size for legacy model exports without a saved limit.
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
    max_positions: usize,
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
        if num_samples == 0 || beam_width == 0 || dim == 0 {
            bail!("encoder requires a positive sample count, descriptor dimension and beam width");
        }
        let enc_in = TensorRef::from_array_view(([num_samples, dim, 1usize], desc_scaled))
            .context("invalid desc2mof encoder input")?;
        let enc_out = encoder
            .run(ort::inputs!["desc" => enc_in])
            .context("desc2mof encoder inference failed")?;
        let (shape, mem) = enc_out
            .get("memory")
            .context("desc2mof encoder output 'memory' is missing")?
            .try_extract_tensor::<f32>()
            .context("desc2mof encoder memory must be float32")?;
        if shape.len() != 3 || shape[0] as usize != num_samples || shape[1] <= 0 || shape[2] <= 0 {
            bail!("desc2mof encoder returned shape {shape:?}, expected [{num_samples}, S, H]");
        }
        let (seq_len, hidden) = (shape[1] as usize, shape[2] as usize);
        let mem_stride = seq_len
            .checked_mul(hidden)
            .context("desc2mof encoder memory shape is too large")?;
        Ok(Self {
            decoder,
            memory: mem.to_vec(),
            mem_stride,
            seq_len,
            hidden,
            beam_width,
            vocab,
            pad,
            max_positions: meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS),
            cached_rows: Vec::new(),
            cached_memory: Vec::new(),
        })
    }
}

impl StepModel for OnnxStepModel<'_> {
    fn next_logits(&mut self, rows: &[usize], tgt: &[i64], cur_len: usize) -> Result<Vec<f32>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let n = rows.len();
        if !(1..=self.max_positions).contains(&cur_len) || n.checked_mul(cur_len) != Some(tgt.len())
        {
            bail!(
                "invalid desc2mof prefix shape [{n}, {cur_len}] for {} tokens",
                tgt.len()
            );
        }
        // Re-gather encoder memory only when the set of live beams changes.
        if self.cached_rows != rows {
            self.cached_memory.clear();
            self.cached_rows.clear();
            let len = n
                .checked_mul(self.mem_stride)
                .context("desc2mof memory batch is too large")?;
            self.cached_memory
                .try_reserve(len)
                .context("cannot allocate desc2mof memory batch")?;
            for &r in rows {
                let s = r / self.beam_width;
                if s >= self.memory.len() / self.mem_stride {
                    bail!("beam row {r} is outside the desc2mof encoder batch");
                }
                self.cached_memory.extend_from_slice(
                    &self.memory[s * self.mem_stride..(s + 1) * self.mem_stride],
                );
            }
            self.cached_rows.extend_from_slice(rows);
        }
        let mem = TensorRef::from_array_view((
            [n, self.seq_len, self.hidden],
            self.cached_memory.as_slice(),
        ))
        .context("invalid desc2mof decoder memory")?;
        let ids = tgt;
        let tgt = TensorRef::from_array_view(([n, cur_len], tgt))
            .context("invalid desc2mof decoder prefixes")?;
        let out = self
            .decoder
            .run(ort::inputs!["memory" => mem, "target_input" => tgt])
            .context("desc2mof decoder inference failed")?;
        let (shape, logits) = out
            .get("logits")
            .context("desc2mof decoder output 'logits' is missing")?
            .try_extract_tensor::<f32>()
            .context("desc2mof decoder logits must be float32")?;
        let vocab = self.vocab;
        if shape.as_ref() == [n as i64, vocab as i64] {
            return Ok(logits.to_vec());
        }
        if shape.as_ref() != [n as i64, cur_len as i64, vocab as i64] {
            bail!("desc2mof decoder returned shape {shape:?}, expected [{n}, {vocab}] or [{n}, {cur_len}, {vocab}]");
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
    score / gnmt_penalty(len, alpha)
}

fn gnmt_penalty(len: usize, alpha: f32) -> f32 {
    if alpha <= 0.0 {
        1.0
    } else {
        ((5.0 + len as f32) / 6.0).powf(alpha)
    }
}

/// Numerically stable `log_softmax(logits / temp)`.
pub fn log_softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    let distribution = LogDistribution::new(logits, temp);
    logits
        .iter()
        .map(|&v| distribution.log_probability(v))
        .collect()
}

struct LogDistribution {
    max: f32,
    inv_temp: f64,
    log_z: f32,
}

impl LogDistribution {
    fn new(logits: &[f32], temp: f32) -> Self {
        let mut distribution = Self {
            max: logits.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            inv_temp: 1.0 / f64::from(temp),
            log_z: 0.0,
        };
        distribution.log_z = logits
            .iter()
            .map(|&v| distribution.centered(v).exp())
            .sum::<f32>()
            .ln();
        distribution
    }

    fn centered(&self, logit: f32) -> f32 {
        // Subtract before dividing. f64 also keeps the difference between opposite
        // finite f32 extremes representable at high temperatures.
        ((f64::from(logit) - f64::from(self.max)) * self.inv_temp) as f32
    }

    fn log_probability(&self, logit: f32) -> f32 {
        self.centered(logit) - self.log_z
    }
}

fn keep_best<T>(items: &mut Vec<T>, k: usize, compare: impl Fn(&T, &T) -> Ordering) {
    retain_best(items, k, &compare);
    items.sort_unstable_by(compare);
}

fn retain_best<T>(items: &mut Vec<T>, k: usize, compare: impl Fn(&T, &T) -> Ordering) {
    if items.len() > k {
        items.select_nth_unstable_by(k, compare);
        items.truncate(k);
    }
}

struct Candidate {
    select: f32,
    raw: f32,
    parent: usize,
    token: i64,
    finished: bool,
    len: usize,
    rank: usize,
    prefix: Option<Prefix>,
}

impl Candidate {
    fn best_first(&self, other: &Self) -> Ordering {
        other
            .select
            .total_cmp(&self.select)
            .then(self.parent.cmp(&other.parent))
            .then(self.rank.cmp(&other.rank))
    }
}

/// Run beam search. Returns `num_samples * beam_width` sequences (leading `[SOS]` kept,
/// frozen beams padded with `[PAD]`), grouped by sample, best beam first.
pub fn beam_search<M: StepModel>(
    model: &mut M,
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
) -> Result<Vec<Vec<i64>>> {
    beam_search_with_options(model, num_samples, cfg, meta, false)
}

/// Beam search with optional canonical grammar constraints. Grammar masking keeps the
/// model's original full-vocabulary log probabilities when comparing surviving beams.
pub fn beam_search_with_options<M: StepModel>(
    model: &mut M,
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
    constrained: bool,
) -> Result<Vec<Vec<i64>>> {
    validate_config(cfg, meta)?;
    let k = cfg.beam_width;
    let vocab = meta.vocab_size;
    let temp = cfg.temperature.max(1e-5);
    let (sos, eos, pad) = (
        meta.special_tokens.sos,
        meta.special_tokens.eos,
        meta.special_tokens.pad,
    );
    let n_beams = num_samples
        .checked_mul(k)
        .context("beam count is too large")?;
    if n_beams == 0 {
        return Ok(Vec::new());
    }
    let grammar = constrained.then(|| Grammar::new(meta));
    if let Some(grammar) = &grammar {
        if !(0..vocab).any(|tok| {
            grammar
                .advance(Prefix::Topology, tok, cfg.max_len - 1)
                .is_some()
        }) {
            bail!(
                "no topology can finish within max_len={} under grammar constraints",
                cfg.max_len
            );
        }
    }

    // Flat state, index = sample * k + beam. Only beam 0 is alive at the start, which is
    // the same as Python starting from a single beam.
    let mut seqs: Vec<Vec<i64>> = vec![vec![sos]; n_beams];
    let mut raw: Vec<f32> = (0..n_beams)
        .map(|i| if i % k == 0 { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    let mut lens = vec![0usize; n_beams];
    let mut finished = vec![false; n_beams];
    let mut prefixes = vec![constrained.then_some(Prefix::Topology); n_beams];
    let mut cands = Vec::new();
    let mut choices = Vec::new();
    let mut rows = Vec::new();
    let mut tgt = Vec::new();

    for step in 0..cfg.max_len {
        let cur_len = step + 1;
        // Beams with -inf score are placeholders at step 0; treat them as frozen.
        rows.clear();
        rows.extend((0..n_beams).filter(|&i| !finished[i] && raw[i].is_finite()));
        if rows.is_empty() {
            break;
        }
        let prefix_len = rows
            .len()
            .checked_mul(cur_len)
            .context("beam prefix batch is too large")?;
        tgt.clear();
        tgt.try_reserve(prefix_len)
            .context("cannot allocate decoder prefixes")?;
        for &r in &rows {
            tgt.extend_from_slice(&seqs[r]);
        }
        let logits = model.next_logits(&rows, &tgt, cur_len)?;
        let expected = rows
            .len()
            .checked_mul(vocab)
            .context("beam logits batch is too large")?;
        if logits.len() != expected {
            bail!(
                "step model returned {} logits, expected {}",
                logits.len(),
                expected
            );
        }

        let mut logit_rows = logits.chunks_exact(vocab);
        let live_penalty = gnmt_penalty(cur_len, cfg.length_penalty_alpha);

        let mut new_seqs = Vec::with_capacity(n_beams);
        let mut new_raw = Vec::with_capacity(n_beams);
        let mut new_lens = Vec::with_capacity(n_beams);
        let mut new_fin = Vec::with_capacity(n_beams);
        let mut new_prefixes = Vec::with_capacity(n_beams);

        for s in 0..num_samples {
            cands.clear();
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
                        rank: 0,
                        prefix: prefixes[b],
                    });
                    continue;
                }
                let row = logit_rows
                    .next()
                    .context("decoder omitted live beam logits")?;
                let distribution = LogDistribution::new(row, temp);
                if !distribution.log_z.is_finite() {
                    bail!(
                        "decoder supplied invalid logits for sample {s}, beam {}, step {cur_len}",
                        b % k
                    );
                }
                choices.clear();
                for (tok, &logit) in row.iter().enumerate() {
                    let lp = distribution.log_probability(logit);
                    if !lp.is_finite() {
                        continue;
                    }
                    let prefix = match (&grammar, prefixes[b]) {
                        (Some(grammar), Some(prefix)) => {
                            let Some(next) = grammar.advance(prefix, tok, cfg.max_len - cur_len)
                            else {
                                continue;
                            };
                            Some(next)
                        }
                        _ => None,
                    };
                    choices.push((tok, lp, prefix));
                }
                keep_best(&mut choices, k, |a, b| {
                    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
                });
                for (rank, &(tok, lp, prefix)) in choices.iter().enumerate() {
                    let r = raw[b] + lp;
                    if !r.is_finite() {
                        continue;
                    }
                    cands.push(Candidate {
                        select: r / live_penalty,
                        raw: r,
                        parent: b,
                        token: tok as i64,
                        finished: tok as i64 == eos,
                        len: cur_len,
                        rank,
                        prefix,
                    });
                }
                // A discarded candidate cannot beat the k candidates already ahead of it.
                // This bounds the sample's temporary candidate storage by 2k.
                retain_best(&mut cands, k, Candidate::best_first);
            }
            if cands.is_empty() {
                bail!("decoder supplied no usable continuation for sample {s} at step {cur_len}");
            }
            keep_best(&mut cands, k, Candidate::best_first);
            for slot in 0..k {
                match cands.get(slot) {
                    Some(c) => {
                        let mut sq = Vec::with_capacity(cur_len + 1);
                        sq.extend_from_slice(&seqs[c.parent]);
                        sq.push(c.token);
                        new_seqs.push(sq);
                        new_raw.push(c.raw);
                        new_lens.push(c.len);
                        new_fin.push(c.finished);
                        new_prefixes.push(c.prefix);
                    }
                    None => {
                        // A constrained or model-masked row can have fewer than k choices.
                        // Keep an invalid placeholder so downstream grouping retains its shape.
                        let mut sq = vec![sos];
                        sq.resize(cur_len + 1, pad);
                        new_seqs.push(sq);
                        new_raw.push(f32::NEG_INFINITY);
                        new_lens.push(0);
                        new_fin.push(true);
                        new_prefixes.push(None);
                    }
                }
            }
        }
        seqs = new_seqs;
        raw = new_raw;
        lens = new_lens;
        finished = new_fin;
        prefixes = new_prefixes;
    }
    Ok(seqs)
}

fn validate_config(cfg: &BeamConfig, meta: &Metadata) -> Result<()> {
    if !(1..=meta.vocab_size).contains(&cfg.beam_width) {
        bail!(
            "beam width must be in 1..={}, got {}",
            meta.vocab_size,
            cfg.beam_width
        );
    }
    let max_positions = meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS);
    if !(1..=max_positions).contains(&cfg.max_len) {
        bail!(
            "max_len must be in 1..={max_positions}, got {}",
            cfg.max_len
        );
    }
    if !cfg.temperature.is_finite() || cfg.temperature <= 0.0 {
        bail!("temperature must be finite and positive");
    }
    if !cfg.length_penalty_alpha.is_finite() || cfg.length_penalty_alpha < 0.0 {
        bail!("length penalty must be finite and non-negative");
    }
    Ok(())
}

/// Convenience wrapper used by the CLI: encoder + decoder ONNX sessions → beams.
pub fn generate_beam(
    encoder_sess: &mut Session,
    decoder_sess: &mut Session,
    desc_scaled: &[f32],
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
) -> Result<Vec<Vec<i64>>> {
    generate_beam_with_options(
        encoder_sess,
        decoder_sess,
        desc_scaled,
        num_samples,
        cfg,
        meta,
        false,
    )
}

/// Encoder + decoder ONNX sessions with optional grammar constraints.
pub fn generate_beam_with_options(
    encoder_sess: &mut Session,
    decoder_sess: &mut Session,
    desc_scaled: &[f32],
    num_samples: usize,
    cfg: &BeamConfig,
    meta: &Metadata,
    constrained: bool,
) -> Result<Vec<Vec<i64>>> {
    validate_config(cfg, meta)?;
    if num_samples == 0 && desc_scaled.is_empty() {
        return Ok(Vec::new());
    }
    let mut model = OnnxStepModel::new(
        encoder_sess,
        decoder_sess,
        desc_scaled,
        num_samples,
        cfg.beam_width,
        meta,
    )?;
    beam_search_with_options(&mut model, num_samples, cfg, meta, constrained)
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
        assert_eq!(
            log_softmax(&[-f32::MAX, f32::MAX], f32::MAX),
            log_softmax(&[-1.0, 1.0], 1.0)
        );
        assert_eq!(
            log_softmax(&[f32::NEG_INFINITY, f32::MAX], 1e-5),
            [f32::NEG_INFINITY, 0.0]
        );
    }

    #[test]
    fn top_k_is_sorted_and_stable() {
        let mut items: Vec<_> = [0.1_f32, 0.9, 0.5, 0.9].into_iter().enumerate().collect();
        keep_best(&mut items, 3, |a, b| {
            b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
        });
        assert_eq!(items, vec![(1, 0.9), (3, 0.9), (2, 0.5)]);
    }

    #[test]
    fn gnmt_penalty_matches_formula() {
        assert_eq!(penalized_score(-3.0, 4, 0.0), -3.0);
        let expect = -3.0 / (9.0f32 / 6.0).powf(0.6);
        assert!((penalized_score(-3.0, 4, 0.6) - expect).abs() < 1e-6);
    }
}
