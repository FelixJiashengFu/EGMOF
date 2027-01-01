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

use std::borrow::Cow;
use std::cmp::Ordering;

use anyhow::{bail, Context, Result};
use ort::session::{Session, SessionInputValue};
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

    /// Notify a stateful model of surviving unfinished beams after each beam-search step.
    /// `parents[new_beam]` is `Some(old_beam)` for each surviving live beam slot, or `None`
    /// for finished/placeholder slots.
    fn reorder_beams(&mut self, _parents: &[Option<usize>]) -> Result<()> {
        Ok(())
    }
}

/// Number of precomputed cross-attention layers exported by `desc2mof_encoder.onnx`
/// (`0` for legacy stateless encoders that output only `"memory"`).
pub(crate) fn detect_encoder_cross_kv_layers(encoder: &Session) -> Result<usize> {
    let inputs = encoder.inputs();
    let outputs = encoder.outputs();
    if inputs.len() != 1 || inputs[0].name() != "desc" {
        bail!(
            "desc2mof encoder must have ONNX input [\"desc\"], got {:?}",
            inputs.iter().map(|i| i.name()).collect::<Vec<_>>(),
        );
    }
    let has_output = |name: &str| outputs.iter().any(|o| o.name() == name);
    if outputs.len() == 1 && has_output("memory") {
        return Ok(0);
    }
    if outputs.len() >= 3 && (outputs.len() - 1).is_multiple_of(2) && has_output("memory") {
        let num_layers = (outputs.len() - 1) / 2;
        if (0..num_layers).all(|l| {
            has_output(&format!("cross_key_{l}")) && has_output(&format!("cross_value_{l}"))
        }) {
            return Ok(num_layers);
        }
    }
    bail!(
        "desc2mof encoder has unsupported ONNX outputs: {:?}",
        outputs.iter().map(|o| o.name()).collect::<Vec<_>>(),
    );
}

/// Number of transformer layers in a KV-cached `desc2mof_decoder.onnx`, or `None` if it is
/// a legacy stateless decoder (`["memory", "target_input"] -> ["logits"]`).
pub(crate) fn detect_kv_cache_layers(decoder: &Session) -> Result<Option<usize>> {
    let inputs = decoder.inputs();
    let outputs = decoder.outputs();
    let has_input = |name: &str| inputs.iter().any(|i| i.name() == name);
    let has_output = |name: &str| outputs.iter().any(|o| o.name() == name);

    if inputs.len() == 2
        && has_input("memory")
        && has_input("target_input")
        && outputs.len() == 1
        && has_output("logits")
    {
        return Ok(None);
    }

    if inputs.len() >= 6
        && (inputs.len() - 2).is_multiple_of(4)
        && has_input("target_input")
        && has_input("key_padding_mask")
        && has_output("logits")
    {
        let num_layers = (inputs.len() - 2) / 4;
        if outputs.len() == 1 + 2 * num_layers
            && (0..num_layers).all(|l| {
                has_input(&format!("cross_key_{l}"))
                    && has_input(&format!("cross_value_{l}"))
                    && has_input(&format!("past_key_{l}"))
                    && has_input(&format!("past_value_{l}"))
                    && has_output(&format!("present_key_{l}"))
                    && has_output(&format!("present_value_{l}"))
            })
        {
            return Ok(Some(num_layers));
        }
    }

    bail!(
        "desc2mof decoder has unsupported ONNX signature (inputs: {:?}, outputs: {:?})",
        inputs.iter().map(|i| i.name()).collect::<Vec<_>>(),
        outputs.iter().map(|o| o.name()).collect::<Vec<_>>(),
    );
}

struct StatelessState {
    memory: Vec<f32>,
    mem_stride: usize,
    seq_len: usize,
    hidden: usize,
    cached_rows: Vec<usize>,
    cached_memory: Vec<f32>,
}

struct KvCacheState {
    num_layers: usize,
    num_samples: usize,
    num_heads: usize,
    src_seq_len: usize,
    head_dim: usize,
    cross_stride: usize,
    cross_keys: Vec<Vec<f32>>,
    cross_values: Vec<Vec<f32>>,
    cached_rows: Vec<usize>,
    cached_cross_keys: Vec<Vec<f32>>,
    cached_cross_values: Vec<Vec<f32>>,
    past_len: usize,
    active_rows: Vec<usize>,
    past_keys: Vec<Vec<f32>>,
    past_values: Vec<Vec<f32>>,
    last_rows: Vec<usize>,
    present_keys: Vec<Vec<f32>>,
    present_values: Vec<Vec<f32>>,
    prev_logits: Vec<f32>,
    logits_history: Option<Vec<Vec<f32>>>,
    history_offset: usize,
}

enum DecoderState {
    Stateless(StatelessState),
    KvCache(Box<KvCacheState>),
}

/// ONNX implementation: `desc2mof_encoder.onnx` once, then `desc2mof_decoder.onnx` per step,
/// fed only the beams that are still alive. Supports both dynamic KV-cached and legacy
/// stateless ONNX bundles.
pub struct OnnxStepModel<'s> {
    decoder: &'s mut Session,
    state: DecoderState,
    beam_width: usize,
    vocab: usize,
    pad: i64,
    max_positions: usize,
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
        let enc_layers = detect_encoder_cross_kv_layers(encoder)?;
        let dec_layers = detect_kv_cache_layers(decoder)?;
        let enc_in = TensorRef::from_array_view(([num_samples, dim, 1usize], desc_scaled))
            .context("invalid desc2mof encoder input")?;
        let enc_out = encoder
            .run(ort::inputs!["desc" => enc_in])
            .context("desc2mof encoder inference failed")?;

        let state = match dec_layers {
            Some(num_layers) => {
                if enc_layers != num_layers {
                    bail!(
                        "desc2mof decoder expects {num_layers} precomputed cross-attention layers, \
                         but encoder provides {enc_layers}"
                    );
                }
                let mut cross_keys = Vec::with_capacity(num_layers);
                let mut cross_values = Vec::with_capacity(num_layers);
                let mut dims: Option<(usize, usize, usize)> = None;
                for l in 0..num_layers {
                    let k_name = format!("cross_key_{l}");
                    let v_name = format!("cross_value_{l}");
                    let (k_shape, k_data) = enc_out
                        .get(k_name.as_str())
                        .with_context(|| format!("desc2mof encoder output '{k_name}' is missing"))?
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("desc2mof encoder '{k_name}' must be float32"))?;
                    let (v_shape, v_data) = enc_out
                        .get(v_name.as_str())
                        .with_context(|| format!("desc2mof encoder output '{v_name}' is missing"))?
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("desc2mof encoder '{v_name}' must be float32"))?;
                    if k_shape.len() != 4
                        || k_shape.as_ref() != v_shape.as_ref()
                        || k_shape[0] as usize != num_samples
                        || k_shape[1] <= 0
                        || k_shape[2] <= 0
                        || k_shape[3] <= 0
                    {
                        bail!(
                            "desc2mof encoder '{k_name}' returned shape {k_shape:?}, \
                             expected [{num_samples}, H, S, D]"
                        );
                    }
                    let layer_dims = (
                        k_shape[1] as usize,
                        k_shape[2] as usize,
                        k_shape[3] as usize,
                    );
                    if let Some(expected) = dims {
                        if layer_dims != expected {
                            bail!(
                                "desc2mof encoder '{k_name}' shape mismatch: got {layer_dims:?}, \
                                 expected {expected:?}"
                            );
                        }
                    } else {
                        dims = Some(layer_dims);
                    }
                    cross_keys.push(k_data.to_vec());
                    cross_values.push(v_data.to_vec());
                }
                let (num_heads, src_seq_len, head_dim) =
                    dims.context("missing cross-attention layers")?;
                let cross_stride = num_heads
                    .checked_mul(src_seq_len)
                    .and_then(|v| v.checked_mul(head_dim))
                    .context("desc2mof cross-attention shape is too large")?;
                DecoderState::KvCache(Box::new(KvCacheState {
                    num_layers,
                    num_samples,
                    num_heads,
                    src_seq_len,
                    head_dim,
                    cross_stride,
                    cross_keys,
                    cross_values,
                    cached_rows: Vec::new(),
                    cached_cross_keys: vec![Vec::new(); num_layers],
                    cached_cross_values: vec![Vec::new(); num_layers],
                    past_len: 0,
                    active_rows: Vec::new(),
                    past_keys: vec![Vec::new(); num_layers],
                    past_values: vec![Vec::new(); num_layers],
                    last_rows: Vec::new(),
                    present_keys: vec![Vec::new(); num_layers],
                    present_values: vec![Vec::new(); num_layers],
                    prev_logits: Vec::new(),
                    logits_history: None,
                    history_offset: 0,
                }))
            }
            None => {
                let (shape, mem) = enc_out
                    .get("memory")
                    .context("desc2mof encoder output 'memory' is missing")?
                    .try_extract_tensor::<f32>()
                    .context("desc2mof encoder memory must be float32")?;
                if shape.len() != 3
                    || shape[0] as usize != num_samples
                    || shape[1] <= 0
                    || shape[2] <= 0
                {
                    bail!(
                        "desc2mof encoder returned shape {shape:?}, expected [{num_samples}, S, H]"
                    );
                }
                let (seq_len, hidden) = (shape[1] as usize, shape[2] as usize);
                let mem_stride = seq_len
                    .checked_mul(hidden)
                    .context("desc2mof encoder memory shape is too large")?;
                DecoderState::Stateless(StatelessState {
                    memory: mem.to_vec(),
                    mem_stride,
                    seq_len,
                    hidden,
                    cached_rows: Vec::new(),
                    cached_memory: Vec::new(),
                })
            }
        };

        Ok(Self {
            decoder,
            state,
            beam_width,
            vocab,
            pad,
            max_positions: meta.decoder_max_positions.unwrap_or(DECODER_MAX_POSITIONS),
        })
    }

    pub fn is_kv_cached(&self) -> bool {
        matches!(self.state, DecoderState::KvCache(_))
    }
}

fn find_row_index(rows: &[usize], target: usize) -> Option<usize> {
    rows.binary_search(&target)
        .ok()
        .or_else(|| rows.iter().position(|&r| r == target))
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

        match &mut self.state {
            DecoderState::Stateless(st) => {
                // Re-gather encoder memory only when the set of live beams changes.
                if st.cached_rows != rows {
                    st.cached_memory.clear();
                    st.cached_rows.clear();
                    let len = n
                        .checked_mul(st.mem_stride)
                        .context("desc2mof memory batch is too large")?;
                    st.cached_memory
                        .try_reserve(len)
                        .context("cannot allocate desc2mof memory batch")?;
                    for &r in rows {
                        let s = r / self.beam_width;
                        if s >= st.memory.len() / st.mem_stride {
                            bail!("beam row {r} is outside the desc2mof encoder batch");
                        }
                        st.cached_memory.extend_from_slice(
                            &st.memory[s * st.mem_stride..(s + 1) * st.mem_stride],
                        );
                    }
                    st.cached_rows.extend_from_slice(rows);
                }
                let mem = TensorRef::from_array_view((
                    [n, st.seq_len, st.hidden],
                    st.cached_memory.as_slice(),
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
                let mut last = Vec::with_capacity(n * vocab);
                for i in 0..n {
                    let row = &ids[i * cur_len..(i + 1) * cur_len];
                    let pos = row.iter().filter(|&&t| t != self.pad).count().max(1) - 1;
                    let off = (i * cur_len + pos) * vocab;
                    last.extend_from_slice(&logits[off..off + vocab]);
                }
                Ok(last)
            }
            DecoderState::KvCache(kv) => {
                if cur_len != kv.past_len + 1 {
                    bail!(
                        "KV-cached decoder expected step length {}, got {cur_len}",
                        kv.past_len + 1
                    );
                }

                // Re-gather static cross-attention K/V only when the set of live beams changes.
                if kv.cached_rows != rows {
                    kv.cached_rows.clear();
                    let len = n
                        .checked_mul(kv.cross_stride)
                        .context("desc2mof cross-attention batch is too large")?;
                    for l in 0..kv.num_layers {
                        kv.cached_cross_keys[l].clear();
                        kv.cached_cross_values[l].clear();
                        kv.cached_cross_keys[l]
                            .try_reserve(len)
                            .context("cannot allocate cross_key batch")?;
                        kv.cached_cross_values[l]
                            .try_reserve(len)
                            .context("cannot allocate cross_value batch")?;
                    }
                    for &r in rows {
                        let s = r / self.beam_width;
                        if s >= kv.num_samples {
                            bail!("beam row {r} is outside the desc2mof encoder batch");
                        }
                        let off = s * kv.cross_stride;
                        for l in 0..kv.num_layers {
                            kv.cached_cross_keys[l]
                                .extend_from_slice(&kv.cross_keys[l][off..off + kv.cross_stride]);
                            kv.cached_cross_values[l]
                                .extend_from_slice(&kv.cross_values[l][off..off + kv.cross_stride]);
                        }
                    }
                    kv.cached_rows.extend_from_slice(rows);
                }

                // Align past_keys/past_values with `rows` when past_len > 0.
                let mut gathered_past_k: Vec<Vec<f32>> = Vec::new();
                let mut gathered_past_v: Vec<Vec<f32>> = Vec::new();
                let use_gathered_past = kv.past_len > 0 && kv.active_rows != rows;
                if use_gathered_past {
                    let stride = kv.num_heads * kv.past_len * kv.head_dim;
                    gathered_past_k.resize_with(kv.num_layers, || Vec::with_capacity(n * stride));
                    gathered_past_v.resize_with(kv.num_layers, || Vec::with_capacity(n * stride));
                    for &r in rows {
                        let idx = find_row_index(&kv.active_rows, r)
                            .with_context(|| format!("missing KV cache entry for beam row {r}"))?;
                        let off = idx * stride;
                        for l in 0..kv.num_layers {
                            gathered_past_k[l]
                                .extend_from_slice(&kv.past_keys[l][off..off + stride]);
                            gathered_past_v[l]
                                .extend_from_slice(&kv.past_values[l][off..off + stride]);
                        }
                    }
                }

                let token_ids: Vec<i64> = (0..n).map(|i| tgt[i * cur_len + cur_len - 1]).collect();
                let key_padding_mask: Vec<bool> = tgt.iter().map(|&t| t == self.pad).collect();

                let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
                    Vec::with_capacity(2 + 4 * kv.num_layers);
                inputs.push((
                    Cow::Borrowed("target_input"),
                    TensorRef::from_array_view(([n, 1usize], token_ids.as_slice()))
                        .context("invalid desc2mof decoder token input")?
                        .into(),
                ));
                inputs.push((
                    Cow::Borrowed("key_padding_mask"),
                    TensorRef::from_array_view(([n, cur_len], key_padding_mask.as_slice()))
                        .context("invalid desc2mof decoder key_padding_mask")?
                        .into(),
                ));
                let empty_f32: &[f32] = &[];
                for l in 0..kv.num_layers {
                    let past_k_slice = if kv.past_len == 0 {
                        empty_f32
                    } else if use_gathered_past {
                        gathered_past_k[l].as_slice()
                    } else {
                        kv.past_keys[l].as_slice()
                    };
                    let past_v_slice = if kv.past_len == 0 {
                        empty_f32
                    } else if use_gathered_past {
                        gathered_past_v[l].as_slice()
                    } else {
                        kv.past_values[l].as_slice()
                    };
                    inputs.push((
                        Cow::Owned(format!("cross_key_{l}")),
                        TensorRef::from_array_view((
                            [n, kv.num_heads, kv.src_seq_len, kv.head_dim],
                            kv.cached_cross_keys[l].as_slice(),
                        ))
                        .context("invalid desc2mof cross_key input")?
                        .into(),
                    ));
                    inputs.push((
                        Cow::Owned(format!("cross_value_{l}")),
                        TensorRef::from_array_view((
                            [n, kv.num_heads, kv.src_seq_len, kv.head_dim],
                            kv.cached_cross_values[l].as_slice(),
                        ))
                        .context("invalid desc2mof cross_value input")?
                        .into(),
                    ));
                    inputs.push((
                        Cow::Owned(format!("past_key_{l}")),
                        TensorRef::from_array_view((
                            [n, kv.num_heads, kv.past_len, kv.head_dim],
                            past_k_slice,
                        ))
                        .context("invalid desc2mof past_key input")?
                        .into(),
                    ));
                    inputs.push((
                        Cow::Owned(format!("past_value_{l}")),
                        TensorRef::from_array_view((
                            [n, kv.num_heads, kv.past_len, kv.head_dim],
                            past_v_slice,
                        ))
                        .context("invalid desc2mof past_value input")?
                        .into(),
                    ));
                }

                let out = self
                    .decoder
                    .run(inputs)
                    .context("desc2mof KV-cached decoder inference failed")?;
                let (shape, logits_slice) = out
                    .get("logits")
                    .context("desc2mof decoder output 'logits' is missing")?
                    .try_extract_tensor::<f32>()
                    .context("desc2mof decoder logits must be float32")?;
                let vocab = self.vocab;
                if shape.as_ref() != [n as i64, vocab as i64] {
                    bail!(
                        "desc2mof KV-cached decoder returned logits shape {shape:?}, \
                         expected [{n}, {vocab}]"
                    );
                }
                let logits = logits_slice.to_vec();

                for l in 0..kv.num_layers {
                    let pk_name = format!("present_key_{l}");
                    let pv_name = format!("present_value_{l}");
                    let (pk_shape, pk_data) = out
                        .get(pk_name.as_str())
                        .with_context(|| format!("desc2mof decoder output '{pk_name}' is missing"))?
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("desc2mof decoder '{pk_name}' must be float32"))?;
                    let (pv_shape, pv_data) = out
                        .get(pv_name.as_str())
                        .with_context(|| format!("desc2mof decoder output '{pv_name}' is missing"))?
                        .try_extract_tensor::<f32>()
                        .with_context(|| format!("desc2mof decoder '{pv_name}' must be float32"))?;
                    let expected_kv_shape = [
                        n as i64,
                        kv.num_heads as i64,
                        cur_len as i64,
                        kv.head_dim as i64,
                    ];
                    if pk_shape.as_ref() != expected_kv_shape
                        || pv_shape.as_ref() != expected_kv_shape
                    {
                        bail!(
                            "desc2mof decoder '{pk_name}'/'{pv_name}' returned shapes \
                             {pk_shape:?}/{pv_shape:?}, expected {expected_kv_shape:?}"
                        );
                    }
                    kv.present_keys[l] = pk_data.to_vec();
                    kv.present_values[l] = pv_data.to_vec();
                }
                kv.last_rows.clear();
                kv.last_rows.extend_from_slice(rows);
                kv.past_len = cur_len;

                let any_pad = key_padding_mask.iter().any(|&b| b);
                if !any_pad {
                    kv.logits_history = None;
                    kv.prev_logits = logits.clone();
                    return Ok(logits);
                }

                // Interior [PAD] emitted by a live beam: maintain per-beam logits history from
                // history_offset so we return logits at index (non-PAD count - 1), matching Python.
                if kv.logits_history.is_none() {
                    let mut history = Vec::with_capacity(n);
                    if cur_len >= 2 && kv.prev_logits.len() == n * vocab {
                        kv.history_offset = cur_len - 2;
                        for i in 0..n {
                            let mut entry = Vec::with_capacity(2 * vocab);
                            entry.extend_from_slice(&kv.prev_logits[i * vocab..(i + 1) * vocab]);
                            entry.extend_from_slice(&logits[i * vocab..(i + 1) * vocab]);
                            history.push(entry);
                        }
                    } else {
                        kv.history_offset = 0;
                        for i in 0..n {
                            history.push(logits[i * vocab..(i + 1) * vocab].to_vec());
                        }
                    }
                    kv.logits_history = Some(history);
                } else if let Some(history) = &mut kv.logits_history {
                    for (i, entry) in history.iter_mut().enumerate().take(n) {
                        entry.extend_from_slice(&logits[i * vocab..(i + 1) * vocab]);
                    }
                }

                let history = kv.logits_history.as_ref().unwrap();
                let mut selected = Vec::with_capacity(n * vocab);
                for (i, entry) in history.iter().enumerate().take(n) {
                    let row = &tgt[i * cur_len..(i + 1) * cur_len];
                    let pos = row.iter().filter(|&&t| t != self.pad).count().max(1) - 1;
                    let rel = pos
                        .checked_sub(kv.history_offset)
                        .context("invalid logits history offset")?;
                    let off = rel * vocab;
                    selected.extend_from_slice(&entry[off..off + vocab]);
                }
                Ok(selected)
            }
        }
    }

    fn reorder_beams(&mut self, parents: &[Option<usize>]) -> Result<()> {
        let DecoderState::KvCache(kv) = &mut self.state else {
            return Ok(());
        };
        let mut new_active_rows = Vec::new();
        let mut parent_indices = Vec::new();
        for (new_beam, parent_opt) in parents.iter().enumerate() {
            if let Some(parent) = *parent_opt {
                let compact = find_row_index(&kv.last_rows, parent).with_context(|| {
                    format!("cannot reorder KV cache: parent beam {parent} was not active")
                })?;
                new_active_rows.push(new_beam);
                parent_indices.push(compact);
            }
        }

        let n_next = new_active_rows.len();
        let kv_stride = kv.num_heads * kv.past_len * kv.head_dim;
        for l in 0..kv.num_layers {
            kv.past_keys[l].clear();
            kv.past_values[l].clear();
            kv.past_keys[l].reserve(n_next * kv_stride);
            kv.past_values[l].reserve(n_next * kv_stride);
            for &compact in &parent_indices {
                let off = compact * kv_stride;
                kv.past_keys[l].extend_from_slice(&kv.present_keys[l][off..off + kv_stride]);
                kv.past_values[l].extend_from_slice(&kv.present_values[l][off..off + kv_stride]);
            }
        }

        if let Some(history) = kv.logits_history.take() {
            let mut next_history = Vec::with_capacity(n_next);
            for &compact in &parent_indices {
                next_history.push(history[compact].clone());
            }
            kv.logits_history = Some(next_history);
        } else if !kv.prev_logits.is_empty() {
            let vocab = self.vocab;
            let mut next_prev = Vec::with_capacity(n_next * vocab);
            for &compact in &parent_indices {
                let off = compact * vocab;
                next_prev.extend_from_slice(&kv.prev_logits[off..off + vocab]);
            }
            kv.prev_logits = next_prev;
        }

        kv.active_rows = new_active_rows;
        Ok(())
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
        let mut parents = Vec::with_capacity(n_beams);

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
                        parents.push((!c.finished).then_some(c.parent));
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
                        parents.push(None);
                    }
                }
            }
        }
        seqs = new_seqs;
        raw = new_raw;
        lens = new_lens;
        finished = new_fin;
        prefixes = new_prefixes;
        model.reorder_beams(&parents)?;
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

    #[test]
    fn reorder_beams_notifies_stateful_step_model() {
        struct RecordingModel {
            vocab: usize,
            eos: i64,
            calls: Vec<(Vec<usize>, usize)>,
            reorders: Vec<Vec<Option<usize>>>,
        }

        impl StepModel for RecordingModel {
            fn next_logits(
                &mut self,
                rows: &[usize],
                _tgt: &[i64],
                cur_len: usize,
            ) -> Result<Vec<f32>> {
                self.calls.push((rows.to_vec(), cur_len));
                let mut logits = vec![-10.0f32; rows.len() * self.vocab];
                for (i, &r) in rows.iter().enumerate() {
                    let row = &mut logits[i * self.vocab..(i + 1) * self.vocab];
                    if cur_len == 1 {
                        // Step 0: prefer tokens 4 and 5
                        row[4] = 2.0;
                        row[5] = 1.0;
                    } else if cur_len == 2 && r == 0 {
                        // Step 1: beam 0 emits EOS, beam 1 stays alive
                        row[self.eos as usize] = 5.0;
                    } else {
                        row[6] = 3.0;
                    }
                }
                Ok(logits)
            }

            fn reorder_beams(&mut self, parents: &[Option<usize>]) -> Result<()> {
                self.reorders.push(parents.to_vec());
                Ok(())
            }
        }

        let meta_json = serde_json::json!({
            "vocab_size": 10,
            "vocab_decode": ["[PAD]", "[SOS]", "[EOS]", "[SEP]", "a", "b", "c", "d", "e", "f"],
            "special_tokens": {"pad": 0, "sos": 1, "eos": 2, "sep": 3},
            "ranges": {
                "topo_start": 4, "topo_end": 5,
                "node_start": 5, "node_end": 6,
                "edge_start": 6, "edge_end": 7,
                "selfies_start": 7, "selfies_end": 8,
                "cn_start": 8, "cn_end": 10
            },
            "lr_token_id": 7,
            "topo_cn_dict": {},
            "bb_cn_dict": {},
            "desc2mof_mean": [0.0],
            "desc2mof_std": [1.0],
            "prop2desc_scaler": {"mode": "standard", "mean": [0.0], "std": [1.0], "target_mean": 0.0, "target_std": 1.0},
            "sk_scaler": {"mode": "standard", "mean": [0.0], "std": [1.0], "target_mean": 0.0, "target_std": 1.0},
            "feature_importances": [1.0],
            "diffusion": {"timestep": 2, "scheduler_mode": "linear", "beta_start": 0.01, "beta_end": 0.02, "padded_dim": 1},
            "bb2selfies": {},
            "selfies2bb": {}
        });
        let meta: Metadata = serde_json::from_value(meta_json).unwrap();
        let cfg = BeamConfig {
            beam_width: 2,
            temperature: 1.0,
            max_len: 3,
            length_penalty_alpha: 0.0,
        };
        let mut model = RecordingModel {
            vocab: 10,
            eos: 2,
            calls: Vec::new(),
            reorders: Vec::new(),
        };
        let seqs = beam_search(&mut model, 1, &cfg, &meta).unwrap();
        assert_eq!(seqs.len(), 2);
        // Step 0: only beam 0 active -> spawns 2 live beams both from parent 0
        assert_eq!(model.calls[0], (vec![0], 1));
        assert_eq!(model.reorders[0], vec![Some(0), Some(0)]);
        // Step 1: beams 0 and 1 active; beam 0 emits EOS -> slot 0 becomes None (finished), slot 1 stays Some(1)
        assert_eq!(model.calls[1], (vec![0, 1], 2));
        assert_eq!(model.reorders[1], vec![None, Some(1)]);
        // Step 2: only beam 1 is queried
        assert_eq!(model.calls[2], (vec![1], 3));
    }
}
