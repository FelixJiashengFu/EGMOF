use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::metadata::Metadata;

pub fn generate_beam(
    encoder_sess: &mut Session,
    decoder_sess: &mut Session,
    desc_scaled: &[f32],
    num_samples: usize,
    topk: usize,
    temperature: f32,
    max_len: usize,
    length_penalty_alpha: f32,
    meta: &Metadata,
) -> Result<Vec<Vec<i64>>> {
    const DIM: usize = 183;
    const HID_DIM: usize = 256;

    // 1. Run Desc2MOF Encoder once: [B, 183, 1] -> [B, 183, 256]
    let enc_in = Tensor::from_array((vec![num_samples, DIM, 1], desc_scaled.to_vec()))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let enc_out = encoder_sess
        .run(ort::inputs!["desc" => enc_in])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_mem_shape, mem_data) = enc_out[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Expand memory for beam search: [B * topk, 183, 256]
    let n_beams = num_samples * topk;
    let mem_stride = DIM * HID_DIM;
    let mut mem_expanded = vec![0.0f32; n_beams * mem_stride];
    for b in 0..num_samples {
        let src = &mem_data[b * mem_stride..(b + 1) * mem_stride];
        for k in 0..topk {
            let dst_idx = b * topk + k;
            mem_expanded[dst_idx * mem_stride..(dst_idx + 1) * mem_stride].copy_from_slice(src);
        }
    }

    let vocab = meta.vocab_size;
    let sos = meta.special_tokens.sos;
    let eos = meta.special_tokens.eos;
    let pad = meta.special_tokens.pad;
    let temp = temperature.max(1e-5);

    // Per-sample beam states: [B][topk]
    let mut seqs: Vec<Vec<Vec<i64>>> = vec![vec![vec![sos]; topk]; num_samples];
    let mut scores: Vec<Vec<f32>> = (0..num_samples)
        .map(|_| {
            let mut s = vec![-1e9f32; topk];
            s[0] = 0.0;
            s
        })
        .collect();
    let mut finished: Vec<Vec<bool>> = vec![vec![false; topk]; num_samples];

    for step in 0..max_len {
        let cur_len = step + 1;
        let mut flat_tgt = Vec::with_capacity(n_beams * cur_len);
        for b in 0..num_samples {
            for k in 0..topk {
                flat_tgt.extend_from_slice(&seqs[b][k]);
            }
        }

        let mem_tensor = Tensor::from_array((vec![n_beams, DIM, HID_DIM], mem_expanded.clone()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let tgt_tensor = Tensor::from_array((vec![n_beams, cur_len], flat_tgt))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let dec_out = decoder_sess
            .run(ort::inputs!["memory" => mem_tensor, "target_input" => tgt_tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (_shape, logits_all) = dec_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        // Extract last-step logits: [n_beams, cur_len, vocab] -> step cur_len - 1
        let mut all_done = true;
        for b in 0..num_samples {
            let mut candidates: Vec<(f32, Vec<i64>, bool)> = Vec::with_capacity(topk * topk);
            for k in 0..topk {
                let beam_idx = b * topk + k;
                if finished[b][k] {
                    let mut next_seq = seqs[b][k].clone();
                    next_seq.push(pad);
                    candidates.push((scores[b][k], next_seq, true));
                    continue;
                }
                all_done = false;
                let offset = (beam_idx * cur_len + (cur_len - 1)) * vocab;
                let step_logits = &logits_all[offset..offset + vocab];
                let log_probs = log_softmax(step_logits, temp);

                // Top-k tokens for this beam
                let mut indexed: Vec<(usize, f32)> = log_probs.into_iter().enumerate().collect();
                indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

                for &(tok_id, lp) in indexed.iter().take(topk) {
                    let mut next_seq = seqs[b][k].clone();
                    let tok_i64 = tok_id as i64;
                    next_seq.push(tok_i64);
                    let is_eos = tok_i64 == eos;
                    candidates.push((scores[b][k] + lp, next_seq, is_eos));
                }
            }

            // Rank candidates with GNMT length penalty using non-PAD length
            candidates.sort_unstable_by(|a, b| {
                let len_a = a.1.iter().filter(|&&t| t != pad).count();
                let len_b = b.1.iter().filter(|&&t| t != pad).count();
                let pa = penalized_score(a.0, len_a, length_penalty_alpha);
                let pb = penalized_score(b.0, len_b, length_penalty_alpha);
                pb.total_cmp(&pa)
            });

            for k in 0..topk {
                let (sc, seq, fin) = candidates[k].clone();
                scores[b][k] = sc;
                seqs[b][k] = seq;
                finished[b][k] = fin;
            }
        }

        if all_done {
            break;
        }
    }

    let mut out = Vec::with_capacity(n_beams);
    for b in 0..num_samples {
        for k in 0..topk {
            out.push(std::mem::take(&mut seqs[b][k]));
        }
    }
    Ok(out)
}

fn penalized_score(score: f32, len: usize, alpha: f32) -> f32 {
    if alpha <= 0.0 {
        score
    } else {
        let lp = ((5.0 + len as f32) / 6.0).powf(alpha);
        score / lp
    }
}

fn log_softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        let s = v / temp;
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum_exp = 0.0f32;
    let mut shifted = Vec::with_capacity(logits.len());
    for &v in logits {
        let s = v / temp - max_v;
        sum_exp += s.exp();
        shifted.push(s);
    }
    let log_z = sum_exp.ln();
    for s in &mut shifted {
        *s -= log_z;
    }
    shifted
}
