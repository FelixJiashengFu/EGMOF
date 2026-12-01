use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::metadata::Metadata;

pub fn cal_wmse(pred: &[f32], target: &[f32], weights: &[f32]) -> f32 {
    let mut w_sum = 0.0f32;
    let mut num = 0.0f32;
    for ((&p, &t), &w) in pred.iter().zip(target.iter()).zip(weights.iter()) {
        let diff = p - t;
        num += w * diff * diff;
        w_sum += w;
    }
    if w_sum <= 1e-12 {
        0.0
    } else {
        num / w_sum
    }
}

pub struct SelectionResult {
    pub filename: String,
    pub wmse: f32,
    pub pred_value: Option<f32>,
    pub valid: bool,
}

pub fn run_mof2desc_and_select(
    mof2desc_sess: &mut Session,
    rf_sess: Option<&mut Session>,
    seqs: &[Vec<i64>],
    valid_flags: &[bool],
    decoded_names: &[String],
    target_desc_scaled: &[f32],
    meta: &Metadata,
    topk: usize,
    wmse_target: f32,
) -> Result<Vec<SelectionResult>> {
    const DIM: usize = 183;
    let total = seqs.len();
    let max_len = seqs.iter().map(|s| s.len()).max().unwrap_or(1).max(1);

    let mut input_ids = vec![meta.special_tokens.pad; total * max_len];
    let mut attention_mask = vec![0i64; total * max_len];

    for (i, seq) in seqs.iter().enumerate() {
        let mut write_pos = 0;
        for &tok in seq {
            if tok == meta.special_tokens.sos || tok == meta.special_tokens.pad {
                continue;
            }
            if tok == meta.special_tokens.eos {
                break;
            }
            if write_pos < max_len {
                input_ids[i * max_len + write_pos] = tok;
                attention_mask[i * max_len + write_pos] = 1;
                write_pos += 1;
            }
        }
    }

    let ids_tensor = Tensor::from_array((vec![total, max_len], input_ids))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mask_tensor = Tensor::from_array((vec![total, max_len], attention_mask))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let outputs = mof2desc_sess
        .run(ort::inputs!["input_ids" => ids_tensor, "attention_mask" => mask_tensor])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (_shape, pred_scaled) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let pred_raw = meta.decode_desc2mof(pred_scaled, total, DIM);

    let num_samples = total / topk;
    let mut best_indices = Vec::with_capacity(num_samples);
    let mut best_wmses = Vec::with_capacity(num_samples);
    let mut best_valid = Vec::with_capacity(num_samples);

    for s in 0..num_samples {
        let target_row = &target_desc_scaled[s * DIM..(s + 1) * DIM];
        let mut best_b = 0usize;
        let mut best_w = f32::INFINITY;
        let mut any_v = false;
        for b in 0..topk {
            let idx = s * topk + b;
            let pred_row = &pred_scaled[idx * DIM..(idx + 1) * DIM];
            let w = cal_wmse(pred_row, target_row, &meta.feature_importances);
            if valid_flags[idx] {
                any_v = true;
                if w < best_w {
                    best_w = w;
                    best_b = b;
                }
            }
        }
        if !any_v {
            let idx0 = s * topk;
            best_w = cal_wmse(
                &pred_scaled[idx0 * DIM..(idx0 + 1) * DIM],
                target_row,
                &meta.feature_importances,
            );
            best_b = 0;
        }
        best_indices.push(s * topk + best_b);
        best_wmses.push(best_w);
        best_valid.push(any_v && best_w < wmse_target);
    }

    let rf_preds: Option<Vec<f32>> = if let Some(rf) = rf_sess {
        let mut selected_raw = vec![0.0f32; num_samples * DIM];
        for (s, &idx) in best_indices.iter().enumerate() {
            selected_raw[s * DIM..(s + 1) * DIM]
                .copy_from_slice(&pred_raw[idx * DIM..(idx + 1) * DIM]);
        }
        let rf_in = meta
            .sk_scaler
            .encode_descriptors(&selected_raw, num_samples, DIM);
        let rf_tensor = Tensor::from_array((vec![num_samples, DIM], rf_in))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let rf_out = rf
            .run(ort::inputs!["features" => rf_tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (_shape, rf_vals) = rf_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Some(
            rf_vals
                .iter()
                .map(|&v| meta.sk_scaler.decode_target(v))
                .collect(),
        )
    } else {
        None
    };

    let mut results = Vec::with_capacity(num_samples);
    for s in 0..num_samples {
        let idx = best_indices[s];
        results.push(SelectionResult {
            filename: decoded_names[idx].clone(),
            wmse: best_wmses[s],
            pred_value: rf_preds.as_ref().map(|v| v[s]),
            valid: best_valid[s],
        });
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cal_wmse() {
        let pred = vec![1.0, 2.0, 3.0];
        let tgt = vec![1.0, 4.0, 3.0];
        let w = vec![0.1, 0.8, 0.1];
        let val = cal_wmse(&pred, &tgt, &w);
        assert!((val - 3.2).abs() < 1e-6);
    }
}
