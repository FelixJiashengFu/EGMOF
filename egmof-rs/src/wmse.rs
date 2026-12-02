//! MOF2Desc re-encoding, weighted-MSE guided selection and the optional RF property
//! predictor.
//!
//! Python reference: `cal_wmse` and `run_mof2desc_and_select` in `src/egmof/generate.py`.
//!
//! For every sample the `beam_width` decoded MOFs are re-encoded by MOF2Desc; the beam
//! whose predicted descriptor is closest to the requested one (in feature-importance
//! weighted MSE, computed in the scaled desc2mof space) is kept, among grammatically valid
//! beams only. If no beam is valid, beam 0 is reported (and marked as not passed), exactly
//! like `np.where(valid, wmse, inf).argmin()` in Python.

use anyhow::{bail, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::metadata::Metadata;
use crate::validator::novel_linker_count;

/// Rows sent to MOF2Desc per ONNX call (Python's DataLoader uses `batch_size=256`).
pub const MOF2DESC_CHUNK: usize = 256;

/// `sum_d w_d (p_d - t_d)^2 / sum_d w_d`.
pub fn cal_wmse(pred: &[f32], target: &[f32], weights: &[f32]) -> f32 {
    let mut w_sum = 0.0f32;
    let mut num = 0.0f32;
    for ((&p, &t), &w) in pred.iter().zip(target).zip(weights) {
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
    /// Python's `final_mask`: some beam is valid **and** the chosen beam has `wmse < wmse_target`.
    pub valid: bool,
    /// SELFIES linkers in the chosen MOF that are not in the building-block library.
    pub novel_linkers: usize,
}

/// Index of the selected beam for one sample, and its WMSE.
/// Pure function so the selection rule can be tested without ONNX.
pub fn select_beam(wmses: &[f32], valid: &[bool]) -> (usize, f32, bool) {
    let mut best = None::<(usize, f32)>;
    for (b, (&w, &v)) in wmses.iter().zip(valid).enumerate() {
        if v && best.is_none_or(|(_, bw)| w < bw) {
            best = Some((b, w));
        }
    }
    match best {
        Some((b, w)) => (b, w, true),
        None => (0, wmses[0], false),
    }
}

/// Python's `final_mask` for one sample: some beam is grammar-valid **and** the chosen beam's
/// WMSE is strictly below `wmse_target`.
pub fn passes(any_valid: bool, wmse: f32, wmse_target: f32) -> bool {
    any_valid && wmse < wmse_target
}

fn run_mof2desc(sess: &mut Session, seqs: &[Vec<i64>], meta: &Metadata) -> Result<Vec<f32>> {
    let dim = meta.desc_dim();
    let st = &meta.special_tokens;
    let mut pred_all = Vec::with_capacity(seqs.len() * dim);
    for chunk in seqs.chunks(MOF2DESC_CHUNK) {
        // Same cleaning as Desc2MOFOutputDataset: drop PAD/SOS/EOS, pad on the right.
        let cleaned: Vec<Vec<i64>> = chunk
            .iter()
            .map(|s| {
                s.iter()
                    .copied()
                    .filter(|&t| t != st.pad && t != st.sos && t != st.eos)
                    .collect()
            })
            .collect();
        let max_len = cleaned.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let n = cleaned.len();
        let mut ids = vec![st.pad; n * max_len];
        let mut mask = vec![0i64; n * max_len];
        for (i, s) in cleaned.iter().enumerate() {
            ids[i * max_len..i * max_len + s.len()].copy_from_slice(s);
            mask[i * max_len..i * max_len + s.len()].fill(1);
        }
        let ids_t = TensorRef::from_array_view(([n, max_len], ids.as_slice()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mask_t = TensorRef::from_array_view(([n, max_len], mask.as_slice()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let out = sess
            .run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (_shape, pred) = out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if pred.len() != n * dim {
            bail!(
                "mof2desc returned {} values, expected {}",
                pred.len(),
                n * dim
            );
        }
        pred_all.extend_from_slice(pred);
    }
    Ok(pred_all)
}

#[allow(clippy::too_many_arguments)]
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
    let dim = meta.desc_dim();
    let total = seqs.len();
    if topk == 0 || !total.is_multiple_of(topk) {
        bail!("{total} sequences cannot be grouped into beams of {topk}");
    }
    let num_samples = total / topk;

    let pred_scaled = run_mof2desc(mof2desc_sess, seqs, meta)?;
    let wmses: Vec<f32> = (0..total)
        .map(|idx| {
            let s = idx / topk;
            cal_wmse(
                &pred_scaled[idx * dim..(idx + 1) * dim],
                &target_desc_scaled[s * dim..(s + 1) * dim],
                &meta.feature_importances,
            )
        })
        .collect();

    let mut chosen = Vec::with_capacity(num_samples);
    for s in 0..num_samples {
        let r = s * topk..(s + 1) * topk;
        let (b, w, any_valid) = select_beam(&wmses[r.clone()], &valid_flags[r]);
        chosen.push((s * topk + b, w, passes(any_valid, w, wmse_target)));
    }

    let rf_preds: Option<Vec<f32>> = match rf_sess {
        Some(rf) => {
            // RF sees raw descriptors (desc2mof decode, no eps), rescaled with its own scaler.
            let mut selected_scaled = Vec::with_capacity(num_samples * dim);
            for &(idx, _, _) in &chosen {
                selected_scaled.extend_from_slice(&pred_scaled[idx * dim..(idx + 1) * dim]);
            }
            let selected_raw = meta.decode_desc2mof(&selected_scaled, num_samples);
            let rf_in = meta.sk_scaler.encode(&selected_raw, num_samples, dim);
            let rf_t = TensorRef::from_array_view(([num_samples, dim], rf_in.as_slice()))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rf_out = rf
                .run(ort::inputs!["features" => rf_t])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let (_shape, vals) = rf_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Some(
                vals.iter()
                    .map(|&v| meta.sk_scaler.decode_target(v, false))
                    .collect(),
            )
        }
        None => None,
    };

    Ok(chosen
        .iter()
        .enumerate()
        .map(|(s, &(idx, wmse, valid))| SelectionResult {
            filename: decoded_names[idx].clone(),
            wmse,
            pred_value: rf_preds.as_ref().map(|v| v[s]),
            valid,
            novel_linkers: novel_linker_count(&seqs[idx], meta),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cal_wmse() {
        let val = cal_wmse(&[1.0, 2.0, 3.0], &[1.0, 4.0, 3.0], &[0.1, 0.8, 0.1]);
        assert!((val - 3.2).abs() < 1e-6);
        assert_eq!(
            cal_wmse(&[1.0], &[2.0], &[0.0]),
            0.0,
            "all-zero weights do not divide by 0"
        );
    }

    #[test]
    fn selection_prefers_lowest_wmse_among_valid() {
        assert_eq!(
            select_beam(&[0.1, 0.5, 0.3], &[false, true, true]),
            (2, 0.3, true)
        );
        // No valid beam: fall back to beam 0 and report its own WMSE, like numpy argmin of all-inf.
        assert_eq!(select_beam(&[0.4, 0.1], &[false, false]), (0, 0.4, false));
        // Ties keep the first beam (numpy argmin semantics).
        assert_eq!(select_beam(&[0.2, 0.2], &[true, true]), (0, 0.2, true));
    }

    #[test]
    fn pass_rule_needs_a_valid_beam_and_wmse_strictly_below_target() {
        assert!(passes(true, 0.49, 0.5));
        assert!(
            !passes(true, 0.5, 0.5),
            "the threshold itself fails (strict <)"
        );
        assert!(!passes(true, 0.81, 0.5));
        assert!(!passes(false, 0.1, 0.5), "no valid beam never passes");
    }
}
