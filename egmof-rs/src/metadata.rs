use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct SpecialTokens {
    pub pad: i64,
    pub sos: i64,
    pub eos: i64,
    pub sep: i64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct TokenRanges {
    pub topo_start: i64,
    pub topo_end: i64,
    pub node_start: i64,
    pub node_end: i64,
    pub edge_start: i64,
    pub edge_end: i64,
    pub selfies_start: i64,
    pub selfies_end: i64,
    pub cn_start: i64,
    pub cn_end: i64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct ScalerConfig {
    pub mode: String,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub target_mean: f32,
    pub target_std: f32,
}

impl ScalerConfig {
    pub fn encode_target(&self, target: f32) -> f32 {
        let denom = if self.target_std.abs() < 1e-12 {
            1.0
        } else {
            self.target_std
        };
        (target - self.target_mean) / denom
    }

    pub fn decode_target(&self, pred_scaled: f32) -> f32 {
        pred_scaled * self.target_std + self.target_mean
    }

    pub fn decode_descriptors(&self, x_scaled: &[f32], n_samples: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_samples * dim];
        for i in 0..n_samples {
            let row_in = &x_scaled[i * dim..(i + 1) * dim];
            let row_out = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                row_out[d] = row_in[d] * self.std[d] + self.mean[d];
            }
        }
        out
    }

    pub fn encode_descriptors(&self, x_raw: &[f32], n_samples: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_samples * dim];
        for i in 0..n_samples {
            let row_in = &x_raw[i * dim..(i + 1) * dim];
            let row_out = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let denom = if self.std[d].abs() < 1e-12 {
                    1.0
                } else {
                    self.std[d]
                };
                row_out[d] = (row_in[d] - self.mean[d]) / denom;
            }
        }
        out
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffusionConfig {
    pub timestep: usize,
    pub scheduler_mode: String,
    pub beta_start: f32,
    pub beta_end: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Metadata {
    pub vocab_size: usize,
    pub vocab_decode: Vec<String>,
    pub special_tokens: SpecialTokens,
    pub ranges: TokenRanges,
    pub lr_token_id: i64,
    pub topo_cn_dict: HashMap<String, Vec<usize>>,
    pub bb_cn_dict: HashMap<String, usize>,
    pub desc2mof_mean: Vec<f32>,
    pub desc2mof_std: Vec<f32>,
    pub prop2desc_scaler: ScalerConfig,
    pub sk_scaler: ScalerConfig,
    pub feature_importances: Vec<f32>,
    pub diffusion: DiffusionConfig,
    #[allow(dead_code)]
    #[serde(default)]
    pub bb2selfies: HashMap<String, String>,
}

impl Metadata {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read metadata file: {}", path.display()))?;
        let meta: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse metadata JSON: {}", path.display()))?;
        Ok(meta)
    }

    pub fn encode_desc2mof(&self, desc_raw: &[f32], n_samples: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_samples * dim];
        for i in 0..n_samples {
            let row_in = &desc_raw[i * dim..(i + 1) * dim];
            let row_out = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                let s = self.desc2mof_std[d];
                let denom = if s.abs() < 1e-12 { 1.0 } else { s };
                row_out[d] = (row_in[d] - self.desc2mof_mean[d]) / denom;
            }
        }
        out
    }

    pub fn decode_desc2mof(&self, desc_scaled: &[f32], n_samples: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_samples * dim];
        for i in 0..n_samples {
            let row_in = &desc_scaled[i * dim..(i + 1) * dim];
            let row_out = &mut out[i * dim..(i + 1) * dim];
            for d in 0..dim {
                row_out[d] = row_in[d] * self.desc2mof_std[d] + self.desc2mof_mean[d];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scaler_roundtrip() {
        let sc = ScalerConfig {
            mode: "standard".to_string(),
            mean: vec![10.0, 20.0, 30.0],
            std: vec![2.0, 4.0, 5.0],
            target_mean: 15.0,
            target_std: 5.0,
        };
        assert!((sc.encode_target(25.0) - 2.0).abs() < 1e-6);
        assert!((sc.decode_target(2.0) - 25.0).abs() < 1e-6);
        let raw = vec![12.0, 24.0, 25.0];
        let enc = sc.encode_descriptors(&raw, 1, 3);
        let dec = sc.decode_descriptors(&enc, 1, 3);
        for (a, b) in raw.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
