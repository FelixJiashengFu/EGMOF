//! `metadata.json`: everything the Rust engine needs besides the ONNX graphs.
//!
//! The file is written by `scripts/export_onnx.py`. Every scaling formula here
//! mirrors one Python class exactly, including where the `eps = 1e-6` guard is
//! (and is not) applied, so that Rust and Python see the same numbers:
//!
//! | Rust call                                  | Python reference                                            |
//! |--------------------------------------------|-------------------------------------------------------------|
//! | `prop2desc_scaler.encode_target`           | `egmof.prop2desc.utils.Scaler.standard_encode_target`        |
//! | `prop2desc_scaler.decode(.., add_eps=true)`| `egmof.prop2desc.utils.Scaler.standard_decode`              |
//! | `Metadata::encode_desc2mof`                | `egmof.desc2mof.dataset.Scaler.encode` (std + eps)          |
//! | `Metadata::decode_desc2mof`                | `egmof.desc2mof.dataset.Scaler.decode` (no eps)             |
//! | `sk_scaler.encode`                         | `egmof.desc2mof.dataset.Scaler.encode` (std + eps)          |
//! | `sk_scaler.decode_target(.., false)`       | `egmof.desc2mof.dataset.Scaler.decode_target` (no eps)      |

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::diffusion::BetaScheduler;

/// Default numerical guard used by every Python `Scaler` class in EGMOF.
pub const DEFAULT_EPS: f32 = 1e-6;

fn default_eps() -> f32 {
    DEFAULT_EPS
}

fn default_padded_dim() -> usize {
    184
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpecialTokens {
    pub pad: i64,
    pub sos: i64,
    pub eos: i64,
    pub sep: i64,
}

/// Half-open id ranges `[start, end)` of each token family in the 1,885-token vocabulary.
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

impl TokenRanges {
    pub fn is_topology(&self, tok: i64) -> bool {
        (self.topo_start..self.topo_end).contains(&tok)
    }
    pub fn is_selfies(&self, tok: i64) -> bool {
        (self.selfies_start..self.selfies_end).contains(&tok)
    }
    pub fn is_cn(&self, tok: i64) -> bool {
        (self.cn_start..self.cn_end).contains(&tok)
    }
}

/// A standard (z-score) scaler: `x_scaled = (x - mean) / (std + eps)`.
#[derive(Debug, Clone, Deserialize)]
pub struct ScalerConfig {
    pub mode: String,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub target_mean: f32,
    pub target_std: f32,
    #[serde(default = "default_eps")]
    pub eps: f32,
}

impl ScalerConfig {
    /// `(target - target_mean) / (target_std + eps)`.
    pub fn encode_target(&self, target: f32) -> f32 {
        (target - self.target_mean) / (self.target_std + self.eps)
    }

    /// Inverse of [`Self::encode_target`]. `add_eps` selects which Python class is mirrored
    /// (`prop2desc` adds eps when decoding, `desc2mof` does not).
    pub fn decode_target(&self, pred_scaled: f32, add_eps: bool) -> f32 {
        let s = if add_eps {
            self.target_std + self.eps
        } else {
            self.target_std
        };
        pred_scaled * s + self.target_mean
    }

    /// Row-major `[n_samples, dim]` → scaled, `(x - mean) / (std + eps)`.
    pub fn encode(&self, x_raw: &[f32], n_samples: usize, dim: usize) -> Vec<f32> {
        standard_encode(x_raw, n_samples, dim, &self.mean, &self.std, self.eps)
    }

    /// Row-major `[n_samples, dim]` → raw, `x * (std [+ eps]) + mean`.
    pub fn decode(
        &self,
        x_scaled: &[f32],
        n_samples: usize,
        dim: usize,
        add_eps: bool,
    ) -> Vec<f32> {
        let eps = if add_eps { self.eps } else { 0.0 };
        standard_decode(x_scaled, n_samples, dim, &self.mean, &self.std, eps)
    }

    fn check(&self, name: &str, dim: usize) -> Result<()> {
        if self.mode != "standard" {
            bail!(
                "{name}: scaler mode '{}' is not supported (only 'standard')",
                self.mode
            );
        }
        if self.mean.len() != dim || self.std.len() != dim {
            bail!(
                "{name}: expected mean/std of length {dim}, got {}/{}",
                self.mean.len(),
                self.std.len()
            );
        }
        check_normalization(name, &self.mean, &self.std, self.eps)?;
        ensure!(
            self.target_mean.is_finite() && valid_std(self.target_std, self.eps),
            "{name}: invalid target mean or standard deviation"
        );
        Ok(())
    }
}

fn valid_std(std: f32, eps: f32) -> bool {
    std.is_finite() && std >= 0.0 && (std + eps).is_finite() && std + eps > 0.0
}

fn check_normalization(name: &str, mean: &[f32], std: &[f32], eps: f32) -> Result<()> {
    ensure!(
        eps.is_finite() && eps >= 0.0,
        "{name}: epsilon must be finite and nonnegative"
    );
    for (i, (&m, &s)) in mean.iter().zip(std).enumerate() {
        ensure!(
            m.is_finite() && valid_std(s, eps),
            "{name}: invalid mean or standard deviation at feature {i}"
        );
    }
    Ok(())
}

pub fn standard_encode(
    x: &[f32],
    n: usize,
    dim: usize,
    mean: &[f32],
    std: &[f32],
    eps: f32,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), n * dim);
    let mut out = vec![0.0f32; n * dim];
    for (row_in, row_out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        for d in 0..dim {
            row_out[d] = (row_in[d] - mean[d]) / (std[d] + eps);
        }
    }
    out
}

pub fn standard_decode(
    x: &[f32],
    n: usize,
    dim: usize,
    mean: &[f32],
    std: &[f32],
    eps: f32,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), n * dim);
    let mut out = vec![0.0f32; n * dim];
    for (row_in, row_out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        for d in 0..dim {
            row_out[d] = row_in[d] * (std[d] + eps) + mean[d];
        }
    }
    out
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffusionConfig {
    pub timestep: usize,
    pub scheduler_mode: String,
    pub beta_start: f32,
    pub beta_end: f32,
    /// Checkpoint beta coefficients for timesteps 1..=T. Older exports omit this field.
    #[serde(default)]
    pub betas: Option<Vec<f32>>,
    /// Descriptor length after zero-padding to a multiple of `dim_mults[-1]` (183 → 184).
    #[serde(default = "default_padded_dim")]
    pub padded_dim: usize,
}

impl DiffusionConfig {
    fn check(&self) -> Result<()> {
        match &self.betas {
            Some(betas) => {
                ensure!(
                    betas.len() == self.timestep,
                    "Diffusion beta list has {} entries, expected {}",
                    betas.len(),
                    self.timestep
                );
                BetaScheduler::check_betas(betas)
            }
            None => BetaScheduler::check_parameters(
                self.timestep,
                &self.scheduler_mode,
                self.beta_start,
                self.beta_end,
            ),
        }
    }

    pub fn scheduler(&self) -> Result<BetaScheduler> {
        self.check()?;
        match &self.betas {
            Some(betas) => BetaScheduler::from_betas(betas),
            None => BetaScheduler::new(
                self.timestep,
                &self.scheduler_mode,
                self.beta_start,
                self.beta_end,
            ),
        }
    }
}

/// Human-readable description of the conditioned property (optional; older exports lack it).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct PropertyInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub unit: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Metadata {
    pub vocab_size: usize,
    pub vocab_decode: Vec<String>,
    pub special_tokens: SpecialTokens,
    pub ranges: TokenRanges,
    pub lr_token_id: i64,
    /// topology id → expected CN of every slot (node CNs, then `2` for each edge).
    pub topo_cn_dict: HashMap<String, Vec<usize>>,
    /// single-token building block id → its CN.
    pub bb_cn_dict: HashMap<String, usize>,
    pub desc2mof_mean: Vec<f32>,
    pub desc2mof_std: Vec<f32>,
    #[serde(default = "default_eps")]
    pub desc2mof_eps: f32,
    pub prop2desc_scaler: ScalerConfig,
    pub sk_scaler: ScalerConfig,
    pub feature_importances: Vec<f32>,
    /// Provenance of the WMSE weights (missing in older exports).
    #[serde(default)]
    pub feature_importances_source: Option<String>,
    /// Maximum target sequence length supported by the exported Desc2MOF decoder.
    #[serde(default)]
    pub decoder_max_positions: Option<usize>,
    pub diffusion: DiffusionConfig,
    #[serde(default)]
    pub bb2selfies: HashMap<String, String>,
    /// SELFIES string → building-block name (`desc2mof/data/selfies2bb.pkl`). If absent,
    /// it is rebuilt by inverting `bb2selfies`.
    #[serde(default)]
    pub selfies2bb: HashMap<String, String>,
    #[serde(default)]
    pub property: Option<PropertyInfo>,
}

impl Metadata {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read metadata file: {}", path.display()))?;
        Self::from_json(&raw).with_context(|| format!("Invalid metadata file: {}", path.display()))
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let mut meta: Self = serde_json::from_str(raw).context("Failed to parse metadata JSON")?;
        if meta.selfies2bb.is_empty() && !meta.bb2selfies.is_empty() {
            // Older exports only carry bb2selfies. Two SELFIES strings are each shared by two
            // BBs (E12/E36, E23/E24); inverting in sorted order keeps the later name (E36, E24),
            // which is exactly what Python's `selfies2bb.pkl` holds.
            let mut pairs: Vec<(&String, &String)> = meta.bb2selfies.iter().collect();
            pairs.sort();
            meta.selfies2bb = pairs
                .into_iter()
                .map(|(bb, sf)| (sf.clone(), bb.clone()))
                .collect();
        }
        meta.check()?;
        Ok(meta)
    }

    /// Number of descriptor features (183 for the published checkpoints).
    pub fn desc_dim(&self) -> usize {
        self.desc2mof_mean.len()
    }

    /// Fail early, with a readable message, on a metadata file that does not match the models.
    pub fn check(&self) -> Result<()> {
        if let Some(max_positions) = self.decoder_max_positions {
            ensure!(
                max_positions > 0 && i64::try_from(max_positions).is_ok(),
                "decoder_max_positions must be positive and fit in an ONNX dimension"
            );
        }
        let dim = self.desc_dim();
        if dim == 0 {
            bail!("desc2mof_mean is empty");
        }
        if self.desc2mof_std.len() != dim {
            bail!(
                "desc2mof_std has length {}, expected {dim}",
                self.desc2mof_std.len()
            );
        }
        check_normalization(
            "desc2mof",
            &self.desc2mof_mean,
            &self.desc2mof_std,
            self.desc2mof_eps,
        )?;
        if self.feature_importances.len() != dim {
            bail!(
                "feature_importances has length {}, expected {dim}",
                self.feature_importances.len()
            );
        }
        ensure!(
            self.feature_importances
                .iter()
                .all(|w| w.is_finite() && *w >= 0.0),
            "feature_importances must be finite and nonnegative"
        );
        self.prop2desc_scaler.check("prop2desc_scaler", dim)?;
        self.sk_scaler.check("sk_scaler", dim)?;
        if self.vocab_decode.len() != self.vocab_size {
            bail!(
                "vocab_decode has {} entries but vocab_size is {}",
                self.vocab_decode.len(),
                self.vocab_size
            );
        }
        if self.diffusion.padded_dim < dim {
            bail!(
                "diffusion.padded_dim ({}) < descriptor dim ({dim})",
                self.diffusion.padded_dim
            );
        }
        self.diffusion.check()?;
        self.check_vocabulary()
    }

    fn check_vocabulary(&self) -> Result<()> {
        let v =
            i64::try_from(self.vocab_size).context("Vocabulary size exceeds the token ID range")?;
        let st = &self.special_tokens;
        let special = [st.pad, st.sos, st.eos, st.sep];
        for (i, &token) in special.iter().enumerate() {
            ensure!(
                (0..v).contains(&token),
                "Special token {token} is outside the vocabulary"
            );
            ensure!(
                !special[..i].contains(&token),
                "Duplicate special token {token}"
            );
        }
        let r = &self.ranges;
        let ranges = [
            ("topo", r.topo_start, r.topo_end),
            ("node", r.node_start, r.node_end),
            ("edge", r.edge_start, r.edge_end),
            ("selfies", r.selfies_start, r.selfies_end),
            ("cn", r.cn_start, r.cn_end),
        ];
        for (i, &(name, s, e)) in ranges.iter().enumerate() {
            if !(0 <= s && s <= e && e <= v) {
                bail!("token range {name} = [{s}, {e}) is outside the vocabulary (size {v})");
            }
            ensure!(
                !special.iter().any(|id| (s..e).contains(id)),
                "Token range {name} contains a special token"
            );
            if s != e {
                for &(other, start, end) in &ranges[..i] {
                    ensure!(
                        start == end || e <= start || end <= s,
                        "Token ranges {name} and {other} overlap"
                    );
                }
            }
        }
        ensure!(
            (0..v).contains(&self.lr_token_id),
            "Lr token is outside the vocabulary"
        );
        if r.selfies_start != r.selfies_end {
            ensure!(
                r.is_selfies(self.lr_token_id),
                "Lr token must be inside the SELFIES range"
            );
        }
        for (key, cns) in &self.topo_cn_dict {
            let id = token_id("topo_cn_dict", key)?;
            ensure!(
                r.is_topology(id) && !cns.is_empty() && cns.iter().all(|&cn| cn > 0),
                "Invalid topology token or coordination numbers in topo_cn_dict[{key}]"
            );
        }
        for (key, cn) in &self.bb_cn_dict {
            let id = token_id("bb_cn_dict", key)?;
            let is_bb = (r.node_start..r.node_end).contains(&id)
                || (r.edge_start..r.edge_end).contains(&id);
            ensure!(
                is_bb && *cn > 0,
                "Invalid building-block token or coordination number in bb_cn_dict[{key}]"
            );
        }
        Ok(())
    }

    /// Raw descriptors → desc2mof input space, `(x - mean) / (std + eps)`.
    pub fn encode_desc2mof(&self, desc_raw: &[f32], n_samples: usize) -> Vec<f32> {
        standard_encode(
            desc_raw,
            n_samples,
            self.desc_dim(),
            &self.desc2mof_mean,
            &self.desc2mof_std,
            self.desc2mof_eps,
        )
    }

    /// desc2mof space → raw descriptors, `x * std + mean` (no eps, as in Python).
    pub fn decode_desc2mof(&self, desc_scaled: &[f32], n_samples: usize) -> Vec<f32> {
        standard_decode(
            desc_scaled,
            n_samples,
            self.desc_dim(),
            &self.desc2mof_mean,
            &self.desc2mof_std,
            0.0,
        )
    }

    pub fn property_name(&self) -> &str {
        match &self.property {
            Some(p) if !p.name.is_empty() => &p.name,
            _ => "property",
        }
    }

    pub fn property_unit(&self) -> &str {
        self.property
            .as_ref()
            .map(|p| p.unit.as_str())
            .unwrap_or("")
    }
}

fn token_id(table: &str, key: &str) -> Result<i64> {
    let id = key
        .parse::<i64>()
        .with_context(|| format!("{table} contains invalid token ID {key:?}"))?;
    ensure!(
        id.to_string() == key,
        "{table} contains noncanonical token ID {key:?}"
    );
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scaler() -> ScalerConfig {
        ScalerConfig {
            mode: "standard".to_string(),
            mean: vec![10.0, 20.0, 30.0],
            std: vec![2.0, 4.0, 5.0],
            target_mean: 15.0,
            target_std: 5.0,
            eps: 0.0,
        }
    }

    #[test]
    fn scaler_roundtrip_without_eps() {
        let sc = scaler();
        assert!((sc.encode_target(25.0) - 2.0).abs() < 1e-6);
        assert!((sc.decode_target(2.0, false) - 25.0).abs() < 1e-6);
        let raw = vec![12.0, 24.0, 25.0];
        let enc = sc.encode(&raw, 1, 3);
        assert_eq!(enc, vec![1.0, 1.0, -1.0]);
        let dec = sc.decode(&enc, 1, 3, false);
        for (a, b) in raw.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn eps_is_applied_like_python() {
        // Python: (x - mean) / (std + eps); prop2desc decode multiplies by (std + eps).
        let mut sc = scaler();
        sc.eps = 0.5;
        let enc = sc.encode(&[12.0, 20.0, 30.0], 1, 3);
        assert!((enc[0] - 2.0 / 2.5).abs() < 1e-6);
        let dec_eps = sc.decode(&enc, 1, 3, true);
        assert!(
            (dec_eps[0] - 12.0).abs() < 1e-5,
            "prop2desc decode is the exact inverse"
        );
        let dec_plain = sc.decode(&enc, 1, 3, false);
        assert!(
            (dec_plain[0] - (0.8 * 2.0 + 10.0)).abs() < 1e-5,
            "ScalerConfig::decode without eps"
        );
        assert!((sc.encode_target(20.0) - 1.0 / 1.1).abs() < 1e-6);
    }

    /// Smallest metadata that passes `check`, with a 2-D descriptor whose second column is
    /// constant (std = 0), like the 27 constant RAC columns.
    fn tiny_meta(desc2mof_eps: f32) -> Metadata {
        let sc = serde_json::json!({"mode": "standard", "mean": [10.0, 0.0], "std": [2.0, 0.0],
                                    "target_mean": 0.0, "target_std": 1.0});
        let raw = serde_json::json!({
            "vocab_size": 4, "vocab_decode": ["[PAD]", "[SOS]", "[EOS]", "[SEP]"],
            "special_tokens": {"pad": 0, "sos": 1, "eos": 2, "sep": 3},
            "ranges": {"topo_start": 4, "topo_end": 4, "node_start": 4, "node_end": 4,
                       "edge_start": 4, "edge_end": 4, "selfies_start": 4, "selfies_end": 4,
                       "cn_start": 4, "cn_end": 4},
            "lr_token_id": 0, "topo_cn_dict": {}, "bb_cn_dict": {},
            "desc2mof_mean": [10.0, 0.0], "desc2mof_std": [2.0, 0.0], "desc2mof_eps": desc2mof_eps,
            "prop2desc_scaler": sc, "sk_scaler": sc, "feature_importances": [1.0, 1.0],
            "diffusion": {"timestep": 10, "scheduler_mode": "linear", "beta_start": 1e-4,
                          "beta_end": 0.02, "padded_dim": 2}
        });
        Metadata::from_json(&raw.to_string()).unwrap()
    }

    #[test]
    fn desc2mof_encode_adds_eps_and_decode_does_not() {
        // The real hops used by the pipeline: Stage A → B input (encode, with eps, which keeps
        // the std = 0 column finite) and the RF chain (decode, no eps), as in Python's
        // desc2mof `Scaler`.
        let m = tiny_meta(0.5);
        assert_eq!(
            m.encode_desc2mof(&[12.0, 1.0], 1),
            vec![2.0 / 2.5, 1.0 / 0.5]
        );
        assert_eq!(m.decode_desc2mof(&[1.0, 1.0], 1), vec![12.0, 0.0]);
        // Default eps 1e-6: a 3e-6 offset on a constant column is 3 standard units.
        let m = tiny_meta(1e-6);
        let z = m.encode_desc2mof(&[10.0, 3e-6], 1);
        assert!((z[1] - 3.0).abs() < 1e-4, "got {}", z[1]);
    }

    #[test]
    fn rejects_minmax_scaler() {
        let mut sc = scaler();
        sc.mode = "minmax".into();
        assert!(sc.check("x", 3).is_err());
    }

    #[test]
    fn metadata_accepts_the_checkpoint_schedule_and_legacy_parameters() {
        let mut m = tiny_meta(DEFAULT_EPS);
        let legacy = m.diffusion.scheduler().unwrap();
        assert_eq!(legacy.timestep, 10);
        assert_eq!(legacy.betas[1], 1e-4);

        m.diffusion.scheduler_mode = "explicit".into();
        m.diffusion.betas = Some(vec![0.05, 0.2]);
        assert!(
            m.check().is_err(),
            "beta count must match the timestep count"
        );
        m.diffusion.timestep = 2;
        m.check().unwrap();
        assert_eq!(m.diffusion.scheduler().unwrap().betas, [0.0, 0.05, 0.2]);
    }

    #[test]
    fn metadata_rejects_unusable_scaling_and_vocabulary() {
        let mut m = tiny_meta(DEFAULT_EPS);
        m.desc2mof_eps = 0.0;
        assert!(m.check().is_err(), "constant feature needs nonzero epsilon");

        let mut m = tiny_meta(DEFAULT_EPS);
        m.feature_importances[0] = -1.0;
        assert!(
            m.check().is_err(),
            "negative WMSE weights can invert rankings"
        );

        let mut m = tiny_meta(DEFAULT_EPS);
        m.special_tokens.eos = m.special_tokens.sos;
        assert!(m.check().is_err(), "special IDs must be distinct");

        let mut m = tiny_meta(DEFAULT_EPS);
        m.decoder_max_positions = Some(0);
        assert!(m.check().is_err(), "decoder capacity must be positive");
    }

    #[test]
    fn metadata_rejects_oversized_diffusion_timestep() {
        use crate::diffusion::MAX_TIMESTEP;

        let make_json = |timestep: usize| {
            let sc = serde_json::json!({"mode": "standard", "mean": [10.0, 0.0], "std": [2.0, 0.0],
                                        "target_mean": 0.0, "target_std": 1.0});
            serde_json::json!({
                "vocab_size": 4, "vocab_decode": ["[PAD]", "[SOS]", "[EOS]", "[SEP]"],
                "special_tokens": {"pad": 0, "sos": 1, "eos": 2, "sep": 3},
                "ranges": {"topo_start": 4, "topo_end": 4, "node_start": 4, "node_end": 4,
                           "edge_start": 4, "edge_end": 4, "selfies_start": 4, "selfies_end": 4,
                           "cn_start": 4, "cn_end": 4},
                "lr_token_id": 0, "topo_cn_dict": {}, "bb_cn_dict": {},
                "desc2mof_mean": [10.0, 0.0], "desc2mof_std": [2.0, 0.0], "desc2mof_eps": DEFAULT_EPS,
                "prop2desc_scaler": sc, "sk_scaler": sc, "feature_importances": [1.0, 1.0],
                "diffusion": {"timestep": timestep, "scheduler_mode": "linear", "beta_start": 1e-4,
                              "beta_end": 0.02, "padded_dim": 2}
            })
            .to_string()
        };

        assert!(Metadata::from_json(&make_json(1000)).is_ok());
        assert!(Metadata::from_json(&make_json(MAX_TIMESTEP)).is_ok());

        for bad in [MAX_TIMESTEP + 1, 1_000_000_000_000] {
            let err = Metadata::from_json(&make_json(bad)).unwrap_err();
            assert!(
                err.to_string().contains("timestep"),
                "expected timestep error for {bad}, got: {err}"
            );
        }
    }
}
