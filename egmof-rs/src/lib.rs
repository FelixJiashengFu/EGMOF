//! `egmof-rs`: a Python-free ONNX Runtime inference engine for EGMOF.
//!
//! Pipeline (each module names its Python reference in its own docs):
//!
//! ```text
//! target property ──prop2desc (diffusion)──▶ 183-D descriptor
//!                 ──desc2mof (beam search)──▶ k token sequences
//!                 ──validator (grammar)─────▶ valid / invalid + MOF name
//!                 ──mof2desc + WMSE─────────▶ best beam per sample (+ optional RF value)
//! ```

pub mod beam;
pub mod diffusion;
pub mod engine;
pub mod metadata;
pub mod validator;
pub mod wmse;
