//! Standalone GPU vision encoders decoupled from decoder silos.
//!
//! - [`qwen4::Qwen4VisionTower`]: Qwen 4 MoE 27-layer CUDA vision tower (`legacy-qwen4`).
//! - [`VisionTower`]: Inkling 2 23-layer CUDA vision tower (`inkling2`).

#[cfg(feature = "inkling2")]
mod inkling2;
#[cfg(feature = "legacy-qwen4")]
pub mod qwen4;

#[cfg(feature = "inkling2")]
pub use inkling2::{PreparedImage, VisionFormat, VisionTower};
#[cfg(feature = "legacy-qwen4")]
pub use qwen4::Qwen4VisionTower;
