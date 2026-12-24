//! Standalone GPU vision encoders decoupled from decoder silos.
//!
//! - [`VisionTower`]: Inkling 2 23-layer CUDA vision tower (`inkling2`).

#[cfg(feature = "inkling2")]
mod inkling2;

#[cfg(feature = "inkling2")]
pub use inkling2::{PreparedImage, VisionFormat, VisionTower};
