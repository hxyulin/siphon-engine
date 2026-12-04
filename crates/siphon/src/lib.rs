//! Loads Inkling 2 Mini checkpoint metadata and plans inference memory on the host.
//!
//! Use [`TextConfig`] for decoder dimensions, [`Checkpoint`] for tensor metadata and
//! bytes, and [`memory::Planner`] to size the GPU allocation. The [`vision`] module
//! prepares image patches and their prompt tokens on the CPU.
//!
//! # Example
//!
//! Inspect the vocabulary and tensor count before loading any weights onto a GPU.
//!
//! ```no_run
//! use siphon_engine::{Checkpoint, TextConfig};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model_dir = "/path/to/inkling-2-mini";
//! let config = TextConfig::load(model_dir)?;
//! let checkpoint = Checkpoint::open(model_dir)?;
//! println!("Vocabulary entries: {}", config.unpadded_vocab_size);
//! println!("Stored tensors: {}", checkpoint.tensors().count());
//! # Ok(())
//! # }
//! ```

mod checkpoint;
mod config;
mod format;
pub mod memory;
pub mod prefix_hash;
pub mod qwen4;
pub mod race;
pub mod tree;
pub mod vision;

pub use checkpoint::{Checkpoint, TensorEntry};
pub use config::{LoopConfig, TextConfig};
pub use format::{
    KvFormat, LmHeadFormat, MIXED_FP8_VISITS, Mxfp8ExpertFormat, Nvfp4ScaleFormat,
    OutputProjection, VisionFormat, WeightFormat,
};
pub use qwen4::{
    ModelArch, Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList, detect_model_arch,
};
