//! Run Inkling 2 Mini inference on a Linux NVIDIA GPU.
//!
//! Start with [`Gpu`] to open a device, [`weights::Weights`] to upload a checkpoint, and
//! [`model::Model`] to prefill and decode token IDs. [`spec::Speculator`] adds speculative
//! decoding and prefix-cache reuse. [`vision::VisionTower`] produces the embeddings
//! for image placeholders.
//!
//! Building for Linux requires the CUDA toolkit. The build script compiles for
//! `sm_120a` by default. Set `SIPHON_CUDA_ARCH=sm_89` before building for an RTX 4090.
//! The library exports its API on Linux.
//!
//! # Example
//!
//! Given token IDs prepared with the checkpoint's tokenizer, prefill the prompt and
//! feed the returned token into the next decode step.
//!
//! ```no_run
//! # #[cfg(any(target_os = "linux", target_os = "windows"))]
//! # mod linux {
//! # use siphon as siphon_engine;
//! use siphon_cuda::{
//!     Gpu,
//!     model::{DEFAULT_PREFILL_CHUNK, Model, PrefillLogits},
//!     weights::Weights,
//! };
//! use siphon_engine::{Checkpoint, TextConfig};
//! use std::path::Path;
//!
//! fn first_two_tokens(model_dir: &Path, prompt: &[u32]) -> anyhow::Result<[u32; 2]> {
//!     let gpu = Gpu::new(0)?;
//!     let checkpoint = Checkpoint::open(model_dir)?;
//!     let config = TextConfig::load(model_dir)?;
//!     let weights = Weights::load(&checkpoint, &config, gpu.stream())?;
//!     let passes = config.loop_config.num_passes;
//!     let mut model = Model::new(&gpu, config, weights, passes, prompt.len() + 2)?;
//!     let first = model.prefill(prompt, DEFAULT_PREFILL_CHUNK, PrefillLogits::Last)?;
//!     let second = model.step(first, None)?;
//!     Ok([first, second])
//! }
//! # }
//! ```

pub mod jit;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod draft;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod gpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod model;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod ops;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod qwen4;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod spec;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vmm;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod weights;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu::{BLOCK_SCALED_MMA, DeviceIn, DeviceOut, Gpu, HostMapped, MemoryUse};

/// A hash of the compiled kernel images, recorded in on-disk prefix-cache entries.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub const KERNELS_HASH: &str = env!("SIPHON_KERNELS_HASH");
