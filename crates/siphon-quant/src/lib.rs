//! Offline quantization, checkpoint packing, Hybrid Hessian LDLQ calibration, EoRA residual
//! adapters, and streaming quantization evaluation for Siphon.
//!
//! - [`t16_pack`]: Model-agnostic streaming `T16` / `AbsVQ` / `QTIP` / `NVFP4` MoE checkpoint
//!   packer built on [`siphon::WeightNameScheme`], [`t16_pack::QuantPackTarget`], and
//!   [`t16_pack::QuantPackRecipe`].
//! - [`dsv41_pack`]: DeepSeek-V4.1 & DFly-2 checkpoint packer (including `S=12` Gaussian trellis
//!   recipes `t16-120g-s12`, `t16-102g-mac-s12-v2`, `t16-92g-pro-s12`, delta upgrades, and MTP
//!   repack) implemented on top of [`t16_pack`].
//! - [`dsv41_ldlq`], [`dsv41_ldlq_linalg`], [`dsv41_ldlq_post`]: Hybrid Hessian LDLQ calibration
//!   (including CUDA GPU `S=12` LDLQ on Linux/Windows) and data-free/Hessian variance-preserving
//!   output-gain correction.
//! - [`dsv41_eval`]: Zero-bandwidth 1-layer-at-a-time streaming PPL/KL quantization evaluator,
//!   sensitivity profiler, knapsack solver, and drafter quant evaluator.
//! - [`dsv41_eora`]: Closed-form EoRA residual adapters and frequency-tiered LM-head probe.
//! - [`dsv41_repack`]: Zero-recompute DeepSeek-V4.1 checkpoint repacker.
//! - [`mistral5_pack`]: Mistral 5 (`NemoChonk`) offline checkpoint packer.

pub mod dsv41_eora;
pub mod dsv41_eval;
pub mod dsv41_ldlq;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod dsv41_ldlq_gpu;
pub mod dsv41_ldlq_linalg;
pub mod dsv41_ldlq_post;
pub mod dsv41_pack;
pub mod dsv41_repack;
pub mod mistral5_pack;
pub mod t16_pack;
