//! Live Apple Silicon Metal GPU backend for DeepSeek-V4.1-Flash using canonical Laminar
//! `laminar_*` Metal shaders emitted dynamically at runtime via `siphon_kernels` (zero
//! handwritten `.metal` files for canonical ops) plus minimal elementwise/gather MSL glue.
//!
//! Features:
//! - Zero-copy page-aligned `mmap` Metal buffers (`MTLDevice::newBufferWithBytesNoCopy`) so
//!   100+ GiB checkpoints bind directly into Apple Silicon unified memory with zero copies.
//! - Full backbone OR arbitrary pipeline-parallel stage ranges (`stage_start..stage_end`).
//! - Pre-allocated persistent Metal scratch arena ([`Dsv41MetalState`]) with single batched
//!   `MetalCmdEncoder` dispatch per forward pass and exact lossless KV/SWA rollback.
//! - Both BF16 and model-native block-16 NVFP4 compressed KV caches (`kv_nvfp4`), row-wise INT8
//!   `lm_head` (`int8_lm_head`), and host zero-copy `Mmap` `embed.weight` (`host_embed`).
//! - All routed MoE expert formats on Metal: `BF16`, `NVFP4-PE`, `MXFP4`, `T16` (`K=2..=8` with
//!   precomputed `"T16Q"`/`"T16P"` LUT buffers), `AbsVQ`, and `QTIP-V2`.
//! - Built-in GPU-resident DSpark drafter ([`Dsv41MetalDSpark`]) and unified speculative decoding
//!   session ([`Dsv41MetalSpecSession`]) supporting Plain, DSpark, Prompt Lookup, and Hybrid modes.

mod batch_decode;
mod dspark;
mod engine;
mod engine_forward;
mod expert_lru;
mod fast_ops;
mod fp8_fast;
mod fused_ops;
mod glue;
mod kernels;
mod macro_fused;
mod nvfp4_fast;
mod profile;
mod spec_session;
mod state;
mod t16_prefill;
mod t16_verify;
#[cfg(test)]
mod tests;
mod weights;

use crate::dsv41::Dsv41Config;
use crate::nvfp4_host::bf16_bits_to_f32;
use half::bf16;

pub use batch_decode::Dsv41MetalBatchSession;
pub use dspark::Dsv41MetalDSpark;
pub use engine::Dsv41MetalEngine;
pub use expert_lru::MetalExpertLruStats;
pub use kernels::Dsv41MetalKernels;
pub use spec_session::Dsv41MetalSpecSession;
pub(crate) use state::Dsv41MetalHostSnapshot;
pub use state::Dsv41MetalState;
pub use weights::{Dsv41MetalEmbedStore, Dsv41MetalMemStats};

/// Runtime precision and unified-memory residency options for [`Dsv41MetalEngine`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent orthogonal Metal residency and precision flags (kv_nvfp4, int8_lm_head, host_embed, nocopy_mmap, load_dspark)"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41MetalOptions {
    /// Store `compress_ratio > 0` compressed KV caches in model-native block-16 NVFP4
    /// (`288 B/tok` vs `1024 B/tok` at `head_dim = 512`, `3.56x` smaller) and attend directly
    /// via `laminar_sparse_kv_attn_sink_nvfp4`.
    ///
    /// Defaults to `true` for real 512-dim models (`head_dim >= 512`) and `false` for smaller
    /// synthetic test configs unless explicitly enabled.
    pub kv_nvfp4: bool,
    /// Quantize `lm_head` (`head.weight`) and DSpark `markov_head` to per-row symmetric INT8 at
    /// load time and execute via `laminar_gemv_int8_rowwise_f32` (`2x` lower DRAM bandwidth).
    pub int8_lm_head: bool,
    /// Keep `embed.weight` host-resident via zero-copy `Mmap` (or `HostVec` for in-memory
    /// weights) and gather only the `1–8` active rows per step. Defaults to `true`.
    pub host_embed: bool,
    /// Wrap safetensors shards directly via zero-copy `newBufferWithBytesNoCopy` (`Mmap`) when
    /// tensor offsets meet Metal alignment requirements. Defaults to `true`.
    pub nocopy_mmap: bool,
    /// Load / expose built-in `DSpark` (`mtp.0..N`) weights when present in the checkpoint.
    /// Defaults to `true`.
    pub load_dspark: bool,
    /// Store `index_head_dim == 128` indexer keys as per-row symmetric `int8` (`128 B`) +
    /// `f16` scale (`2 B`) = `130 B/latent` (`1.97x` smaller than `256 B` BF16 and `2x` lower
    /// indexer scan bandwidth at 512K–2M context).
    ///
    /// Defaults to `true` for real 512-dim models with `index_head_dim == 128` and `false` for
    /// smaller synthetic test configs unless explicitly enabled.
    pub index_k_i8: bool,
    /// Optional wired GPU memory budget (in bytes) for routed MoE experts via Metal Expert SLRU
    /// Cache (`F_NOCACHE` NVMe `pread` directly into unified-memory slot buffers). When `None`
    /// (default), all routed experts stay 100% resident via zero-copy `mmap`.
    pub expert_cache_bytes: Option<u64>,
    /// Optional explicit per-layer slot count override for the Metal Expert SLRU Cache.
    pub expert_cache_slots: Option<usize>,
    /// Enable layer-ahead async NVMe prefetching when the Metal Expert SLRU Cache is active.
    /// Defaults to `true`.
    pub expert_cache_prefetch: bool,
}

impl Dsv41MetalOptions {
    /// Default options for `cfg` (`kv_nvfp4 = cfg.head_dim >= 512`, `int8_lm_head = false`,
    /// `host_embed = true`, `nocopy_mmap = true`, `load_dspark = true`,
    /// `index_k_i8 = cfg.head_dim >= 512 && cfg.index_head_dim == 128`).
    #[must_use]
    pub const fn for_config(cfg: &Dsv41Config) -> Self {
        Self {
            kv_nvfp4: cfg.head_dim >= 512,
            int8_lm_head: false,
            host_embed: true,
            nocopy_mmap: true,
            load_dspark: true,
            index_k_i8: cfg.head_dim >= 512 && cfg.index_head_dim == 128,
            expert_cache_bytes: None,
            expert_cache_slots: None,
            expert_cache_prefetch: true,
        }
    }
}

#[inline]
pub(super) fn f32_slice_to_bf16_bits(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
}

#[inline]
pub(super) fn bf16_bits_slice_to_f32(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&b| bf16_bits_to_f32(b)).collect()
}

#[inline]
pub(super) fn u16_slice_as_bytes(src: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding or invalid bit patterns; byte length is exact.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
}

#[inline]
pub(super) fn u32_slice_as_bytes(src: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding or invalid bit patterns; byte length is exact.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
}

#[inline]
pub(super) fn i32_slice_as_bytes(src: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding or invalid bit patterns; byte length is exact.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
}

#[inline]
pub(super) fn f32_slice_as_bytes(src: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding or invalid bit patterns; byte length is exact.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) }
}
