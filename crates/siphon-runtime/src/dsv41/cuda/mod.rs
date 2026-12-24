//! Live NVIDIA CUDA GPU backend for DeepSeek-V4.1-Flash using canonical Laminar
//! `laminar_*` kernels compiled on demand via `KernelJitCache` (zero handwritten `.cu` files)
//! plus minimal NVRTC elementwise/gather glue for 100% GPU-resident zero-sync execution.
//!
//! Features:
//! - Full backbone OR arbitrary pipeline-parallel stage ranges (`stage_start..stage_end`),
//!   passing `(h, pre_mix)` via [`super::Dsv41StageBoundary`] (compatible with CPU stages and TCP/RDMA
//!   stage transports).
//! - Pre-allocated persistent GPU scratch arena ([`Dsv41CudaState`]) — zero per-step/per-layer
//!   VRAM allocations in steady-state decode and speculative verify.
//! - Zero-sync mHC Sinkhorn, zero-sync MoE router (`gate_temp == 1.0` and general `gate_temp`),
//!   zero-sync GPU SWA rollback snapshots, and GPU greedy `laminar_argmax_f32` (`4–24 B` DtoH).
//! - Zero-VRAM NVMe Engram offloading: triggers `EngramDiskStore::prefetch_hashes` at step start,
//!   uploads only the tiny `[seq_len, n_cols * engram_head_dim]` BF16 unpacked rows (`12 KiB/tok`),
//!   and runs `laminar_gemm_fp8_b32_ue8m0_bf16` + `laminar_gated_stream_inject_bf16` on GPU.
//! - All 5 routed MoE expert formats on GPU: `BF16`, `NVFP4-PE`, `MXFP4`, `AbsVQ-4D-256`, and
//!   `AbsVQ-8D-4096` (with universal 1 KiB & 32 KiB codebooks uploaded once).
//! - 100% GPU-resident Built-in DSpark drafter ([`Dsv41CudaDSpark`], `40 B` greedy DtoH) and
//!   100% GPU-resident zero-KV-cache DFly-2 drafter ([`Dsv41CudaDfly2`], reading target GPU KV
//!   caches directly with `0 B` target KV download and `20–24 B` greedy DtoH).
//! - Unified GPU speculative decoding session ([`Dsv41CudaSpecSession`]) supporting Plain,
//!   Built-in DSpark, DFly-2, DFlash-2, Prompt Lookup, and Hybrid modes with 100% lossless GPU
//!   cache rollback.

mod dfly2;
mod dspark;
mod engine;
mod engine_attn;
mod engine_forward;
mod glue;
mod graphs;
mod hybrid_moe;
mod hybrid_store;
mod kernels;
mod kernels_ops;
mod loader;
mod spec_session;
mod state;
mod stream_eval;
mod turboquant;
mod weights;

use crate::dsv41::Dsv41Config;
use crate::nvfp4_host::bf16_bits_to_f32;
use crate::turboquant::TurboQuantFormat;
use anyhow::{Context as _, Result};
use cudarc::driver::{CudaStream, LaunchConfig, sys};
use half::bf16;

pub use dfly2::Dsv41CudaDfly2;
pub use dspark::Dsv41CudaDSpark;
pub use engine::Dsv41CudaEngine;
pub use graphs::{Dsv41CudaGraphStats, ENV_DSV41_CUDA_GRAPH};
pub use hybrid_moe::Dsv41HybridMoeStats;
pub use kernels::Dsv41CudaKernels;
#[cfg(test)]
pub(crate) use loader::{PinnedStreamUploader, UploadSegment};
pub use spec_session::Dsv41CudaSpecSession;
pub(crate) use state::Dsv41CudaHostSnapshot;
pub use state::Dsv41CudaState;
pub use stream_eval::{
    Dsv41CudaStreamDenseLayer, Dsv41CudaStreamEval, Dsv41CudaStreamExpertSlab,
    Dsv41CudaStreamRecipeState,
};
pub use weights::{Dsv41CudaMemStats, Dsv41EmbedStore};

#[inline]
pub(super) fn launch_memcpy_dtod_bytes(
    stream: &CudaStream,
    dst_ptr: u64,
    src_ptr: u64,
    n_bytes: usize,
) -> Result<()> {
    if n_bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller guarantees valid non-overlapping device allocations of >= `n_bytes`.
    unsafe { sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, n_bytes, stream.cu_stream()) }
        .result()
        .context("cuMemcpyDtoDAsync_v2")
}

/// Runtime precision and residency options for [`Dsv41CudaEngine`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent orthogonal CUDA residency and precision flags (KV NVFP4, INT8 lm_head, host embed, hybrid prefetch)"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41CudaOptions {
    /// Store `compress_ratio > 0` compressed KV caches in model-native block-16 NVFP4
    /// (`288 B/tok` vs `1024 B/tok` at `head_dim = 512`, `3.56x` smaller) and attend directly
    /// via `laminar_sparse_kv_attn_sink_nvfp4`.
    ///
    /// Defaults to `true` for real 512-dim models (`head_dim >= 512`) and `false` for smaller
    /// synthetic test configs unless explicitly enabled.
    pub kv_nvfp4: bool,
    /// Optional **`TurboQuant`** KV cache compression (`Tq3` `200 B/tok`, `Tq2Qjl` `200 B/tok`,
    /// `Tq3Qjl` `264 B/tok` vs `288 B/tok` NVFP4 and `1024 B/tok` BF16) for `head_dim == 512`
    /// long-context `compress_kv` caches.
    ///
    /// When `None`, reads `SIPHON_KV_TURBOQUANT` (`tq3` / `tq2qjl` / `tq3qjl`) automatically on
    /// `head_dim == 512` engines. When active, supersedes `kv_nvfp4`.
    pub kv_turboquant: Option<TurboQuantFormat>,
    /// Quantize `lm_head` (`head.weight`) to per-row symmetric INT8 at load time and execute
    /// via `laminar_gemv_int8_rowwise_f32` (`2x` smaller `lm_head` bandwidth).
    pub int8_lm_head: bool,
    /// Keep `embed.weight` (`1.32 GiB` per host at `[129280, 5120]` BF16) host-resident via
    /// zero-copy `Mmap` (or `HostVec` for in-memory weights) and gather only the `1–6` active rows
    /// (`10–60 KiB`) per step before HtoD transfer.
    ///
    /// Defaults to `true` (`~2.64 GiB` saved across 2× DGX Sparks with `< 5 µs` CPU lookup!).
    pub host_embed: bool,
    /// Optional total GPU VRAM budget (in bytes) for per-layer routed `T16` expert LRU caches
    /// in hybrid GPU+CPU MoE mode.
    ///
    /// - `None` (default): auto-detect during streaming load. If all routed `T16` experts do not
    ///   fit in `88%` of free VRAM (after dense weights + `3.0 GiB` KV/scratch reserve),
    ///   automatically enables hybrid mode and splits remaining VRAM across `T16` layers.
    /// - `Some(0)`: force full-VRAM (never hybrid).
    /// - `Some(bytes)`: force hybrid mode with explicit total expert VRAM budget.
    pub hybrid_moe_vram_bytes: Option<u64>,
    /// Optional explicit per-layer GPU expert cache slot cap (`< n_routed_experts`) for
    /// deterministic tests and manual overrides. Overrides `hybrid_moe_vram_bytes` when set.
    pub hybrid_expert_slots: Option<usize>,
    /// Enable Rung-0 `+1`-lead asynchronous lookahead expert prefetch on a dedicated CUDA stream
    /// in hybrid GPU+CPU `T16` MoE mode (default `true`).
    pub hybrid_prefetch: bool,
    /// Reserve VRAM for the built-in `DSpark` (`mtp.*`, ~`7.4 GiB`) drafter when auto-sizing
    /// hybrid `T16` GPU expert caches on the last stage (default `true`; set `false` for
    /// `--spec none` / `--spec lookup` / `--spec dfly2` to reclaim `+7.4 GiB` of VRAM).
    pub reserve_dspark_vram: bool,
    /// Extra VRAM bytes to reserve for external drafters (such as `--dfly2`) when auto-sizing
    /// hybrid `T16` GPU expert caches.
    pub extra_vram_reserve_bytes: u64,
}

impl Dsv41CudaOptions {
    /// Default options for `cfg` (`kv_nvfp4 = cfg.head_dim >= 512`, `int8_lm_head = false`,
    /// `host_embed = true`, auto hybrid `T16` offload when needed, `hybrid_prefetch = true`,
    /// `reserve_dspark_vram = true`, `extra_vram_reserve_bytes = 0`).
    #[must_use]
    pub const fn for_config(cfg: &Dsv41Config) -> Self {
        Self {
            kv_nvfp4: cfg.head_dim >= 512,
            kv_turboquant: None,
            int8_lm_head: false,
            host_embed: true,
            hybrid_moe_vram_bytes: None,
            hybrid_expert_slots: None,
            hybrid_prefetch: true,
            reserve_dspark_vram: true,
            extra_vram_reserve_bytes: 0,
        }
    }
}

#[inline]
pub(super) const fn lcfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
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
