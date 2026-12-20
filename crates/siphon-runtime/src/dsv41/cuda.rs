//! Live NVIDIA CUDA GPU backend for DeepSeek-V4.1-Flash using canonical Laminar
//! `laminar_*` kernels compiled on demand via [`KernelJitCache`] (zero handwritten `.cu` files)
//! plus minimal NVRTC elementwise/gather glue for 100% GPU-resident zero-sync execution.
//!
//! Features:
//! - Full backbone OR arbitrary pipeline-parallel stage ranges (`stage_start..stage_end`),
//!   passing `(h, pre_mix)` via [`Dsv41StageBoundary`] (compatible with CPU stages and TCP/RDMA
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

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ffi::c_void,
    fs::File,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _,
        DevicePtrMut as _, LaunchConfig, PinnedHostSlice, sys,
    },
    nvrtc::Ptx,
};
use half::bf16;
use memmap2::Mmap;
use siphon::SamplingParams;
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalMoeKind, KernelJitCache, canonical_bundle_spec_for_dsv41,
    jit::compile_cuda_source_to_cubin,
};

use crate::{
    absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_nvfp4_row, quantize_bf16_slices_to_int8_host,
    },
    dflash2_generic::{
        Dflash2DraftStep, Dflash2VerifyOutcome, verify_dflash2_greedy, verify_dflash2_stochastic,
    },
    dsv41::{
        DSparkDraftOutput, Dfly2AttentiveCorrectionConfig, Dfly2Config, Dfly2DraftOutput,
        Dfly2Drafter, Dfly2TargetLayerContext, Dfly2Weights, Dsv41CaptureOpts, Dsv41Config,
        Dsv41Dflash2Bridge, Dsv41Dfly2TargetState, Dsv41EngramTable, Dsv41ExpertWeight,
        Dsv41LayerWeights, Dsv41LinearWeight, Dsv41ModelWeights, Dsv41MtpLayerWeights,
        Dsv41ScoringFunc, Dsv41SpecMode, Dsv41SpecStats, Dsv41StageBoundary, Dsv41StageOutput,
        Dsv41StepOutput,
        cpu::{precompute_rope_inv_freq, rms_norm_f32, sigmoid_f32},
        pp_net::Dsv41Stage0Client,
        spec::{
            DSPARK_ADAPTIVE_EXTEND_PROB, DSPARK_ADAPTIVE_MAX_K, DSPARK_ADAPTIVE_STOP_PROB,
            DSparkTreeBranch, Dsv41VerifyPolicy, apply_dspark_adaptive_tile8,
            dsv41_pipespec_env_enabled, extract_high_conf_dspark_pred_b,
            predict_pipespec_next_tokens, resolve_hybrid_lookup_and_neural_with_burst,
            select_dspark_tree_branch, should_use_lookup_direct, verify_full_vocab_coupled,
            verify_relaxed_acceptance,
        },
        weights::{
            Dsv41HcWeights, Dsv41MoeWeights, SafetensorsShardIndex, TensorLoc,
            fadvise_dontneed_range, read_exact_at_file,
        },
    },
    dsv41_pack::Dsv41QuantManifest,
    engram::{EngramDiskStore, NgramHashState, load_or_build_compressed_token_map},
    gpu::{Gpu, GpuArchCaps, GraphCache, KernelArgs, capture_graph, load_module},
    host_sampling::sample_logits_host,
    jit::{ENV_JIT_DIR, JitRegistry, kernel_bundle_dir},
    nvfp4_host::bf16_bits_to_f32,
    prompt_lookup::{
        DEFAULT_TILE8_MAX_DRAFT, MAX_LOOKUP_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT,
        PROMPT_LOOKUP_BURST_MAX_DRAFT, PromptLookup, PromptLookupDraft,
    },
};

/// Opt-out environment variable controlling CUDA Graph capture & replay in [`Dsv41CudaEngine`].
///
/// Enabled by default (`1`); set `SIPHON_DSV41_CUDA_GRAPH=0` for eager A/B benchmarking.
pub const ENV_DSV41_CUDA_GRAPH: &str = "SIPHON_DSV41_CUDA_GRAPH";

/// Maximum batch/verify sequence length captured into CUDA graphs (`M = 1..=8`, matching `T_TILE=8`).
const MAX_DSV41_GRAPH_SEQ_LEN: usize = DEFAULT_TILE8_MAX_DRAFT + 1;

#[must_use]
fn dsv41_cuda_graph_env_enabled() -> bool {
    match std::env::var(ENV_DSV41_CUDA_GRAPH) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Cumulative CUDA Graph capture & replay statistics for a [`Dsv41CudaState`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dsv41CudaGraphStats {
    /// Number of distinct CUDA graphs currently cached on this state.
    pub num_graphs: usize,
    /// Total number of CUDA kernel/memcpy nodes across all currently cached graphs.
    pub total_captured_nodes: usize,
    /// Number of multi-layer / full-layer super-segment graphs currently cached.
    pub super_segment_graphs: usize,
    /// Cumulative `cuGraphLaunch` executions performed by this state.
    pub graph_launches: usize,
    /// Cumulative CUDA graph captures (cache misses) performed by this state.
    pub graph_captures: usize,
    /// Cumulative individual CUDA kernel/memcpy ops executed via `cuGraphLaunch`.
    pub nodes_replayed: usize,
}

#[inline]
fn launch_memcpy_dtod_bytes(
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41CudaOptions {
    /// Store `compress_ratio > 0` compressed KV caches in model-native block-16 NVFP4
    /// (`288 B/tok` vs `1024 B/tok` at `head_dim = 512`, `3.56x` smaller) and attend directly
    /// via `laminar_sparse_kv_attn_sink_nvfp4`.
    ///
    /// Defaults to `true` for real 512-dim models (`head_dim >= 512`) and `false` for smaller
    /// synthetic test configs unless explicitly enabled.
    pub kv_nvfp4: bool,
    /// Quantize `lm_head` (`head.weight`) to per-row symmetric INT8 at load time and execute
    /// via `laminar_gemv_int8_rowwise_f32` (`2x` smaller `lm_head` bandwidth).
    pub int8_lm_head: bool,
    /// Keep `embed.weight` (`1.32 GiB` per host at `[129280, 5120]` BF16) host-resident via
    /// zero-copy `Mmap` (or `HostVec` for in-memory weights) and gather only the `1–6` active rows
    /// (`10–60 KiB`) per step before HtoD transfer.
    ///
    /// Defaults to `true` (`~2.64 GiB` saved across 2× DGX Sparks with `< 5 µs` CPU lookup!).
    pub host_embed: bool,
}

impl Dsv41CudaOptions {
    /// Default options for `cfg` (`kv_nvfp4 = cfg.head_dim >= 512`, `int8_lm_head = false`,
    /// `host_embed = true`).
    #[must_use]
    pub const fn for_config(cfg: &Dsv41Config) -> Self {
        Self {
            kv_nvfp4: cfg.head_dim >= 512,
            int8_lm_head: false,
            host_embed: true,
        }
    }
}

#[inline]
const fn lcfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    }
}

#[inline]
fn f32_slice_to_bf16_bits(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
}

#[inline]
fn bf16_bits_slice_to_f32(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&b| bf16_bits_to_f32(b)).collect()
}

// ---------------------------------------------------------------------------
// 1. Minimal NVRTC Elementwise / Gather Glue Kernels (Zero External Headers)
// ---------------------------------------------------------------------------

const DSV41_GLUE_CUDA_SRC: &str = r#"
__device__ __forceinline__ float dsv41_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16u);
}

__device__ __forceinline__ unsigned short dsv41_f32_to_bf16(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int exp_bits = u & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        return (unsigned short)((u >> 16u) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    unsigned int lsb = (u >> 16u) & 1u;
    unsigned int rounding_bias = 0x7fffu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16u);
}

extern "C" __global__ void dsv41_bf16_to_f32_scale(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n,
    float scale
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = dsv41_bf16_to_f32(src[i]) * scale;
    }
}

extern "C" __global__ void dsv41_add_f32_bf16_to_f32(
    const float* __restrict__ a,
    const unsigned short* __restrict__ b,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + dsv41_bf16_to_f32(b[i]);
    }
}

extern "C" __global__ void dsv41_add_f32_f32_to_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

extern "C" __global__ void dsv41_fill_i32(
    int* __restrict__ dst,
    unsigned int n,
    int val
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = val;
    }
}

extern "C" __global__ void dsv41_indexer_causal_mask_f32(
    float* __restrict__ scores,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int start_pos,
    unsigned int ratio
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= comp_len_max || t >= seq_len) return;
    unsigned int comp_len_t = (start_pos + t + 1u) / ratio;
    if (j >= comp_len_t) {
        scores[(unsigned long long)t * comp_len_max + j] = __int_as_float(0xff800000);
    }
}

extern "C" __global__ void dsv41_block_max_scores_f32(
    const float* __restrict__ scores,
    float* __restrict__ block_scores,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int num_blocks,
    unsigned int block_size,
    unsigned int start_pos,
    unsigned int ratio
) {
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (b >= num_blocks || t >= seq_len) return;
    unsigned int comp_len_t = (start_pos + t + 1u) / ratio;
    float neg_inf = __int_as_float(0xff800000);
    if (comp_len_t == 0u || b * block_size >= comp_len_t) {
        block_scores[(unsigned long long)t * num_blocks + b] = neg_inf;
        return;
    }
    unsigned int last_block = (comp_len_t - 1u) / block_size;
    if (b == last_block) {
        block_scores[(unsigned long long)t * num_blocks + b] = 3.4028234e38f;
        return;
    }
    unsigned int j0 = b * block_size;
    unsigned int j1 = j0 + block_size;
    if (j1 > comp_len_t) j1 = comp_len_t;
    const float* row = scores + (unsigned long long)t * comp_len_max;
    float mx = neg_inf;
    for (unsigned int j = j0; j < j1; ++j) {
        float v = row[j];
        if (v > mx) mx = v;
    }
    block_scores[(unsigned long long)t * num_blocks + b] = mx;
}

extern "C" __global__ void dsv41_mark_selected_blocks_u8(
    const int* __restrict__ topk_blocks,
    unsigned char* __restrict__ block_mask,
    unsigned int seq_len,
    unsigned int topk_n,
    unsigned int num_blocks
) {
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (k >= topk_n || t >= seq_len) return;
    int b = topk_blocks[(unsigned long long)t * topk_n + k];
    if (b >= 0 && (unsigned int)b < num_blocks) {
        block_mask[(unsigned long long)t * num_blocks + (unsigned int)b] = 1u;
    }
}

extern "C" __global__ void dsv41_apply_block_mask_f32(
    float* __restrict__ scores,
    const unsigned char* __restrict__ block_mask,
    unsigned int seq_len,
    unsigned int comp_len_max,
    unsigned int block_size,
    unsigned int num_blocks
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= comp_len_max || t >= seq_len) return;
    unsigned int b = j / block_size;
    if (b >= num_blocks || block_mask[(unsigned long long)t * num_blocks + b] == 0u) {
        scores[(unsigned long long)t * comp_len_max + j] = __int_as_float(0xff800000);
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_bf16(
    const unsigned short* __restrict__ src,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst,
    unsigned int n_idx,
    unsigned int row_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    if (j >= row_dim || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        dst[(unsigned long long)(dst_row_offset + t) * row_dim + j] =
            src[(unsigned long long)(unsigned int)src_row * row_dim + j];
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_nvfp4(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned char* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    if (j >= half_d || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
        unsigned long long d_off = (unsigned long long)(dst_row_offset + t);
        dst_q[d_off * half_d + j] = src_q[s_off * half_d + j];
        if (j < n_blk) {
            dst_s[d_off * n_blk + j] = src_s[s_off * n_blk + j];
        }
    }
}

__device__ __forceinline__ float dsv41_fp8_e4m3_to_f32(unsigned char b) {
    unsigned int sign = (b >> 7u) & 1u;
    unsigned int exp = (b >> 3u) & 0xFu;
    unsigned int mant = b & 7u;
    float val;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float dsv41_e2m1_to_f32(unsigned int nib) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xFu];
}

extern "C" __global__ void dsv41_gather_dequant_nvfp4_i32_bf16(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst_bf16,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    unsigned int max_src_rows
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= head_dim || t >= n_idx) return;
    int src_row = indices[t];
    if (src_row < 0 || (unsigned int)src_row >= max_src_rows) return;
    unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    unsigned char qb = src_q[s_off * half_d + (j >> 1u)];
    unsigned int nib = (j & 1u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
    float sc = dsv41_fp8_e4m3_to_f32(src_s[s_off * n_blk + (j >> 4u)]);
    dst_bf16[(unsigned long long)(dst_row_offset + t) * head_dim + j] =
        dsv41_f32_to_bf16(dsv41_e2m1_to_f32(nib) * sc);
}

extern "C" __global__ void dsv41_build_swa_plus_topk_idxs_i32(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int seq_len,
    unsigned int start_pos,
    unsigned int win,
    unsigned int win_valid_max,
    unsigned int n_comp_slots,
    unsigned int comp_len
) {
    unsigned int max_k = win_valid_max + n_comp_slots;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= seq_len) return;
    unsigned int valid_t = start_pos + t + 1u;
    if (valid_t > win) valid_t = win;
    int val = -1;
    if (j < win_valid_max) {
        if (j < valid_t) val = (int)j;
    } else {
        unsigned int k = j - win_valid_max;
        int idx = topk_i32[(unsigned long long)t * n_comp_slots + k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)(win_valid_max + t * n_comp_slots + k);
        }
    }
    out_idxs[(unsigned long long)t * max_k + j] = val;
}

extern "C" __global__ void dsv41_build_dfly2_kv_idxs_i32(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int n_rows,
    unsigned int win_len,
    unsigned int n_comp_slots,
    unsigned int comp_len,
    unsigned int extra_base_valid,
    unsigned int extra_total,
    unsigned int causal_extra
) {
    unsigned int max_k = win_len + n_comp_slots + extra_total;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = blockIdx.y;
    if (j >= max_k || r >= n_rows) return;
    int val = -1;
    if (j < win_len) {
        val = (int)j;
    } else if (j < win_len + n_comp_slots) {
        unsigned int k = j - win_len;
        int idx = topk_i32[k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)j;
        }
    } else {
        unsigned int e = j - (win_len + n_comp_slots);
        unsigned int valid_e = extra_base_valid + (causal_extra ? r : 0u);
        if (e < valid_e) {
            val = (int)j;
        }
    }
    out_idxs[(unsigned long long)r * max_k + j] = val;
}

extern "C" __global__ void dsv41_init_pre_mix_f32(
    float* __restrict__ dst,
    unsigned int seq_len,
    unsigned int hc_mult
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = seq_len * hc_mult;
    if (i < total) {
        dst[i] = ((i % hc_mult) == 0u) ? 1.0f : 0.0f;
    }
}

extern "C" __global__ void dsv41_embed_gather_expand_bf16(
    const unsigned short* __restrict__ table,
    const unsigned int* __restrict__ tok_ids,
    unsigned short* __restrict__ out,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    unsigned int tok = tok_ids[t];
    unsigned short v = table[(unsigned long long)tok * dim + j];
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        out[((unsigned long long)t * hc_mult + c) * dim + j] = v;
    }
}

extern "C" __global__ void dsv41_expand_hc_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    unsigned short v = src[(unsigned long long)t * dim + j];
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        dst[((unsigned long long)t * hc_mult + c) * dim + j] = v;
    }
}

extern "C" __global__ void dsv41_stream_mean_scatter_bf16(
    const unsigned short* __restrict__ h,
    unsigned short* __restrict__ dst,
    unsigned int n_toks,
    unsigned int hc_mult,
    unsigned int dim,
    unsigned int n_targets,
    unsigned int target_idx
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= dim || t >= n_toks) return;
    float acc = 0.0f;
    for (unsigned int c = 0u; c < hc_mult; ++c) {
        acc += dsv41_bf16_to_f32(h[((unsigned long long)t * hc_mult + c) * dim + j]);
    }
    dst[((unsigned long long)t * n_targets + target_idx) * dim + j] =
        dsv41_f32_to_bf16(acc / (float)hc_mult);
}

extern "C" __global__ void dsv41_pack_grouped_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int total_stride,
    unsigned int group_offset,
    unsigned int group_len
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= group_len || t >= seq_len) return;
    dst[(unsigned long long)t * group_len + j] =
        src[(unsigned long long)t * total_stride + group_offset + j];
}

extern "C" __global__ void dsv41_unpack_grouped_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int total_stride,
    unsigned int group_offset,
    unsigned int group_len
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= group_len || t >= seq_len) return;
    dst[(unsigned long long)t * total_stride + group_offset + j] =
        src[(unsigned long long)t * group_len + j];
}

extern "C" __global__ void dsv41_write_swa_ring_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ ring,
    unsigned int start_pos,
    unsigned int n_rows,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= head_dim || t >= n_rows) return;
    unsigned int slot = (start_pos + t) % win_size;
    ring[(unsigned long long)slot * head_dim + j] =
        src[(unsigned long long)t * head_dim + j];
}

extern "C" __global__ void dsv41_copy_swa_ring_ordered_bf16(
    const unsigned short* __restrict__ ring,
    unsigned short* __restrict__ dst,
    unsigned int seq_len,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int win_len = (seq_len < win_size) ? seq_len : win_size;
    if (j >= head_dim || t >= win_len) return;
    unsigned int slot = (seq_len <= win_size) ? t : (((seq_len % win_size) + t) % win_size);
    dst[(unsigned long long)t * head_dim + j] =
        ring[(unsigned long long)slot * head_dim + j];
}

extern "C" __global__ void dsv41_fill_dense_kv_idxs(
    int* __restrict__ idxs,
    unsigned int rows,
    unsigned int max_k,
    unsigned int base_valid,
    unsigned int causal_step
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= rows) return;
    unsigned int valid_t = base_valid + (causal_step ? t : 0u);
    if (valid_t > max_k) valid_t = max_k;
    idxs[(unsigned long long)t * max_k + j] = (j < valid_t) ? (int)j : -1;
}

extern "C" __global__ void dsv41_dspark_confidence_dot(
    const unsigned short* __restrict__ x_slot,
    const unsigned short* __restrict__ m_emb,
    const float* __restrict__ proj,
    float* __restrict__ out_conf,
    unsigned int d,
    unsigned int mrank,
    unsigned int out_idx
) {
    __shared__ float s_red[256];
    unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    for (unsigned int i = tid; i < d; i += 256u) {
        acc = fmaf(dsv41_bf16_to_f32(x_slot[i]), proj[i], acc);
    }
    for (unsigned int i = tid; i < mrank; i += 256u) {
        acc = fmaf(dsv41_bf16_to_f32(m_emb[i]), proj[d + i], acc);
    }
    s_red[tid] = acc;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_conf[out_idx] = s_red[0];
    }
}

extern "C" __global__ void dsv41_dfly2_mtp_fusion_bf16(
    unsigned short* __restrict__ draft_hidden,
    const unsigned short* __restrict__ fused,
    const float* __restrict__ gate,
    const float* __restrict__ mask_gate,
    unsigned int bsz,
    unsigned int d,
    unsigned int mode
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float fv = dsv41_bf16_to_f32(fused[j]);
    if (mode == 0u) {
        float v = dsv41_bf16_to_f32(draft_hidden[j]) + gate[j] * fv;
        draft_hidden[j] = dsv41_f32_to_bf16(v);
    } else if (mode == 1u && bsz > 1u) {
        float v = dsv41_bf16_to_f32(draft_hidden[(unsigned long long)d + j]) + gate[j] * fv;
        draft_hidden[(unsigned long long)d + j] = dsv41_f32_to_bf16(v);
    } else if (mode == 2u) {
        float v0 = dsv41_bf16_to_f32(draft_hidden[j]) + gate[j] * fv;
        draft_hidden[j] = dsv41_f32_to_bf16(v0);
        if (mask_gate != 0) {
            float mg = mask_gate[j] * fv;
            for (unsigned int s = 1u; s < bsz; ++s) {
                unsigned long long idx = (unsigned long long)s * d + j;
                draft_hidden[idx] = dsv41_f32_to_bf16(dsv41_bf16_to_f32(draft_hidden[idx]) + mg);
            }
        }
    }
}

extern "C" __global__ void dsv41_dfly2_gated_block_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ block_keys,
    const float* __restrict__ block_sink,
    const float* __restrict__ rel_bias,
    const unsigned short* __restrict__ gate_lin,
    const float* __restrict__ gate_bias,
    unsigned short* __restrict__ read_inout,
    unsigned int nh,
    unsigned int hd,
    unsigned int n_bk,
    unsigned int slot_s,
    unsigned int max_slots,
    float scale
) {
    unsigned int h = blockIdx.x;
    if (h >= nh) return;
    unsigned int tid = threadIdx.x;
    __shared__ float s_red[256];
    __shared__ float s_weights[32];
    __shared__ float s_inv;
    __shared__ float s_gval;

    const unsigned short* qh = q + (unsigned long long)h * hd;
    unsigned int nb = (n_bk <= 32u) ? n_bk : 32u;
    for (unsigned int k = 0u; k < nb; ++k) {
        const unsigned short* bk = block_keys + (unsigned long long)k * hd;
        float dot = 0.0f;
        for (unsigned int j = tid; j < hd; j += 256u) {
            dot = fmaf(dsv41_bf16_to_f32(qh[j]), dsv41_bf16_to_f32(bk[j]), dot);
        }
        s_red[tid] = dot;
        __syncthreads();
        for (unsigned int off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                s_red[tid] += s_red[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            unsigned int back = slot_s - k;
            s_weights[k] = s_red[0] * scale + rel_bias[(unsigned long long)h * max_slots + back];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sink = block_sink[h];
        float max_sc = sink;
        for (unsigned int k = 0u; k < nb; ++k) {
            if (s_weights[k] > max_sc) max_sc = s_weights[k];
        }
        float sum_exp = expf(sink - max_sc);
        for (unsigned int k = 0u; k < nb; ++k) {
            float wt = expf(s_weights[k] - max_sc);
            s_weights[k] = wt;
            sum_exp += wt;
        }
        s_inv = 1.0f / sum_exp;
        float gl = dsv41_bf16_to_f32(gate_lin[h]);
        s_gval = tanhf(gl + gate_bias[(unsigned long long)h * max_slots + slot_s]);
    }
    __syncthreads();

    unsigned short* dst = read_inout + (unsigned long long)h * hd;
    float factor = s_inv * s_gval;
    for (unsigned int j = tid; j < hd; j += 256u) {
        float bread = 0.0f;
        for (unsigned int k = 0u; k < nb; ++k) {
            bread = fmaf(s_weights[k], dsv41_bf16_to_f32(block_keys[(unsigned long long)k * hd + j]), bread);
        }
        float cur = dsv41_bf16_to_f32(dst[j]);
        dst[j] = dsv41_f32_to_bf16(cur + bread * factor);
    }
}

extern "C" __global__ void dsv41_write_swa_ring_pos_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ ring,
    unsigned short* __restrict__ undo_dst,
    const unsigned int* __restrict__ pos_ids,
    unsigned int seq_len,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= head_dim) return;
    for (unsigned int t = 0u; t < seq_len; ++t) {
        unsigned int slot = pos_ids[t] % win_size;
        unsigned long long r_idx = (unsigned long long)slot * head_dim + j;
        if (undo_dst != 0) {
            undo_dst[(unsigned long long)t * head_dim + j] = ring[r_idx];
        }
        ring[r_idx] = src[(unsigned long long)t * head_dim + j];
    }
}

extern "C" __global__ void dsv41_write_swa_ring_one_pos_bf16(
    const unsigned short* __restrict__ src_row,
    unsigned short* __restrict__ ring,
    const unsigned int* __restrict__ pos_id_ptr,
    unsigned int win_size,
    unsigned int head_dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= head_dim) return;
    unsigned int slot = (*pos_id_ptr) % win_size;
    ring[(unsigned long long)slot * head_dim + j] = src_row[j];
}

extern "C" __global__ void dsv41_build_swa_plus_topk_idxs_i32_devlen(
    const int* __restrict__ topk_i32,
    int* __restrict__ out_idxs,
    unsigned int seq_len,
    unsigned int win_valid_max,
    unsigned int n_comp_slots,
    const unsigned int* __restrict__ comp_len_ptr
) {
    unsigned int max_k = win_valid_max + n_comp_slots;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= max_k || t >= seq_len) return;
    unsigned int comp_len = *comp_len_ptr;
    int val = -1;
    if (j < win_valid_max) {
        val = (int)j;
    } else {
        unsigned int k = j - win_valid_max;
        int idx = topk_i32[(unsigned long long)t * n_comp_slots + k];
        if (idx >= 0 && (unsigned int)idx < comp_len) {
            val = (int)(win_valid_max + t * n_comp_slots + k);
        }
    }
    out_idxs[(unsigned long long)t * max_k + j] = val;
}

extern "C" __global__ void dsv41_gather_rows_i32_bf16_devlen(
    const unsigned short* __restrict__ src,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst,
    unsigned int n_idx,
    unsigned int row_dim,
    unsigned int dst_row_offset,
    const unsigned int* __restrict__ max_src_rows_ptr
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    if (j >= row_dim || t >= n_idx) return;
    unsigned int max_src_rows = *max_src_rows_ptr;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        dst[(unsigned long long)(dst_row_offset + t) * row_dim + j] =
            src[(unsigned long long)(unsigned int)src_row * row_dim + j];
    }
}

extern "C" __global__ void dsv41_gather_rows_i32_nvfp4_devlen(
    const unsigned char* __restrict__ src_q,
    const unsigned char* __restrict__ src_s,
    const int* __restrict__ indices,
    unsigned char* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    unsigned int n_idx,
    unsigned int head_dim,
    unsigned int dst_row_offset,
    const unsigned int* __restrict__ max_src_rows_ptr
) {
    unsigned int j = blockIdx.y * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.x;
    unsigned int half_d = head_dim >> 1u;
    unsigned int n_blk = head_dim >> 4u;
    if (j >= half_d || t >= n_idx) return;
    unsigned int max_src_rows = *max_src_rows_ptr;
    int src_row = indices[t];
    if (src_row >= 0 && (unsigned int)src_row < max_src_rows) {
        unsigned long long s_off = (unsigned long long)(unsigned int)src_row;
        unsigned long long d_off = (unsigned long long)(dst_row_offset + t);
        dst_q[d_off * half_d + j] = src_q[s_off * half_d + j];
        if (j < n_blk) {
            dst_s[d_off * n_blk + j] = src_s[s_off * n_blk + j];
        }
    }
}

extern "C" __global__ void dsv41_fill_pos_ids_u32(
    unsigned int* __restrict__ dst,
    unsigned int start_pos,
    unsigned int seq_len
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < seq_len) {
        dst[i] = start_pos + i;
    }
}

extern "C" __global__ void dsv41_set_u32(
    unsigned int* __restrict__ dst,
    unsigned int val
) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *dst = val;
    }
}

extern "C" __global__ void dsv41_top1_softmax_prob_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_prob,
    unsigned int vocab,
    unsigned int out_idx
) {
    __shared__ float s_red[256];
    unsigned int tid = threadIdx.x;
    float mx = -3.402823466e38f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > mx) mx = v;
    }
    s_red[tid] = mx;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off && s_red[tid + off] > s_red[tid]) {
            s_red[tid] = s_red[tid + off];
        }
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads();
    float sum_e = 0.0f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        sum_e += expf(logits[i] - row_max);
    }
    s_red[tid] = sum_e;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_prob[out_idx] = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    }
}

extern "C" __global__ void dsv41_top2_softmax_probs_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_top1_prob,
    unsigned int* __restrict__ out_top2_tok,
    float* __restrict__ out_top2_prob,
    unsigned int vocab,
    unsigned int out_idx
) {
    __shared__ float s_v1[256];
    __shared__ unsigned int s_i1[256];
    __shared__ float s_v2[256];
    __shared__ unsigned int s_i2[256];
    __shared__ float s_sum[256];

    unsigned int tid = threadIdx.x;
    float v1 = -3.402823466e38f;
    unsigned int i1 = 0u;
    float v2 = -3.402823466e38f;
    unsigned int i2 = 0u;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > v1 || (v == v1 && i < i1)) {
            v2 = v1;
            i2 = i1;
            v1 = v;
            i1 = i;
        } else if (v > v2 || (v == v2 && i < i2)) {
            v2 = v;
            i2 = i;
        }
    }
    s_v1[tid] = v1;
    s_i1[tid] = i1;
    s_v2[tid] = v2;
    s_i2[tid] = i2;
    __syncthreads();

    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float av1 = s_v1[tid];
            unsigned int ai1 = s_i1[tid];
            float av2 = s_v2[tid];
            unsigned int ai2 = s_i2[tid];
            float bv1 = s_v1[tid + off];
            unsigned int bi1 = s_i1[tid + off];
            float bv2 = s_v2[tid + off];
            unsigned int bi2 = s_i2[tid + off];
            float nv1, nv2;
            unsigned int ni1, ni2;
            if (bv1 > av1 || (bv1 == av1 && bi1 < ai1)) {
                nv1 = bv1;
                ni1 = bi1;
                if (av1 > bv2 || (av1 == bv2 && ai1 < bi2)) {
                    nv2 = av1;
                    ni2 = ai1;
                } else {
                    nv2 = bv2;
                    ni2 = bi2;
                }
            } else {
                nv1 = av1;
                ni1 = ai1;
                if (bv1 > av2 || (bv1 == av2 && bi1 < ai2)) {
                    nv2 = bv1;
                    ni2 = bi1;
                } else {
                    nv2 = av2;
                    ni2 = ai2;
                }
            }
            s_v1[tid] = nv1;
            s_i1[tid] = ni1;
            s_v2[tid] = nv2;
            s_i2[tid] = ni2;
        }
        __syncthreads();
    }

    float row_max = s_v1[0];
    float row_second = s_v2[0];
    unsigned int second_id = s_i2[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (unsigned int i = tid; i < vocab; i += 256u) {
        sum_e += expf(logits[i] - row_max);
    }
    s_sum[tid] = sum_e;
    __syncthreads();
    for (unsigned int off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float inv = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
        out_top1_prob[out_idx] = inv;
        out_top2_tok[out_idx] = second_id;
        out_top2_prob[out_idx] = (vocab > 1u) ? (expf(row_second - row_max) * inv) : 0.0f;
    }
}

__device__ __forceinline__ float dsv41_f16_to_f32(unsigned short h) {
    unsigned int s = ((unsigned int)(h & 0x8000u)) << 16u;
    unsigned int e = (h >> 10u) & 0x1Fu;
    unsigned int m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float v = ldexpf((float)m, -24);
        return s ? -v : v;
    }
    if (e == 31u) {
        return __uint_as_float(s | 0x7F800000u | (m << 13u));
    }
    return __uint_as_float(s | ((e + 112u) << 23u) | (m << 13u));
}

extern "C" __global__ void dsv41_dequant_absvq8d_to_bf16(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const unsigned char* __restrict__ cb_u8,
    const unsigned int* __restrict__ expert_map,
    unsigned short* __restrict__ dst_bf16,
    unsigned int ce,
    unsigned int out_dim,
    unsigned int in_dim,
    unsigned int group_shift,
    unsigned int is_16
) {
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane = tid & 31u;
    unsigned int n_chunks_row = in_dim >> 8u;
    unsigned long long total_chunks = (unsigned long long)ce * out_dim * n_chunks_row;
    unsigned long long chunk_id = (unsigned long long)blockIdx.x * 4ull + warp_id;
    if (chunk_id >= total_chunks || n_chunks_row == 0u) return;

    unsigned int sub_row = (unsigned int)(chunk_id / n_chunks_row);
    unsigned int ch = (unsigned int)(chunk_id % n_chunks_row);
    unsigned int sub_e = sub_row / out_dim;
    unsigned int r = sub_row % out_dim;
    unsigned int dst_e = (expert_map != 0) ? expert_map[sub_e] : sub_e;
    unsigned int c0 = (ch << 8u) + (lane << 3u);

    unsigned int idx, sgn;
    if (is_16) {
        const unsigned char* ch_q = codes + chunk_id * 48ull;
        unsigned char nb = ch_q[lane >> 1u];
        idx = (lane & 1u) ? ((nb >> 4u) & 0xFu) : (nb & 0xFu);
        sgn = ch_q[16u + lane];
    } else {
        const unsigned char* ch_q = codes + chunk_id * 64ull;
        idx = ch_q[lane * 2u];
        sgn = ch_q[lane * 2u + 1u];
    }

    unsigned int s_stride = in_dim >> group_shift;
    float sc64 = dsv41_f16_to_f32(scales[(unsigned long long)sub_row * s_stride + (c0 >> group_shift)]) * 0.015625f;
    const unsigned char* cp = cb_u8 + idx * 8u;
    float v0 = ((sgn & 1u) ? -1.0f : 1.0f) * (float)cp[0] * sc64;
    float v1 = ((sgn & 2u) ? -1.0f : 1.0f) * (float)cp[1] * sc64;
    float v2 = ((sgn & 4u) ? -1.0f : 1.0f) * (float)cp[2] * sc64;
    float v3 = ((sgn & 8u) ? -1.0f : 1.0f) * (float)cp[3] * sc64;
    float v4 = ((sgn & 16u) ? -1.0f : 1.0f) * (float)cp[4] * sc64;
    float v5 = ((sgn & 32u) ? -1.0f : 1.0f) * (float)cp[5] * sc64;
    float v6 = ((sgn & 64u) ? -1.0f : 1.0f) * (float)cp[6] * sc64;
    float v7 = ((sgn & 128u) ? -1.0f : 1.0f) * (float)cp[7] * sc64;

    { float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }
    { float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }
    { float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }
    { float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }
    #pragma unroll
    for (unsigned int bit = 1u; bit <= 16u; bit <<= 1u) {
        bool lower = ((lane & bit) == 0u);
        float o0 = __shfl_xor_sync(0xffffffffu, v0, (int)bit); v0 = lower ? (v0 + o0) : (o0 - v0);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, (int)bit); v1 = lower ? (v1 + o1) : (o1 - v1);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, (int)bit); v2 = lower ? (v2 + o2) : (o2 - v2);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, (int)bit); v3 = lower ? (v3 + o3) : (o3 - v3);
        float o4 = __shfl_xor_sync(0xffffffffu, v4, (int)bit); v4 = lower ? (v4 + o4) : (o4 - v4);
        float o5 = __shfl_xor_sync(0xffffffffu, v5, (int)bit); v5 = lower ? (v5 + o5) : (o5 - v5);
        float o6 = __shfl_xor_sync(0xffffffffu, v6, (int)bit); v6 = lower ? (v6 + o6) : (o6 - v6);
        float o7 = __shfl_xor_sync(0xffffffffu, v7, (int)bit); v7 = lower ? (v7 + o7) : (o7 - v7);
    }

    unsigned long long dst_off = ((unsigned long long)dst_e * out_dim + r) * in_dim + c0;
    dst_bf16[dst_off + 0u] = dsv41_f32_to_bf16(v0 * 0.0625f);
    dst_bf16[dst_off + 1u] = dsv41_f32_to_bf16(v1 * 0.0625f);
    dst_bf16[dst_off + 2u] = dsv41_f32_to_bf16(v2 * 0.0625f);
    dst_bf16[dst_off + 3u] = dsv41_f32_to_bf16(v3 * 0.0625f);
    dst_bf16[dst_off + 4u] = dsv41_f32_to_bf16(v4 * 0.0625f);
    dst_bf16[dst_off + 5u] = dsv41_f32_to_bf16(v5 * 0.0625f);
    dst_bf16[dst_off + 6u] = dsv41_f32_to_bf16(v6 * 0.0625f);
    dst_bf16[dst_off + 7u] = dsv41_f32_to_bf16(v7 * 0.0625f);
}
"#;

struct Dsv41CudaGlueKernels {
    bf16_to_f32_scale: CudaFunction,
    add_f32_bf16_to_f32: CudaFunction,
    add_f32_f32_to_f32: CudaFunction,
    fill_i32: CudaFunction,
    indexer_causal_mask_f32: CudaFunction,
    block_max_scores_f32: CudaFunction,
    mark_selected_blocks_u8: CudaFunction,
    apply_block_mask_f32: CudaFunction,
    gather_rows_i32_bf16: CudaFunction,
    gather_rows_i32_nvfp4: CudaFunction,
    gather_dequant_nvfp4_i32_bf16: CudaFunction,
    build_swa_plus_topk_idxs_i32: CudaFunction,
    build_dfly2_kv_idxs_i32: CudaFunction,
    init_pre_mix_f32: CudaFunction,
    embed_gather_expand_bf16: CudaFunction,
    expand_hc_bf16: CudaFunction,
    stream_mean_scatter_bf16: CudaFunction,
    pack_grouped_bf16: CudaFunction,
    unpack_grouped_bf16: CudaFunction,
    write_swa_ring_bf16: CudaFunction,
    write_swa_ring_pos_bf16: CudaFunction,
    write_swa_ring_one_pos_bf16: CudaFunction,
    copy_swa_ring_ordered_bf16: CudaFunction,
    fill_dense_kv_idxs: CudaFunction,
    dspark_confidence_dot: CudaFunction,
    top2_softmax_probs_f32: CudaFunction,
    dfly2_mtp_fusion_bf16: CudaFunction,
    dfly2_gated_block_attn_bf16: CudaFunction,
    build_swa_plus_topk_idxs_i32_devlen: CudaFunction,
    gather_rows_i32_bf16_devlen: CudaFunction,
    gather_rows_i32_nvfp4_devlen: CudaFunction,
    fill_pos_ids_u32: CudaFunction,
    set_u32: CudaFunction,
    dequant_absvq8d_to_bf16: CudaFunction,
    _module: Arc<CudaModule>,
}

impl Dsv41CudaGlueKernels {
    fn compile_and_load_on(ctx: &Arc<CudaContext>) -> Result<Self> {
        let ptx = cudarc::nvrtc::compile_ptx(DSV41_GLUE_CUDA_SRC)
            .context("compiling DeepSeek-V4.1 NVRTC elementwise/gather glue PTX")?;
        let module = ctx
            .load_module(ptx)
            .context("loading DeepSeek-V4.1 glue CUDA module")?;
        Self::from_module(module)
    }

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let req = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading DeepSeek-V4.1 glue kernel `{name}`"))
        };
        Ok(Self {
            bf16_to_f32_scale: req("dsv41_bf16_to_f32_scale")?,
            add_f32_bf16_to_f32: req("dsv41_add_f32_bf16_to_f32")?,
            add_f32_f32_to_f32: req("dsv41_add_f32_f32_to_f32")?,
            fill_i32: req("dsv41_fill_i32")?,
            indexer_causal_mask_f32: req("dsv41_indexer_causal_mask_f32")?,
            block_max_scores_f32: req("dsv41_block_max_scores_f32")?,
            mark_selected_blocks_u8: req("dsv41_mark_selected_blocks_u8")?,
            apply_block_mask_f32: req("dsv41_apply_block_mask_f32")?,
            gather_rows_i32_bf16: req("dsv41_gather_rows_i32_bf16")?,
            gather_rows_i32_nvfp4: req("dsv41_gather_rows_i32_nvfp4")?,
            gather_dequant_nvfp4_i32_bf16: req("dsv41_gather_dequant_nvfp4_i32_bf16")?,
            build_swa_plus_topk_idxs_i32: req("dsv41_build_swa_plus_topk_idxs_i32")?,
            build_dfly2_kv_idxs_i32: req("dsv41_build_dfly2_kv_idxs_i32")?,
            init_pre_mix_f32: req("dsv41_init_pre_mix_f32")?,
            embed_gather_expand_bf16: req("dsv41_embed_gather_expand_bf16")?,
            expand_hc_bf16: req("dsv41_expand_hc_bf16")?,
            stream_mean_scatter_bf16: req("dsv41_stream_mean_scatter_bf16")?,
            pack_grouped_bf16: req("dsv41_pack_grouped_bf16")?,
            unpack_grouped_bf16: req("dsv41_unpack_grouped_bf16")?,
            write_swa_ring_bf16: req("dsv41_write_swa_ring_bf16")?,
            write_swa_ring_pos_bf16: req("dsv41_write_swa_ring_pos_bf16")?,
            write_swa_ring_one_pos_bf16: req("dsv41_write_swa_ring_one_pos_bf16")?,
            copy_swa_ring_ordered_bf16: req("dsv41_copy_swa_ring_ordered_bf16")?,
            fill_dense_kv_idxs: req("dsv41_fill_dense_kv_idxs")?,
            dspark_confidence_dot: req("dsv41_dspark_confidence_dot")?,
            top2_softmax_probs_f32: req("dsv41_top2_softmax_probs_f32")?,
            dfly2_mtp_fusion_bf16: req("dsv41_dfly2_mtp_fusion_bf16")?,
            dfly2_gated_block_attn_bf16: req("dsv41_dfly2_gated_block_attn_bf16")?,
            build_swa_plus_topk_idxs_i32_devlen: req("dsv41_build_swa_plus_topk_idxs_i32_devlen")?,
            gather_rows_i32_bf16_devlen: req("dsv41_gather_rows_i32_bf16_devlen")?,
            gather_rows_i32_nvfp4_devlen: req("dsv41_gather_rows_i32_nvfp4_devlen")?,
            fill_pos_ids_u32: req("dsv41_fill_pos_ids_u32")?,
            set_u32: req("dsv41_set_u32")?,
            dequant_absvq8d_to_bf16: req("dsv41_dequant_absvq8d_to_bf16")?,
            _module: module,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Canonical Laminar CUDA Kernel Bindings
// ---------------------------------------------------------------------------

/// Pre-allocated GPU scratch buffers for unique-expert CSR grouping + hoisted FWHT (`M > 1`).
struct GpuMoeCsrScratch {
    unique_expert_ids: CudaSlice<u32>,
    csr_offsets: CudaSlice<u32>,
    sorted_tok_slot: CudaSlice<u32>,
    num_unique_out: CudaSlice<u32>,
    x_rot_bf16: CudaSlice<u16>,
    eh_rot_bf16: CudaSlice<u16>,
}

impl GpuMoeCsrScratch {
    fn new(
        stream: &Arc<CudaStream>,
        cap_seq: usize,
        max_topk: usize,
        d: usize,
        inter: usize,
    ) -> Result<Self> {
        let cap_slots = (cap_seq * max_topk).max(1);
        Ok(Self {
            unique_expert_ids: stream.alloc_zeros::<u32>(cap_slots)?,
            csr_offsets: stream.alloc_zeros::<u32>(cap_slots + 1)?,
            sorted_tok_slot: stream.alloc_zeros::<u32>(cap_slots)?,
            num_unique_out: stream.alloc_zeros::<u32>(1)?,
            x_rot_bf16: stream.alloc_zeros::<u16>((cap_seq * d).max(1))?,
            eh_rot_bf16: stream.alloc_zeros::<u16>((cap_slots * inter).max(1))?,
        })
    }

    fn gpu_bytes(&self) -> u64 {
        ((self.unique_expert_ids.len()
            + self.csr_offsets.len()
            + self.sorted_tok_slot.len()
            + self.num_unique_out.len())
            * size_of::<u32>()
            + (self.x_rot_bf16.len() + self.eh_rot_bf16.len()) * size_of::<u16>()) as u64
    }
}

/// Loaded canonical Laminar `laminar_*` CUDA functions for DeepSeek-V4.1-Flash.
pub struct Dsv41CudaKernels {
    pub rmsnorm_bf16: CudaFunction,
    pub gemm_bf16: CudaFunction,
    pub gemm_bf16_small_n: CudaFunction,
    pub gemm_fp8_b32_ue8m0_bf16: CudaFunction,
    pub gemv_int8_rowwise_f32: CudaFunction,
    pub add_inplace_bf16: CudaFunction,
    pub swiglu_bf16: CudaFunction,
    pub argmax_f32: CudaFunction,
    pub topk_f32_i32: CudaFunction,
    pub quant_pack_nvfp4_b16_bf16: CudaFunction,
    pub mhc_sinkhorn_f32: CudaFunction,
    pub mhc_pre_bf16: CudaFunction,
    pub mhc_post_bf16: CudaFunction,
    pub gated_stream_inject_bf16: CudaFunction,
    pub rope_interleaved_partial_bf16: CudaFunction,
    pub sparse_kv_attn_sink_bf16: CudaFunction,
    pub sparse_kv_attn_sink_nvfp4: CudaFunction,
    pub indexer_score_bf16: CudaFunction,
    pub moe_router_group_topk: CudaFunction,
    pub moe_csr_group_u32: Option<CudaFunction>,
    pub clipped_swiglu_bf16: CudaFunction,
    pub fwht256_bf16_to_f32: Option<CudaFunction>,
    pub fwht256_bf16: Option<CudaFunction>,
    pub moe_absvq4d256_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4d256_w2_combine: Option<CudaFunction>,
    pub moe_absvq4d256_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq4d256_w2_combine_csr: Option<CudaFunction>,
    pub moe_absvq4096_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4096_w2_combine: Option<CudaFunction>,
    pub moe_absvq4096_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq4096_w2_combine_csr: Option<CudaFunction>,
    pub moe_mxfp4_gate_up_swiglu: Option<CudaFunction>,
    pub moe_mxfp4_w2_combine: Option<CudaFunction>,
    pub moe_mxfp4_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_mxfp4_w2_combine_csr: Option<CudaFunction>,
    pub moe_nvfp4_pe_gate_up_swiglu: Option<CudaFunction>,
    pub moe_nvfp4_pe_w2_combine: Option<CudaFunction>,
    pub moe_nvfp4_pe_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_nvfp4_pe_w2_combine_csr: Option<CudaFunction>,
    pub moe_bf16_gate_up_swiglu: Option<CudaFunction>,
    pub moe_bf16_down_combine: Option<CudaFunction>,
    glue: Arc<Dsv41CudaGlueKernels>,
    _module: Arc<CudaModule>,
    _override_modules: Vec<Arc<CudaModule>>,
}

fn load_canonical_module_from_cache(
    ctx: &Arc<CudaContext>,
    cache: &KernelJitCache,
    arch_caps: &GpuArchCaps,
    bundle_spec: &CanonicalBundleSpec,
) -> Result<Arc<CudaModule>> {
    let target = arch_caps.to_engine_target();
    let stem = "laminar_dsv41";
    let artifact = cache
        .compile_canonical_cuda_bundle(&target, stem, bundle_spec)
        .context("compiling canonical DeepSeek-V4.1 CUDA kernel bundle")?;
    let cubin_bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
        format!(
            "reading compiled canonical cubin {}",
            artifact.artifact_path.display()
        )
    })?;
    load_module(ctx, stem, &cubin_bytes)
}

impl Dsv41CudaKernels {
    /// Compiles (or hits disk cache for) the exact minimal canonical CUDA bundle for
    /// `bundle_spec` via [`KernelJitCache`] (or `SIPHON_JIT_DIR` / `--kernels` if set) and binds
    /// all `laminar_*` entry points.
    pub fn compile_and_load(gpu: &Gpu, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        Self::compile_and_load_with_dir(gpu.context(), &gpu.arch_caps(), bundle_spec, None, None)
    }

    /// Loads or hot-reloads canonical Laminar `laminar_*` kernels via `cuModuleLoadData`.
    ///
    /// - When `jit_dir` is `Some(path)`: supports a direct `.cubin`/`.ptx`/`.cu` file, a flat
    ///   override directory (`manifest.json`, `laminar_dsv41.{cubin,ptx,cu}`, and/or per-function
    ///   `<laminar_fn>.{cubin,ptx,cu}` overrides), or a `KernelJitCache` root directory.
    /// - When `jit_dir` is `None`: honors `--kernels` / `SIPHON_JIT_DIR` if set, otherwise reads
    ///   fresh from [`KernelJitCache::default_root()`] (picking up updated `.cubin` files on disk!).
    /// - Reuses `reuse_glue` whenever no `dsv41_glue` override is present so hot-reload avoids
    ///   recompiling glue PTX (`< 15 ms` total reload!).
    fn compile_and_load_with_dir(
        ctx: &Arc<CudaContext>,
        arch_caps: &GpuArchCaps,
        bundle_spec: &CanonicalBundleSpec,
        jit_dir: Option<&Path>,
        reuse_glue: Option<&Arc<Dsv41CudaGlueKernels>>,
    ) -> Result<Self> {
        let stem = "laminar_dsv41";
        let target = arch_caps.to_engine_target();
        let effective_dir: Option<PathBuf> = jit_dir
            .map(Path::to_path_buf)
            .or_else(kernel_bundle_dir)
            .or_else(|| {
                std::env::var(ENV_JIT_DIR)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });

        let (module, registry) = if let Some(ref path) = effective_dir {
            if path.is_file() {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or_default();
                let loaded = if ext.eq_ignore_ascii_case("cubin") {
                    let bytes = std::fs::read(path)
                        .with_context(|| format!("reading hot-reload cubin {}", path.display()))?;
                    load_module(ctx, stem, &bytes)?
                } else if ext.eq_ignore_ascii_case("ptx") {
                    let text = std::fs::read_to_string(path)
                        .with_context(|| format!("reading hot-reload PTX {}", path.display()))?;
                    ctx.load_module(Ptx::from_src(text))
                        .with_context(|| format!("loading hot-reload PTX {}", path.display()))?
                } else if ext.eq_ignore_ascii_case("cu") {
                    let cubin = compile_cuda_source_to_cubin(path, &target)?;
                    load_module(ctx, stem, &cubin)?
                } else {
                    bail!(
                        "unsupported hot-reload kernel file {} (expected .cubin, .ptx, or .cu)",
                        path.display()
                    );
                };
                (loaded, None)
            } else {
                ensure!(
                    path.is_dir(),
                    "hot-reload kernel directory {} does not exist or is not a directory",
                    path.display()
                );
                let reg = JitRegistry::from_dir(path, &arch_caps.arch_name(), Vec::new())?;
                let loaded = if let Some(m) = reg.load_module_override(ctx, stem)? {
                    m
                } else if path.join(format!("{stem}.cu")).is_file() {
                    let cu_path = path.join(format!("{stem}.cu"));
                    let cubin = compile_cuda_source_to_cubin(&cu_path, &target)?;
                    load_module(ctx, stem, &cubin)?
                } else if path.join(target.cache_key()).is_dir() {
                    let custom_cache = KernelJitCache::new(path);
                    load_canonical_module_from_cache(ctx, &custom_cache, arch_caps, bundle_spec)?
                } else {
                    let default_cache = KernelJitCache::default_root();
                    load_canonical_module_from_cache(ctx, &default_cache, arch_caps, bundle_spec)?
                };
                (loaded, Some(reg))
            }
        } else {
            let cache = KernelJitCache::default_root();
            let loaded = load_canonical_module_from_cache(ctx, &cache, arch_caps, bundle_spec)?;
            (loaded, None)
        };

        let glue = if let Some(ref reg) = registry
            && let Some(glue_mod) = reg.load_module_override(ctx, "dsv41_glue")?
        {
            Arc::new(Dsv41CudaGlueKernels::from_module(glue_mod)?)
        } else if let Some(existing) = reuse_glue {
            Arc::clone(existing)
        } else {
            Arc::new(Dsv41CudaGlueKernels::compile_and_load_on(ctx)?)
        };

        Self::load(ctx, module, registry.as_ref(), glue, bundle_spec)
    }

    fn load(
        ctx: &Arc<CudaContext>,
        module: Arc<CudaModule>,
        registry: Option<&JitRegistry>,
        glue: Arc<Dsv41CudaGlueKernels>,
        bundle_spec: &CanonicalBundleSpec,
    ) -> Result<Self> {
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let req = |name: &str| -> Result<CudaFunction> {
            if let Some(reg) = registry
                && let Some(func) = reg.load_function_override(ctx, name)?
            {
                return Ok(func);
            }
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA kernel `{name}`"))
        };
        let opt = |name: &str| -> Result<Option<CudaFunction>> {
            if selected.contains(name) {
                Ok(Some(req(name)?))
            } else {
                Ok(None)
            }
        };
        let loaded = Self {
            rmsnorm_bf16: req("laminar_rmsnorm_bf16")?,
            gemm_bf16: req("laminar_gemm_bf16")?,
            gemm_bf16_small_n: req("laminar_gemm_bf16_small_n")?,
            gemm_fp8_b32_ue8m0_bf16: req("laminar_gemm_fp8_b32_ue8m0_bf16")?,
            gemv_int8_rowwise_f32: req("laminar_gemv_int8_rowwise_f32")?,
            add_inplace_bf16: req("laminar_add_inplace_bf16")?,
            swiglu_bf16: req("laminar_swiglu_bf16")?,
            argmax_f32: req("laminar_argmax_f32")?,
            topk_f32_i32: req("laminar_topk_f32_i32")?,
            quant_pack_nvfp4_b16_bf16: req("laminar_quant_pack_nvfp4_b16_bf16")?,
            mhc_sinkhorn_f32: req("laminar_mhc_sinkhorn_f32")?,
            mhc_pre_bf16: req("laminar_mhc_pre_bf16")?,
            mhc_post_bf16: req("laminar_mhc_post_bf16")?,
            gated_stream_inject_bf16: req("laminar_gated_stream_inject_bf16")?,
            rope_interleaved_partial_bf16: req("laminar_rope_interleaved_partial_bf16")?,
            sparse_kv_attn_sink_bf16: req("laminar_sparse_kv_attn_sink_bf16")?,
            sparse_kv_attn_sink_nvfp4: req("laminar_sparse_kv_attn_sink_nvfp4")?,
            indexer_score_bf16: req("laminar_indexer_score_bf16")?,
            moe_router_group_topk: req("laminar_moe_router_group_topk")?,
            moe_csr_group_u32: opt("laminar_moe_csr_group_u32")?,
            clipped_swiglu_bf16: req("laminar_clipped_swiglu_bf16")?,
            fwht256_bf16_to_f32: opt("laminar_fwht256_bf16_to_f32")?,
            fwht256_bf16: opt("laminar_fwht256_bf16")?,
            moe_absvq4d256_gate_up_swiglu: opt("laminar_moe_absvq4d256_gate_up_swiglu")?,
            moe_absvq4d256_w2_combine: opt("laminar_moe_absvq4d256_w2_combine")?,
            moe_absvq4d256_gate_up_swiglu_csr: opt("laminar_moe_absvq4d256_gate_up_swiglu_csr")?,
            moe_absvq4d256_w2_combine_csr: opt("laminar_moe_absvq4d256_w2_combine_csr")?,
            moe_absvq4096_gate_up_swiglu: opt("laminar_moe_absvq4096_gate_up_swiglu")?,
            moe_absvq4096_w2_combine: opt("laminar_moe_absvq4096_w2_combine")?,
            moe_absvq4096_gate_up_swiglu_csr: opt("laminar_moe_absvq4096_gate_up_swiglu_csr")?,
            moe_absvq4096_w2_combine_csr: opt("laminar_moe_absvq4096_w2_combine_csr")?,
            moe_mxfp4_gate_up_swiglu: opt("laminar_moe_mxfp4_gate_up_swiglu")?,
            moe_mxfp4_w2_combine: opt("laminar_moe_mxfp4_w2_combine")?,
            moe_mxfp4_gate_up_swiglu_csr: opt("laminar_moe_mxfp4_gate_up_swiglu_csr")?,
            moe_mxfp4_w2_combine_csr: opt("laminar_moe_mxfp4_w2_combine_csr")?,
            moe_nvfp4_pe_gate_up_swiglu: opt("laminar_moe_nvfp4_pe_gate_up_swiglu")?,
            moe_nvfp4_pe_w2_combine: opt("laminar_moe_nvfp4_pe_w2_combine")?,
            moe_nvfp4_pe_gate_up_swiglu_csr: opt("laminar_moe_nvfp4_pe_gate_up_swiglu_csr")?,
            moe_nvfp4_pe_w2_combine_csr: opt("laminar_moe_nvfp4_pe_w2_combine_csr")?,
            moe_bf16_gate_up_swiglu: opt("laminar_moe_bf16_gate_up_swiglu")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            glue,
            _module: module,
            _override_modules: registry.map_or_else(Vec::new, JitRegistry::cached_override_modules),
        };
        Ok(loaded)
    }

    const fn supports_expert(&self, w: &Dsv41ExpertWeight) -> bool {
        match w {
            Dsv41ExpertWeight::Bf16 { .. } => {
                self.moe_bf16_gate_up_swiglu.is_some() && self.moe_bf16_down_combine.is_some()
            }
            Dsv41ExpertWeight::Mxfp4 { .. } => {
                self.moe_mxfp4_gate_up_swiglu.is_some() && self.moe_mxfp4_w2_combine.is_some()
            }
            Dsv41ExpertWeight::Nvfp4 { .. } => {
                self.moe_nvfp4_pe_gate_up_swiglu.is_some() && self.moe_nvfp4_pe_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq4d256 { .. } => {
                self.moe_absvq4d256_gate_up_swiglu.is_some()
                    && self.moe_absvq4d256_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq4096 { .. } => {
                self.moe_absvq4096_gate_up_swiglu.is_some()
                    && self.moe_absvq4096_w2_combine.is_some()
            }
        }
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors the 4 orthogonal MoE expert weight families"
    )]
    const fn supports_moe_families(
        &self,
        has_bf16: bool,
        has_absvq: bool,
        has_mxfp4: bool,
        has_nvfp4_pe: bool,
    ) -> bool {
        (!has_bf16
            || (self.moe_bf16_gate_up_swiglu.is_some() && self.moe_bf16_down_combine.is_some()))
            && (!has_absvq
                || (self.moe_absvq4d256_gate_up_swiglu.is_some()
                    && self.moe_absvq4d256_w2_combine.is_some()
                    && self.moe_absvq4096_gate_up_swiglu.is_some()
                    && self.moe_absvq4096_w2_combine.is_some()))
            && (!has_mxfp4
                || (self.moe_mxfp4_gate_up_swiglu.is_some() && self.moe_mxfp4_w2_combine.is_some()))
            && (!has_nvfp4_pe
                || (self.moe_nvfp4_pe_gate_up_swiglu.is_some()
                    && self.moe_nvfp4_pe_w2_combine.is_some()))
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_rmsnorm(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        y_ptr: u64,
        eps: f32,
        dim: usize,
        rows: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(w_ptr)
            .arg(y_ptr)
            .arg(eps)
            .arg(dim as u32)
            .arg(rows as u32)
            .arg(0u32);
        // SAFETY: exact ABI match for `laminar_rmsnorm_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.rmsnorm_bf16,
                lcfg((rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_linear(
        &self,
        stream: &CudaStream,
        w: &GpuLinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
    ) -> Result<()> {
        match w {
            GpuLinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => {
                let w_ptr = data.device_ptr(stream).0;
                if m > 1 && *out_dim <= 64 {
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(w_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16_small_n`.
                    unsafe {
                        a.launch(
                            stream,
                            &self.gemm_bf16_small_n,
                            lcfg(
                                ((*out_dim as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                                (256, 1, 1),
                            ),
                        )
                    }
                } else {
                    let (gx, gy) = if m == 1 {
                        ((*out_dim as u32).div_ceil(4), 1)
                    } else {
                        ((*out_dim as u32).div_ceil(16), (m as u32).div_ceil(16))
                    };
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(w_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16`.
                    unsafe { a.launch(stream, &self.gemm_bf16, lcfg((gx, gy, 1), (128, 1, 1))) }
                }
            }
            GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride,
            } => {
                let mut a = KernelArgs::default();
                a.arg(x_ptr)
                    .arg(weight.device_ptr(stream).0)
                    .arg(scale.device_ptr(stream).0)
                    .arg(y_ptr)
                    .arg(m as u32)
                    .arg(*out_dim as u32)
                    .arg(*in_dim as u32)
                    .arg(*s_stride as u32);
                // SAFETY: exact ABI match for `laminar_gemm_fp8_b32_ue8m0_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.gemm_fp8_b32_ue8m0_bf16,
                        lcfg(
                            ((*out_dim as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
                            (128, 1, 1),
                        ),
                    )
                }
            }
        }
    }

    fn launch_add_inplace(
        &self,
        stream: &CudaStream,
        a_ptr: u64,
        b_ptr: u64,
        n_elems: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(a_ptr).arg(b_ptr).arg(n_elems as u32);
        // SAFETY: exact ABI match for `laminar_add_inplace_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.add_inplace_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_swiglu(
        &self,
        stream: &CudaStream,
        gate_ptr: u64,
        up_ptr: u64,
        out_ptr: u64,
        n_elems: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(gate_ptr).arg(up_ptr).arg(out_ptr).arg(n_elems as u32);
        // SAFETY: exact ABI match for `laminar_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.swiglu_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_argmax_f32(
        &self,
        stream: &CudaStream,
        logits_f32_ptr: u64,
        out_ids_ptr: u64,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(logits_f32_ptr)
            .arg(out_ids_ptr)
            .arg(rows as u32)
            .arg(vocab as u32);
        // SAFETY: exact ABI match for `laminar_argmax_f32`.
        unsafe {
            a.launch(
                stream,
                &self.argmax_f32,
                lcfg((rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_topk_f32_i32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        topk_out_ptr: u64,
        n_rows: usize,
        len: usize,
        score_stride: usize,
        top_k: usize,
        index_offset: i32,
    ) -> Result<()> {
        if n_rows == 0 || top_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(topk_out_ptr)
            .arg(n_rows as u32)
            .arg(len as u32)
            .arg(score_stride as u32)
            .arg(top_k as u32)
            .arg(index_offset);
        // SAFETY: exact ABI match for `laminar_topk_f32_i32`.
        unsafe {
            a.launch(
                stream,
                &self.topk_f32_i32,
                lcfg((n_rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_quant_pack_nvfp4_b16_bf16(
        &self,
        stream: &CudaStream,
        src_bf16_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_bf16_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_rows as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_quant_pack_nvfp4_b16_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.quant_pack_nvfp4_b16_bf16,
                lcfg((n_rows as u32, 1, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_gemv_int8_rowwise_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_q_ptr: u64,
        w_scale_ptr: u64,
        y_f32_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(w_q_ptr)
            .arg(w_scale_ptr)
            .arg(y_f32_ptr)
            .arg(m as u32)
            .arg(n as u32)
            .arg(k as u32)
            .arg(1.0f32)
            .arg(0.0f32);
        // SAFETY: exact ABI match for `laminar_gemv_int8_rowwise_f32`.
        unsafe {
            a.launch(
                stream,
                &self.gemv_int8_rowwise_f32,
                lcfg(
                    ((n as u32).div_ceil(4), (m as u32).div_ceil(4), 1),
                    (128, 1, 1),
                ),
            )
        }
    }

    /// Launches `lm_head` producing FP32 logits directly in `logits_f32_ptr` (using
    /// `laminar_gemv_int8_rowwise_f32` for INT8 heads or BF16/FP8 GEMM + BF16->F32 cast).
    fn launch_head_to_f32(
        &self,
        stream: &CudaStream,
        head: &GpuHeadWeight,
        x_ptr: u64,
        scratch_bf16_ptr: u64,
        logits_f32_ptr: u64,
        m: usize,
    ) -> Result<()> {
        match head {
            GpuHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => self.launch_gemv_int8_rowwise_f32(
                stream,
                x_ptr,
                weight.device_ptr(stream).0,
                scale.device_ptr(stream).0,
                logits_f32_ptr,
                m,
                *out_dim,
                *in_dim,
            ),
            GpuHeadWeight::Linear(lin) => {
                self.launch_linear(stream, lin, x_ptr, scratch_bf16_ptr, m)?;
                self.launch_bf16_to_f32_scale(
                    stream,
                    scratch_bf16_ptr,
                    logits_f32_ptr,
                    m * lin.out_dim(),
                    1.0,
                )
            }
        }
    }

    fn launch_fwht256_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let func = self
            .fwht256_bf16
            .as_ref()
            .context("missing laminar_fwht256_bf16")?;
        let mut a = KernelArgs::default();
        a.arg(src_ptr).arg(dst_ptr).arg(rows as u32).arg(k as u32);
        // SAFETY: exact ABI match for `laminar_fwht256_bf16`.
        unsafe {
            a.launch(
                stream,
                func,
                lcfg(((k / 256) as u32, rows as u32, 1), (32, 1, 1)),
            )
        }
    }

    fn launch_moe_csr_group_u32(
        &self,
        stream: &CudaStream,
        topk_ids_ptr: u64,
        csr: &GpuMoeCsrScratch,
        total_slots: usize,
        num_experts: usize,
    ) -> Result<()> {
        let func = self
            .moe_csr_group_u32
            .as_ref()
            .context("missing laminar_moe_csr_group_u32")?;
        let mut a = KernelArgs::default();
        a.arg(topk_ids_ptr)
            .arg(csr.unique_expert_ids.device_ptr(stream).0)
            .arg(csr.csr_offsets.device_ptr(stream).0)
            .arg(csr.sorted_tok_slot.device_ptr(stream).0)
            .arg(csr.num_unique_out.device_ptr(stream).0)
            .arg(total_slots as u32)
            .arg(num_experts as u32);
        // SAFETY: exact ABI match for `laminar_moe_csr_group_u32`.
        unsafe { a.launch(stream, func, lcfg((1, 1, 1), (256, 1, 1))) }
    }

    fn launch_clipped_swiglu(
        &self,
        stream: &CudaStream,
        gate_ptr: u64,
        up_ptr: u64,
        out_ptr: u64,
        n_elems: usize,
        limit: f32,
    ) -> Result<()> {
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        let mut a = KernelArgs::default();
        a.arg(gate_ptr)
            .arg(up_ptr)
            .arg(out_ptr)
            .arg(n_elems as u32)
            .arg(1.0f32)
            .arg(eff_limit)
            .arg(0.0f32);
        // SAFETY: exact ABI match for `laminar_clipped_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.clipped_swiglu_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_mhc_sinkhorn(
        &self,
        stream: &CudaStream,
        mixes_f32: u64,
        scale_f32: u64,
        base_f32: u64,
        pre_f32: u64,
        post_f32: u64,
        comb_f32: u64,
        n_tokens: usize,
        num_streams: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(mixes_f32)
            .arg(scale_f32)
            .arg(base_f32)
            .arg(pre_f32)
            .arg(post_f32)
            .arg(comb_f32)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(sinkhorn_iters as u32)
            .arg(eps);
        // SAFETY: exact ABI match for `laminar_mhc_sinkhorn_f32`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_sinkhorn_f32,
                lcfg((n_tokens as u32, 1, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_mhc_pre(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        pre_ptr: u64,
        y_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(pre_ptr)
            .arg(y_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_mhc_pre_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_pre_bf16,
                lcfg(
                    ((dim as u32).div_ceil(256), n_tokens as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_mhc_post(
        &self,
        stream: &CudaStream,
        residual_ptr: u64,
        branch_ptr: u64,
        post_ptr: u64,
        comb_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(residual_ptr)
            .arg(branch_ptr)
            .arg(post_ptr)
            .arg(comb_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_mhc_post_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_post_bf16,
                lcfg(
                    (
                        (dim as u32).div_ceil(256),
                        num_streams as u32,
                        n_tokens as u32,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_gated_stream_inject(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        key_ptr: u64,
        value_ptr: u64,
        qk_weight_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
        clamp_min: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(h_ptr)
            .arg(key_ptr)
            .arg(value_ptr)
            .arg(qk_weight_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32)
            .arg(eps)
            .arg(clamp_min);
        // SAFETY: exact ABI match for `laminar_gated_stream_inject_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.gated_stream_inject_bf16,
                lcfg((n_tokens as u32, num_streams as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_rope_partial(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        pos_ids_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        inverse: bool,
    ) -> Result<()> {
        let rope_offset = head_dim - rope_dim;
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(cos_ptr)
            .arg(sin_ptr)
            .arg(pos_ids_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(rope_offset as u32)
            .arg(rope_dim as u32)
            .arg(u32::from(inverse));
        // SAFETY: exact ABI match for `laminar_rope_interleaved_partial_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.rope_interleaved_partial_bf16,
                lcfg((n_heads as u32, n_tokens as u32, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_indexer_score(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        k_ptr: u64,
        weights_ptr: u64,
        scores_out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(k_ptr)
            .arg(weights_ptr)
            .arg(scores_out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32);
        // SAFETY: exact ABI match for `laminar_indexer_score_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.indexer_score_bf16,
                lcfg((kv_len as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_sparse_kv_attn_sink(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        kv_ptr: u64,
        topk_idxs_ptr: u64,
        attn_sink_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(kv_ptr)
            .arg(topk_idxs_ptr)
            .arg(attn_sink_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32)
            .arg(max_k as u32)
            .arg(softmax_scale);
        // SAFETY: exact ABI match for `laminar_sparse_kv_attn_sink_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.sparse_kv_attn_sink_bf16,
                lcfg((n_heads as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_sparse_kv_attn_sink_nvfp4(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        kv_nibbles_ptr: u64,
        kv_scales_ptr: u64,
        topk_idxs_ptr: u64,
        attn_sink_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(kv_nibbles_ptr)
            .arg(kv_scales_ptr)
            .arg(topk_idxs_ptr)
            .arg(attn_sink_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32)
            .arg(max_k as u32)
            .arg(softmax_scale);
        // SAFETY: exact ABI match for `laminar_sparse_kv_attn_sink_nvfp4`.
        unsafe {
            a.launch(
                stream,
                &self.sparse_kv_attn_sink_nvfp4,
                lcfg((n_heads as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_moe_router_group_topk(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        bias_ptr: u64,
        topk_ids_ptr: u64,
        topk_weights_ptr: u64,
        n_tokens: usize,
        num_experts: usize,
        top_k: usize,
        scoring: Dsv41ScoringFunc,
        renorm: bool,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        let scoring_mode: u32 = match scoring {
            Dsv41ScoringFunc::Softmax => 0,
            Dsv41ScoringFunc::Sigmoid => 1,
            Dsv41ScoringFunc::SqrtSoftplus => 2,
        };
        let mut a = KernelArgs::default();
        a.arg(logits_ptr)
            .arg(bias_ptr)
            .arg(topk_ids_ptr)
            .arg(topk_weights_ptr)
            .arg(n_tokens as u32)
            .arg(num_experts as u32)
            .arg(top_k as u32)
            .arg(1u32) // n_group = 1
            .arg(1u32) // topk_group = 1
            .arg(scoring_mode)
            .arg(1u32) // has_bias = 1
            .arg(u32::from(renorm))
            .arg(routed_scaling_factor);
        // SAFETY: exact ABI match for `laminar_moe_router_group_topk`.
        unsafe {
            a.launch(
                stream,
                &self.moe_router_group_topk,
                lcfg((n_tokens as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    // --- Glue launchers ---

    fn launch_bf16_to_f32_scale(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        n: usize,
        scale: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr).arg(dst_ptr).arg(n as u32).arg(scale);
        // SAFETY: matches `dsv41_bf16_to_f32_scale`.
        unsafe {
            a.launch(
                stream,
                &self.glue.bf16_to_f32_scale,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_add_f32_bf16_to_f32(
        &self,
        stream: &CudaStream,
        a_f32_ptr: u64,
        b_bf16_ptr: u64,
        dst_f32_ptr: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(a_f32_ptr)
            .arg(b_bf16_ptr)
            .arg(dst_f32_ptr)
            .arg(n as u32);
        // SAFETY: matches `dsv41_add_f32_bf16_to_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.add_f32_bf16_to_f32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_add_f32_f32_to_f32(
        &self,
        stream: &CudaStream,
        a_f32_ptr: u64,
        b_f32_ptr: u64,
        dst_f32_ptr: u64,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(a_f32_ptr)
            .arg(b_f32_ptr)
            .arg(dst_f32_ptr)
            .arg(n as u32);
        // SAFETY: matches `dsv41_add_f32_f32_to_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.add_f32_f32_to_f32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_fill_i32(&self, stream: &CudaStream, dst_ptr: u64, n: usize, val: i32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(n as u32).arg(val);
        // SAFETY: matches `dsv41_fill_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_i32,
                lcfg(((n as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_indexer_causal_mask_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        start_pos: usize,
        ratio: usize,
    ) -> Result<()> {
        if seq_len == 0 || comp_len_max == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(start_pos as u32)
            .arg(ratio as u32);
        // SAFETY: matches `dsv41_indexer_causal_mask_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.indexer_causal_mask_f32,
                lcfg(
                    ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_block_max_scores_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        block_scores_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        num_blocks: usize,
        block_size: usize,
        start_pos: usize,
        ratio: usize,
    ) -> Result<()> {
        if seq_len == 0 || num_blocks == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(block_scores_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(num_blocks as u32)
            .arg(block_size as u32)
            .arg(start_pos as u32)
            .arg(ratio as u32);
        // SAFETY: matches `dsv41_block_max_scores_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.block_max_scores_f32,
                lcfg(
                    ((num_blocks as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    fn launch_mark_selected_blocks_u8(
        &self,
        stream: &CudaStream,
        topk_blocks_ptr: u64,
        block_mask_ptr: u64,
        seq_len: usize,
        topk_n: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if seq_len == 0 || topk_n == 0 || num_blocks == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_blocks_ptr)
            .arg(block_mask_ptr)
            .arg(seq_len as u32)
            .arg(topk_n as u32)
            .arg(num_blocks as u32);
        // SAFETY: matches `dsv41_mark_selected_blocks_u8`.
        unsafe {
            a.launch(
                stream,
                &self.glue.mark_selected_blocks_u8,
                lcfg(
                    ((topk_n as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_apply_block_mask_f32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        block_mask_ptr: u64,
        seq_len: usize,
        comp_len_max: usize,
        block_size: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if seq_len == 0 || comp_len_max == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(block_mask_ptr)
            .arg(seq_len as u32)
            .arg(comp_len_max as u32)
            .arg(block_size as u32)
            .arg(num_blocks as u32);
        // SAFETY: matches `dsv41_apply_block_mask_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.apply_block_mask_f32,
                lcfg(
                    ((comp_len_max as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    fn launch_init_pre_mix_f32(
        &self,
        stream: &CudaStream,
        dst_ptr: u64,
        seq_len: usize,
        hc_mult: usize,
    ) -> Result<()> {
        let total = seq_len * hc_mult;
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(seq_len as u32).arg(hc_mult as u32);
        // SAFETY: matches `dsv41_init_pre_mix_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.init_pre_mix_f32,
                lcfg(((total as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_embed_gather_expand_bf16(
        &self,
        stream: &CudaStream,
        table_ptr: u64,
        tok_ids_ptr: u64,
        out_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(table_ptr)
            .arg(tok_ids_ptr)
            .arg(out_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32);
        // SAFETY: matches `dsv41_embed_gather_expand_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.embed_gather_expand_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_expand_hc_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32);
        // SAFETY: matches `dsv41_expand_hc_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.expand_hc_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_stream_mean_scatter_bf16(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        dst_ptr: u64,
        n_toks: usize,
        hc_mult: usize,
        dim: usize,
        n_targets: usize,
        target_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(h_ptr)
            .arg(dst_ptr)
            .arg(n_toks as u32)
            .arg(hc_mult as u32)
            .arg(dim as u32)
            .arg(n_targets as u32)
            .arg(target_idx as u32);
        // SAFETY: matches `dsv41_stream_mean_scatter_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.stream_mean_scatter_bf16,
                lcfg(((dim as u32).div_ceil(256), n_toks as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_pack_grouped_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(total_stride as u32)
            .arg(group_offset as u32)
            .arg(group_len as u32);
        // SAFETY: matches `dsv41_pack_grouped_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.pack_grouped_bf16,
                lcfg(
                    ((group_len as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_unpack_grouped_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        total_stride: usize,
        group_offset: usize,
        group_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(total_stride as u32)
            .arg(group_offset as u32)
            .arg(group_len as u32);
        // SAFETY: matches `dsv41_unpack_grouped_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.unpack_grouped_bf16,
                lcfg(
                    ((group_len as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_write_swa_ring_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        ring_ptr: u64,
        start_pos: usize,
        n_rows: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        // If `n_rows > win_size`, only the last `win_size` rows survive in the ring; advancing
        // `src_ptr` keeps every target slot unique (zero write-write race).
        let skip = n_rows.saturating_sub(win_size);
        let eff_rows = n_rows - skip;
        let eff_src = src_ptr + (skip * head_dim * size_of::<u16>()) as u64;
        let eff_pos = start_pos + skip;
        let mut a = KernelArgs::default();
        a.arg(eff_src)
            .arg(ring_ptr)
            .arg(eff_pos as u32)
            .arg(eff_rows as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), eff_rows as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    fn launch_copy_swa_ring_ordered_bf16(
        &self,
        stream: &CudaStream,
        ring_ptr: u64,
        dst_ptr: u64,
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        let win_len = seq_len.min(win_size);
        if win_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(ring_ptr)
            .arg(dst_ptr)
            .arg(seq_len as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_copy_swa_ring_ordered_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.copy_swa_ring_ordered_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), win_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_gather_rows_i32_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        indices_i32_ptr: u64,
        dst_ptr: u64,
        n_idx: usize,
        row_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_ptr)
            .arg(n_idx as u32)
            .arg(row_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_rows_i32_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_bf16,
                lcfg(
                    (n_idx as u32, (row_dim as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_gather_rows_i32_nvfp4(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let half_d = head_dim / 2;
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_rows_i32_nvfp4`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_nvfp4,
                lcfg(
                    (n_idx as u32, (half_d as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_gather_dequant_nvfp4_i32_bf16(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_bf16_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows: usize,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_bf16_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows as u32);
        // SAFETY: matches `dsv41_gather_dequant_nvfp4_i32_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_dequant_nvfp4_i32_bf16,
                lcfg(
                    ((head_dim as u32).div_ceil(256), n_idx as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_build_swa_plus_topk_idxs_i32(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        win: usize,
        win_valid_max: usize,
        n_comp_slots: usize,
        comp_len: usize,
    ) -> Result<()> {
        let max_k = win_valid_max + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(seq_len as u32)
            .arg(start_pos as u32)
            .arg(win as u32)
            .arg(win_valid_max as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len as u32);
        // SAFETY: matches `dsv41_build_swa_plus_topk_idxs_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_swa_plus_topk_idxs_i32,
                lcfg(
                    ((max_k as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_build_dfly2_kv_idxs_i32(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        n_rows: usize,
        win_len: usize,
        n_comp_slots: usize,
        comp_len: usize,
        extra_base_valid: usize,
        extra_total: usize,
        causal_extra: bool,
    ) -> Result<()> {
        let max_k = win_len + n_comp_slots + extra_total;
        if n_rows == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(n_rows as u32)
            .arg(win_len as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len as u32)
            .arg(extra_base_valid as u32)
            .arg(extra_total as u32)
            .arg(u32::from(causal_extra));
        // SAFETY: matches `dsv41_build_dfly2_kv_idxs_i32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_dfly2_kv_idxs_i32,
                lcfg(
                    ((max_k as u32).div_ceil(256), n_rows as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    fn launch_fill_dense_kv_idxs(
        &self,
        stream: &CudaStream,
        idxs_ptr: u64,
        rows: usize,
        max_k: usize,
        base_valid: usize,
        causal: bool,
    ) -> Result<()> {
        if rows == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(idxs_ptr)
            .arg(rows as u32)
            .arg(max_k as u32)
            .arg(base_valid as u32)
            .arg(u32::from(causal));
        // SAFETY: matches `dsv41_fill_dense_kv_idxs`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_dense_kv_idxs,
                lcfg(((max_k as u32).div_ceil(256), rows as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_dspark_confidence_dot(
        &self,
        stream: &CudaStream,
        x_slot_ptr: u64,
        m_emb_ptr: u64,
        proj_ptr: u64,
        out_conf_ptr: u64,
        d: usize,
        mrank: usize,
        out_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_slot_ptr)
            .arg(m_emb_ptr)
            .arg(proj_ptr)
            .arg(out_conf_ptr)
            .arg(d as u32)
            .arg(mrank as u32)
            .arg(out_idx as u32);
        // SAFETY: matches `dsv41_dspark_confidence_dot`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dspark_confidence_dot,
                lcfg((1, 1, 1), (256, 1, 1)),
            )
        }
    }

    fn launch_fill_pos_ids_u32(
        &self,
        stream: &CudaStream,
        dst_ptr: u64,
        start_pos: usize,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(start_pos as u32).arg(seq_len as u32);
        // SAFETY: matches `dsv41_fill_pos_ids_u32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.fill_pos_ids_u32,
                lcfg(((seq_len as u32).div_ceil(64), 1, 1), (64, 1, 1)),
            )
        }
    }

    fn launch_set_u32(&self, stream: &CudaStream, dst_ptr: u64, val: u32) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(dst_ptr).arg(val);
        // SAFETY: matches `dsv41_set_u32`.
        unsafe { a.launch(stream, &self.glue.set_u32, lcfg((1, 1, 1), (1, 1, 1))) }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_top2_softmax_probs_f32(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        out_top1_prob_ptr: u64,
        out_top2_tok_ptr: u64,
        out_top2_prob_ptr: u64,
        vocab: usize,
        out_idx: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(logits_ptr)
            .arg(out_top1_prob_ptr)
            .arg(out_top2_tok_ptr)
            .arg(out_top2_prob_ptr)
            .arg(vocab as u32)
            .arg(out_idx as u32);
        // SAFETY: matches `dsv41_top2_softmax_probs_f32`.
        unsafe {
            a.launch(
                stream,
                &self.glue.top2_softmax_probs_f32,
                lcfg((1, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_write_swa_ring_pos_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        ring_ptr: u64,
        undo_dst_ptr: u64,
        pos_ids_ptr: u64,
        seq_len: usize,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(ring_ptr)
            .arg(undo_dst_ptr)
            .arg(pos_ids_ptr)
            .arg(seq_len as u32)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_pos_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_pos_bf16,
                lcfg(((head_dim as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_write_swa_ring_one_pos_bf16(
        &self,
        stream: &CudaStream,
        src_row_ptr: u64,
        ring_ptr: u64,
        pos_id_ptr: u64,
        win_size: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(src_row_ptr)
            .arg(ring_ptr)
            .arg(pos_id_ptr)
            .arg(win_size as u32)
            .arg(head_dim as u32);
        // SAFETY: matches `dsv41_write_swa_ring_one_pos_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.write_swa_ring_one_pos_bf16,
                lcfg(((head_dim as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_build_swa_plus_topk_idxs_i32_devlen(
        &self,
        stream: &CudaStream,
        topk_i32_ptr: u64,
        out_idxs_ptr: u64,
        seq_len: usize,
        win_valid_max: usize,
        n_comp_slots: usize,
        comp_len_ptr: u64,
    ) -> Result<()> {
        let max_k = win_valid_max + n_comp_slots;
        if seq_len == 0 || max_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(topk_i32_ptr)
            .arg(out_idxs_ptr)
            .arg(seq_len as u32)
            .arg(win_valid_max as u32)
            .arg(n_comp_slots as u32)
            .arg(comp_len_ptr);
        // SAFETY: matches `dsv41_build_swa_plus_topk_idxs_i32_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.build_swa_plus_topk_idxs_i32_devlen,
                lcfg(
                    ((max_k as u32).div_ceil(256), seq_len as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_gather_rows_i32_bf16_devlen(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        indices_i32_ptr: u64,
        dst_ptr: u64,
        n_idx: usize,
        row_dim: usize,
        dst_row_offset: usize,
        max_src_rows_ptr: u64,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_ptr)
            .arg(n_idx as u32)
            .arg(row_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows_ptr);
        // SAFETY: matches `dsv41_gather_rows_i32_bf16_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_bf16_devlen,
                lcfg(
                    (n_idx as u32, (row_dim as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_gather_rows_i32_nvfp4_devlen(
        &self,
        stream: &CudaStream,
        src_nibbles_ptr: u64,
        src_scales_ptr: u64,
        indices_i32_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_idx: usize,
        head_dim: usize,
        dst_row_offset: usize,
        max_src_rows_ptr: u64,
    ) -> Result<()> {
        if n_idx == 0 {
            return Ok(());
        }
        let half_d = head_dim / 2;
        let mut a = KernelArgs::default();
        a.arg(src_nibbles_ptr)
            .arg(src_scales_ptr)
            .arg(indices_i32_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_idx as u32)
            .arg(head_dim as u32)
            .arg(dst_row_offset as u32)
            .arg(max_src_rows_ptr);
        // SAFETY: matches `dsv41_gather_rows_i32_nvfp4_devlen`.
        unsafe {
            a.launch(
                stream,
                &self.glue.gather_rows_i32_nvfp4_devlen,
                lcfg(
                    (n_idx as u32, (half_d as u32).div_ceil(256), 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_dfly2_mtp_fusion(
        &self,
        stream: &CudaStream,
        draft_hidden_ptr: u64,
        fused_ptr: u64,
        gate_ptr: u64,
        mask_gate_ptr: u64,
        bsz: usize,
        d: usize,
        mode: u32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(draft_hidden_ptr)
            .arg(fused_ptr)
            .arg(gate_ptr)
            .arg(mask_gate_ptr)
            .arg(bsz as u32)
            .arg(d as u32)
            .arg(mode);
        // SAFETY: matches `dsv41_dfly2_mtp_fusion_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dfly2_mtp_fusion_bf16,
                lcfg(((d as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "glue kernel ABI")]
    fn launch_dfly2_gated_block_attn(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        block_keys_ptr: u64,
        block_sink_ptr: u64,
        rel_bias_ptr: u64,
        gate_lin_ptr: u64,
        gate_bias_ptr: u64,
        read_inout_ptr: u64,
        nh: usize,
        hd: usize,
        n_bk: usize,
        slot_s: usize,
        max_slots: usize,
        scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(block_keys_ptr)
            .arg(block_sink_ptr)
            .arg(rel_bias_ptr)
            .arg(gate_lin_ptr)
            .arg(gate_bias_ptr)
            .arg(read_inout_ptr)
            .arg(nh as u32)
            .arg(hd as u32)
            .arg(n_bk as u32)
            .arg(slot_s as u32)
            .arg(max_slots as u32)
            .arg(scale);
        // SAFETY: matches `dsv41_dfly2_gated_block_attn_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.glue.dfly2_gated_block_attn_bf16,
                lcfg((nh as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    // --- Shared composite GPU sub-blocks (Backbone + DSpark + DFly-2) ---

    /// Zero-sync mHC Sinkhorn projection (`rmsnorm -> linear -> bf16->f32 -> mhc_sinkhorn`).
    #[expect(clippy::too_many_arguments, reason = "shared mHC GPU sub-block")]
    fn run_hc_mixes_gpu(
        &self,
        stream: &CudaStream,
        ones_hc_dim: &CudaSlice<u16>,
        h_gpu: &CudaSlice<u16>,
        hc_w: &GpuHcWeights,
        h_normed_gpu: &CudaSlice<u16>,
        mixes_bf16_gpu: &CudaSlice<u16>,
        mixes_f32_gpu: &CudaSlice<f32>,
        pre_out: &CudaSlice<f32>,
        post_out: &CudaSlice<f32>,
        comb_out: &CudaSlice<f32>,
        seq_len: usize,
        hc: usize,
        d: usize,
        sinkhorn_iters: usize,
        hc_eps: f32,
        rms_norm_eps: f32,
    ) -> Result<()> {
        let hc_dim = hc * d;
        let mix_hc = (2 + hc) * hc;
        self.launch_rmsnorm(
            stream,
            h_gpu.device_ptr(stream).0,
            ones_hc_dim.device_ptr(stream).0,
            h_normed_gpu.device_ptr(stream).0,
            rms_norm_eps,
            hc_dim,
            seq_len,
        )?;
        self.launch_linear(
            stream,
            &hc_w.fn_w_bf16,
            h_normed_gpu.device_ptr(stream).0,
            mixes_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_bf16_to_f32_scale(
            stream,
            mixes_bf16_gpu.device_ptr(stream).0,
            mixes_f32_gpu.device_ptr(stream).0,
            seq_len * mix_hc,
            1.0,
        )?;
        self.launch_mhc_sinkhorn(
            stream,
            mixes_f32_gpu.device_ptr(stream).0,
            hc_w.scale.device_ptr(stream).0,
            hc_w.base.device_ptr(stream).0,
            pre_out.device_ptr(stream).0,
            post_out.device_ptr(stream).0,
            comb_out.device_ptr(stream).0,
            seq_len,
            hc,
            sinkhorn_iters,
            hc_eps,
        )
    }

    /// Zero-alloc grouped `wo_a` + `wo_b` projection on GPU.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared grouped output projection"
    )]
    fn run_grouped_wo_gpu(
        &self,
        stream: &CudaStream,
        wo_a_groups: &[GpuLinearWeight],
        wo_b: &GpuLinearWeight,
        attn_o_gpu: &CudaSlice<u16>,
        wo_proj_gpu: &CudaSlice<u16>,
        wo_g_in_gpu: &CudaSlice<u16>,
        wo_g_out_gpu: &CudaSlice<u16>,
        sub_out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        nh: usize,
        hd: usize,
        o_groups: usize,
        o_rank: usize,
    ) -> Result<()> {
        let group_in = (nh / o_groups) * hd;
        if seq_len == 1 {
            let o_base = attn_o_gpu.device_ptr(stream).0;
            let p_base = wo_proj_gpu.device_ptr(stream).0;
            for (g, wg) in wo_a_groups.iter().enumerate() {
                self.launch_linear(
                    stream,
                    wg,
                    o_base + (g * group_in * size_of::<u16>()) as u64,
                    p_base + (g * o_rank * size_of::<u16>()) as u64,
                    1,
                )?;
            }
        } else {
            let total_in = nh * hd;
            let total_proj = o_groups * o_rank;
            for (g, wg) in wo_a_groups.iter().enumerate() {
                self.launch_pack_grouped_bf16(
                    stream,
                    attn_o_gpu.device_ptr(stream).0,
                    wo_g_in_gpu.device_ptr(stream).0,
                    seq_len,
                    total_in,
                    g * group_in,
                    group_in,
                )?;
                self.launch_linear(
                    stream,
                    wg,
                    wo_g_in_gpu.device_ptr(stream).0,
                    wo_g_out_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                self.launch_unpack_grouped_bf16(
                    stream,
                    wo_g_out_gpu.device_ptr(stream).0,
                    wo_proj_gpu.device_ptr(stream).0,
                    seq_len,
                    total_proj,
                    g * o_rank,
                    o_rank,
                )?;
            }
        }
        self.launch_linear(
            stream,
            wo_b,
            wo_proj_gpu.device_ptr(stream).0,
            sub_out_gpu.device_ptr(stream).0,
            seq_len,
        )
    }

    /// Zero-sync GPU MoE sub-block (router -> optional CSR grouping + hoisted FWHT -> routed
    /// experts -> shared expert -> residual add).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper forwarding to run_moe_gpu_ref"
    )]
    fn run_moe_gpu(
        &self,
        stream: &Arc<CudaStream>,
        moe: &GpuMoeWeights,
        absvq_4d256_cb: &CudaSlice<u8>,
        absvq_4096_cb: &CudaSlice<u8>,
        x_in_gpu: &CudaSlice<u16>,
        router_logits_bf16_gpu: &CudaSlice<u16>,
        router_logits_f32_gpu: &CudaSlice<f32>,
        topk_ids_gpu: &CudaSlice<u32>,
        topk_weights_gpu: &CudaSlice<f32>,
        csr: &GpuMoeCsrScratch,
        expert_hidden_gpu: &CudaSlice<u16>,
        sh_gate_gpu: &CudaSlice<u16>,
        sh_up_gpu: &CudaSlice<u16>,
        sh_act_gpu: &CudaSlice<u16>,
        sh_out_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
    ) -> Result<()> {
        self.run_moe_gpu_ref(
            stream,
            moe.as_ref(),
            absvq_4d256_cb,
            absvq_4096_cb,
            x_in_gpu,
            router_logits_bf16_gpu,
            router_logits_f32_gpu,
            topk_ids_gpu,
            topk_weights_gpu,
            csr,
            expert_hidden_gpu,
            sh_gate_gpu,
            sh_up_gpu,
            sh_act_gpu,
            sh_out_gpu,
            out_gpu,
            seq_len,
            d,
            inter,
            topk_exp,
            scoring_func,
            gate_temp,
            norm_topk_prob,
            routed_scaling_factor,
            swiglu_limit,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches all 5 routed expert formats (decode + M>1 CSR with hoisted FWHT) + shared expert with zero host syncs"
    )]
    fn run_moe_gpu_ref(
        &self,
        stream: &Arc<CudaStream>,
        moe: GpuMoeWeightsRef<'_>,
        absvq_4d256_cb: &CudaSlice<u8>,
        absvq_4096_cb: &CudaSlice<u8>,
        x_in_gpu: &CudaSlice<u16>,
        router_logits_bf16_gpu: &CudaSlice<u16>,
        router_logits_f32_gpu: &CudaSlice<f32>,
        topk_ids_gpu: &CudaSlice<u32>,
        topk_weights_gpu: &CudaSlice<f32>,
        csr: &GpuMoeCsrScratch,
        expert_hidden_gpu: &CudaSlice<u16>,
        sh_gate_gpu: &CudaSlice<u16>,
        sh_up_gpu: &CudaSlice<u16>,
        sh_act_gpu: &CudaSlice<u16>,
        sh_out_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        d: usize,
        inter: usize,
        topk_exp: usize,
        scoring_func: Dsv41ScoringFunc,
        gate_temp: f32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        swiglu_limit: f32,
    ) -> Result<()> {
        let n_exp = moe.gate_weight.out_dim();
        let top_n = topk_exp.min(n_exp);

        // 1. Router GEMM + GPU BF16->F32 (with optional temperature scaling) -> group top-K.
        //    ZERO DtoH/HtoD roundtrip for both `gate_temp == 1.0` and arbitrary `gate_temp`!
        self.launch_linear(
            stream,
            moe.gate_weight,
            x_in_gpu.device_ptr(stream).0,
            router_logits_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
            1.0
        } else {
            1.0 / gate_temp.max(1.0e-6)
        };
        self.launch_bf16_to_f32_scale(
            stream,
            router_logits_bf16_gpu.device_ptr(stream).0,
            router_logits_f32_gpu.device_ptr(stream).0,
            seq_len * n_exp,
            inv_t,
        )?;
        self.launch_moe_router_group_topk(
            stream,
            router_logits_f32_gpu.device_ptr(stream).0,
            moe.gate_bias.device_ptr(stream).0,
            topk_ids_gpu.device_ptr(stream).0,
            topk_weights_gpu.device_ptr(stream).0,
            seq_len,
            n_exp,
            top_n,
            scoring_func,
            norm_topk_prob && top_n > 1,
            routed_scaling_factor,
        )?;

        // 1b. For M > 1 (verify/prefill) with quantized experts, group unique active experts
        //     into CSR on GPU once (`<= 512` experts) so duplicate expert weights are read ONCE!
        let use_csr_w13 = seq_len > 1
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w1, GpuExpertWeight::Bf16 { .. });
        let use_csr_w2 = seq_len > 1
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w2, GpuExpertWeight::Bf16 { .. });
        if use_csr_w13 || use_csr_w2 {
            self.launch_moe_csr_group_u32(
                stream,
                topk_ids_gpu.device_ptr(stream).0,
                csr,
                seq_len * top_n,
                n_exp,
            )?;
        }
        let max_unique = (seq_len * top_n).min(n_exp) as u32;
        let csr_ue_ptr = csr.unique_expert_ids.device_ptr(stream).0;
        let csr_off_ptr = csr.csr_offsets.device_ptr(stream).0;
        let csr_sts_ptr = csr.sorted_tok_slot.device_ptr(stream).0;
        let csr_nu_ptr = csr.num_unique_out.device_ptr(stream).0;

        // 2. Routed experts Gate + Up + Clamped SwiGLU.
        let gate_up_grid = ((inter as u32).div_ceil(4), top_n as u32, seq_len as u32);
        let gate_up_csr_grid = ((inter as u32).div_ceil(4), max_unique, 1);
        match (moe.experts_w1, moe.experts_w3) {
            (GpuExpertWeight::Bf16 { data: wg }, GpuExpertWeight::Bf16 { data: wu }) => {
                let func = self
                    .moe_bf16_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_bf16_gate_up_swiglu")?;
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(wg.device_ptr(stream).0)
                    .arg(wu.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq1,
                    scale: ws1,
                    gs2: gs1,
                },
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq3,
                    scale: ws3,
                    gs2: gs3,
                },
            ) => {
                if use_csr_w13 && let Some(func) = self.moe_nvfp4_pe_gate_up_swiglu_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(gs1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(gs3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_nvfp4_pe_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(gs1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(gs3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            (
                GpuExpertWeight::Mxfp4 {
                    weight: wq1,
                    scale: ws1,
                },
                GpuExpertWeight::Mxfp4 {
                    weight: wq3,
                    scale: ws3,
                },
            ) => {
                if use_csr_w13 && let Some(func) = self.moe_mxfp4_gate_up_swiglu_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_mxfp4_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(wq1.device_ptr(stream).0)
                        .arg(ws1.device_ptr(stream).0)
                        .arg(wq3.device_ptr(stream).0)
                        .arg(ws3.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            (
                GpuExpertWeight::AbsVq4d256 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4d256 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(
                    *gs1 == *gs3,
                    "AbsVQ-4D-256 w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                if use_csr_w13 && let Some(func) = self.moe_absvq4d256_gate_up_swiglu_csr.as_ref() {
                    let (x_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            x_in_gpu.device_ptr(stream).0,
                            csr.x_rot_bf16.device_ptr(stream).0,
                            seq_len,
                            d,
                        )?;
                        (csr.x_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (x_in_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(absvq_4d256_cb.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4d256_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_absvq4d256_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_absvq4d256_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(absvq_4d256_cb.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4d256_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            (
                GpuExpertWeight::AbsVq4096 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4096 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(
                    *gs1 == *gs3,
                    "AbsVQ-8D-4096 w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                if use_csr_w13 && let Some(func) = self.moe_absvq4096_gate_up_swiglu_csr.as_ref() {
                    let (x_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            x_in_gpu.device_ptr(stream).0,
                            csr.x_rot_bf16.device_ptr(stream).0,
                            seq_len,
                            d,
                        )?;
                        (csr.x_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (x_in_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(absvq_4096_cb.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4096_gate_up_swiglu_csr`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_absvq4096_gate_up_swiglu
                        .as_ref()
                        .context("missing laminar_moe_absvq4096_gate_up_swiglu")?;
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(absvq_4096_cb.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4096_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                }
            }
            _ => bail!("mismatched or unsupported GPU expert w1/w3 pair format"),
        }

        // 3. Routed experts W2 + weighted combine.
        let down_grid = ((d as u32).div_ceil(4), seq_len as u32, 1);
        let down_csr_grid = ((d as u32).div_ceil(4), (seq_len as u32).div_ceil(8), 1);
        match moe.experts_w2 {
            GpuExpertWeight::Bf16 { data: w2 } => {
                let func = self
                    .moe_bf16_down_combine
                    .as_ref()
                    .context("missing laminar_moe_bf16_down_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(w2.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_down_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::Nvfp4Pe {
                weight: w2q,
                scale: w2s,
                gs2: w2g,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_nvfp4_pe_w2_combine_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(w2g.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_nvfp4_pe_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_nvfp4_pe_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(w2g.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
            GpuExpertWeight::Mxfp4 {
                weight: w2q,
                scale: w2s,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_mxfp4_w2_combine_csr.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_mxfp4_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_mxfp4_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(w2q.device_ptr(stream).0)
                        .arg(w2s.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32);
                    // SAFETY: exact ABI match for `laminar_moe_mxfp4_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
            GpuExpertWeight::AbsVq4d256 {
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_absvq4d256_w2_combine_csr.as_ref() {
                    let (eh_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            expert_hidden_gpu.device_ptr(stream).0,
                            csr.eh_rot_bf16.device_ptr(stream).0,
                            seq_len * top_n,
                            inter,
                        )?;
                        (csr.eh_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (expert_hidden_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(eh_ptr)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(absvq_4d256_cb.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4d256_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_absvq4d256_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_absvq4d256_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(absvq_4d256_cb.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4d256_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
            GpuExpertWeight::AbsVq4096 {
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                if use_csr_w2 && let Some(func) = self.moe_absvq4096_w2_combine_csr.as_ref() {
                    let (eh_ptr, pre_rot) = if self.fwht256_bf16.is_some() {
                        self.launch_fwht256_bf16(
                            stream,
                            expert_hidden_gpu.device_ptr(stream).0,
                            csr.eh_rot_bf16.device_ptr(stream).0,
                            seq_len * top_n,
                            inter,
                        )?;
                        (csr.eh_rot_bf16.device_ptr(stream).0, 1u32)
                    } else {
                        (expert_hidden_gpu.device_ptr(stream).0, 0u32)
                    };
                    let mut a = KernelArgs::default();
                    a.arg(eh_ptr)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(csr_ue_ptr)
                        .arg(csr_off_ptr)
                        .arg(csr_sts_ptr)
                        .arg(csr_nu_ptr)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(absvq_4096_cb.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift)
                        .arg(pre_rot);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4096_w2_combine_csr`.
                    unsafe { a.launch(stream, func, lcfg(down_csr_grid, (128, 1, 1))) }?;
                } else {
                    let func = self
                        .moe_absvq4096_w2_combine
                        .as_ref()
                        .context("missing laminar_moe_absvq4096_w2_combine")?;
                    let mut a = KernelArgs::default();
                    a.arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(topk_weights_gpu.device_ptr(stream).0)
                        .arg(c2.device_ptr(stream).0)
                        .arg(s2.device_ptr(stream).0)
                        .arg(absvq_4096_cb.device_ptr(stream).0)
                        .arg(out_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*group_shift);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4096_w2_combine`.
                    unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
                }
            }
        }

        // 4. Shared expert + in-place add into `out_gpu`.
        self.launch_linear(
            stream,
            moe.shared_w1,
            x_in_gpu.device_ptr(stream).0,
            sh_gate_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_linear(
            stream,
            moe.shared_w3,
            x_in_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_clipped_swiglu(
            stream,
            sh_gate_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            sh_act_gpu.device_ptr(stream).0,
            seq_len * inter,
            swiglu_limit,
        )?;
        self.launch_linear(
            stream,
            moe.shared_w2,
            sh_act_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.launch_add_inplace(
            stream,
            out_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len * d,
        )
    }

    /// Exact CUDA kernel launch count emitted by [`Self::run_moe_gpu`] for graph node accounting.
    #[must_use]
    fn exact_moe_nodes(&self, moe: &GpuMoeWeights, seq_len: usize) -> usize {
        let n_exp = moe.gate_weight.out_dim();
        let use_csr_w13 = seq_len > 1
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w1, GpuExpertWeight::Bf16 { .. });
        let use_csr_w2 = seq_len > 1
            && n_exp <= 512
            && self.moe_csr_group_u32.is_some()
            && !matches!(moe.experts_w2, GpuExpertWeight::Bf16 { .. });
        let mut nodes = 3 + 2 + 5; // router(3) + routed w13/w2(2) + shared expert(5)
        if use_csr_w13 || use_csr_w2 {
            nodes += 1;
        }
        if use_csr_w13
            && self.fwht256_bf16.is_some()
            && matches!(
                moe.experts_w1,
                GpuExpertWeight::AbsVq4d256 { .. } | GpuExpertWeight::AbsVq4096 { .. }
            )
        {
            nodes += 1;
        }
        if use_csr_w2
            && self.fwht256_bf16.is_some()
            && matches!(
                moe.experts_w2,
                GpuExpertWeight::AbsVq4d256 { .. } | GpuExpertWeight::AbsVq4096 { .. }
            )
        {
            nodes += 1;
        }
        nodes
    }
}

// ---------------------------------------------------------------------------
// 3. GPU Weight Representations
// ---------------------------------------------------------------------------

enum GpuLinearWeight {
    Bf16 {
        data: CudaSlice<u16>,
        out_dim: usize,
        in_dim: usize,
    },
    Fp8B32Ue8m0 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
        s_stride: usize,
    },
}

impl GpuLinearWeight {
    fn upload(stream: &Arc<CudaStream>, w: &Dsv41LinearWeight) -> Result<Self> {
        match w {
            Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => {
                let bf16_data = f32_slice_to_bf16_bits(data);
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&bf16_data)?,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
            } => Ok(Self::Fp8B32Ue8m0 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
                s_stride: in_dim.div_ceil(32),
            }),
        }
    }

    fn upload_row_slice(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        row_start: usize,
        row_len: usize,
    ) -> Result<Self> {
        let in_dim = w.in_dim();
        ensure!(row_start + row_len <= w.out_dim());
        match w {
            Dsv41LinearWeight::Bf16 { data, .. } => {
                let slice = &data[row_start * in_dim..(row_start + row_len) * in_dim];
                Ok(Self::Bf16 {
                    data: stream.clone_htod(slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp32 { data, .. } => {
                let slice = f32_slice_to_bf16_bits(
                    &data[row_start * in_dim..(row_start + row_len) * in_dim],
                );
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_stride = in_dim.div_ceil(32);
                if row_start.is_multiple_of(32) {
                    let w_slice = &weight[row_start * in_dim..(row_start + row_len) * in_dim];
                    let sb0 = row_start / 32;
                    let sb_len = row_len.div_ceil(32);
                    let s_slice = &scale[sb0 * s_stride..(sb0 + sb_len) * s_stride];
                    Ok(Self::Fp8B32Ue8m0 {
                        weight: stream.clone_htod(w_slice)?,
                        scale: stream.clone_htod(s_slice)?,
                        out_dim: row_len,
                        in_dim,
                        s_stride,
                    })
                } else {
                    let mut bf16_rows = vec![0u16; row_len * in_dim];
                    for r in 0..row_len {
                        let gr = row_start + r;
                        let s_row = (gr / 32) * s_stride;
                        for c in 0..in_dim {
                            let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                            let v =
                                crate::nvfp4_host::fp8_e4m3_to_f32(weight[gr * in_dim + c]) * sc;
                            bf16_rows[r * in_dim + c] = bf16::from_f32(v).to_bits();
                        }
                    }
                    Ok(Self::Bf16 {
                        data: stream.clone_htod(&bf16_rows)?,
                        out_dim: row_len,
                        in_dim,
                    })
                }
            }
        }
    }

    const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } | Self::Fp8B32Ue8m0 { out_dim, .. } => *out_dim,
        }
    }

    fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data, .. } => (data.len() * size_of::<u16>()) as u64,
            Self::Fp8B32Ue8m0 { weight, scale, .. } => (weight.len() + scale.len()) as u64,
        }
    }
}

fn linear_to_bf16_bytes(w: &Dsv41LinearWeight) -> Vec<u8> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &bits in data {
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        Dsv41LinearWeight::Fp32 { data, .. } => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            out
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut out = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            out
        }
    }
}

enum GpuHeadWeight {
    Linear(GpuLinearWeight),
    Int8Rowwise {
        weight: CudaSlice<u8>,
        scale: CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl GpuHeadWeight {
    fn upload(stream: &Arc<CudaStream>, w: &Dsv41LinearWeight, int8_lm_head: bool) -> Result<Self> {
        if int8_lm_head {
            let out_dim = w.out_dim();
            let in_dim = w.in_dim();
            let bf16_bytes = linear_to_bf16_bytes(w);
            let (q_u8, s_f32) =
                quantize_bf16_slices_to_int8_host(&[(&bf16_bytes, out_dim)], in_dim);
            Ok(Self::Int8Rowwise {
                weight: stream.clone_htod(&q_u8)?,
                scale: stream.clone_htod(&s_f32)?,
                out_dim,
                in_dim,
            })
        } else {
            Ok(Self::Linear(GpuLinearWeight::upload(stream, w)?))
        }
    }

    fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Linear(w) => w.gpu_bytes(),
            Self::Int8Rowwise { weight, scale, .. } => {
                (weight.len() + scale.len() * size_of::<f32>()) as u64
            }
        }
    }
}

fn linear_to_bf16_vec(w: &Dsv41LinearWeight) -> Vec<u16> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => data.clone(),
        Dsv41LinearWeight::Fp32 { data, .. } => f32_slice_to_bf16_bits(data),
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut bf16_rows = vec![0u16; out_dim * in_dim];
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    bf16_rows[r * *in_dim + c] = bf16::from_f32(v).to_bits();
                }
            }
            bf16_rows
        }
    }
}

/// Token embedding storage for [`Dsv41CudaEngine`], [`Dsv41CudaDSpark`], and [`Dsv41CudaDfly2`].
///
/// Keeping `embed.weight` (`[129280, 5120]` BF16 = `1.32 GiB` per host) host-resident via
/// [`Self::HostMmap`] frees `~2.64 GiB` across a 2× DGX Spark cluster while gathering only the
/// `1–6` active rows (`10–60 KiB`) per step in `< 5 µs`.
pub enum Dsv41EmbedStore {
    /// Full `[vocab_size, hidden_size]` BF16 table resident in GPU VRAM.
    Gpu {
        table: CudaSlice<u16>,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Zero-copy read-only `Mmap` over the checkpoint's `embed.weight` BF16 safetensors shard
    /// (`0 B` GPU VRAM; reads only the `1–6` active rows on CPU before HtoD copy).
    HostMmap {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        vocab_size: usize,
        hidden_size: usize,
    },
    /// In-memory host BF16 table (used for synthetic tests or non-BF16 embed checkpoints when
    /// `host_embed = true`).
    HostVec {
        data: Vec<u16>,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl Dsv41EmbedStore {
    fn from_linear(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        host_embed: bool,
    ) -> Result<Self> {
        let vocab_size = w.out_dim();
        let hidden_size = w.in_dim();
        if host_embed {
            Ok(Self::HostVec {
                data: linear_to_bf16_vec(w),
                vocab_size,
                hidden_size,
            })
        } else {
            Ok(Self::Gpu {
                table: upload_bf16_table(stream, w)?,
                vocab_size,
                hidden_size,
            })
        }
    }

    fn from_reader(
        stream: &Arc<CudaStream>,
        uploader: &mut PinnedStreamUploader,
        reader: &mut SafetensorsShardIndex,
        prefix: &str,
        host_embed: bool,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        if host_embed {
            if let Some(m) = reader.open_standalone_mmap_bf16_2d(&w_name)? {
                return Ok(Self::HostMmap {
                    _file: m.file,
                    mmap: m.mmap,
                    data_offset: m.data_offset,
                    vocab_size: m.rows,
                    hidden_size: m.cols,
                });
            }
            let host = reader.load_linear(prefix)?;
            let vocab_size = host.out_dim();
            let hidden_size = host.in_dim();
            Ok(Self::HostVec {
                data: linear_to_bf16_vec(&host),
                vocab_size,
                hidden_size,
            })
        } else {
            let loc = reader.tensor_loc(&w_name)?;
            ensure!(
                loc.shape.len() == 2,
                "expected 2D embed `{w_name}`, got {:?}",
                loc.shape
            );
            let vocab_size = loc.shape[0];
            let hidden_size = loc.shape[1];
            let table = upload_bf16_table_from_reader(stream, uploader, reader, prefix)?;
            Ok(Self::Gpu {
                table,
                vocab_size,
                hidden_size,
            })
        }
    }

    /// Bytes occupied in GPU VRAM (`0` for `HostMmap` and `HostVec`).
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Gpu { table, .. } => (table.len() * size_of::<u16>()) as u64,
            Self::HostMmap { .. } | Self::HostVec { .. } => 0,
        }
    }

    /// Logical BF16 table bytes kept on host/mmap (`0` for `Gpu`).
    #[must_use]
    pub const fn host_bytes(&self) -> u64 {
        match self {
            Self::Gpu { .. } => 0,
            Self::HostMmap {
                vocab_size,
                hidden_size,
                ..
            }
            | Self::HostVec {
                vocab_size,
                hidden_size,
                ..
            } => (*vocab_size * *hidden_size * size_of::<u16>()) as u64,
        }
    }

    /// Concise residency mode label for `[dsv41-mem]` diagnostics.
    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        match self {
            Self::Gpu { .. } => "gpu",
            Self::HostMmap { .. } => "host-mmap",
            Self::HostVec { .. } => "host-vec",
        }
    }

    fn gather_host_rows_bf16(&self, tokens: &[u32], hidden_size: usize) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(tokens.len() * hidden_size);
        match self {
            Self::HostMmap {
                mmap,
                data_offset,
                vocab_size,
                hidden_size: d,
                ..
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                let row_bytes = hidden_size * size_of::<u16>();
                for &tok in tokens {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    let off = *data_offset + row * row_bytes;
                    let slice = &mmap[off..off + row_bytes];
                    #[cfg(target_endian = "little")]
                    {
                        // SAFETY: `u16` accepts any bit pattern; `align_to` validates alignment.
                        let (pre, mid, suf) = unsafe { slice.align_to::<u16>() };
                        if pre.is_empty() && suf.is_empty() {
                            out.extend_from_slice(mid);
                            continue;
                        }
                    }
                    for ch in slice.as_chunks::<2>().0 {
                        out.push(u16::from_le_bytes(*ch));
                    }
                }
            }
            Self::HostVec {
                data,
                vocab_size,
                hidden_size: d,
            } => {
                ensure!(
                    *d == hidden_size,
                    "embed hidden_size ({d}) != expected ({hidden_size})"
                );
                for &tok in tokens {
                    let row = tok as usize;
                    ensure!(
                        row < *vocab_size,
                        "embed token id {row} out of bounds (vocab_size={vocab_size})"
                    );
                    out.extend_from_slice(&data[row * hidden_size..(row + 1) * hidden_size]);
                }
            }
            Self::Gpu { .. } => bail!("gather_host_rows_bf16 called on GPU embed store"),
        }
        Ok(out)
    }

    /// Gathers `tokens` into `dst_gpu` (`[tokens.len(), hc_mult, dim]` BF16).
    ///
    /// On `HostMmap` / `HostVec`, copies ONLY the tiny `[tokens.len(), dim]` BF16 slice (`10 KiB`
    /// per token!) over HtoD, then expands across `hc_mult` streams on GPU when `hc_mult > 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared GPU/host-mmap embed gather helper across backbone, DSpark, and DFly-2"
    )]
    fn gather_expand_to_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        stream: &Arc<CudaStream>,
        tokens: &[u32],
        tok_ids_gpu: &mut CudaSlice<u32>,
        row_scratch_gpu: Option<&mut CudaSlice<u16>>,
        dst_gpu: &mut CudaSlice<u16>,
        hc_mult: usize,
        dim: usize,
    ) -> Result<()> {
        let n_toks = tokens.len();
        match self {
            Self::Gpu { table, .. } => {
                stream.memcpy_htod(tokens, &mut tok_ids_gpu.slice_mut(0..n_toks))?;
                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    table.device_ptr(stream).0,
                    tok_ids_gpu.device_ptr(stream).0,
                    dst_gpu.device_ptr(stream).0,
                    n_toks,
                    hc_mult,
                    dim,
                )
            }
            Self::HostMmap { .. } | Self::HostVec { .. } => {
                let rows = self.gather_host_rows_bf16(tokens, dim)?;
                if hc_mult == 1 {
                    stream.memcpy_htod(&rows, &mut dst_gpu.slice_mut(0..n_toks * dim))?;
                    Ok(())
                } else {
                    let scratch = row_scratch_gpu.ok_or_else(|| {
                        anyhow::anyhow!("row_scratch_gpu required when hc_mult ({hc_mult}) > 1")
                    })?;
                    stream.memcpy_htod(&rows, &mut scratch.slice_mut(0..n_toks * dim))?;
                    kernels.launch_expand_hc_bf16(
                        stream,
                        scratch.device_ptr(stream).0,
                        dst_gpu.device_ptr(stream).0,
                        n_toks,
                        hc_mult,
                        dim,
                    )
                }
            }
        }
    }

    /// Gathers a single token row (`[1, dim]` BF16) into `dst_gpu` for DFly-2 `hidden_correction`.
    #[expect(
        clippy::too_many_arguments,
        reason = "DFly-2 single-token embed helper"
    )]
    fn gather_single_row_to_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        stream: &Arc<CudaStream>,
        known_host_tok: Option<u32>,
        device_tok_slice: &cudarc::driver::CudaView<'_, u32>,
        device_tok_ptr: u64,
        dst_gpu: &mut CudaSlice<u16>,
        dim: usize,
    ) -> Result<()> {
        match self {
            Self::Gpu { table, .. } => kernels.launch_embed_gather_expand_bf16(
                stream,
                table.device_ptr(stream).0,
                device_tok_ptr,
                dst_gpu.device_ptr(stream).0,
                1,
                1,
                dim,
            ),
            Self::HostMmap { .. } | Self::HostVec { .. } => {
                let tok = match known_host_tok {
                    Some(t) => t,
                    None => stream.clone_dtoh(device_tok_slice)?[0],
                };
                let row = self.gather_host_rows_bf16(&[tok], dim)?;
                stream.memcpy_htod(&row, &mut dst_gpu.slice_mut(0..dim))?;
                Ok(())
            }
        }
    }
}

/// Structured GPU & host memory residency breakdown for `[dsv41-mem]` diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41CudaMemStats {
    pub stage_start: usize,
    pub stage_end: usize,
    pub gpu_backbone_bytes: u64,
    pub gpu_drafter_bytes: u64,
    pub gpu_kv_bytes: u64,
    pub gpu_scratch_bytes: u64,
    pub host_embed_bytes: u64,
    pub embed_mode: &'static str,
    pub engram_lru_bytes: u64,
}

impl Dsv41CudaMemStats {
    /// Total GPU VRAM allocated across backbone, drafter(s), KV caches, and scratch arenas.
    #[must_use]
    pub const fn gpu_total_bytes(&self) -> u64 {
        self.gpu_backbone_bytes
            + self.gpu_drafter_bytes
            + self.gpu_kv_bytes
            + self.gpu_scratch_bytes
    }

    /// Formats a clean single-line `[dsv41-mem]` breakdown in GiB.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        format!(
            "[dsv41-mem] stage=[{}..{}) | GPU backbone={:.2} GiB | GPU drafter={:.2} GiB | GPU KV={:.3} GiB | GPU scratch={:.3} GiB | GPU total={:.2} GiB | Host/mmap embed={:.2} GiB ({}) | Engram LRU={:.2} GiB",
            self.stage_start,
            self.stage_end,
            self.gpu_backbone_bytes as f64 / GIB,
            self.gpu_drafter_bytes as f64 / GIB,
            self.gpu_kv_bytes as f64 / GIB,
            self.gpu_scratch_bytes as f64 / GIB,
            self.gpu_total_bytes() as f64 / GIB,
            self.host_embed_bytes as f64 / GIB,
            self.embed_mode,
            self.engram_lru_bytes as f64 / GIB,
        )
    }
}

fn upload_bf16_table(stream: &Arc<CudaStream>, w: &Dsv41LinearWeight) -> Result<CudaSlice<u16>> {
    match w {
        Dsv41LinearWeight::Bf16 { data, .. } => Ok(stream.clone_htod(data)?),
        Dsv41LinearWeight::Fp32 { data, .. } => {
            Ok(stream.clone_htod(&f32_slice_to_bf16_bits(data))?)
        }
        Dsv41LinearWeight::Fp8B32Ue8m0 {
            weight,
            scale,
            out_dim,
            in_dim,
        } => {
            let s_stride = in_dim.div_ceil(32);
            let mut bf16_rows = vec![0u16; out_dim * in_dim];
            for r in 0..*out_dim {
                let s_row = (r / 32) * s_stride;
                for c in 0..*in_dim {
                    let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                    let v = crate::nvfp4_host::fp8_e4m3_to_f32(weight[r * *in_dim + c]) * sc;
                    bf16_rows[r * *in_dim + c] = bf16::from_f32(v).to_bits();
                }
            }
            Ok(stream.clone_htod(&bf16_rows)?)
        }
    }
}

enum GpuExpertWeight {
    Bf16 {
        data: CudaSlice<u16>,
    },
    Nvfp4Pe {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        gs2: CudaSlice<f32>,
    },
    Mxfp4 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
    },
    AbsVq4d256 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    AbsVq4096 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
}

impl GpuExpertWeight {
    fn upload(stream: &Arc<CudaStream>, w: &Dsv41ExpertWeight) -> Result<Self> {
        match w {
            Dsv41ExpertWeight::Bf16 { data, .. } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
            }),
            Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                ..
            } => Ok(Self::Nvfp4Pe {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(weight_scale)?,
                gs2: stream.clone_htod(weight_scale_2)?,
            }),
            Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => Ok(Self::Mxfp4 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
            }),
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4d256 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4096 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
        }
    }

    fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data } => (data.len() * size_of::<u16>()) as u64,
            Self::Nvfp4Pe { weight, scale, gs2 } => {
                (weight.len() + scale.len() + gs2.len() * size_of::<f32>()) as u64
            }
            Self::Mxfp4 { weight, scale } => (weight.len() + scale.len()) as u64,
            Self::AbsVq4d256 { codes, scales, .. } | Self::AbsVq4096 { codes, scales, .. } => {
                (codes.len() + scales.len() * size_of::<u16>()) as u64
            }
        }
    }
}

struct GpuHcWeights {
    fn_w_bf16: GpuLinearWeight,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

impl GpuHcWeights {
    fn upload(
        stream: &Arc<CudaStream>,
        hc_w: &Dsv41HcWeights,
        hc: usize,
        d: usize,
    ) -> Result<Self> {
        let mix_hc = (2 + hc) * hc;
        let fn_bf16 = Dsv41LinearWeight::Bf16 {
            data: f32_slice_to_bf16_bits(&hc_w.fn_w),
            out_dim: mix_hc,
            in_dim: hc * d,
        };
        Ok(Self {
            fn_w_bf16: GpuLinearWeight::upload(stream, &fn_bf16)?,
            base: stream.clone_htod(&hc_w.base)?,
            scale: stream.clone_htod(&hc_w.scale)?,
        })
    }

    fn gpu_bytes(&self) -> u64 {
        self.fn_w_bf16.gpu_bytes()
            + ((self.base.len() + self.scale.len()) * size_of::<f32>()) as u64
    }
}

struct GpuEngramWeights {
    layer_hash_index: usize,
    table: Dsv41EngramTable,
    wk: GpuLinearWeight,
    wv: GpuLinearWeight,
    qk_weight: CudaSlice<u16>,
    in_dim: usize,
}

impl GpuEngramWeights {
    fn gpu_bytes(&self) -> u64 {
        self.wk.gpu_bytes() + self.wv.gpu_bytes() + (self.qk_weight.len() * size_of::<u16>()) as u64
    }
}

struct GpuCompressorWeights {
    norm_bf16: CudaSlice<u16>,
    norm_f32: Vec<f32>,
    wkv: GpuLinearWeight,
    wgate: Option<GpuLinearWeight>,
}

impl GpuCompressorWeights {
    fn gpu_bytes(&self) -> u64 {
        (self.norm_bf16.len() * size_of::<u16>()) as u64
            + self.wkv.gpu_bytes()
            + self.wgate.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
    }
}

struct GpuIndexerWeights {
    owns_k: bool,
    wq_b: GpuLinearWeight,
    weights_proj: GpuLinearWeight,
    wk: Option<GpuLinearWeight>,
    k_norm_bf16: Option<CudaSlice<u16>>,
}

impl GpuIndexerWeights {
    fn gpu_bytes(&self) -> u64 {
        self.wq_b.gpu_bytes()
            + self.weights_proj.gpu_bytes()
            + self.wk.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
            + self
                .k_norm_bf16
                .as_ref()
                .map_or(0, |b| (b.len() * size_of::<u16>()) as u64)
    }
}

struct GpuAttentionWeights {
    attn_sink: CudaSlice<f32>,
    wq_a: GpuLinearWeight,
    q_norm: CudaSlice<u16>,
    wq_b: GpuLinearWeight,
    wkv: GpuLinearWeight,
    kv_norm: CudaSlice<u16>,
    wo_a_groups: Vec<GpuLinearWeight>,
    wo_b: GpuLinearWeight,
    compressor: Option<GpuCompressorWeights>,
    indexer: Option<GpuIndexerWeights>,
}

impl GpuAttentionWeights {
    fn gpu_bytes(&self) -> u64 {
        (self.attn_sink.len() * size_of::<f32>()
            + (self.q_norm.len() + self.kv_norm.len()) * size_of::<u16>()) as u64
            + self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wkv.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self
                .compressor
                .as_ref()
                .map_or(0, GpuCompressorWeights::gpu_bytes)
            + self
                .indexer
                .as_ref()
                .map_or(0, GpuIndexerWeights::gpu_bytes)
    }
}

struct GpuMoeWeights {
    gate_weight: GpuLinearWeight,
    gate_bias: CudaSlice<f32>,
    experts_w1: GpuExpertWeight,
    experts_w2: GpuExpertWeight,
    experts_w3: GpuExpertWeight,
    shared_w1: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    shared_w3: GpuLinearWeight,
}

#[derive(Clone, Copy)]
struct GpuMoeWeightsRef<'a> {
    gate_weight: &'a GpuLinearWeight,
    gate_bias: &'a CudaSlice<f32>,
    experts_w1: &'a GpuExpertWeight,
    experts_w2: &'a GpuExpertWeight,
    experts_w3: &'a GpuExpertWeight,
    shared_w1: &'a GpuLinearWeight,
    shared_w2: &'a GpuLinearWeight,
    shared_w3: &'a GpuLinearWeight,
}

impl GpuMoeWeights {
    const fn as_ref(&self) -> GpuMoeWeightsRef<'_> {
        GpuMoeWeightsRef {
            gate_weight: &self.gate_weight,
            gate_bias: &self.gate_bias,
            experts_w1: &self.experts_w1,
            experts_w2: &self.experts_w2,
            experts_w3: &self.experts_w3,
            shared_w1: &self.shared_w1,
            shared_w2: &self.shared_w2,
            shared_w3: &self.shared_w3,
        }
    }

    fn upload(stream: &Arc<CudaStream>, ffn: &Dsv41MoeWeights) -> Result<Self> {
        Ok(Self {
            gate_weight: GpuLinearWeight::upload(stream, &ffn.gate_weight)?,
            gate_bias: stream.clone_htod(&ffn.gate_bias)?,
            experts_w1: GpuExpertWeight::upload(stream, &ffn.experts_w1)?,
            experts_w2: GpuExpertWeight::upload(stream, &ffn.experts_w2)?,
            experts_w3: GpuExpertWeight::upload(stream, &ffn.experts_w3)?,
            shared_w1: GpuLinearWeight::upload(stream, &ffn.shared_w1)?,
            shared_w2: GpuLinearWeight::upload(stream, &ffn.shared_w2)?,
            shared_w3: GpuLinearWeight::upload(stream, &ffn.shared_w3)?,
        })
    }

    fn gpu_bytes(&self) -> u64 {
        self.gate_weight.gpu_bytes()
            + (self.gate_bias.len() * size_of::<f32>()) as u64
            + self.experts_w1.gpu_bytes()
            + self.experts_w2.gpu_bytes()
            + self.experts_w3.gpu_bytes()
            + self.shared_w1.gpu_bytes()
            + self.shared_w2.gpu_bytes()
            + self.shared_w3.gpu_bytes()
    }
}

struct GpuLayerWeights {
    layer_id: usize,
    engram: Option<GpuEngramWeights>,
    attn_norm: CudaSlice<u16>,
    attn: GpuAttentionWeights,
    ffn_norm: CudaSlice<u16>,
    ffn: GpuMoeWeights,
    hc_attn: GpuHcWeights,
    hc_ffn: GpuHcWeights,
}

impl GpuLayerWeights {
    fn upload(stream: &Arc<CudaStream>, cfg: &Dsv41Config, lw: &Dsv41LayerWeights) -> Result<Self> {
        let hc = cfg.hc_mult;
        let d = cfg.hidden_size;
        let engram = if let Some(ref eng) = lw.engram {
            let wk = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, 0, hc * d)?;
            let wv = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, hc * d, d)?;
            let qk_prod: Vec<u16> = eng
                .q_weight
                .iter()
                .zip(&eng.k_weight)
                .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                .collect();
            Some(GpuEngramWeights {
                layer_hash_index: eng.layer_hash_index,
                table: eng.table.clone(),
                wk,
                wv,
                qk_weight: stream.clone_htod(&qk_prod)?,
                in_dim: eng.wkv.in_dim(),
            })
        } else {
            None
        };

        let wo_a_groups = upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?;

        let compressor = if let Some(ref comp) = lw.attn.compressor {
            Some(GpuCompressorWeights {
                norm_bf16: stream.clone_htod(&f32_slice_to_bf16_bits(&comp.norm))?,
                norm_f32: comp.norm.clone(),
                wkv: GpuLinearWeight::upload(stream, &comp.wkv)?,
                wgate: comp
                    .wgate
                    .as_ref()
                    .map(|wg| GpuLinearWeight::upload(stream, wg))
                    .transpose()?,
            })
        } else {
            None
        };

        let indexer = if let Some(ref idx) = lw.attn.indexer {
            Some(GpuIndexerWeights {
                owns_k: idx.owns_k,
                wq_b: GpuLinearWeight::upload(stream, &idx.wq_b)?,
                weights_proj: GpuLinearWeight::upload(stream, &idx.weights_proj)?,
                wk: idx
                    .wk
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                k_norm_bf16: idx
                    .k_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
            })
        } else {
            None
        };

        let attn = GpuAttentionWeights {
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: GpuLinearWeight::upload(stream, &lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups,
            wo_b: GpuLinearWeight::upload(stream, &lw.attn.wo_b)?,
            compressor,
            indexer,
        };

        let ffn = GpuMoeWeights::upload(stream, &lw.ffn)?;
        Ok(Self {
            layer_id: lw.layer_id,
            engram,
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            ffn,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, hc, d)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, hc, d)?,
        })
    }

    fn gpu_bytes(&self) -> u64 {
        self.engram.as_ref().map_or(0, GpuEngramWeights::gpu_bytes)
            + ((self.attn_norm.len() + self.ffn_norm.len()) * size_of::<u16>()) as u64
            + self.attn.gpu_bytes()
            + self.ffn.gpu_bytes()
            + self.hc_attn.gpu_bytes()
            + self.hc_ffn.gpu_bytes()
    }
}

fn upload_wo_a_groups(
    stream: &Arc<CudaStream>,
    wo_a: &Dsv41LinearWeight,
    o_groups: usize,
    o_lora_rank: usize,
) -> Result<Vec<GpuLinearWeight>> {
    let mut out = Vec::with_capacity(o_groups);
    for g in 0..o_groups {
        out.push(GpuLinearWeight::upload_row_slice(
            stream,
            wo_a,
            g * o_lora_rank,
            o_lora_rank,
        )?);
    }
    Ok(out)
}

/// Zero-copy HtoD copy of little-endian `u16` bytes directly from an mmap slice when aligned,
/// falling back to a conversion buffer only for unaligned headers.
fn htod_u16_le_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u16>> {
    ensure!(
        bytes.len().is_multiple_of(2),
        "expected even byte length for u16 tensor, got {}",
        bytes.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` has no invalid bit patterns; `align_to` checks alignment & length.
        let (pre, mid, suf) = unsafe { bytes.align_to::<u16>() };
        if pre.is_empty() && suf.is_empty() {
            return Ok(stream.clone_htod(mid)?);
        }
    }
    let vals: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    Ok(stream.clone_htod(&vals)?)
}

/// Zero-copy HtoD copy of little-endian `f32` bytes directly from an mmap slice when aligned.
fn htod_f32_le_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "expected multiple-of-4 byte length for f32 tensor, got {}",
        bytes.len()
    );
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` accepts all 32-bit bit patterns; `align_to` checks alignment & length.
        let (pre, mid, suf) = unsafe { bytes.align_to::<f32>() };
        if pre.is_empty() && suf.is_empty() {
            return Ok(stream.clone_htod(mid)?);
        }
    }
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(stream.clone_htod(&vals)?)
}

/// Default pinned host staging buffer size per double-buffer slot (`32 MiB` × 2 = `64 MiB`).
const PINNED_STAGE_BUF_BYTES: usize = 32 * 1024 * 1024;
/// Minimum tensor / contiguous expert-array byte size routed through [`PinnedStreamUploader`].
const PINNED_LARGE_TENSOR_THRESHOLD: usize = 1024 * 1024;
/// Default worker thread count for parallel `pread` slices (`6–8` saturates Gen4 NVMe queues).
const PINNED_DEFAULT_THREADS: usize = 8;
/// Target per-worker `pread` slice size (`2–4 MiB`) inside each `32 MiB` staging chunk.
const PINNED_MIN_SLICE_BYTES: usize = 2 * 1024 * 1024;
const PINNED_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone)]
pub(crate) struct UploadSegment {
    pub(crate) file: Arc<File>,
    pub(crate) file_offset: u64,
    pub(crate) byte_len: usize,
}

/// Reusable double-buffered page-locked host staging uploader with multi-threaded positional
/// `pread` (`FileExt::read_exact_at`) and per-chunk `POSIX_FADV_DONTNEED` eviction.
///
/// Overlaps `6–8` worker threads filling pinned buffer `A` from disk (`2–4 MiB` slices) with
/// asynchronous `cuMemcpyHtoDAsync_v2` DMA from pinned buffer `B` directly into pre-allocated
/// GPU memory, keeping OS page cache near `0 GiB`.
pub(crate) struct PinnedStreamUploader {
    bufs: [PinnedHostSlice<u8>; 2],
    events: [CudaEvent; 2],
    in_flight: [bool; 2],
    next_slot: usize,
    buf_bytes: usize,
    num_threads: usize,
    large_threshold: usize,
}

impl Drop for PinnedStreamUploader {
    fn drop(&mut self) {
        for slot in 0..2 {
            if self.in_flight[slot] {
                let _ = self.events[slot].synchronize();
                self.in_flight[slot] = false;
            }
        }
    }
}

impl PinnedStreamUploader {
    /// Creates a default `2 × 32 MiB` double-buffered pinned uploader using `6–8` worker threads.
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map_or(PINNED_DEFAULT_THREADS, |n| n.get().clamp(6, 8));
        Self::with_config(
            stream,
            PINNED_STAGE_BUF_BYTES,
            threads,
            PINNED_LARGE_TENSOR_THRESHOLD,
        )
    }

    /// Creates a pinned uploader with explicit buffer size, thread count, and size threshold.
    pub(crate) fn with_config(
        stream: &Arc<CudaStream>,
        buf_bytes: usize,
        num_threads: usize,
        large_threshold: usize,
    ) -> Result<Self> {
        ensure!(
            buf_bytes >= 4096 && buf_bytes.is_multiple_of(4),
            "pinned staging buffer size ({buf_bytes}) must be >= 4096 and 4-byte aligned"
        );
        let ctx = stream.context();
        let alloc_buf = || -> Result<PinnedHostSlice<u8>> {
            // SAFETY: immediately zero-initialized below before any slice reference is formed.
            let mut buf =
                unsafe { ctx.alloc_pinned_with_flags::<u8>(buf_bytes, 0) }.with_context(|| {
                    format!("allocating {} MiB pinned staging buffer", buf_bytes >> 20)
                })?;
            let ptr = buf.as_mut_ptr()?;
            // SAFETY: `ptr` owns `buf_bytes` writable bytes in page-locked host memory.
            unsafe {
                std::ptr::write_bytes(ptr, 0, buf_bytes);
            }
            Ok(buf)
        };
        let b0 = alloc_buf()?;
        let b1 = alloc_buf()?;
        let e0 = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .context("creating pinned uploader event 0")?;
        let e1 = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .context("creating pinned uploader event 1")?;
        Ok(Self {
            bufs: [b0, b1],
            events: [e0, e1],
            in_flight: [false, false],
            next_slot: 0,
            buf_bytes,
            num_threads: num_threads.max(1),
            large_threshold,
        })
    }

    /// Waits for all in-flight asynchronous HtoD transfers from both staging buffers to finish.
    pub(crate) fn flush(&mut self) -> Result<()> {
        for slot in 0..2 {
            if self.in_flight[slot] {
                self.events[slot].synchronize()?;
                self.in_flight[slot] = false;
            }
        }
        Ok(())
    }

    fn acquire_slot(&mut self) -> Result<usize> {
        let slot = self.next_slot;
        self.next_slot ^= 1;
        if self.in_flight[slot] {
            self.events[slot].synchronize()?;
            self.in_flight[slot] = false;
        }
        Ok(slot)
    }

    fn parallel_pread_into(
        num_threads: usize,
        dst: &mut [u8],
        ops: &[(Arc<File>, u64, usize)],
    ) -> Result<()> {
        let mut tasks: Vec<(&mut [u8], &Arc<File>, u64)> = Vec::with_capacity(ops.len());
        let mut rem = dst;
        for (file, off, len) in ops {
            let (head, tail) = rem.split_at_mut(*len);
            tasks.push((head, file, *off));
            rem = tail;
        }
        ensure!(
            rem.is_empty(),
            "parallel_pread_into op length sum mismatch ({} bytes remaining)",
            rem.len()
        );
        if tasks.len() <= 1 || num_threads <= 1 {
            for (slice, file, off) in tasks {
                read_exact_at_file(file, off, slice)
                    .with_context(|| format!("pread {} bytes at offset {off}", slice.len()))?;
                fadvise_dontneed_range(file, off, slice.len() as u64);
            }
            return Ok(());
        }

        let n_workers = num_threads.min(tasks.len());
        let mut buckets: Vec<Vec<(&mut [u8], &Arc<File>, u64)>> =
            (0..n_workers).map(|_| Vec::new()).collect();
        for (idx, task) in tasks.into_iter().enumerate() {
            buckets[idx % n_workers].push(task);
        }

        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let handles: Vec<_> = buckets
                .into_iter()
                .map(|bucket| {
                    s.spawn(move || -> Result<()> {
                        for (slice, file, off) in bucket {
                            read_exact_at_file(file, off, slice).with_context(|| {
                                format!("pread {} bytes at offset {off}", slice.len())
                            })?;
                            fadvise_dontneed_range(file, off, slice.len() as u64);
                        }
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(anyhow::anyhow!("pread worker thread panicked"));
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn upload_segments_raw(
        &mut self,
        stream: &Arc<CudaStream>,
        dev_ptr: u64,
        total_bytes: usize,
        segments: &[UploadSegment],
    ) -> Result<()> {
        let seg_sum: usize = segments.iter().map(|s| s.byte_len).sum();
        ensure!(
            seg_sum == total_bytes,
            "PinnedStreamUploader segment sum ({seg_sum}) != total_bytes ({total_bytes})"
        );
        if total_bytes == 0 {
            return Ok(());
        }

        let mut seg_idx = 0usize;
        let mut seg_off = 0usize;
        let mut dst_off = 0usize;
        let mut ops: Vec<(Arc<File>, u64, usize)> = Vec::new();

        while dst_off < total_bytes {
            let chunk_len = (total_bytes - dst_off).min(self.buf_bytes);
            let slice_cap = if chunk_len >= PINNED_MIN_SLICE_BYTES * 2 {
                (chunk_len / self.num_threads).clamp(PINNED_MIN_SLICE_BYTES, PINNED_MAX_SLICE_BYTES)
            } else {
                let min_slice = if self.buf_bytes >= 256 * 1024 {
                    64 * 1024
                } else {
                    4096
                };
                chunk_len.div_ceil(self.num_threads).max(min_slice)
            };

            ops.clear();
            let mut filled = 0usize;
            while filled < chunk_len {
                let seg = &segments[seg_idx];
                let avail = seg.byte_len - seg_off;
                let mut take = avail.min(chunk_len - filled);
                let mut cur_file_off = seg.file_offset + seg_off as u64;
                seg_off += take;
                filled += take;
                while take > 0 {
                    let piece = take.min(slice_cap);
                    ops.push((Arc::clone(&seg.file), cur_file_off, piece));
                    cur_file_off += piece as u64;
                    take -= piece;
                }
                if seg_off == seg.byte_len {
                    seg_idx += 1;
                    seg_off = 0;
                }
            }

            let slot = self.acquire_slot()?;
            {
                let buf_slice = &mut self.bufs[slot].as_mut_slice()?[..chunk_len];
                Self::parallel_pread_into(self.num_threads, buf_slice, &ops)?;
            }
            let host_ptr = self.bufs[slot].as_mut_ptr()?.cast_const();
            // SAFETY: `host_ptr` points to `chunk_len <= self.buf_bytes` initialized bytes of
            // page-locked host memory that will not be overwritten until `self.events[slot]`
            // completes; `dev_ptr + dst_off` lies within the live device allocation of
            // `total_bytes` bytes.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dev_ptr + dst_off as u64,
                    host_ptr.cast::<c_void>(),
                    chunk_len,
                    stream.cu_stream(),
                )
            }
            .result()
            .context("cuMemcpyHtoDAsync_v2 in PinnedStreamUploader")?;
            self.events[slot].record(stream)?;
            self.in_flight[slot] = true;
            dst_off += chunk_len;
        }
        Ok(())
    }

    /// Uploads a contiguous sequence of file segments into a newly allocated `CudaSlice<u8>`.
    pub(crate) fn upload_segments_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        segments: &[UploadSegment],
        total_bytes: usize,
    ) -> Result<CudaSlice<u8>> {
        if total_bytes == 0 {
            return Ok(stream.alloc_zeros::<u8>(0)?);
        }
        if total_bytes < self.large_threshold {
            let mut host = vec![0u8; total_bytes];
            let mut off = 0usize;
            for seg in segments {
                read_exact_at_file(
                    &seg.file,
                    seg.file_offset,
                    &mut host[off..off + seg.byte_len],
                )?;
                fadvise_dontneed_range(&seg.file, seg.file_offset, seg.byte_len as u64);
                off += seg.byte_len;
            }
            ensure!(off == total_bytes);
            return Ok(stream.clone_htod(&host)?);
        }
        // SAFETY: `upload_segments_raw` overwrites all `total_bytes` bytes before return.
        let mut dst: CudaSlice<u8> = unsafe { stream.alloc(total_bytes)? };
        {
            let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
            self.upload_segments_raw(stream, dev_ptr, total_bytes, segments)?;
        }
        Ok(dst)
    }

    fn upload_file_range_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<u8>> {
        let file = reader.shard_file(shard_path)?;
        self.upload_segments_u8(
            stream,
            &[UploadSegment {
                file,
                file_offset: abs_offset,
                byte_len,
            }],
            byte_len,
        )
    }

    fn upload_file_range_u16_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            byte_len.is_multiple_of(2),
            "expected even byte length for u16 tensor, got {byte_len}"
        );
        if byte_len == 0 {
            return Ok(stream.alloc_zeros::<u16>(0)?);
        }
        let file = reader.shard_file(shard_path)?;
        #[cfg(target_endian = "little")]
        if byte_len >= self.large_threshold {
            // SAFETY: `upload_segments_raw` overwrites all `byte_len` bytes before return.
            let mut dst: CudaSlice<u16> = unsafe { stream.alloc(byte_len / 2)? };
            {
                let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
                self.upload_segments_raw(
                    stream,
                    dev_ptr,
                    byte_len,
                    &[UploadSegment {
                        file,
                        file_offset: abs_offset,
                        byte_len,
                    }],
                )?;
            }
            return Ok(dst);
        }
        let mut host = vec![0u8; byte_len];
        read_exact_at_file(&file, abs_offset, &mut host)?;
        fadvise_dontneed_range(&file, abs_offset, byte_len as u64);
        htod_u16_le_bytes(stream, &host)
    }

    fn upload_file_range_f32_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            byte_len.is_multiple_of(4),
            "expected multiple-of-4 byte length for f32 tensor, got {byte_len}"
        );
        if byte_len == 0 {
            return Ok(stream.alloc_zeros::<f32>(0)?);
        }
        let file = reader.shard_file(shard_path)?;
        #[cfg(target_endian = "little")]
        if byte_len >= self.large_threshold {
            // SAFETY: `upload_segments_raw` overwrites all `byte_len` bytes before return.
            let mut dst: CudaSlice<f32> = unsafe { stream.alloc(byte_len / 4)? };
            {
                let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
                self.upload_segments_raw(
                    stream,
                    dev_ptr,
                    byte_len,
                    &[UploadSegment {
                        file,
                        file_offset: abs_offset,
                        byte_len,
                    }],
                )?;
            }
            return Ok(dst);
        }
        let mut host = vec![0u8; byte_len];
        read_exact_at_file(&file, abs_offset, &mut host)?;
        fadvise_dontneed_range(&file, abs_offset, byte_len as u64);
        htod_f32_le_bytes(stream, &host)
    }

    fn upload_tensor_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<u8>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_u8(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    fn upload_tensor_u16_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<u16>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_u16_le(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    fn upload_tensor_f32_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<f32>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_f32_le(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    /// Streams a large 2D BF16 `lm_head` weight from disk in parallel row chunks, quantizes each
    /// row chunk to symmetric per-row INT8 in parallel directly into the pinned double buffer, and
    /// uploads via `cuMemcpyHtoDAsync_v2` (bit-exact with `quantize_bf16_slices_to_int8_host`).
    fn upload_bf16_head_as_int8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        loc: &TensorLoc,
    ) -> Result<(CudaSlice<u8>, CudaSlice<f32>)> {
        let out_dim = loc.shape[0];
        let in_dim = loc.shape[1];
        let row_bf16_bytes = in_dim * 2;
        ensure!(
            loc.byte_len == out_dim * row_bf16_bytes,
            "BF16 head byte_len ({}) != shape {:?} * 2",
            loc.byte_len,
            loc.shape
        );
        let file = reader.shard_file(&loc.shard_path)?;
        if loc.byte_len < self.large_threshold {
            let mut bf16_bytes = vec![0u8; loc.byte_len];
            read_exact_at_file(&file, loc.abs_offset, &mut bf16_bytes)?;
            fadvise_dontneed_range(&file, loc.abs_offset, loc.byte_len as u64);
            let (q_u8, s_f32) =
                quantize_bf16_slices_to_int8_host(&[(&bf16_bytes, out_dim)], in_dim);
            return Ok((stream.clone_htod(&q_u8)?, stream.clone_htod(&s_f32)?));
        }

        let rows_per_chunk = (self.buf_bytes / row_bf16_bytes).clamp(1, out_dim);
        let mut bf16_chunk = vec![0u8; rows_per_chunk * row_bf16_bytes];
        let mut scales_host = vec![0.0f32; out_dim];
        // SAFETY: every row `0..out_dim` is written below before return.
        let mut weight: CudaSlice<u8> = unsafe { stream.alloc(out_dim * in_dim)? };
        {
            let (dev_ptr, _guard) = weight.device_ptr_mut(stream);
            let mut row_start = 0usize;
            while row_start < out_dim {
                let n_rows = (out_dim - row_start).min(rows_per_chunk);
                let chunk_bf16_len = n_rows * row_bf16_bytes;
                let file_base = loc.abs_offset + (row_start * row_bf16_bytes) as u64;

                let n_workers = self.num_threads.min(n_rows.max(1));
                let rows_per_w = n_rows.div_ceil(n_workers);
                let mut ops = Vec::with_capacity(n_workers);
                let mut r_cur = 0usize;
                while r_cur < n_rows {
                    let rc = (n_rows - r_cur).min(rows_per_w);
                    ops.push((
                        Arc::clone(&file),
                        file_base + (r_cur * row_bf16_bytes) as u64,
                        rc * row_bf16_bytes,
                    ));
                    r_cur += rc;
                }
                Self::parallel_pread_into(
                    self.num_threads,
                    &mut bf16_chunk[..chunk_bf16_len],
                    &ops,
                )?;

                let slot = self.acquire_slot()?;
                let q_bytes = n_rows * in_dim;
                {
                    let q_dst = &mut self.bufs[slot].as_mut_slice()?[..q_bytes];
                    let s_dst = &mut scales_host[row_start..row_start + n_rows];
                    let bf16_src = &bf16_chunk[..chunk_bf16_len];
                    if n_workers <= 1 {
                        let (q_u8, s_f32) =
                            quantize_bf16_slices_to_int8_host(&[(bf16_src, n_rows)], in_dim);
                        q_dst.copy_from_slice(&q_u8);
                        s_dst.copy_from_slice(&s_f32);
                    } else {
                        std::thread::scope(|s| {
                            let mut q_rem = q_dst;
                            let mut s_rem = s_dst;
                            let mut r_off = 0usize;
                            while r_off < n_rows {
                                let rc = (n_rows - r_off).min(rows_per_w);
                                let (qh, qt) = q_rem.split_at_mut(rc * in_dim);
                                let (sh, st) = s_rem.split_at_mut(rc);
                                let src_part = &bf16_src
                                    [r_off * row_bf16_bytes..(r_off + rc) * row_bf16_bytes];
                                s.spawn(move || {
                                    let (q_u8, s_f32) = quantize_bf16_slices_to_int8_host(
                                        &[(src_part, rc)],
                                        in_dim,
                                    );
                                    qh.copy_from_slice(&q_u8);
                                    sh.copy_from_slice(&s_f32);
                                });
                                q_rem = qt;
                                s_rem = st;
                                r_off += rc;
                            }
                        });
                    }
                }
                let host_ptr = self.bufs[slot].as_mut_ptr()?.cast_const();
                // SAFETY: `host_ptr` holds `q_bytes <= self.buf_bytes` initialized bytes and is
                // guarded by `self.events[slot]`; `dev_ptr + row_start * in_dim` lies in `weight`.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dev_ptr + (row_start * in_dim) as u64,
                        host_ptr.cast::<c_void>(),
                        q_bytes,
                        stream.cu_stream(),
                    )
                }
                .result()
                .context("cuMemcpyHtoDAsync_v2 INT8 lm_head chunk")?;
                self.events[slot].record(stream)?;
                self.in_flight[slot] = true;
                row_start += n_rows;
            }
        }
        let scale = stream.clone_htod(&scales_host)?;
        Ok((weight, scale))
    }
}

fn upload_linear_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<GpuLinearWeight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let has_scale = reader.contains(&s_name);
    let w_loc = reader.tensor_loc(&w_name)?;
    ensure!(
        w_loc.shape.len() == 2,
        "expected 2D linear `{w_name}`, got {:?}",
        w_loc.shape
    );
    let out_dim = w_loc.shape[0];
    let in_dim = w_loc.shape[1];
    match w_loc.dtype.as_str() {
        "F8_E4M3" | "U8" if has_scale => {
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset,
                w_loc.byte_len,
            )?;
            let scale = uploader.upload_tensor_u8(stream, reader, &s_name)?;
            Ok(GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride: in_dim.div_ceil(32),
            })
        }
        "BF16" => Ok(GpuLinearWeight::Bf16 {
            data: uploader.upload_file_range_u16_le(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset,
                w_loc.byte_len,
            )?,
            out_dim,
            in_dim,
        }),
        "F32" => {
            let (_, w_bytes) = reader.read_bytes(&w_name)?;
            let bf16_vals: Vec<u16> = w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect();
            Ok(GpuLinearWeight::Bf16 {
                data: stream.clone_htod(&bf16_vals)?,
                out_dim,
                in_dim,
            })
        }
        other => bail!("unsupported linear dtype `{other}` for `{w_name}`"),
    }
}

fn upload_linear_row_slice_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    row_start: usize,
    row_len: usize,
) -> Result<GpuLinearWeight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let has_scale = reader.contains(&s_name);
    let w_loc = reader.tensor_loc(&w_name)?;
    ensure!(w_loc.shape.len() == 2);
    let out_dim = w_loc.shape[0];
    let in_dim = w_loc.shape[1];
    ensure!(row_start + row_len <= out_dim);
    match w_loc.dtype.as_str() {
        "BF16" => {
            let byte_off = (row_start * in_dim * 2) as u64;
            let byte_len = row_len * in_dim * 2;
            Ok(GpuLinearWeight::Bf16 {
                data: uploader.upload_file_range_u16_le(
                    stream,
                    reader,
                    &w_loc.shard_path,
                    w_loc.abs_offset + byte_off,
                    byte_len,
                )?,
                out_dim: row_len,
                in_dim,
            })
        }
        "F32" => {
            let (_, w_bytes) = reader.read_bytes(&w_name)?;
            let slice = &w_bytes[row_start * in_dim * 4..(row_start + row_len) * in_dim * 4];
            let bf16_vals: Vec<u16> = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect();
            Ok(GpuLinearWeight::Bf16 {
                data: stream.clone_htod(&bf16_vals)?,
                out_dim: row_len,
                in_dim,
            })
        }
        "F8_E4M3" | "U8" if has_scale && row_start.is_multiple_of(32) => {
            let s_stride = in_dim.div_ceil(32);
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset + (row_start * in_dim) as u64,
                row_len * in_dim,
            )?;
            let s_loc = reader.tensor_loc(&s_name)?;
            let sb0 = row_start / 32;
            let sb_len = row_len.div_ceil(32);
            let scale = uploader.upload_file_range_u8(
                stream,
                reader,
                &s_loc.shard_path,
                s_loc.abs_offset + (sb0 * s_stride) as u64,
                sb_len * s_stride,
            )?;
            Ok(GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim: row_len,
                in_dim,
                s_stride,
            })
        }
        _ => {
            let host = reader.load_linear(prefix)?;
            GpuLinearWeight::upload_row_slice(stream, &host, row_start, row_len)
        }
    }
}

fn upload_wo_a_groups_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    o_groups: usize,
    o_lora_rank: usize,
) -> Result<Vec<GpuLinearWeight>> {
    let mut out = Vec::with_capacity(o_groups);
    for g in 0..o_groups {
        out.push(upload_linear_row_slice_from_reader(
            stream,
            uploader,
            reader,
            prefix,
            g * o_lora_rank,
            o_lora_rank,
        )?);
    }
    Ok(out)
}

fn upload_bf16_table_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<CudaSlice<u16>> {
    let w_name = format!("{prefix}.weight");
    let w_loc = reader.tensor_loc(&w_name)?;
    if w_loc.dtype == "BF16" {
        return uploader.upload_file_range_u16_le(
            stream,
            reader,
            &w_loc.shard_path,
            w_loc.abs_offset,
            w_loc.byte_len,
        );
    }
    let host = reader.load_linear(prefix)?;
    upload_bf16_table(stream, &host)
}

fn upload_head_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    int8_lm_head: bool,
) -> Result<GpuHeadWeight> {
    if !int8_lm_head {
        return Ok(GpuHeadWeight::Linear(upload_linear_from_reader(
            stream, uploader, reader, prefix,
        )?));
    }
    let w_name = format!("{prefix}.weight");
    let w_loc = reader.tensor_loc(&w_name)?;
    if w_loc.dtype == "BF16" && w_loc.shape.len() == 2 {
        let out_dim = w_loc.shape[0];
        let in_dim = w_loc.shape[1];
        let (weight, scale) = uploader.upload_bf16_head_as_int8(stream, reader, &w_loc)?;
        return Ok(GpuHeadWeight::Int8Rowwise {
            weight,
            scale,
            out_dim,
            in_dim,
        });
    }
    let host = reader.load_linear(prefix)?;
    GpuHeadWeight::upload(stream, &host, true)
}

fn upload_hc_from_reader(
    stream: &Arc<CudaStream>,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    hc: usize,
    d: usize,
) -> Result<GpuHcWeights> {
    let fn_w = reader.load_f32_vec(&format!("{prefix}_fn"))?;
    let base = reader.load_f32_vec(&format!("{prefix}_base"))?;
    let sc = reader.load_f32_vec(&format!("{prefix}_scale"))?;
    ensure!(sc.len() == 3, "`{prefix}_scale` len {} != 3", sc.len());
    let hc_w = Dsv41HcWeights {
        fn_w,
        base,
        scale: [sc[0], sc[1], sc[2]],
    };
    GpuHcWeights::upload(stream, &hc_w, hc, d)
}

fn upload_packed_expert_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    fmt: MoeMatrixFormat,
    group_shift: u32,
) -> Result<GpuExpertWeight> {
    let base = format!("{prefix}.experts.{proj}");
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::AbsVq4096 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::Nvfp4 => {
            let weight = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scale =
                uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight_scale"))?;
            let gs2 =
                uploader.upload_tensor_f32_le(stream, reader, &format!("{base}.weight_scale_2"))?;
            Ok(GpuExpertWeight::Nvfp4Pe { weight, scale, gs2 })
        }
        other => bail!("unsupported packed DeepSeek-V4.1 expert format {other:?}"),
    }
}

fn upload_raw_nvfp4_experts_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    num_experts: usize,
) -> Result<GpuExpertWeight> {
    let first_w = format!("{prefix}.experts.0.{proj}.weight");
    let w0 = reader.tensor_loc(&first_w)?;
    ensure!(w0.shape.len() == 2);
    let out_dim = w0.shape[0];
    let packed_k = w0.shape[1];
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * (packed_k / 8);

    let mut w_segs = Vec::with_capacity(num_experts);
    let mut s_segs = Vec::with_capacity(num_experts);
    let mut gs2_host = vec![1.0f32; num_experts];
    for (e, g2_dst) in gs2_host.iter_mut().enumerate() {
        let wl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight"))?;
        ensure!(wl.byte_len == q_stride);
        let wf = reader.shard_file(&wl.shard_path)?;
        w_segs.push(UploadSegment {
            file: wf,
            file_offset: wl.abs_offset,
            byte_len: wl.byte_len,
        });
        let sl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight_scale"))?;
        ensure!(sl.byte_len == s_stride);
        let sf = reader.shard_file(&sl.shard_path)?;
        s_segs.push(UploadSegment {
            file: sf,
            file_offset: sl.abs_offset,
            byte_len: sl.byte_len,
        });
        let (_, g2_bytes) =
            reader.read_bytes(&format!("{prefix}.experts.{e}.{proj}.weight_scale_2"))?;
        ensure!(g2_bytes.len() >= 4);
        *g2_dst = f32::from_le_bytes([g2_bytes[0], g2_bytes[1], g2_bytes[2], g2_bytes[3]]);
    }
    let weight = uploader.upload_segments_u8(stream, &w_segs, num_experts * q_stride)?;
    let scale = uploader.upload_segments_u8(stream, &s_segs, num_experts * s_stride)?;
    let gs2 = stream.clone_htod(&gs2_host)?;
    Ok(GpuExpertWeight::Nvfp4Pe { weight, scale, gs2 })
}

fn upload_raw_mxfp4_experts_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    num_experts: usize,
) -> Result<GpuExpertWeight> {
    let first_w = format!("{prefix}.experts.0.{proj}.weight");
    let w0 = reader.tensor_loc(&first_w)?;
    ensure!(w0.shape.len() == 2);
    let out_dim = w0.shape[0];
    let packed_k = w0.shape[1];
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * (packed_k / 16);

    let mut w_segs = Vec::with_capacity(num_experts);
    let mut s_segs = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let wl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight"))?;
        ensure!(wl.byte_len == q_stride);
        let wf = reader.shard_file(&wl.shard_path)?;
        w_segs.push(UploadSegment {
            file: wf,
            file_offset: wl.abs_offset,
            byte_len: wl.byte_len,
        });
        let sl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.scale"))?;
        ensure!(sl.byte_len == s_stride);
        let sf = reader.shard_file(&sl.shard_path)?;
        s_segs.push(UploadSegment {
            file: sf,
            file_offset: sl.abs_offset,
            byte_len: sl.byte_len,
        });
    }
    let weight = uploader.upload_segments_u8(stream, &w_segs, num_experts * q_stride)?;
    let scale = uploader.upload_segments_u8(stream, &s_segs, num_experts * s_stride)?;
    Ok(GpuExpertWeight::Mxfp4 { weight, scale })
}

fn upload_moe_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    num_experts: usize,
    packed_spec: Option<&crate::dsv41_pack::Dsv41LayerQuantSpec>,
    use_mxfp4_raw: bool,
) -> Result<GpuMoeWeights> {
    let gate_weight =
        upload_linear_from_reader(stream, uploader, reader, &format!("{prefix}.gate"))?;
    let gate_bias_h = reader.load_f32_vec(&format!("{prefix}.gate.bias"))?;
    let gate_bias = stream.clone_htod(&gate_bias_h)?;
    let (experts_w1, experts_w2, experts_w3) = if let Some(spec) = packed_spec {
        (
            upload_packed_expert_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w1",
                spec.w1,
                spec.group_shift,
            )?,
            upload_packed_expert_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w2",
                spec.w2,
                spec.group_shift,
            )?,
            upload_packed_expert_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w3",
                spec.w3,
                spec.group_shift,
            )?,
        )
    } else if use_mxfp4_raw {
        (
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w1",
                num_experts,
            )?,
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w2",
                num_experts,
            )?,
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w3",
                num_experts,
            )?,
        )
    } else if reader.contains(&format!("{prefix}.experts.0.w1.weight_scale")) {
        (
            upload_raw_nvfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w1",
                num_experts,
            )?,
            upload_raw_nvfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w2",
                num_experts,
            )?,
            upload_raw_nvfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w3",
                num_experts,
            )?,
        )
    } else {
        (
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w1",
                num_experts,
            )?,
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w2",
                num_experts,
            )?,
            upload_raw_mxfp4_experts_from_reader(
                stream,
                uploader,
                reader,
                prefix,
                "w3",
                num_experts,
            )?,
        )
    };
    let shared_w1 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w1"),
    )?;
    let shared_w2 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w2"),
    )?;
    let shared_w3 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w3"),
    )?;
    Ok(GpuMoeWeights {
        gate_weight,
        gate_bias,
        experts_w1,
        experts_w2,
        experts_w3,
        shared_w1,
        shared_w2,
        shared_w3,
    })
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "pinned double-buffered streaming CUDA upload of one full decoder layer (engram, attn, compressor, indexer, MoE, mHC)"
)]
fn upload_layer_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    l: usize,
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    engram_store: Option<&Arc<EngramDiskStore>>,
    stage_engram_layers: &[usize],
) -> Result<GpuLayerWeights> {
    let p = format!("layers.{l}");
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;

    let engram = if let Some(hash_idx) = cfg.engram_layer_ids.iter().position(|&x| x == l) {
        let store = Arc::clone(engram_store.expect("engram store open"));
        let store_layer_idx = stage_engram_layers
            .iter()
            .position(|&x| x == l)
            .expect("engram layer in stage");
        let wkv_name = format!("{p}.engram.wkv");
        let wkv_loc = reader.tensor_loc(&format!("{wkv_name}.weight"))?;
        let in_dim = wkv_loc.shape[1];
        let wk =
            upload_linear_row_slice_from_reader(stream, uploader, reader, &wkv_name, 0, hc * d)?;
        let wv =
            upload_linear_row_slice_from_reader(stream, uploader, reader, &wkv_name, hc * d, d)?;
        let q_w = reader.load_f32_vec(&format!("{p}.engram.q_weight"))?;
        let k_w = reader.load_f32_vec(&format!("{p}.engram.k_weight"))?;
        let qk_prod: Vec<u16> = q_w
            .iter()
            .zip(&k_w)
            .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
            .collect();
        Some(GpuEngramWeights {
            layer_hash_index: hash_idx,
            table: Dsv41EngramTable::Disk {
                store,
                store_layer_idx,
                head_dim: cfg.engram_head_dim,
            },
            wk,
            wv,
            qk_weight: stream.clone_htod(&qk_prod)?,
            in_dim,
        })
    } else {
        None
    };

    let ap = format!("{p}.attn");
    let compressor = if cfg.is_kv_source(l) {
        let ratio = cfg.compress_ratio(l);
        let cp = format!("{ap}.compressor");
        let norm_f32 = reader.load_f32_vec(&format!("{cp}.norm.weight"))?;
        let norm_bf16 = stream.clone_htod(&f32_slice_to_bf16_bits(&norm_f32))?;
        let wkv = upload_linear_from_reader(stream, uploader, reader, &format!("{cp}.wkv"))?;
        let wgate = if ratio > 1 {
            Some(upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{cp}.wgate"),
            )?)
        } else {
            None
        };
        Some(GpuCompressorWeights {
            norm_bf16,
            norm_f32,
            wkv,
            wgate,
        })
    } else {
        None
    };

    let indexer = if cfg.is_index_source(l) {
        let owns_k = cfg.is_kv_source(l);
        let ip = format!("{ap}.indexer");
        let wk = if owns_k {
            Some(upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{ip}.wk"),
            )?)
        } else {
            None
        };
        let k_norm_bf16 = if owns_k {
            let kn = reader.load_f32_vec(&format!("{ip}.k_norm.weight"))?;
            Some(stream.clone_htod(&f32_slice_to_bf16_bits(&kn))?)
        } else {
            None
        };
        Some(GpuIndexerWeights {
            owns_k,
            wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ip}.wq_b"))?,
            weights_proj: upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{ip}.weights_proj"),
            )?,
            wk,
            k_norm_bf16,
        })
    } else {
        None
    };

    let attn = GpuAttentionWeights {
        attn_sink: stream.clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
        wq_a: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_a"))?,
        q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
        ))?,
        wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_b"))?,
        wkv: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wkv"))?,
        kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
        ))?,
        wo_a_groups: upload_wo_a_groups_from_reader(
            stream,
            uploader,
            reader,
            &format!("{ap}.wo_a"),
            cfg.o_groups,
            cfg.o_lora_rank,
        )?,
        wo_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wo_b"))?,
        compressor,
        indexer,
    };

    let packed_spec = manifest.and_then(|m| m.layers.get(&l));
    let (n_exp, _) = cfg.moe_counts_for_layer(l);
    let ffn = upload_moe_from_reader(
        stream,
        uploader,
        reader,
        &format!("{p}.ffn"),
        n_exp,
        packed_spec,
        false,
    )?;

    Ok(GpuLayerWeights {
        layer_id: l,
        engram,
        attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{p}.attn_norm.weight"))?,
        ))?,
        attn,
        ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{p}.ffn_norm.weight"))?,
        ))?,
        ffn,
        hc_attn: upload_hc_from_reader(stream, reader, &format!("{p}.hc_attn"), hc, d)?,
        hc_ffn: upload_hc_from_reader(stream, reader, &format!("{p}.hc_ffn"), hc, d)?,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared pinned streaming CUDA upload for DSpark mtp.* and DFly-2 model.layers.*"
)]
fn upload_draft_layer_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    num_experts: usize,
    o_groups: usize,
    o_lora_rank: usize,
    hc: usize,
    d: usize,
) -> Result<GpuDsparkLayerWeights> {
    let ap = format!("{prefix}.attn");
    Ok(GpuDsparkLayerWeights {
        attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{prefix}.attn_norm.weight"))?,
        ))?,
        attn_sink: stream.clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
        wq_a: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_a"))?,
        q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
        ))?,
        wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_b"))?,
        wkv: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wkv"))?,
        kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
        ))?,
        wo_a_groups: upload_wo_a_groups_from_reader(
            stream,
            uploader,
            reader,
            &format!("{ap}.wo_a"),
            o_groups,
            o_lora_rank,
        )?,
        wo_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wo_b"))?,
        ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{prefix}.ffn_norm.weight"))?,
        ))?,
        ffn: upload_moe_from_reader(
            stream,
            uploader,
            reader,
            &format!("{prefix}.ffn"),
            num_experts,
            None,
            true,
        )?,
        hc_attn: upload_hc_from_reader(stream, reader, &format!("{prefix}.hc_attn"), hc, d)?,
        hc_ffn: upload_hc_from_reader(stream, reader, &format!("{prefix}.hc_ffn"), hc, d)?,
    })
}

struct RopeTableGpu {
    inv_freq: Vec<f32>,
    max_pos: usize,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
    generation: u64,
}

impl RopeTableGpu {
    fn new(stream: &Arc<CudaStream>, inv_freq: Vec<f32>, initial_max_pos: usize) -> Result<Self> {
        let max_pos = initial_max_pos.max(64);
        let (cos_h, sin_h) = Self::build_host_tables(&inv_freq, max_pos);
        Ok(Self {
            inv_freq,
            max_pos,
            cos: stream.clone_htod(&cos_h)?,
            sin: stream.clone_htod(&sin_h)?,
            generation: 0,
        })
    }

    fn build_host_tables(inv_freq: &[f32], max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            let pf = p as f32;
            for &freq in inv_freq {
                let ang = pf * freq;
                cos.push(ang.cos());
                sin.push(ang.sin());
            }
        }
        (cos, sin)
    }

    fn ensure_len(&mut self, stream: &Arc<CudaStream>, required_pos: usize) -> Result<()> {
        if required_pos <= self.max_pos {
            return Ok(());
        }
        let next_cap = required_pos.next_power_of_two().max(self.max_pos * 2);
        let (cos_h, sin_h) = Self::build_host_tables(&self.inv_freq, next_cap);
        self.cos = stream.clone_htod(&cos_h)?;
        self.sin = stream.clone_htod(&sin_h)?;
        self.max_pos = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn gpu_bytes(&self) -> u64 {
        ((self.cos.len() + self.sin.len()) * size_of::<f32>()) as u64
    }
}

// ---------------------------------------------------------------------------
// 4. Persistent GPU Scratch Arena & Per-Sequence KV/Rollback State
// ---------------------------------------------------------------------------

/// Pre-allocated persistent GPU scratch arena owned by [`Dsv41CudaState`].
/// Grows monotonically on larger prefill chunks so steady-state decode & speculative verify
/// perform **zero** `cuMemAlloc` / `alloc_zeros` calls across all 40 layers!
struct GpuScratchArena {
    cap_seq: usize,
    tok_ids_gpu: CudaSlice<u32>,
    pos_ids_gpu: CudaSlice<u32>,
    cpos_gpu: CudaSlice<u32>,
    h_gpu: CudaSlice<u16>,
    scratch_h_alt: CudaSlice<u16>,
    h_normed_gpu: CudaSlice<u16>,
    pre_mix_gpu: CudaSlice<f32>,
    scratch_mixes_bf16: CudaSlice<u16>,
    scratch_mixes: CudaSlice<f32>,
    scratch_pre: CudaSlice<f32>,
    scratch_post: CudaSlice<f32>,
    scratch_comb: CudaSlice<f32>,
    scratch_ffn_pre: CudaSlice<f32>,
    scratch_ffn_post: CudaSlice<f32>,
    scratch_ffn_comb: CudaSlice<f32>,
    pre_collapsed_gpu: CudaSlice<u16>,
    x_in_gpu: CudaSlice<u16>,
    scratch_ffn_out: CudaSlice<u16>,
    scratch_qr_raw: CudaSlice<u16>,
    scratch_qr: CudaSlice<u16>,
    scratch_q: CudaSlice<u16>,
    wkv_raw_gpu: CudaSlice<u16>,
    wkv_normed_gpu: CudaSlice<u16>,
    scratch_o: CudaSlice<u16>,
    wo_proj_gpu: CudaSlice<u16>,
    wo_g_in_gpu: CudaSlice<u16>,
    wo_g_out_gpu: CudaSlice<u16>,
    comp_raw: CudaSlice<u16>,
    comp_normed: CudaSlice<u16>,
    comp_sc_all: CudaSlice<u16>,
    idx_k_raw: CudaSlice<u16>,
    idx_k_normed: CudaSlice<u16>,
    idx_q: CudaSlice<u16>,
    idx_w_bf16: CudaSlice<u16>,
    idx_w_f32: CudaSlice<f32>,
    scratch_scores: CudaSlice<f32>,
    active_topk_gpu: CudaSlice<i32>,
    cand_block_scores_gpu: CudaSlice<f32>,
    cand_topk_blocks_gpu: CudaSlice<i32>,
    cand_mask_gpu: CudaSlice<u8>,
    scratch_kv_cat: CudaSlice<u16>,
    scratch_kv_cat_q: CudaSlice<u8>,
    scratch_kv_cat_s: CudaSlice<u8>,
    scratch_topk_idxs: CudaSlice<i32>,
    scratch_win_step: CudaSlice<u16>,
    eng_in_gpu: CudaSlice<u16>,
    eng_key_gpu: CudaSlice<u16>,
    eng_val_gpu: CudaSlice<u16>,
    router_logits_bf16: CudaSlice<u16>,
    scratch_router_logits: CudaSlice<f32>,
    topk_ids: CudaSlice<u32>,
    topk_weights: CudaSlice<f32>,
    csr: GpuMoeCsrScratch,
    scratch_moe_hidden: CudaSlice<u16>,
    sh_gate: CudaSlice<u16>,
    sh_up: CudaSlice<u16>,
    sh_act: CudaSlice<u16>,
    sh_out: CudaSlice<u16>,
    logits_bf16: CudaSlice<u16>,
    logits_f32: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    dspark_taps_gpu: CudaSlice<u16>,
    final_norm_history_gpu: CudaSlice<u16>,
    /// 1-element device `u32` control buffer updated before graph replay with current `comp_len`.
    graph_ctrl_comp_len_gpu: CudaSlice<u32>,
    max_engram_in: usize,
    generation: u64,
}

impl GpuScratchArena {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        max_engram_in: usize,
        initial_seq: usize,
    ) -> Result<Self> {
        let cap_seq = initial_seq.max(PROMPT_LOOKUP_BURST_MAX_DRAFT + 1);
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let mix_hc = (2 + hc) * hc;
        let inter = cfg.moe_intermediate_size;
        let max_exp = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts).max(1);
        let max_topk = cfg
            .num_experts_per_tok
            .max(cfg.dspark_num_experts_per_tok)
            .max(1);
        let group_in = (nh / cfg.o_groups) * hd;
        let idx_hd = cfg.index_head_dim.max(1);
        let idx_nh = cfg.index_n_heads.max(1);
        let win = cfg.sliding_window.max(1);
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let init_kv_rows = win + cap_seq * cfg.index_topk.max(1);

        Ok(Self {
            cap_seq,
            tok_ids_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            cpos_gpu: stream.alloc_zeros::<u32>(cap_seq)?,
            h_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            scratch_h_alt: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            pre_mix_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_mixes_bf16: stream.alloc_zeros::<u16>(cap_seq * mix_hc)?,
            scratch_mixes: stream.alloc_zeros::<f32>(cap_seq * mix_hc)?,
            scratch_pre: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_post: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_comb: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
            scratch_ffn_pre: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_ffn_post: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            scratch_ffn_comb: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
            pre_collapsed_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            scratch_ffn_out: stream.alloc_zeros::<u16>(cap_seq * d)?,
            scratch_qr_raw: stream.alloc_zeros::<u16>(cap_seq * cfg.q_lora_rank)?,
            scratch_qr: stream.alloc_zeros::<u16>(cap_seq * cfg.q_lora_rank)?,
            scratch_q: stream.alloc_zeros::<u16>(cap_seq * nh * hd)?,
            wkv_raw_gpu: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            wkv_normed_gpu: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            scratch_o: stream.alloc_zeros::<u16>(cap_seq * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(cap_seq * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(cap_seq * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(cap_seq * cfg.o_lora_rank)?,
            comp_raw: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            comp_normed: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            comp_sc_all: stream.alloc_zeros::<u16>(cap_seq * hd)?,
            idx_k_raw: stream.alloc_zeros::<u16>(cap_seq * idx_hd)?,
            idx_k_normed: stream.alloc_zeros::<u16>(cap_seq * idx_hd)?,
            idx_q: stream.alloc_zeros::<u16>(cap_seq * idx_nh * idx_hd)?,
            idx_w_bf16: stream.alloc_zeros::<u16>(cap_seq * idx_nh)?,
            idx_w_f32: stream.alloc_zeros::<f32>(cap_seq * idx_nh)?,
            scratch_scores: stream.alloc_zeros::<f32>((cap_seq * 256).max(1))?,
            active_topk_gpu: stream.alloc_zeros::<i32>((cap_seq * cfg.index_topk).max(1))?,
            cand_block_scores_gpu: stream.alloc_zeros::<f32>((cap_seq * 64).max(1))?,
            cand_topk_blocks_gpu: stream.alloc_zeros::<i32>((cap_seq * 64).max(1))?,
            cand_mask_gpu: stream.alloc_zeros::<u8>((cap_seq * 64).max(1))?,
            scratch_kv_cat: stream.alloc_zeros::<u16>(init_kv_rows * hd)?,
            scratch_kv_cat_q: stream.alloc_zeros::<u8>((init_kv_rows * (hd / 2)).max(1))?,
            scratch_kv_cat_s: stream.alloc_zeros::<u8>((init_kv_rows * (hd / 16)).max(1))?,
            scratch_topk_idxs: stream
                .alloc_zeros::<i32>(cap_seq * (win + cfg.index_topk).max(1))?,
            scratch_win_step: stream.alloc_zeros::<u16>(win * hd)?,
            eng_in_gpu: stream.alloc_zeros::<u16>((cap_seq * max_engram_in).max(1))?,
            eng_key_gpu: stream.alloc_zeros::<u16>(if max_engram_in > 0 {
                cap_seq * hc * d
            } else {
                1
            })?,
            eng_val_gpu: stream.alloc_zeros::<u16>(if max_engram_in > 0 {
                cap_seq * d
            } else {
                1
            })?,
            router_logits_bf16: stream.alloc_zeros::<u16>(cap_seq * max_exp)?,
            scratch_router_logits: stream.alloc_zeros::<f32>(cap_seq * max_exp)?,
            topk_ids: stream.alloc_zeros::<u32>(cap_seq * max_topk)?,
            topk_weights: stream.alloc_zeros::<f32>(cap_seq * max_topk)?,
            csr: GpuMoeCsrScratch::new(stream, cap_seq, max_topk, d, inter)?,
            scratch_moe_hidden: stream.alloc_zeros::<u16>(cap_seq * max_topk * inter)?,
            sh_gate: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_up: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_act: stream.alloc_zeros::<u16>(cap_seq * inter)?,
            sh_out: stream.alloc_zeros::<u16>(cap_seq * d)?,
            logits_bf16: stream.alloc_zeros::<u16>(cap_seq * cfg.vocab_size)?,
            logits_f32: stream.alloc_zeros::<f32>(cap_seq * cfg.vocab_size)?,
            argmax_ids: stream.alloc_zeros::<u32>(cap_seq)?,
            dspark_taps_gpu: stream.alloc_zeros::<u16>((cap_seq * n_dspark_targets * d).max(1))?,
            final_norm_history_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            graph_ctrl_comp_len_gpu: stream.alloc_zeros::<u32>(1)?,
            max_engram_in,
            generation: 0,
        })
    }

    fn ensure_seq_len(
        &mut self,
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len <= self.cap_seq {
            return Ok(());
        }
        let next = seq_len.next_power_of_two().max(self.cap_seq * 2);
        let next_gen = self.generation.wrapping_add(1);
        *self = Self::new(stream, cfg, self.max_engram_in, next)?;
        self.generation = next_gen;
        Ok(())
    }

    fn ensure_scores(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed > self.scratch_scores.len() {
            let next = needed
                .next_power_of_two()
                .max(self.scratch_scores.len() * 2);
            self.scratch_scores = stream.alloc_zeros::<f32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_cand_buffers(
        &mut self,
        stream: &Arc<CudaStream>,
        needed_blocks: usize,
        needed_topk: usize,
    ) -> Result<()> {
        let mut changed = false;
        if needed_blocks > self.cand_block_scores_gpu.len() {
            let next = needed_blocks
                .next_power_of_two()
                .max(self.cand_block_scores_gpu.len() * 2);
            self.cand_block_scores_gpu = stream.alloc_zeros::<f32>(next)?;
            changed = true;
        }
        if needed_blocks > self.cand_mask_gpu.len() {
            let next = needed_blocks
                .next_power_of_two()
                .max(self.cand_mask_gpu.len() * 2);
            self.cand_mask_gpu = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if needed_topk > self.cand_topk_blocks_gpu.len() {
            let next = needed_topk
                .next_power_of_two()
                .max(self.cand_topk_blocks_gpu.len() * 2);
            self.cand_topk_blocks_gpu = stream.alloc_zeros::<i32>(next)?;
            changed = true;
        }
        if changed {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_kv_cat(&mut self, stream: &Arc<CudaStream>, needed_elems: usize) -> Result<()> {
        if needed_elems > self.scratch_kv_cat.len() {
            let next = needed_elems
                .next_power_of_two()
                .max(self.scratch_kv_cat.len() * 2);
            self.scratch_kv_cat = stream.alloc_zeros::<u16>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_kv_cat_nvfp4(
        &mut self,
        stream: &Arc<CudaStream>,
        needed_rows: usize,
        head_dim: usize,
    ) -> Result<()> {
        let need_q = needed_rows * (head_dim / 2);
        let need_s = needed_rows * (head_dim / 16);
        let mut changed = false;
        if need_q > self.scratch_kv_cat_q.len() {
            let next = need_q
                .next_power_of_two()
                .max(self.scratch_kv_cat_q.len() * 2);
            self.scratch_kv_cat_q = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if need_s > self.scratch_kv_cat_s.len() {
            let next = need_s
                .next_power_of_two()
                .max(self.scratch_kv_cat_s.len() * 2);
            self.scratch_kv_cat_s = stream.alloc_zeros::<u8>(next)?;
            changed = true;
        }
        if changed {
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_topk_idxs(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed > self.scratch_topk_idxs.len() {
            let next = needed
                .next_power_of_two()
                .max(self.scratch_topk_idxs.len() * 2);
            self.scratch_topk_idxs = stream.alloc_zeros::<i32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_logits(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed > self.logits_bf16.len() {
            let next = needed.next_power_of_two().max(self.logits_bf16.len() * 2);
            self.logits_bf16 = stream.alloc_zeros::<u16>(next)?;
            self.logits_f32 = stream.alloc_zeros::<f32>(next)?;
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(())
    }

    fn gpu_bytes(&self) -> u64 {
        let u8_b =
            self.cand_mask_gpu.len() + self.scratch_kv_cat_q.len() + self.scratch_kv_cat_s.len();
        let u16_b = (self.h_gpu.len()
            + self.scratch_h_alt.len()
            + self.h_normed_gpu.len()
            + self.scratch_mixes_bf16.len()
            + self.pre_collapsed_gpu.len()
            + self.x_in_gpu.len()
            + self.scratch_ffn_out.len()
            + self.scratch_qr_raw.len()
            + self.scratch_qr.len()
            + self.scratch_q.len()
            + self.wkv_raw_gpu.len()
            + self.wkv_normed_gpu.len()
            + self.scratch_o.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.comp_raw.len()
            + self.comp_normed.len()
            + self.comp_sc_all.len()
            + self.idx_k_raw.len()
            + self.idx_k_normed.len()
            + self.idx_q.len()
            + self.idx_w_bf16.len()
            + self.scratch_kv_cat.len()
            + self.scratch_win_step.len()
            + self.eng_in_gpu.len()
            + self.eng_key_gpu.len()
            + self.eng_val_gpu.len()
            + self.router_logits_bf16.len()
            + self.scratch_moe_hidden.len()
            + self.sh_gate.len()
            + self.sh_up.len()
            + self.sh_act.len()
            + self.sh_out.len()
            + self.logits_bf16.len()
            + self.dspark_taps_gpu.len()
            + self.final_norm_history_gpu.len())
            * size_of::<u16>();
        let u32_f32_b = (self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
            + self.cpos_gpu.len()
            + self.pre_mix_gpu.len()
            + self.scratch_mixes.len()
            + self.scratch_pre.len()
            + self.scratch_post.len()
            + self.scratch_comb.len()
            + self.scratch_ffn_pre.len()
            + self.scratch_ffn_post.len()
            + self.scratch_ffn_comb.len()
            + self.idx_w_f32.len()
            + self.scratch_scores.len()
            + self.active_topk_gpu.len()
            + self.cand_block_scores_gpu.len()
            + self.cand_topk_blocks_gpu.len()
            + self.scratch_topk_idxs.len()
            + self.scratch_router_logits.len()
            + self.topk_ids.len()
            + self.topk_weights.len()
            + self.logits_f32.len()
            + self.argmax_ids.len())
            * size_of::<u32>();
        (u8_b + u16_b + u32_f32_b) as u64 + self.csr.gpu_bytes()
    }
}

struct GpuLayerKvState {
    compress_ratio: usize,
    window_size: usize,
    head_dim: usize,
    index_head_dim: usize,
    is_kv_source: bool,
    kv_nvfp4: bool,
    window_kv_gpu: CudaSlice<u16>,
    compress_kv_gpu: CudaSlice<u16>,
    compress_kv_q_gpu: CudaSlice<u8>,
    compress_kv_s_gpu: CudaSlice<u8>,
    compress_kv_cap: usize,
    compress_len: usize,
    index_k_gpu: CudaSlice<u16>,
    index_k_cap: usize,
    index_k_len: usize,
    comp_kv_state: Vec<f32>,
    comp_score_state: Vec<f32>,
    generation: u64,
}

impl GpuLayerKvState {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        layer_id: usize,
        kv_nvfp4: bool,
    ) -> Result<Self> {
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let win = cfg.sliding_window;
        let hd = cfg.head_dim;
        let idx_hd = cfg.index_head_dim;
        let init_comp_cap = if is_kv_src { 256 } else { 0 };
        let (comp_kv_state, comp_score_state) = if is_kv_src && ratio > 1 {
            (
                vec![0.0f32; ratio * hd],
                vec![f32::NEG_INFINITY; ratio * hd],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let (compress_kv_gpu, compress_kv_nibbles, compress_kv_scales) = if is_kv_src && kv_nvfp4 {
            (
                stream.alloc_zeros::<u16>(1)?,
                stream.alloc_zeros::<u8>((init_comp_cap * (hd / 2)).max(1))?,
                stream.alloc_zeros::<u8>((init_comp_cap * (hd / 16)).max(1))?,
            )
        } else {
            (
                stream.alloc_zeros::<u16>((init_comp_cap * hd).max(1))?,
                stream.alloc_zeros::<u8>(1)?,
                stream.alloc_zeros::<u8>(1)?,
            )
        };
        Ok(Self {
            compress_ratio: ratio,
            window_size: win,
            head_dim: hd,
            index_head_dim: idx_hd,
            is_kv_source: is_kv_src,
            kv_nvfp4,
            window_kv_gpu: stream.alloc_zeros::<u16>(win * hd)?,
            compress_kv_gpu,
            compress_kv_q_gpu: compress_kv_nibbles,
            compress_kv_s_gpu: compress_kv_scales,
            compress_kv_cap: init_comp_cap,
            compress_len: 0,
            index_k_gpu: stream.alloc_zeros::<u16>((init_comp_cap * idx_hd).max(1))?,
            index_k_cap: init_comp_cap,
            index_k_len: 0,
            comp_kv_state,
            comp_score_state,
            generation: 0,
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        stream.memset_zeros(&mut self.window_kv_gpu)?;
        self.compress_len = 0;
        self.index_k_len = 0;
        self.comp_kv_state.fill(0.0);
        self.comp_score_state.fill(f32::NEG_INFINITY);
        Ok(())
    }

    fn gpu_bytes(&self) -> u64 {
        ((self.window_kv_gpu.len() + self.compress_kv_gpu.len() + self.index_k_gpu.len())
            * size_of::<u16>()
            + self.compress_kv_q_gpu.len()
            + self.compress_kv_s_gpu.len()) as u64
    }

    fn ensure_compress_cap(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed <= self.compress_kv_cap {
            return Ok(());
        }
        let next_cap = needed
            .next_power_of_two()
            .max(self.compress_kv_cap * 2)
            .max(64);
        if self.kv_nvfp4 {
            let half_d = self.head_dim / 2;
            let n_blk = self.head_dim / 16;
            let mut new_q = stream.alloc_zeros::<u8>(next_cap * half_d)?;
            let mut new_s = stream.alloc_zeros::<u8>(next_cap * n_blk)?;
            if self.compress_len > 0 {
                let copy_q = self.compress_len * half_d;
                let copy_s = self.compress_len * n_blk;
                stream.memcpy_dtod(
                    &self.compress_kv_q_gpu.slice(0..copy_q),
                    &mut new_q.slice_mut(0..copy_q),
                )?;
                stream.memcpy_dtod(
                    &self.compress_kv_s_gpu.slice(0..copy_s),
                    &mut new_s.slice_mut(0..copy_s),
                )?;
            }
            self.compress_kv_q_gpu = new_q;
            self.compress_kv_s_gpu = new_s;
        } else {
            let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.head_dim)?;
            if self.compress_len > 0 {
                let copy_elems = self.compress_len * self.head_dim;
                stream.memcpy_dtod(
                    &self.compress_kv_gpu.slice(0..copy_elems),
                    &mut new_buf.slice_mut(0..copy_elems),
                )?;
            }
            self.compress_kv_gpu = new_buf;
        }
        self.compress_kv_cap = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn ensure_index_k_cap(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed <= self.index_k_cap {
            return Ok(());
        }
        let next_cap = needed.next_power_of_two().max(self.index_k_cap * 2).max(64);
        let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.index_head_dim)?;
        if self.index_k_len > 0 {
            let copy_elems = self.index_k_len * self.index_head_dim;
            stream.memcpy_dtod(
                &self.index_k_gpu.slice(0..copy_elems),
                &mut new_buf.slice_mut(0..copy_elems),
            )?;
        }
        self.index_k_gpu = new_buf;
        self.index_k_cap = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }
}

struct GpuAltBranchLayerState {
    alt_wkv_gpu: CudaSlice<u16>,
    alt_emits_comp: bool,
    alt_comp_idx: usize,
    alt_comp_kv_bf16: Option<CudaSlice<u16>>,
    alt_comp_kv_q: Option<CudaSlice<u8>>,
    alt_comp_kv_s: Option<CudaSlice<u8>>,
    alt_index_k_gpu: Option<CudaSlice<u16>>,
    alt_comp_state: Option<(Vec<f32>, Vec<f32>)>,
}

struct GpuAltBranchSnapshot {
    branch_pos: usize,
    alt_tok: u32,
    alt_idx: usize,
    kv_nvfp4: bool,
    layers: Vec<GpuAltBranchLayerState>,
}

struct GpuCacheSnapshot {
    start_pos: usize,
    end_pos: usize,
    /// Per local stage layer: overwritten SWA slot index for each step `t in 0..steps`.
    /// The overwritten BF16 vectors live directly on GPU in `state.win_undo_gpu[li][t * hd..]`.
    win_undo_slots: Vec<Vec<usize>>,
    /// Per local stage layer (`is_kv_source && ratio > 1`): `(kv_state, score_state)` at every
    /// `delta in 0..=steps`.
    comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    prev_dfly2_topk_idxs: BTreeMap<usize, Vec<u32>>,
    prev_final_norm_hidden: Vec<f32>,
    dfly2_topk_history: BTreeMap<usize, Vec<Vec<u32>>>,
    final_norm_history: Vec<Vec<f32>>,
    has_gpu_final_norm: bool,
    dfly2_gpu_layers: Vec<usize>,
    alt_branch: Option<GpuAltBranchSnapshot>,
    /// When `true`, SWA undo vectors live in `state.prev_win_undo_gpu` (archived across a
    /// chained `PipeSpec` speculative prefetch so double rollback stays 100% lossless).
    use_prev_undo: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PreAttnGraphKey {
    li: usize,
    seq_len: usize,
    dspark_target_idx: Option<usize>,
    h_ptr: u64,
    pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PostAttnGraphKey {
    li: usize,
    seq_len: usize,
    h_ptr: u64,
    pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SuperSegGraphKey {
    li_start: usize,
    li_end: usize,
    seq_len: usize,
    has_comp: bool,
    kv_src_local: usize,
    record_rollback: bool,
    capture_dspark: bool,
    h_ptr: u64,
    pre_mix_ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FinalHeadGraphKey {
    seq_len: usize,
    want_all_rows: bool,
    run_argmax: bool,
    record_rollback: bool,
    h_ptr: u64,
    pre_mix_ptr: u64,
}

/// Per-state CUDA Graph executable cache invalidated automatically on kernel hot-reload
/// (`kernel_generation`) or any GPU scratch/KV/RoPE buffer reallocation (`buffers_gen`).
struct Dsv41CudaGraphCache {
    kernel_generation: u64,
    buffers_gen: u64,
    /// Keeps the `Dsv41CudaKernels` (and its `CudaModule`s) alive while any cached `CudaGraph`
    /// references its functions. Dropped strictly AFTER clearing all `GraphCache`s!
    bound_kernels: Option<Arc<Dsv41CudaKernels>>,
    pre_attn: GraphCache<PreAttnGraphKey>,
    post_attn: GraphCache<PostAttnGraphKey>,
    super_seg: GraphCache<SuperSegGraphKey>,
    final_head: GraphCache<FinalHeadGraphKey>,
    pre_attn_nodes: HashMap<PreAttnGraphKey, usize>,
    post_attn_nodes: HashMap<PostAttnGraphKey, usize>,
    super_seg_nodes: HashMap<SuperSegGraphKey, usize>,
    final_head_nodes: HashMap<FinalHeadGraphKey, usize>,
    stats: Dsv41CudaGraphStats,
}

impl Dsv41CudaGraphCache {
    fn new(kernel_generation: u64) -> Self {
        Self {
            kernel_generation,
            buffers_gen: 0,
            bound_kernels: None,
            pre_attn: GraphCache::default(),
            post_attn: GraphCache::default(),
            super_seg: GraphCache::default(),
            final_head: GraphCache::default(),
            pre_attn_nodes: HashMap::new(),
            post_attn_nodes: HashMap::new(),
            super_seg_nodes: HashMap::new(),
            final_head_nodes: HashMap::new(),
            stats: Dsv41CudaGraphStats::default(),
        }
    }

    fn clear(&mut self, kernel_generation: u64, buffers_gen: u64) {
        // Destroy all `CUgraphExec` handles BEFORE dropping `bound_kernels` (`cuModuleUnload`).
        self.pre_attn.clear();
        self.post_attn.clear();
        self.super_seg.clear();
        self.final_head.clear();
        self.pre_attn_nodes.clear();
        self.post_attn_nodes.clear();
        self.super_seg_nodes.clear();
        self.final_head_nodes.clear();
        self.stats.num_graphs = 0;
        self.stats.total_captured_nodes = 0;
        self.stats.super_segment_graphs = 0;
        self.kernel_generation = kernel_generation;
        self.buffers_gen = buffers_gen;
        self.bound_kernels = None;
    }

    fn sync_generations(
        &mut self,
        kernel_generation: u64,
        buffers_gen: u64,
        kernels: &Arc<Dsv41CudaKernels>,
    ) {
        if self.kernel_generation != kernel_generation || self.buffers_gen != buffers_gen {
            self.clear(kernel_generation, buffers_gen);
        }
        if self.bound_kernels.is_none() {
            self.bound_kernels = Some(Arc::clone(kernels));
        }
    }

    fn record_capture(&mut self, n_nodes: usize, is_super_seg: bool) {
        self.stats.num_graphs += 1;
        self.stats.total_captured_nodes += n_nodes;
        if is_super_seg {
            self.stats.super_segment_graphs += 1;
        }
        self.stats.graph_captures += 1;
    }

    fn record_launch(&mut self, n_nodes: usize) {
        self.stats.graph_launches += 1;
        self.stats.nodes_replayed += n_nodes;
    }
}

impl Drop for Dsv41CudaGraphCache {
    fn drop(&mut self) {
        self.clear(0, 0);
    }
}

/// Mutable per-sequence GPU inference state for one DeepSeek-V4.1 CUDA stage (or full model).
pub struct Dsv41CudaState {
    stream: Arc<CudaStream>,
    pub seq_len: usize,
    pub stage_start: usize,
    pub stage_end: usize,
    hidden_size: usize,
    layers: Vec<GpuLayerKvState>,
    scratch: Box<GpuScratchArena>,
    /// Persistent per-layer GPU rollback undo buffers (`[undo_cap * head_dim]`).
    win_undo_gpu: Vec<CudaSlice<u16>>,
    win_undo_gen: u64,
    /// Secondary per-layer GPU rollback undo buffers preserving the immediately preceding
    /// speculative verify snapshot across a chained `PipeSpec` Stage-0 prefetch.
    prev_win_undo_gpu: Vec<CudaSlice<u16>>,
    cuda_graph_enabled: bool,
    graph_cache: Dsv41CudaGraphCache,
    pub engram_hash: Option<NgramHashState>,
    pub dfly2_last_topk_idxs: BTreeMap<usize, Vec<u32>>,
    /// GPU-resident last top-K compressed KV indices per tracked index layer (`(i32_buf, valid_slots)`).
    /// Unused slots contain `-1` (output of `laminar_topk_f32_i32`, zero host sync!).
    dfly2_last_topk_idxs_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    /// Previous `dfly2_last_topk_idxs_gpu` saved before verify for `delta == 0` GPU-to-GPU rollback.
    dfly2_prev_topk_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    /// Per-step `[seq_len, k_slots]` top-K history on GPU for `delta > 0` GPU-to-GPU rollback.
    dfly2_topk_history_gpu: BTreeMap<usize, (CudaSlice<i32>, usize)>,
    pub dfly2_last_final_norm_hidden: Vec<f32>,
    /// Last post-`final_norm` hidden state `[hidden_size]` BF16 kept resident on GPU for DFly-2.
    last_final_norm_gpu: CudaSlice<u16>,
    /// Previous `last_final_norm_gpu` saved before speculative verify for `delta == 0` rollback.
    prev_final_norm_gpu: CudaSlice<u16>,
    /// Last accepted DSpark target tap row `[n_dspark_targets * hidden_size]` BF16 kept on GPU.
    last_dspark_tap_gpu: CudaSlice<u16>,
    last_snapshot: Option<GpuCacheSnapshot>,
    prev_snapshot: Option<GpuCacheSnapshot>,
}

impl Dsv41CudaState {
    /// Returns whether CUDA Graph capture & replay is enabled on this state.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_enabled
    }

    /// Enables or disables CUDA Graph capture & replay on this state (overrides
    /// `SIPHON_DSV41_CUDA_GRAPH` for A/B verification).
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.cuda_graph_enabled = enabled;
    }

    /// Immediately drops all cached CUDA graph executables on this state.
    pub fn clear_cuda_graphs(&mut self) {
        let kgen = self.graph_cache.kernel_generation;
        let bgen = self.graph_cache.buffers_gen;
        self.graph_cache.clear(kgen, bgen);
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this state.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.graph_cache.stats
    }

    fn buffers_generation(&self, swa_rope_gen: u64, compress_rope_gen: u64) -> u64 {
        let mut h = self.scratch.generation.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.win_undo_gen.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ swa_rope_gen.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ compress_rope_gen.wrapping_mul(0xd6e8_feb8_6659_fd93);
        for (i, layer) in self.layers.iter().enumerate() {
            h ^= layer
                .generation
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15u64.wrapping_add(i as u64));
        }
        h
    }

    fn ensure_win_undo_cap(&mut self, steps: usize) -> Result<()> {
        let mut changed = false;
        for (li, layer) in self.layers.iter().enumerate() {
            let needed = steps * layer.head_dim;
            if needed > self.win_undo_gpu[li].len() {
                let next = needed
                    .next_power_of_two()
                    .max(self.win_undo_gpu[li].len() * 2);
                self.win_undo_gpu[li] = self.stream.alloc_zeros::<u16>(next)?;
                changed = true;
            }
        }
        if changed {
            self.win_undo_gen = self.win_undo_gen.wrapping_add(1);
        }
        Ok(())
    }

    fn archive_last_snapshot_for_chained_rollback(&mut self, start_pos: usize) -> Result<()> {
        let should_archive = self
            .last_snapshot
            .as_ref()
            .is_some_and(|prev| prev.end_pos == start_pos && !prev.use_prev_undo);
        if !should_archive {
            self.prev_snapshot = None;
            return Ok(());
        }
        let mut prev = self.last_snapshot.take().expect("checked above");
        let prev_steps = prev.end_pos.saturating_sub(prev.start_pos);
        if self.prev_win_undo_gpu.len() != self.layers.len() {
            self.prev_win_undo_gpu = self
                .layers
                .iter()
                .map(|l| {
                    self.stream
                        .alloc_zeros::<u16>(prev_steps.max(1) * l.head_dim)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let needed = prev_steps * layer.head_dim;
            if needed > self.prev_win_undo_gpu[li].len() {
                let next = needed
                    .next_power_of_two()
                    .max(self.prev_win_undo_gpu[li].len() * 2);
                self.prev_win_undo_gpu[li] = self.stream.alloc_zeros::<u16>(next)?;
            }
            if needed > 0 {
                self.stream.memcpy_dtod(
                    &self.win_undo_gpu[li].slice(0..needed),
                    &mut self.prev_win_undo_gpu[li].slice_mut(0..needed),
                )?;
            }
        }
        prev.use_prev_undo = true;
        self.prev_snapshot = Some(prev);
        Ok(())
    }

    fn save_prev_dfly2_topk_gpu(&mut self, layer_ids: &[usize]) -> Result<()> {
        for &layer_id in layer_ids {
            let Some((cur_buf, cur_len)) = self.dfly2_last_topk_idxs_gpu.get(&layer_id) else {
                continue;
            };
            let len = *cur_len;
            let prev = self.dfly2_prev_topk_gpu.entry(layer_id).or_insert_with(|| {
                let cap = len.max(64).next_power_of_two();
                (
                    self.stream
                        .alloc_zeros::<i32>(cap)
                        .expect("alloc dfly2 prev topk gpu"),
                    0,
                )
            });
            if len > prev.0.len() {
                prev.0 = self.stream.alloc_zeros::<i32>(len.next_power_of_two())?;
            }
            if len > 0 {
                self.stream
                    .memcpy_dtod(&cur_buf.slice(0..len), &mut prev.0.slice_mut(0..len))?;
            }
            prev.1 = len;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) const fn dspark_taps_gpu(&self) -> &CudaSlice<u16> {
        &self.scratch.dspark_taps_gpu
    }

    #[cfg(test)]
    pub(crate) const fn last_dspark_tap_gpu(&self) -> &CudaSlice<u16> {
        &self.last_dspark_tap_gpu
    }

    /// Clears all GPU KV, Compressor, Indexer, Engram, and DFly-2 caches for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset(&self.stream)?;
        }
        if let Some(ref mut eh) = self.engram_hash {
            eh.reset();
        }
        self.dfly2_last_topk_idxs.clear();
        for (_, len) in self.dfly2_last_topk_idxs_gpu.values_mut() {
            *len = 0;
        }
        for (_, len) in self.dfly2_prev_topk_gpu.values_mut() {
            *len = 0;
        }
        for (_, len) in self.dfly2_topk_history_gpu.values_mut() {
            *len = 0;
        }
        self.dfly2_last_final_norm_hidden.clear();
        self.stream.memset_zeros(&mut self.last_final_norm_gpu)?;
        self.stream.memset_zeros(&mut self.prev_final_norm_gpu)?;
        self.stream.memset_zeros(&mut self.last_dspark_tap_gpu)?;
        self.last_snapshot = None;
        self.prev_snapshot = None;
        Ok(())
    }

    /// Rewinds GPU SWA rings, compressed KV lengths, indexer K lengths, `r=2` Compressor state,
    /// Engram n-gram cursor, and DFly-2 last-token state back to `new_len` — 100% lossless and
    /// GPU-to-GPU (`memcpy_dtod`, zero host SWA downloads/uploads).
    #[expect(
        clippy::too_many_lines,
        reason = "restores GPU SWA rings, compressed/indexer lengths, r=2 compressor state, Engram cursor, and GPU DFly-2 top-K state"
    )]
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        if new_len == self.seq_len {
            return Ok(());
        }
        let snap = self
            .last_snapshot
            .take()
            .ok_or_else(|| anyhow::anyhow!("rollback_to({new_len}) called without snapshot"))?;
        if !snap.use_prev_undo
            && new_len < snap.start_pos
            && self
                .prev_snapshot
                .as_ref()
                .is_some_and(|ps| ps.end_pos == snap.start_pos && new_len >= ps.start_pos)
        {
            let mid = snap.start_pos;
            self.last_snapshot = Some(snap);
            self.rollback_to(mid)?;
            return self.rollback_to(new_len);
        }
        ensure!(
            new_len >= snap.start_pos && new_len <= snap.end_pos && self.seq_len == snap.end_pos,
            "rollback_to({new_len}) outside snapshot range [{}..={}] (seq_len={})",
            snap.start_pos,
            snap.end_pos,
            self.seq_len
        );
        let delta = new_len - snap.start_pos;
        let steps = snap.end_pos - snap.start_pos;
        let undo_bufs = if snap.use_prev_undo {
            &self.prev_win_undo_gpu
        } else {
            &self.win_undo_gpu
        };

        for (li, layer) in self.layers.iter_mut().enumerate() {
            let hd = layer.head_dim;
            for t in (delta..steps).rev() {
                let slot = snap.win_undo_slots[li][t];
                self.stream.memcpy_dtod(
                    &undo_bufs[li].slice(t * hd..(t + 1) * hd),
                    &mut layer.window_kv_gpu.slice_mut(slot * hd..(slot + 1) * hd),
                )?;
            }
            if let Some(target_comp) = new_len.checked_div(layer.compress_ratio) {
                if layer.compress_len > target_comp {
                    layer.compress_len = target_comp;
                }
                if layer.index_k_len > target_comp {
                    layer.index_k_len = target_comp;
                }
                if !snap.comp_states[li].is_empty() {
                    let (ref kvs, ref scs) = snap.comp_states[li][delta];
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(new_len);
        }

        let d = self.hidden_size;
        if delta == 0 {
            self.dfly2_last_topk_idxs = snap.prev_dfly2_topk_idxs;
            self.dfly2_last_final_norm_hidden = snap.prev_final_norm_hidden;
            if snap.has_gpu_final_norm {
                self.stream.memcpy_dtod(
                    &self.prev_final_norm_gpu.slice(0..d),
                    &mut self.last_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            for &layer_id in &snap.dfly2_gpu_layers {
                if let Some((prev_buf, prev_len)) = self.dfly2_prev_topk_gpu.get(&layer_id) {
                    let len = *prev_len;
                    if let Some((dst_buf, dst_len)) =
                        self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                    {
                        if len > 0 {
                            self.stream.memcpy_dtod(
                                &prev_buf.slice(0..len),
                                &mut dst_buf.slice_mut(0..len),
                            )?;
                        }
                        *dst_len = len;
                    }
                } else if let Some((_, dst_len)) = self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                {
                    *dst_len = 0;
                }
            }
        } else {
            self.dfly2_last_topk_idxs.clear();
            for (&layer_id, hist) in &snap.dfly2_topk_history {
                self.dfly2_last_topk_idxs
                    .insert(layer_id, hist[delta - 1].clone());
            }
            if !snap.final_norm_history.is_empty() {
                self.dfly2_last_final_norm_hidden = snap.final_norm_history[delta - 1].clone();
            }
            if snap.has_gpu_final_norm {
                self.stream.memcpy_dtod(
                    &self
                        .scratch
                        .final_norm_history_gpu
                        .slice((delta - 1) * d..delta * d),
                    &mut self.last_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            for &layer_id in &snap.dfly2_gpu_layers {
                if let Some((hist_buf, k_slots)) = self.dfly2_topk_history_gpu.get(&layer_id) {
                    let ks = *k_slots;
                    if let Some((dst_buf, dst_len)) =
                        self.dfly2_last_topk_idxs_gpu.get_mut(&layer_id)
                    {
                        if ks > 0 {
                            let off = (delta - 1) * ks;
                            self.stream.memcpy_dtod(
                                &hist_buf.slice(off..off + ks),
                                &mut dst_buf.slice_mut(0..ks),
                            )?;
                        }
                        *dst_len = ks;
                    }
                }
            }
        }

        self.seq_len = new_len;
        if !snap.use_prev_undo
            && new_len == snap.start_pos
            && self
                .prev_snapshot
                .as_ref()
                .is_some_and(|ps| ps.end_pos == new_len)
        {
            self.last_snapshot = self.prev_snapshot.take();
        } else {
            self.prev_snapshot = None;
        }
        Ok(())
    }

    /// Commits the alternate branch (`alt`) from the immediately preceding single-pass 2-branch
    /// tree verification: rewinds primary tokens `>= branch_pos` cleanly via [`Self::rollback_to`],
    /// patches `alt`'s exact 1-row SWA / Compressor / Indexer / Engram / `last_final_norm_gpu`
    /// state at `branch_pos`, and advances `seq_len` to `branch_pos + 1` with ZERO extra target
    /// forward passes!
    pub fn commit_alt_branch(&mut self) -> Result<()> {
        let alt = self
            .last_snapshot
            .as_mut()
            .and_then(|s| s.alt_branch.take())
            .ok_or_else(|| {
                anyhow::anyhow!("commit_alt_branch called without alt_branch snapshot")
            })?;
        let has_gpu_final_norm = self
            .last_snapshot
            .as_ref()
            .is_some_and(|s| s.has_gpu_final_norm);

        self.rollback_to(alt.branch_pos)?;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            let hd = layer.head_dim;
            let al = &alt.layers[li];
            let slot = alt.branch_pos % layer.window_size;
            self.stream.memcpy_dtod(
                &al.alt_wkv_gpu.slice(0..hd),
                &mut layer.window_kv_gpu.slice_mut(slot * hd..(slot + 1) * hd),
            )?;

            if layer.is_kv_source && layer.compress_ratio > 0 {
                if let Some((ref kvs, ref scs)) = al.alt_comp_state {
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
                if al.alt_emits_comp {
                    let c_idx = al.alt_comp_idx;
                    layer.ensure_compress_cap(&self.stream, c_idx + 1)?;
                    if alt.kv_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        if let (Some(q_row), Some(s_row)) = (&al.alt_comp_kv_q, &al.alt_comp_kv_s) {
                            self.stream.memcpy_dtod(
                                &q_row.slice(0..half_d),
                                &mut layer
                                    .compress_kv_q_gpu
                                    .slice_mut(c_idx * half_d..(c_idx + 1) * half_d),
                            )?;
                            self.stream.memcpy_dtod(
                                &s_row.slice(0..n_blk),
                                &mut layer
                                    .compress_kv_s_gpu
                                    .slice_mut(c_idx * n_blk..(c_idx + 1) * n_blk),
                            )?;
                        }
                    } else if let Some(ref kv_row) = al.alt_comp_kv_bf16 {
                        self.stream.memcpy_dtod(
                            &kv_row.slice(0..hd),
                            &mut layer
                                .compress_kv_gpu
                                .slice_mut(c_idx * hd..(c_idx + 1) * hd),
                        )?;
                    }
                    layer.compress_len = c_idx + 1;
                }
            }
            if al.alt_emits_comp
                && let Some(ref ik_row) = al.alt_index_k_gpu
            {
                let c_idx = al.alt_comp_idx;
                let idx_hd = layer.index_head_dim;
                layer.ensure_index_k_cap(&self.stream, c_idx + 1)?;
                self.stream.memcpy_dtod(
                    &ik_row.slice(0..idx_hd),
                    &mut layer
                        .index_k_gpu
                        .slice_mut(c_idx * idx_hd..(c_idx + 1) * idx_hd),
                )?;
                layer.index_k_len = c_idx + 1;
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            let _ = eh.hash_tokens(&[alt.alt_tok], alt.branch_pos, None)?;
        }

        if has_gpu_final_norm {
            let d = self.hidden_size;
            self.stream.memcpy_dtod(
                &self
                    .scratch
                    .final_norm_history_gpu
                    .slice(alt.alt_idx * d..(alt.alt_idx + 1) * d),
                &mut self.last_final_norm_gpu.slice_mut(0..d),
            )?;
        }

        self.seq_len = alt.branch_pos + 1;
        Ok(())
    }

    /// Bytes currently allocated on GPU for KV, Compressor, Indexer, and SWA undo buffers.
    #[must_use]
    pub fn gpu_kv_bytes(&self) -> u64 {
        let layer_kv: u64 = self.layers.iter().map(GpuLayerKvState::gpu_bytes).sum();
        let undo: u64 = self
            .win_undo_gpu
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum();
        layer_kv + undo
    }

    /// Bytes currently allocated on GPU for persistent scratch & drafter-tap buffers.
    #[must_use]
    pub fn gpu_scratch_bytes(&self) -> u64 {
        let extra = ((self.last_final_norm_gpu.len()
            + self.prev_final_norm_gpu.len()
            + self.last_dspark_tap_gpu.len())
            * size_of::<u16>()) as u64;
        let topk_hist: u64 = self
            .dfly2_last_topk_idxs_gpu
            .values()
            .chain(self.dfly2_prev_topk_gpu.values())
            .chain(self.dfly2_topk_history_gpu.values())
            .map(|(b, _)| (b.len() * size_of::<i32>()) as u64)
            .sum();
        self.scratch.gpu_bytes() + extra + topk_hist
    }
}

// ---------------------------------------------------------------------------
// 5. DeepSeek-V4.1 CUDA Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuForwardMode {
    /// Public API: returns host `Vec<f32>` logits, `final_norm_hidden`, and `dspark_main_hidden`.
    HostFull,
    /// GPU-resident greedy decode/prefill: `laminar_argmax_f32` on last row (`4 B` DtoH).
    GpuArgmaxLast,
    /// GPU-resident greedy verify: `laminar_argmax_f32` on all `seq_len` rows (`4 * seq_len B`).
    GpuArgmaxAll,
    /// GPU-resident stochastic decode/prefill: downloads last row logits only; taps stay on GPU.
    GpuLogitsLast,
    /// GPU-resident stochastic verify: downloads all rows logits; taps stay on GPU.
    GpuLogitsAll,
}

struct FastStageResult {
    output: Dsv41StageOutput,
    argmax_tokens: Vec<u32>,
}

enum Dsv41DsparkSource {
    InMemory(Vec<Dsv41MtpLayerWeights>),
    StreamingDir(PathBuf),
}

/// Live NVIDIA CUDA engine for a full DeepSeek-V4.1 model or pipeline stage `[stage_start..stage_end)`.
///
/// Retains **zero** host `Vec<u8>` layer weights after GPU upload (critical for 121 GiB unified-RAM
/// systems like DGX Spark where double-buffering 105 GiB of host + device weights would OOM!).
pub struct Dsv41CudaEngine {
    gpu: Gpu,
    bundle_spec: CanonicalBundleSpec,
    kernels: Arc<RwLock<Arc<Dsv41CudaKernels>>>,
    kernel_generation: AtomicU64,
    config: Dsv41Config,
    stage_start: usize,
    stage_end: usize,
    options: Dsv41CudaOptions,
    engram_cache_bytes: usize,
    engram_token_map: Option<(Vec<i32>, usize)>,
    dspark_source: Option<Dsv41DsparkSource>,
    embed: Option<Dsv41EmbedStore>,
    layers: Vec<GpuLayerWeights>,
    final_norm: Option<CudaSlice<u16>>,
    head: Option<GpuHeadWeight>,
    ones_hc_dim: CudaSlice<u16>,
    absvq_4d256_cb: CudaSlice<u8>,
    absvq_4096_cb: CudaSlice<u8>,
    swa_rope: Mutex<RopeTableGpu>,
    compress_rope: Mutex<RopeTableGpu>,
}

impl Dsv41CudaEngine {
    /// Uploads `weights` (for the stage range `weights.stage_start..weights.stage_end`) onto CUDA
    /// device `device_ordinal` with default options (`Dsv41CudaOptions::for_config`).
    pub fn new(weights: Arc<Dsv41ModelWeights>, device_ordinal: usize) -> Result<Self> {
        let opts = Dsv41CudaOptions::for_config(&weights.config);
        Self::new_with_options(weights, device_ordinal, opts)
    }

    /// Uploads `weights` onto CUDA device `device_ordinal` with explicit [`Dsv41CudaOptions`]
    /// (`kv_nvfp4`, `int8_lm_head`, `host_embed`). Drops all host layer weights after upload.
    #[expect(
        clippy::too_many_lines,
        clippy::needless_pass_by_value,
        reason = "uploads stage weights onto CUDA while keeping ergonomic Arc<Dsv41ModelWeights> API parity with Dsv41CudaEngine::new"
    )]
    pub fn new_with_options(
        weights: Arc<Dsv41ModelWeights>,
        device_ordinal: usize,
        options: Dsv41CudaOptions,
    ) -> Result<Self> {
        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1"))?;
        let stream = gpu.stream();
        let cfg = weights.config.clone();

        // Detect exact MoE expert formats across backbone AND built-in DSpark `mtp.*` layers.
        let mut has_bf16_exp = false;
        let mut has_absvq = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4_pe = false;
        let inspect_exp =
            |ew: &Dsv41ExpertWeight, bf: &mut bool, av: &mut bool, mx: &mut bool, nv: &mut bool| {
                match ew {
                    Dsv41ExpertWeight::Bf16 { .. } => *bf = true,
                    Dsv41ExpertWeight::AbsVq4d256 { .. } | Dsv41ExpertWeight::AbsVq4096 { .. } => {
                        *av = true;
                    }
                    Dsv41ExpertWeight::Mxfp4 { .. } => *mx = true,
                    Dsv41ExpertWeight::Nvfp4 { .. } => *nv = true,
                }
            };
        for lw in &weights.layers {
            inspect_exp(
                &lw.ffn.experts_w1,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w2,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w3,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        for mtp in &weights.mtp {
            inspect_exp(
                &mtp.ffn.experts_w1,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &mtp.ffn.experts_w2,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &mtp.ffn.experts_w3,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
        if has_bf16_exp && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
            bundle_spec.moe = CanonicalMoeKind::All;
        }
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        let embed = weights
            .embed
            .as_ref()
            .map(|e| Dsv41EmbedStore::from_linear(stream, e, options.host_embed))
            .transpose()?;

        let mut gpu_layers = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            gpu_layers.push(GpuLayerWeights::upload(stream, &cfg, lw)?);
        }

        let final_norm = weights
            .norm
            .as_ref()
            .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
            .transpose()?;
        let head = weights
            .head
            .as_ref()
            .map(|h| GpuHeadWeight::upload(stream, h, options.int8_lm_head))
            .transpose()?;

        let dspark_source = if !weights.mtp.is_empty() && cfg.dspark_block_size > 0 {
            Some(Dsv41DsparkSource::InMemory(weights.mtp.clone()))
        } else {
            None
        };

        Self::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg,
            weights.stage_start,
            weights.stage_end,
            options,
            0,
            weights.engram_token_map.clone(),
            dspark_source,
            embed,
            gpu_layers,
            final_norm,
            head,
        )
    }

    /// Streams a raw or packed (`dsv41_quant.json`) DeepSeek-V4.1 checkpoint (or pipeline stage)
    /// **1 layer at a time** from disk directly onto CUDA device `device_ordinal`, immediately
    /// dropping each host layer after upload (`~105 GiB` peak unified RAM instead of `~210 GiB`!).
    pub fn load_dir_streaming(
        dir: &Path,
        stage_range: Option<(usize, usize)>,
        engram_cache_bytes: usize,
        device_ordinal: usize,
    ) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(dir)?;
        let opts = Dsv41CudaOptions::for_config(&cfg);
        Self::load_dir_streaming_with_options(
            dir,
            stage_range,
            engram_cache_bytes,
            device_ordinal,
            opts,
        )
    }

    /// Streaming 1-layer-at-a-time CUDA loader with explicit [`Dsv41CudaOptions`] (`kv_nvfp4`,
    /// `int8_lm_head`, `host_embed`). Overlaps NVMe read-ahead (`POSIX_FADV_WILLNEED` +
    /// `MADV_WILLNEED`) for layer `L + 1` with CUDA upload of layer `L`, skips unused `vision.*`
    /// shards completely, and evicts finished shards via `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`.
    #[expect(
        clippy::too_many_lines,
        reason = "streams embed, pipelined 1-layer-at-a-time GPU uploads with 1-shard lookahead, norm/head, and Engram disk handles"
    )]
    pub fn load_dir_streaming_with_options(
        dir: &Path,
        stage_range: Option<(usize, usize)>,
        engram_cache_bytes: usize,
        device_ordinal: usize,
        options: Dsv41CudaOptions,
    ) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(dir)?;
        let manifest = Dsv41QuantManifest::load_optional(dir)?;
        let (stage_start, stage_end) = match stage_range.or_else(|| manifest.as_ref()?.stage) {
            Some((s, e)) => {
                ensure!(
                    s < e && e <= cfg.num_hidden_layers,
                    "invalid stage range ({s}, {e}) for num_hidden_layers={}",
                    cfg.num_hidden_layers
                );
                (s, e)
            }
            None => (0, cfg.num_hidden_layers),
        };

        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1"))?;
        let stream = gpu.stream();
        let mut reader = SafetensorsShardIndex::open(dir)?;
        let mut uploader = PinnedStreamUploader::new(stream)?;

        // Detect exact MoE expert formats from headers + manifest alone (0 weight bytes loaded!).
        let (has_bf16_exp, has_absvq, has_mxfp4, has_nvfp4_pe) =
            reader.detect_dsv41_moe_families(stage_start, stage_end, &cfg, manifest.as_ref());
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
        if has_bf16_exp && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
            bundle_spec.moe = CanonicalMoeKind::All;
        }
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        let is_first = stage_start == 0;
        let is_last = stage_end == cfg.num_hidden_layers;

        // Embed: default `host_embed = true` keeps `1.32 GiB` BF16 table zero-copy host-mmapped
        // (`0 B` GPU VRAM!); `host_embed = false` streams to GPU via pinned double-buffered DMA.
        let embed = if (is_first || is_last) && reader.contains("embed.weight") {
            let store = Dsv41EmbedStore::from_reader(
                stream,
                &mut uploader,
                &mut reader,
                "embed",
                options.host_embed,
            )?;
            if !options.host_embed {
                uploader.flush()?;
                stream.synchronize()?;
                let keep = reader.shard_paths_needed_after(stage_start, stage_end, is_last);
                reader.evict_shard_files_not_in(&keep);
            }
            Some(store)
        } else {
            None
        };

        // Open EngramDiskStore only for Engram layers owned by this stage.
        let stage_engram_layers: Vec<usize> = cfg
            .engram_layer_ids
            .iter()
            .copied()
            .filter(|&l| l >= stage_start && l < stage_end)
            .collect();
        let engram_store = if stage_engram_layers.is_empty() {
            None
        } else {
            Some(Arc::new(EngramDiskStore::open_from_dir(
                dir,
                &stage_engram_layers,
                engram_cache_bytes,
            )?))
        };
        let engram_token_map = if stage_engram_layers.is_empty() {
            None
        } else {
            let (map, csize) = load_or_build_compressed_token_map(dir)?;
            if cfg.engram_compressed_vocab_size > 0 {
                ensure!(
                    csize == cfg.engram_compressed_vocab_size,
                    "Engram compressed_vocab_size mismatch: built {csize} vs config.json {}",
                    cfg.engram_compressed_vocab_size
                );
            }
            Some((map, csize))
        };
        let active_engram_cache = if stage_engram_layers.is_empty() {
            0
        } else {
            engram_cache_bytes
        };

        // Stream 1 decoder layer at a time via multi-threaded `pread` into double-buffered 32 MiB
        // pinned host buffers overlapped with `cuMemcpyHtoDAsync_v2`, evicting each finished chunk
        // and finished shard (`POSIX_FADV_DONTNEED`) so OS page cache stays near `0 GiB`.
        let mut gpu_layers = Vec::with_capacity(stage_end - stage_start);
        for l in stage_start..stage_end {
            let gpu_layer = upload_layer_from_reader(
                stream,
                &mut uploader,
                &mut reader,
                l,
                &cfg,
                manifest.as_ref(),
                engram_store.as_ref(),
                &stage_engram_layers,
            )?;
            gpu_layers.push(gpu_layer);
            uploader.flush()?;
            stream.synchronize()?;
            let keep = reader.shard_paths_needed_after(l + 1, stage_end, is_last);
            reader.evict_shard_files_not_in(&keep);
        }

        let final_norm = if is_last {
            let norm_host = reader.load_f32_vec("norm.weight")?;
            Some(stream.clone_htod(&f32_slice_to_bf16_bits(&norm_host))?)
        } else {
            None
        };
        let head = if is_last {
            Some(upload_head_from_reader(
                stream,
                &mut uploader,
                &mut reader,
                "head",
                options.int8_lm_head,
            )?)
        } else {
            None
        };
        uploader.flush()?;
        drop(uploader);
        stream.synchronize()?;
        reader.evict_all_shard_files();

        let has_mtp = is_last
            && cfg.dspark_block_size > 0
            && cfg.num_nextn_predict_layers > 0
            && reader.contains("mtp.0.attn_norm.weight");
        let dspark_source = has_mtp.then(|| Dsv41DsparkSource::StreamingDir(dir.to_path_buf()));

        Self::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg,
            stage_start,
            stage_end,
            options,
            active_engram_cache,
            engram_token_map,
            dspark_source,
            embed,
            gpu_layers,
            final_norm,
            head,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "shared constructor finalizer")]
    fn finish_init(
        gpu: Gpu,
        bundle_spec: CanonicalBundleSpec,
        kernels: Arc<Dsv41CudaKernels>,
        config: Dsv41Config,
        stage_start: usize,
        stage_end: usize,
        options: Dsv41CudaOptions,
        engram_cache_bytes: usize,
        engram_token_map: Option<(Vec<i32>, usize)>,
        dspark_source: Option<Dsv41DsparkSource>,
        embed: Option<Dsv41EmbedStore>,
        layers: Vec<GpuLayerWeights>,
        final_norm: Option<CudaSlice<u16>>,
        head: Option<GpuHeadWeight>,
    ) -> Result<Self> {
        let stream = gpu.stream();
        let hc = config.hc_mult;
        let d = config.hidden_size;
        let ones_hc = vec![bf16::ONE.to_bits(); hc * d];
        let ones_hc_dim = stream.clone_htod(&ones_hc)?;
        let absvq_4d256_cb = stream.clone_htod(ABSVQ_4D256_CB.as_slice())?;
        let absvq_4096_cb = stream.clone_htod(ABSVQ_4096_CB.as_slice())?;

        let swa_inv = precompute_rope_inv_freq(
            config.qk_rope_head_dim,
            config.rope_theta,
            0,
            1.0,
            config.rope_scaling.beta_fast,
            config.rope_scaling.beta_slow,
        );
        let comp_inv = precompute_rope_inv_freq(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            config.rope_scaling.original_max_position_embeddings,
            config.rope_scaling.factor,
            config.rope_scaling.beta_fast,
            config.rope_scaling.beta_slow,
        );
        let init_rope = config.max_position_embeddings.clamp(256, 4096);
        let swa_rope = RopeTableGpu::new(stream, swa_inv, init_rope)?;
        let compress_rope = RopeTableGpu::new(stream, comp_inv, init_rope)?;

        Ok(Self {
            gpu,
            bundle_spec,
            kernels: Arc::new(RwLock::new(kernels)),
            kernel_generation: AtomicU64::new(0),
            config,
            stage_start,
            stage_end,
            options,
            engram_cache_bytes,
            engram_token_map,
            dspark_source,
            embed,
            layers,
            final_norm,
            head,
            ones_hc_dim,
            absvq_4d256_cb,
            absvq_4096_cb,
            swa_rope: Mutex::new(swa_rope),
            compress_rope: Mutex::new(compress_rope),
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Dsv41Config {
        &self.config
    }

    #[must_use]
    pub const fn stage_start(&self) -> usize {
        self.stage_start
    }

    #[must_use]
    pub const fn stage_end(&self) -> usize {
        self.stage_end
    }

    #[must_use]
    pub const fn options(&self) -> Dsv41CudaOptions {
        self.options
    }

    #[must_use]
    pub fn has_engram(&self) -> bool {
        self.layers.iter().any(|l| l.engram.is_some())
    }

    #[must_use]
    pub const fn has_dspark(&self) -> bool {
        self.dspark_source.is_some()
    }

    #[must_use]
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    #[must_use]
    pub fn kernels(&self) -> Arc<Dsv41CudaKernels> {
        Arc::clone(&self.kernels.read().expect("kernels rwlock"))
    }

    #[must_use]
    pub const fn embed_store(&self) -> Option<&Dsv41EmbedStore> {
        self.embed.as_ref()
    }

    /// Hot-reloads Laminar CUDA kernels via `cuModuleLoadData` while keeping 100% of GPU weights
    /// resident (**ZERO** weight reallocation, **ZERO** weight reload, `< 50 ms`).
    ///
    /// - `jit_dir = Some(dir)`: loads updated `.cubin`/`.ptx` (or compiles `.cu` via NVRTC/`nvcc`)
    ///   from `dir`, atomically swaps `self.kernels`, and drops the previous `CudaModule`.
    /// - `jit_dir = None`: re-reads fresh from [`KernelJitCache::default_root()`] (picking up any
    ///   updated `.cubin` written into the cache directory!).
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.reload_kernels_shared(jit_dir)
    }

    /// Shared-reference variant of [`Self::reload_kernels`] usable when the engine is held behind
    /// `Arc<Dsv41CudaEngine>` (e.g. inside [`Dsv41CudaSpecSession`] or [`Dsv41Stage0Server`]).
    pub fn reload_kernels_shared(&self, jit_dir: Option<&Path>) -> Result<()> {
        // Ensure no in-flight kernels on our stream still reference the outgoing `CudaModule`.
        self.gpu.stream().synchronize()?;
        let existing_glue = Arc::clone(&self.kernels().glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.gpu.context(),
            &self.gpu.arch_caps(),
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        // Atomic swap: new `CudaModule` is fully loaded BEFORE old `Arc<Dsv41CudaKernels>` drops.
        let mut guard = self.kernels.write().expect("kernels rwlock");
        let _old = std::mem::replace(&mut *guard, Arc::new(new_kernels));
        drop(guard);
        // Invalidate all cached CUDA graphs across all states bound to this engine so subsequent
        // steps automatically re-capture fresh graphs referencing the reloaded `CudaModule`.
        self.kernel_generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Computes exact GPU & host memory residency breakdown for `[dsv41-mem]` logging.
    #[must_use]
    pub fn mem_stats(
        &self,
        state: Option<&Dsv41CudaState>,
        dspark: Option<&Dsv41CudaDSpark>,
        dfly2: Option<&Dsv41CudaDfly2>,
    ) -> Dsv41CudaMemStats {
        let layers_bytes: u64 = self.layers.iter().map(GpuLayerWeights::gpu_bytes).sum();
        let embed_gpu_bytes = self.embed.as_ref().map_or(0, Dsv41EmbedStore::gpu_bytes);
        let host_embed_bytes = self.embed.as_ref().map_or(0, Dsv41EmbedStore::host_bytes);
        let embed_mode = self
            .embed
            .as_ref()
            .map_or("none", Dsv41EmbedStore::mode_label);
        let norm_bytes = self
            .final_norm
            .as_ref()
            .map_or(0, |b| (b.len() * size_of::<u16>()) as u64);
        let head_bytes = self.head.as_ref().map_or(0, GpuHeadWeight::gpu_bytes);
        let misc_bytes = (self.ones_hc_dim.len() * size_of::<u16>()
            + self.absvq_4d256_cb.len()
            + self.absvq_4096_cb.len()) as u64
            + self.swa_rope.lock().expect("swa_rope lock").gpu_bytes()
            + self
                .compress_rope
                .lock()
                .expect("compress_rope lock")
                .gpu_bytes();
        let gpu_backbone_bytes =
            layers_bytes + embed_gpu_bytes + norm_bytes + head_bytes + misc_bytes;
        let gpu_drafter_bytes = dspark.map_or(0, Dsv41CudaDSpark::gpu_bytes)
            + dfly2.map_or(0, Dsv41CudaDfly2::gpu_bytes);
        let gpu_kv_bytes = state.map_or(0, Dsv41CudaState::gpu_kv_bytes);
        let gpu_scratch_bytes = state.map_or(0, Dsv41CudaState::gpu_scratch_bytes);
        Dsv41CudaMemStats {
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            gpu_backbone_bytes,
            gpu_drafter_bytes,
            gpu_kv_bytes,
            gpu_scratch_bytes,
            host_embed_bytes,
            embed_mode,
            engram_lru_bytes: self.engram_cache_bytes as u64,
        }
    }

    #[cfg(test)]
    pub(crate) fn first_layer_weight_ptr(&self) -> u64 {
        self.layers
            .first()
            .map_or(0, |l| l.attn_norm.device_ptr(self.gpu.stream()).0)
    }

    #[cfg(test)]
    pub(crate) fn bundle_spec(&self) -> &CanonicalBundleSpec {
        &self.bundle_spec
    }

    /// Allocates fresh per-sequence GPU KV / Compressor / Indexer / Engram state + persistent
    /// scratch arena for this stage.
    pub fn new_state(&self) -> Result<Dsv41CudaState> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let init_undo_steps = PROMPT_LOOKUP_BURST_MAX_DRAFT + 1;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut win_undo_gpu = Vec::with_capacity(self.layers.len());
        for l in self.stage_start..self.stage_end {
            layers.push(GpuLayerKvState::new(stream, cfg, l, self.options.kv_nvfp4)?);
            win_undo_gpu.push(stream.alloc_zeros::<u16>(init_undo_steps * cfg.head_dim)?);
        }
        let max_engram_in = self
            .layers
            .iter()
            .filter_map(|l| l.engram.as_ref().map(|e| e.in_dim))
            .max()
            .unwrap_or(0);
        let scratch = Box::new(GpuScratchArena::new(stream, cfg, max_engram_in, 16)?);
        let has_stage_engram = self.has_engram();
        let engram_hash = if has_stage_engram {
            let layout = cfg
                .engram_layout()?
                .ok_or_else(|| anyhow::anyhow!("engram layer present without valid layout"))?;
            let (token_map, compressed_vocab) = self
                .engram_token_map
                .clone()
                .ok_or_else(|| anyhow::anyhow!("missing engram_token_map"))?;
            Some(NgramHashState::new(
                layout,
                token_map,
                compressed_vocab,
                cfg.engram_pad_token_id,
            )?)
        } else {
            None
        };
        let d = cfg.hidden_size;
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let kgen = self.kernel_generation.load(Ordering::Acquire);
        Ok(Dsv41CudaState {
            stream: Arc::clone(stream),
            seq_len: 0,
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            hidden_size: d,
            layers,
            scratch,
            win_undo_gpu,
            win_undo_gen: 0,
            prev_win_undo_gpu: Vec::new(),
            cuda_graph_enabled: dsv41_cuda_graph_env_enabled(),
            graph_cache: Dsv41CudaGraphCache::new(kgen),
            engram_hash,
            dfly2_last_topk_idxs: BTreeMap::new(),
            dfly2_last_topk_idxs_gpu: BTreeMap::new(),
            dfly2_prev_topk_gpu: BTreeMap::new(),
            dfly2_topk_history_gpu: BTreeMap::new(),
            dfly2_last_final_norm_hidden: Vec::new(),
            last_final_norm_gpu: stream.alloc_zeros::<u16>(d)?,
            prev_final_norm_gpu: stream.alloc_zeros::<u16>(d)?,
            last_dspark_tap_gpu: stream.alloc_zeros::<u16>((n_dspark_targets * d).max(1))?,
            last_snapshot: None,
            prev_snapshot: None,
        })
    }

    /// Runs this stage on CUDA GPU over `seq_len` tokens starting at `start_pos`.
    pub fn forward_stage_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        Ok(self
            .forward_stage_cuda_internal(
                state,
                input_ids,
                boundary_in,
                start_pos,
                capture,
                GpuForwardMode::HostFull,
                None,
            )?
            .output)
    }

    /// Single-pass 2-branch tree forward on CUDA GPU: `input_ids` has layout
    /// `[anchor_tok, p_0, ..., p_{K-1}, alt_tok]` where `alt_tok` branches off at draft slot
    /// `branch_slot` (`0 <= branch_slot < K`, logical position `start_pos + branch_slot + 1`).
    ///
    /// Guarantees ZERO cross-branch bleed across SWA, Compressor (`r=1`/`r=2`), Indexer,
    /// Candidate Blocks, and Engram; leaves `state` at the primary chain (`start_pos + K + 1`)
    /// with rollback + `commit_alt_branch()` snapshot recorded.
    #[cfg(test)]
    pub(crate) fn forward_tokens_tree_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: &[u32],
        start_pos: usize,
        branch_slot: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        Ok(self
            .forward_stage_cuda_internal(
                state,
                Some(input_ids),
                None,
                start_pos,
                capture,
                GpuForwardMode::HostFull,
                Some(branch_slot),
            )?
            .output)
    }

    /// Internal unified stage forward supporting both public full-logits output and zero-sync
    /// GPU-resident greedy argmax / GPU-resident drafter taps, plus optional single-pass 2-branch
    /// tree verification (`tree_branch = Some(b)`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates zero-alloc GPU stage execution: Engram, mHC, SWA+Compressor+Indexer+SparseAttn, MoE, 2-branch tree isolation, GPU taps, GPU argmax, and GPU rollback"
    )]
    fn forward_stage_cuda_internal(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        tree_branch: Option<usize>,
    ) -> Result<FastStageResult> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let kernels = self.kernels();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let is_first = self.stage_start == 0;
        let is_last = self.stage_end == cfg.num_hidden_layers;

        ensure!(
            start_pos == state.seq_len,
            "start_pos ({start_pos}) != state.seq_len ({})",
            state.seq_len
        );

        let seq_len = if is_first {
            let toks = input_ids.ok_or_else(|| anyhow::anyhow!("stage 0 requires input_ids"))?;
            ensure!(!toks.is_empty(), "seq_len must be positive");
            toks.len()
        } else {
            let b = boundary_in
                .ok_or_else(|| anyhow::anyhow!("downstream stage requires boundary_in"))?;
            ensure!(
                b.hc_mult == hc && b.dim == d,
                "stage boundary shape mismatch"
            );
            ensure!(b.seq_len > 0, "seq_len must be positive");
            b.seq_len
        };
        let primary_len = if let Some(b) = tree_branch {
            ensure!(
                is_first && is_last,
                "single-pass GPU 2-branch tree verification requires a single-node full stage"
            );
            ensure!(
                seq_len >= 3 && b + 2 < seq_len,
                "invalid tree_branch slot {b} for seq_len {seq_len} (need seq_len >= 3 and b + 2 < seq_len)"
            );
            seq_len - 1
        } else {
            seq_len
        };

        // Ensure persistent scratch arena & rollback buffers cover `seq_len` (0 allocs steady-state).
        state.scratch.ensure_seq_len(stream, cfg, seq_len)?;
        if capture.record_rollback_snapshot {
            state.archive_last_snapshot_for_chained_rollback(start_pos)?;
            state.ensure_win_undo_cap(seq_len)?;
        } else {
            state.prev_snapshot = None;
        }

        // Canonicalize double-buffered scratch pointers at step start (both buffers are
        // overwritten immediately below) so every layer sees identical device addresses across
        // steps regardless of odd layer counts or Engram swaps.
        if state.scratch.h_gpu.device_ptr(stream).0
            > state.scratch.scratch_h_alt.device_ptr(stream).0
        {
            std::mem::swap(&mut state.scratch.h_gpu, &mut state.scratch.scratch_h_alt);
        }
        if state.scratch.pre_mix_gpu.device_ptr(stream).0
            > state.scratch.scratch_ffn_pre.device_ptr(stream).0
        {
            std::mem::swap(
                &mut state.scratch.pre_mix_gpu,
                &mut state.scratch.scratch_ffn_pre,
            );
        }

        // Load inputs into `state.scratch.h_gpu` and `state.scratch.pre_mix_gpu`.
        if is_first {
            let toks = input_ids.expect("validated above");
            let embed = self
                .embed
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("stage 0 missing embed"))?;
            embed.gather_expand_to_gpu(
                &kernels,
                stream,
                toks,
                &mut state.scratch.tok_ids_gpu,
                Some(&mut state.scratch.x_in_gpu),
                &mut state.scratch.h_gpu,
                hc,
                d,
            )?;
            kernels.launch_init_pre_mix_f32(
                stream,
                state.scratch.pre_mix_gpu.device_ptr(stream).0,
                seq_len,
                hc,
            )?;
        } else {
            let b = boundary_in.expect("validated above");
            let h_bf16 = f32_slice_to_bf16_bits(&b.h);
            stream.memcpy_htod(
                &h_bf16,
                &mut state.scratch.h_gpu.slice_mut(0..seq_len * hc * d),
            )?;
            stream.memcpy_htod(
                &b.pre_mix,
                &mut state.scratch.pre_mix_gpu.slice_mut(0..seq_len * hc),
            )?;
        }

        // Ensure GPU RoPE cos/sin tables cover [0 .. start_pos + seq_len].
        let max_needed_pos = start_pos + seq_len + 1;
        let (swa_cos_ptr, swa_sin_ptr, swa_rope_gen) = {
            let mut guard = self.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, max_needed_pos)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };
        let (comp_cos_ptr, comp_sin_ptr, comp_rope_gen) = {
            let mut guard = self.compress_rope.lock().expect("compress_rope lock");
            guard.ensure_len(stream, max_needed_pos)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };

        let use_cuda_graph = state.cuda_graph_enabled && seq_len <= MAX_DSV41_GRAPH_SEQ_LEN;
        let kgen = self.kernel_generation.load(Ordering::Acquire);
        if state.graph_cache.kernel_generation != kgen {
            let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
            state.graph_cache.clear(kgen, bgen);
        }

        // Compute Engram hashes at step start and immediately prefetch NVMe rows asynchronously.
        let engram_hashes = if let Some(ref mut eh) = state.engram_hash {
            let toks =
                input_ids.ok_or_else(|| anyhow::anyhow!("stage with Engram requires input_ids"))?;
            ensure!(toks.len() == seq_len);
            let hashes = if let Some(b) = tree_branch {
                let mut h_all = eh.hash_tokens(&toks[..primary_len], start_pos, None)?;
                let h_alt = eh.hash_tokens(&[toks[primary_len]], start_pos + b + 1, None)?;
                let _ = eh.hash_tokens(&toks[b + 1..primary_len], start_pos + b + 1, None)?;
                for (dst, src) in h_all.iter_mut().zip(h_alt) {
                    dst.extend_from_slice(&src);
                }
                h_all
            } else {
                eh.hash_tokens(toks, start_pos, None)?
            };
            for lw in &self.layers {
                if let Some(ref eng) = lw.engram
                    && let Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } = &eng.table
                {
                    store.prefetch_hashes(*store_layer_idx, &hashes[eng.layer_hash_index]);
                }
            }
            Some(hashes)
        } else {
            None
        };

        if let Some(b) = tree_branch {
            let mut pos_h = Vec::with_capacity(seq_len);
            for t in 0..primary_len {
                pos_h.push((start_pos + t) as u32);
            }
            pos_h.push((start_pos + b + 1) as u32);
            stream.memcpy_htod(&pos_h, &mut state.scratch.pos_ids_gpu.slice_mut(0..seq_len))?;
        } else {
            kernels.launch_fill_pos_ids_u32(
                stream,
                state.scratch.pos_ids_gpu.device_ptr(stream).0,
                start_pos,
                seq_len,
            )?;
        }

        let n_local = self.layers.len();
        let mut alt_tree_rec = if let Some(b) = tree_branch {
            let alt_tok = input_ids.expect("validated")[primary_len];
            Some(AltTreeRec {
                branch_slot: b,
                branch_pos: start_pos + b + 1,
                alt_tok,
                alt_idx: primary_len,
                kv_nvfp4: self.options.kv_nvfp4,
                layers: (0..n_local).map(|_| None).collect(),
                alt_cand_all_valid: true,
                alt_cand_num_blocks: 0,
                alt_cand_mask_gpu: stream.alloc_zeros::<u8>(64)?,
            })
        } else {
            None
        };

        // Rollback snapshot recording (100% GPU-to-GPU for SWA & final_norm!).
        let mut win_undo_slots: Vec<Vec<usize>> = if capture.record_rollback_snapshot {
            vec![Vec::with_capacity(primary_len); n_local]
        } else {
            Vec::new()
        };
        let mut comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>> = if capture.record_rollback_snapshot {
            (0..n_local)
                .map(|li| {
                    let ls = &state.layers[li];
                    if ls.is_kv_source && ls.compress_ratio > 1 {
                        let mut v = Vec::with_capacity(primary_len + 1);
                        v.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        v
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let prev_dfly2_topk_idxs = state.dfly2_last_topk_idxs.clone();
        let prev_final_norm_hidden = state.dfly2_last_final_norm_hidden.clone();
        if capture.record_rollback_snapshot {
            if is_last {
                stream.memcpy_dtod(
                    &state.last_final_norm_gpu.slice(0..d),
                    &mut state.prev_final_norm_gpu.slice_mut(0..d),
                )?;
            }
            if !capture.capture_dfly2_target_layers.is_empty() {
                state.save_prev_dfly2_topk_gpu(&capture.capture_dfly2_target_layers)?;
            }
        }

        // Capture accumulators.
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let mut dspark_taps_captured = false;
        let mut dflash_taps: Vec<Vec<f32>> = vec![Vec::new(); capture.dflash_tap_layers.len()];
        let mut dfly2_topk_idxs_per_layer: BTreeMap<usize, Vec<Vec<u32>>> = BTreeMap::new();

        // Intra-stage shared attention state (100% GPU-resident via `state.scratch.active_topk_gpu`).
        let mut active_kv_source_local: Option<usize> = None;
        let mut active_comp_len_max: usize = 0;
        let mut cand_all_valid: bool = true;
        let mut cand_num_blocks: usize = 0;
        let mut last_ctrl_comp_len: Option<u32> = None;

        let win = cfg.sliding_window;
        let mut li = 0usize;
        while li < n_local {
            // Fast path: fuse contiguous steady-state follower layers (`start_pos >= win`, no
            // Engram / KV-source / Index-source / host taps / tree branch) into ONE multi-layer CUDA Graph!
            if use_cuda_graph && start_pos >= win && tree_branch.is_none() {
                let can_fuse = |j: usize, kv_src_opt: Option<usize>| -> bool {
                    let lw_j = &self.layers[j];
                    let lid_j = lw_j.layer_id;
                    if lw_j.engram.is_some()
                        || cfg.is_kv_source(lid_j)
                        || cfg.is_index_source(lid_j)
                        || capture.dflash_tap_layers.contains(&lid_j)
                        || capture.capture_dfly2_target_layers.contains(&lid_j)
                    {
                        return false;
                    }
                    let ratio_j = cfg.compress_ratio(lid_j);
                    if ratio_j > 0 {
                        kv_src_opt.is_some_and(|ks| state.layers[ks].compress_len > 0)
                    } else {
                        true
                    }
                };

                if can_fuse(li, active_kv_source_local) {
                    let mut li_end = li + 1;
                    while li_end < n_local && can_fuse(li_end, active_kv_source_local) {
                        li_end += 1;
                    }
                    let has_comp =
                        (li..li_end).any(|j| cfg.compress_ratio(self.layers[j].layer_id) > 0);
                    let kv_src_local = if has_comp {
                        active_kv_source_local.expect("validated by can_fuse")
                    } else {
                        0
                    };
                    let n_comp_slots = if has_comp { cfg.index_topk } else { 0 };
                    let max_k = (win + n_comp_slots).max(1);
                    state.scratch.ensure_topk_idxs(stream, max_k)?;
                    if has_comp {
                        let kv_rows = (win + n_comp_slots).max(1);
                        if self.options.kv_nvfp4 {
                            state
                                .scratch
                                .ensure_kv_cat_nvfp4(stream, kv_rows, cfg.head_dim)?;
                        } else {
                            state
                                .scratch
                                .ensure_kv_cat(stream, kv_rows * cfg.head_dim)?;
                        }
                        let comp_len_u32 = state.layers[kv_src_local].compress_len as u32;
                        if last_ctrl_comp_len != Some(comp_len_u32) {
                            kernels.launch_set_u32(
                                stream,
                                state.scratch.graph_ctrl_comp_len_gpu.device_ptr(stream).0,
                                comp_len_u32,
                            )?;
                            last_ctrl_comp_len = Some(comp_len_u32);
                        }
                    }
                    if capture.record_rollback_snapshot {
                        for j in li..li_end {
                            for t in 0..seq_len {
                                win_undo_slots[j].push((start_pos + t) % win);
                            }
                        }
                    }
                    if capture.capture_dspark_hidden
                        && (li..li_end).any(|j| {
                            cfg.dspark_target_layer_ids
                                .contains(&self.layers[j].layer_id)
                        })
                    {
                        dspark_taps_captured = true;
                    }

                    let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                    state.graph_cache.sync_generations(kgen, bgen, &kernels);
                    let skey = SuperSegGraphKey {
                        li_start: li,
                        li_end,
                        seq_len,
                        has_comp,
                        kv_src_local,
                        record_rollback: capture.record_rollback_snapshot,
                        capture_dspark: capture.capture_dspark_hidden,
                        h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                        pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                    };
                    if !state.graph_cache.super_seg.contains_key(&skey) {
                        let label = format!("dsv41_super_l{li}..{li_end}_m{seq_len}");
                        let mut n_nodes = 0usize;
                        let graph = capture_graph(stream, &label, || {
                            for (step_idx, j) in (li..li_end).enumerate() {
                                let lw_j = &self.layers[j];
                                let lid_j = lw_j.layer_id;
                                let ratio_j = cfg.compress_ratio(lid_j);
                                let (cos_p, sin_p) = if ratio_j > 0 {
                                    (comp_cos_ptr, comp_sin_ptr)
                                } else {
                                    (swa_cos_ptr, swa_sin_ptr)
                                };
                                let dspark_idx = if capture.capture_dspark_hidden {
                                    cfg.dspark_target_layer_ids
                                        .iter()
                                        .position(|&id| id == lid_j)
                                } else {
                                    None
                                };
                                let (cur_pm, next_pm) = if step_idx.is_multiple_of(2) {
                                    (&state.scratch.pre_mix_gpu, &state.scratch.scratch_ffn_pre)
                                } else {
                                    (&state.scratch.scratch_ffn_pre, &state.scratch.pre_mix_gpu)
                                };
                                n_nodes += self.enqueue_layer_pre_attn_gpu(
                                    &kernels,
                                    lw_j,
                                    cos_p,
                                    sin_p,
                                    seq_len,
                                    dspark_idx,
                                    &state.scratch.h_gpu,
                                    cur_pm,
                                    &state.scratch,
                                )?;
                                n_nodes += self.enqueue_follower_attn_core_gpu(
                                    &kernels,
                                    &lw_j.attn,
                                    j,
                                    ratio_j,
                                    kv_src_local,
                                    seq_len,
                                    &state.layers,
                                    &state.win_undo_gpu,
                                    &state.scratch,
                                    capture.record_rollback_snapshot,
                                )?;
                                n_nodes += self.enqueue_layer_post_attn_moe_gpu(
                                    &kernels,
                                    lw_j,
                                    cos_p,
                                    sin_p,
                                    seq_len,
                                    &state.scratch.h_gpu,
                                    &state.scratch.scratch_h_alt,
                                    next_pm,
                                    &state.scratch,
                                )?;
                            }
                            Ok(())
                        })?;
                        state.graph_cache.super_seg.insert(skey, graph);
                        state.graph_cache.super_seg_nodes.insert(skey, n_nodes);
                        state.graph_cache.record_capture(n_nodes, true);
                    }
                    state.graph_cache.super_seg.launch(&skey)?;
                    let n_nodes = state.graph_cache.super_seg_nodes[&skey];
                    state.graph_cache.record_launch(n_nodes);
                    if (li_end - li) % 2 == 1 {
                        std::mem::swap(
                            &mut state.scratch.pre_mix_gpu,
                            &mut state.scratch.scratch_ffn_pre,
                        );
                    }
                    li = li_end;
                    continue;
                }
            }

            let lw = &self.layers[li];
            let layer_id = lw.layer_id;
            let ratio = cfg.compress_ratio(layer_id);
            let is_kv_src = cfg.is_kv_source(layer_id);
            let is_idx_src = cfg.is_index_source(layer_id);
            if is_kv_src {
                active_kv_source_local = Some(li);
            }
            let (cos_ptr, sin_ptr) = if ratio > 0 {
                (comp_cos_ptr, comp_sin_ptr)
            } else {
                (swa_cos_ptr, swa_sin_ptr)
            };

            // 1. Engram injection (NVMe/LRU fetch -> GPU FP8/BF16 GEMM -> gated stream inject).
            if let Some(ref eng) = lw.engram {
                let hashes = engram_hashes.as_ref().expect("engram_hashes present")
                    [eng.layer_hash_index]
                    .as_slice();
                let e_hd = cfg.engram_head_dim;
                let total_elems = hashes.len() * e_hd;
                let mut rows_bf16_u16 = vec![0u16; total_elems];
                match &eng.table {
                    Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } => {
                        let mut tmp_bf16 = vec![bf16::ZERO; total_elems];
                        store.fetch_rows_bf16(*store_layer_idx, hashes, &mut tmp_bf16)?;
                        for (dst, &src) in rows_bf16_u16.iter_mut().zip(&tmp_bf16) {
                            *dst = src.to_bits();
                        }
                    }
                    Dsv41EngramTable::InMemory {
                        data,
                        num_rows,
                        head_dim,
                    } => {
                        for (i, &r) in hashes.iter().enumerate() {
                            let row = usize::try_from(r)?;
                            ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                            rows_bf16_u16[i * *head_dim..(i + 1) * *head_dim]
                                .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                        }
                    }
                }
                stream.memcpy_htod(
                    &rows_bf16_u16,
                    &mut state.scratch.eng_in_gpu.slice_mut(0..total_elems),
                )?;
                kernels.launch_linear(
                    stream,
                    &eng.wk,
                    state.scratch.eng_in_gpu.device_ptr(stream).0,
                    state.scratch.eng_key_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                kernels.launch_linear(
                    stream,
                    &eng.wv,
                    state.scratch.eng_in_gpu.device_ptr(stream).0,
                    state.scratch.eng_val_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                kernels.launch_gated_stream_inject(
                    stream,
                    state.scratch.h_gpu.device_ptr(stream).0,
                    state.scratch.eng_key_gpu.device_ptr(stream).0,
                    state.scratch.eng_val_gpu.device_ptr(stream).0,
                    eng.qk_weight.device_ptr(stream).0,
                    state.scratch.scratch_h_alt.device_ptr(stream).0,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                    1.0e-6,
                )?;
                std::mem::swap(&mut state.scratch.h_gpu, &mut state.scratch.scratch_h_alt);
            }

            // 2. Optional host DFlash-2 tap capture (reads `h_gpu` before Pre-Attn).
            if let Some(slot) = capture
                .dflash_tap_layers
                .iter()
                .position(|&id| id == layer_id)
            {
                let h_host = stream.clone_dtoh(&state.scratch.h_gpu.slice(0..seq_len * hc * d))?;
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h_host[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += bf16_bits_to_f32(sv) * inv_hc;
                        }
                    }
                }
                dflash_taps[slot] = mean_h;
            }

            let dspark_target_idx = if capture.capture_dspark_hidden {
                cfg.dspark_target_layer_ids
                    .iter()
                    .position(|&id| id == layer_id)
            } else {
                None
            };
            if dspark_target_idx.is_some() {
                dspark_taps_captured = true;
            }

            // 3a. Pre-Attention sub-segment (DSpark tap + mHC + attn_norm + Q/RoPE + SWA-KV/RoPE):
            //     zero host `pos`/`kv_len` args -> captured into a per-layer CUDA Graph!
            if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let pkey = PreAttnGraphKey {
                    li,
                    seq_len,
                    dspark_target_idx,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.pre_attn.contains_key(&pkey) {
                    let label = format!("dsv41_pre_l{li}_m{seq_len}");
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_layer_pre_attn_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            dspark_target_idx,
                            &state.scratch.h_gpu,
                            &state.scratch.pre_mix_gpu,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.pre_attn.insert(pkey, graph);
                    state.graph_cache.pre_attn_nodes.insert(pkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.pre_attn.launch(&pkey)?;
                let n_nodes = state.graph_cache.pre_attn_nodes[&pkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_layer_pre_attn_gpu(
                    &kernels,
                    lw,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    dspark_target_idx,
                    &state.scratch.h_gpu,
                    &state.scratch.pre_mix_gpu,
                    &state.scratch,
                )?;
            }

            // 3b. Dynamic Attention Core (SWA ring write + Compressor + Indexer + Sparse Attn).
            if let Some(ref mut alt_rec) = alt_tree_rec {
                self.run_layer_attn_core_tree_gpu(
                    &kernels,
                    &lw.attn,
                    layer_id,
                    li,
                    ratio,
                    is_kv_src,
                    is_idx_src,
                    active_kv_source_local,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    start_pos,
                    &mut state.layers,
                    &mut state.scratch,
                    &mut active_comp_len_max,
                    &mut cand_all_valid,
                    &mut cand_num_blocks,
                    if capture.record_rollback_snapshot {
                        Some((&mut win_undo_slots[li], &mut state.win_undo_gpu[li]))
                    } else {
                        None
                    },
                    if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                        Some(&mut comp_states[li])
                    } else {
                        None
                    },
                    alt_rec,
                )?;
            } else {
                self.run_layer_attn_core_gpu(
                    &kernels,
                    &lw.attn,
                    layer_id,
                    li,
                    ratio,
                    is_kv_src,
                    is_idx_src,
                    active_kv_source_local,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    start_pos,
                    &mut state.layers,
                    &mut state.scratch,
                    &mut active_comp_len_max,
                    &mut cand_all_valid,
                    &mut cand_num_blocks,
                    if capture.record_rollback_snapshot {
                        Some((&mut win_undo_slots[li], &mut state.win_undo_gpu[li]))
                    } else {
                        None
                    },
                    if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                        Some(&mut comp_states[li])
                    } else {
                        None
                    },
                )?;
            }

            if capture.capture_dfly2_target_layers.contains(&layer_id) {
                let k_slots = if ratio > 0 && active_comp_len_max > 0 {
                    cfg.index_topk
                } else {
                    0
                };
                // Keep DFly-2 target top-K indices 100% GPU-resident (zero host sync!).
                let active_topk_src = &state.scratch.active_topk_gpu;
                let entry = state
                    .dfly2_last_topk_idxs_gpu
                    .entry(layer_id)
                    .or_insert_with(|| {
                        let cap = k_slots.max(64).next_power_of_two();
                        (
                            stream
                                .alloc_zeros::<i32>(cap)
                                .expect("alloc dfly2 topk gpu"),
                            0,
                        )
                    });
                if k_slots > entry.0.len() {
                    entry.0 = stream.alloc_zeros::<i32>(k_slots.next_power_of_two())?;
                }
                if k_slots > 0 {
                    let last_off = (seq_len - 1) * k_slots;
                    stream.memcpy_dtod(
                        &active_topk_src.slice(last_off..last_off + k_slots),
                        &mut entry.0.slice_mut(0..k_slots),
                    )?;
                }
                entry.1 = k_slots;

                if capture.record_rollback_snapshot {
                    let total = seq_len * k_slots;
                    let hist = state
                        .dfly2_topk_history_gpu
                        .entry(layer_id)
                        .or_insert_with(|| {
                            let cap = total.max(64).next_power_of_two();
                            (
                                stream
                                    .alloc_zeros::<i32>(cap)
                                    .expect("alloc dfly2 topk history gpu"),
                                0,
                            )
                        });
                    if total > hist.0.len() {
                        hist.0 = stream.alloc_zeros::<i32>(total.next_power_of_two())?;
                    }
                    if total > 0 {
                        stream.memcpy_dtod(
                            &active_topk_src.slice(0..total),
                            &mut hist.0.slice_mut(0..total),
                        )?;
                    }
                    hist.1 = k_slots;
                }

                // Populate host `Vec<u32>` mirror ONLY for `HostFull` public API callers.
                if fwd_mode == GpuForwardMode::HostFull {
                    let per_tok: Vec<Vec<u32>> = if k_slots > 0 {
                        let raw_i32 =
                            stream.clone_dtoh(&active_topk_src.slice(0..seq_len * k_slots))?;
                        (0..seq_len)
                            .map(|t| {
                                raw_i32[t * k_slots..(t + 1) * k_slots]
                                    .iter()
                                    .filter_map(|&v| u32::try_from(v).ok())
                                    .collect()
                            })
                            .collect()
                    } else {
                        vec![Vec::new(); seq_len]
                    };
                    if let Some(last) = per_tok.last() {
                        state.dfly2_last_topk_idxs.insert(layer_id, last.clone());
                    }
                    dfly2_topk_idxs_per_layer.insert(layer_id, per_tok);
                }
            }

            // 4. Post-Attention + FFN/MoE + mHC sub-segment (30–48 kernels/layer, 0 host `pos`/
            //    `kv_len` args -> captured into ONE per-layer CUDA Graph!).
            if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let qkey = PostAttnGraphKey {
                    li,
                    seq_len,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.post_attn.contains_key(&qkey) {
                    let label = format!("dsv41_post_l{li}_m{seq_len}");
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_layer_post_attn_moe_gpu(
                            &kernels,
                            lw,
                            cos_ptr,
                            sin_ptr,
                            seq_len,
                            &state.scratch.h_gpu,
                            &state.scratch.scratch_h_alt,
                            &state.scratch.scratch_ffn_pre,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.post_attn.insert(qkey, graph);
                    state.graph_cache.post_attn_nodes.insert(qkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.post_attn.launch(&qkey)?;
                let n_nodes = state.graph_cache.post_attn_nodes[&qkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_layer_post_attn_moe_gpu(
                    &kernels,
                    lw,
                    cos_ptr,
                    sin_ptr,
                    seq_len,
                    &state.scratch.h_gpu,
                    &state.scratch.scratch_h_alt,
                    &state.scratch.scratch_ffn_pre,
                    &state.scratch,
                )?;
            }
            std::mem::swap(
                &mut state.scratch.pre_mix_gpu,
                &mut state.scratch.scratch_ffn_pre,
            );
            li += 1;
        }

        // Final collapse + final RMSNorm + LM head (+ GPU argmax for greedy!) on the last stage.
        let mut argmax_tokens = Vec::new();
        let (logits, final_norm_hidden, final_norm_history) = if is_last {
            let norm_w = self
                .final_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing final_norm"))?;
            let head_w = self
                .head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing head"))?;
            let vocab = cfg.vocab_size;
            let want_all_rows = matches!(
                fwd_mode,
                GpuForwardMode::GpuArgmaxAll | GpuForwardMode::GpuLogitsAll
            ) || (fwd_mode == GpuForwardMode::HostFull && capture.full_logits);
            let run_argmax = matches!(
                fwd_mode,
                GpuForwardMode::GpuArgmaxLast | GpuForwardMode::GpuArgmaxAll
            );
            let n_logit_rows = if want_all_rows { seq_len } else { 1 };
            state.scratch.ensure_logits(stream, n_logit_rows * vocab)?;

            if use_cuda_graph {
                let bgen = state.buffers_generation(swa_rope_gen, comp_rope_gen);
                state.graph_cache.sync_generations(kgen, bgen, &kernels);
                let fkey = FinalHeadGraphKey {
                    seq_len,
                    want_all_rows,
                    run_argmax,
                    record_rollback: capture.record_rollback_snapshot,
                    h_ptr: state.scratch.h_gpu.device_ptr(stream).0,
                    pre_mix_ptr: state.scratch.pre_mix_gpu.device_ptr(stream).0,
                };
                if !state.graph_cache.final_head.contains_key(&fkey) {
                    let label = format!(
                        "dsv41_head_m{seq_len}_all{}_arg{}_rb{}",
                        usize::from(want_all_rows),
                        usize::from(run_argmax),
                        usize::from(capture.record_rollback_snapshot)
                    );
                    let mut n_nodes = 0usize;
                    let graph = capture_graph(stream, &label, || {
                        n_nodes = self.enqueue_final_head_gpu(
                            &kernels,
                            norm_w,
                            head_w,
                            seq_len,
                            want_all_rows,
                            run_argmax,
                            capture.record_rollback_snapshot,
                            &state.last_final_norm_gpu,
                            &state.scratch,
                        )?;
                        Ok(())
                    })?;
                    state.graph_cache.final_head.insert(fkey, graph);
                    state.graph_cache.final_head_nodes.insert(fkey, n_nodes);
                    state.graph_cache.record_capture(n_nodes, false);
                }
                state.graph_cache.final_head.launch(&fkey)?;
                let n_nodes = state.graph_cache.final_head_nodes[&fkey];
                state.graph_cache.record_launch(n_nodes);
            } else {
                self.enqueue_final_head_gpu(
                    &kernels,
                    norm_w,
                    head_w,
                    seq_len,
                    want_all_rows,
                    run_argmax,
                    capture.record_rollback_snapshot,
                    &state.last_final_norm_gpu,
                    &state.scratch,
                )?;
            }

            let (fn_opt, fn_hist) = if fwd_mode == GpuForwardMode::HostFull {
                let fn_bf16_host =
                    stream.clone_dtoh(&state.scratch.x_in_gpu.slice(0..seq_len * d))?;
                let fn_all = bf16_bits_slice_to_f32(&fn_bf16_host);
                let fn_hist = if capture.record_rollback_snapshot {
                    (0..seq_len)
                        .map(|t| fn_all[t * d..(t + 1) * d].to_vec())
                        .collect()
                } else {
                    Vec::new()
                };
                state.dfly2_last_final_norm_hidden =
                    fn_all[(seq_len - 1) * d..seq_len * d].to_vec();
                (Some(fn_all), fn_hist)
            } else {
                state.dfly2_last_final_norm_hidden.clear();
                (None, Vec::new())
            };

            let logits_opt = if run_argmax {
                // Download ONLY `n_logit_rows * 4` bytes (4–32 bytes instead of 0.5–4 MiB)!
                argmax_tokens =
                    stream.clone_dtoh(&state.scratch.argmax_ids.slice(0..n_logit_rows))?;
                None
            } else {
                Some(stream.clone_dtoh(&state.scratch.logits_f32.slice(0..n_logit_rows * vocab))?)
            };
            (logits_opt, fn_opt, fn_hist)
        } else {
            (None, None, Vec::new())
        };

        // Download DSpark target taps to host ONLY for `HostFull` public API callers.
        let dspark_main_hidden = if dspark_taps_captured && fwd_mode == GpuForwardMode::HostFull {
            let total = seq_len * n_dspark_targets * d;
            let raw = stream.clone_dtoh(&state.scratch.dspark_taps_gpu.slice(0..total))?;
            Some(bf16_bits_slice_to_f32(&raw))
        } else {
            None
        };

        // Download stage boundary `(h, pre_mix)` only when needed (non-last stage).
        let boundary = if is_last {
            Dsv41StageBoundary {
                h: Vec::new(),
                pre_mix: Vec::new(),
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        } else {
            let h_out_bf16 = stream.clone_dtoh(&state.scratch.h_gpu.slice(0..seq_len * hc * d))?;
            let pm_out = stream.clone_dtoh(&state.scratch.pre_mix_gpu.slice(0..seq_len * hc))?;
            Dsv41StageBoundary {
                h: bf16_bits_slice_to_f32(&h_out_bf16),
                pre_mix: pm_out,
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        };

        if tree_branch.is_some() && is_last {
            // `enqueue_final_head_gpu` copied row `seq_len - 1` (`alt_idx`) to `last_final_norm_gpu`;
            // restore `last_final_norm_gpu` to the end of the primary chain (`primary_len - 1`).
            let src_fn = if capture.record_rollback_snapshot {
                &state.scratch.final_norm_history_gpu
            } else {
                &state.scratch.x_in_gpu
            };
            stream.memcpy_dtod(
                &src_fn.slice((primary_len - 1) * d..primary_len * d),
                &mut state.last_final_norm_gpu.slice_mut(0..d),
            )?;
        }

        state.seq_len = start_pos + primary_len;
        let alt_branch_snap = alt_tree_rec.map(|rec| GpuAltBranchSnapshot {
            branch_pos: rec.branch_pos,
            alt_tok: rec.alt_tok,
            alt_idx: rec.alt_idx,
            kv_nvfp4: rec.kv_nvfp4,
            layers: rec
                .layers
                .into_iter()
                .map(|o| o.expect("all local layers recorded alt state"))
                .collect(),
        });
        state.last_snapshot = if capture.record_rollback_snapshot {
            Some(GpuCacheSnapshot {
                start_pos,
                end_pos: state.seq_len,
                win_undo_slots,
                comp_states,
                prev_dfly2_topk_idxs,
                prev_final_norm_hidden,
                dfly2_topk_history: dfly2_topk_idxs_per_layer.clone(),
                final_norm_history,
                has_gpu_final_norm: is_last,
                dfly2_gpu_layers: capture.capture_dfly2_target_layers.clone(),
                alt_branch: alt_branch_snap,
                use_prev_undo: false,
            })
        } else {
            None
        };

        Ok(FastStageResult {
            output: Dsv41StageOutput {
                boundary,
                logits,
                final_norm_hidden,
                dspark_main_hidden,
                dflash_taps,
                dfly2_topk_idxs_per_layer,
            },
            argmax_tokens,
        })
    }

    /// Convenience wrapper for full-model CUDA forward (`stage_start == 0`, `stage_end == n_layers`).
    pub fn forward_tokens_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: &[u32],
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        self.forward_stage_cuda(state, Some(input_ids), None, start_pos, capture)
    }

    /// Builds a host-side DFly-2 target context snapshot from GPU `state` (for host parity / CPU
    /// drafter inspection). GPU-resident [`Dsv41CudaDfly2`] reads GPU KV caches directly without
    /// calling this method!
    #[expect(
        clippy::too_many_lines,
        reason = "builds host-side DFly-2 target snapshot from BF16 or packed NVFP4 GPU caches"
    )]
    pub fn build_dfly2_target_state(
        &self,
        state: &Dsv41CudaState,
        target_kv_layers: &[usize],
        target_index_layers: &[usize],
    ) -> Result<Dsv41Dfly2TargetState> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let hd = cfg.head_dim;
        ensure!(
            target_kv_layers.len() == target_index_layers.len(),
            "target_kv_layers len ({}) != target_index_layers len ({})",
            target_kv_layers.len(),
            target_index_layers.len()
        );
        let mut layer_contexts = Vec::with_capacity(target_kv_layers.len());
        for (&kv_layer, &idx_layer) in target_kv_layers.iter().zip(target_index_layers) {
            ensure!(
                kv_layer >= state.stage_start && kv_layer < state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                state.stage_start,
                state.stage_end
            );
            let local_kv = kv_layer - state.stage_start;
            let ls = &state.layers[local_kv];
            let win = ls.window_size;
            let win_len = state.seq_len.min(win);
            let win_bf16 = stream.clone_dtoh(&ls.window_kv_gpu)?;

            let mut keys = Vec::new();
            let mut num_keys = 0usize;
            if state.seq_len <= win {
                for slot in 0..win_len {
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            } else {
                let oldest = state.seq_len % win;
                for off in 0..win {
                    let slot = (oldest + off) % win;
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            }

            if let Some(kv_src_id) = cfg.kv_source_for_layer(kv_layer) {
                let idxs_vec: Vec<u32> = if let Some(host_idxs) =
                    state.dfly2_last_topk_idxs.get(&idx_layer)
                {
                    host_idxs.clone()
                } else if let Some((gpu_buf, len)) = state.dfly2_last_topk_idxs_gpu.get(&idx_layer)
                    && *len > 0
                {
                    stream
                        .clone_dtoh(&gpu_buf.slice(0..*len))?
                        .into_iter()
                        .filter_map(|v| u32::try_from(v).ok())
                        .collect()
                } else {
                    Vec::new()
                };
                if !idxs_vec.is_empty() {
                    let src_local = kv_src_id - state.stage_start;
                    let src_ls = &state.layers[src_local];
                    let comp_len = src_ls.compress_len;
                    let half_d = hd / 2;
                    let n_blk = hd / 16;
                    let mut deq_tmp = vec![0.0f32; hd];
                    for idx_u32 in idxs_vec {
                        let idx = idx_u32 as usize;
                        if idx < comp_len {
                            if src_ls.kv_nvfp4 {
                                let q_row = stream.clone_dtoh(
                                    &src_ls
                                        .compress_kv_q_gpu
                                        .slice(idx * half_d..(idx + 1) * half_d),
                                )?;
                                let s_row = stream.clone_dtoh(
                                    &src_ls
                                        .compress_kv_s_gpu
                                        .slice(idx * n_blk..(idx + 1) * n_blk),
                                )?;
                                dequant_nvfp4_row(&q_row, &s_row, 1.0, &mut deq_tmp);
                                keys.extend_from_slice(&deq_tmp);
                            } else {
                                let row_bf16 = stream.clone_dtoh(
                                    &src_ls.compress_kv_gpu.slice(idx * hd..(idx + 1) * hd),
                                )?;
                                for b in row_bf16 {
                                    keys.push(bf16_bits_to_f32(b));
                                }
                            }
                            num_keys += 1;
                        }
                    }
                }
            }

            layer_contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys,
                head_dim: hd,
            });
        }
        let last_final_norm_hidden = if state.dfly2_last_final_norm_hidden.is_empty() {
            let raw = stream.clone_dtoh(&state.last_final_norm_gpu)?;
            bf16_bits_slice_to_f32(&raw)
        } else {
            state.dfly2_last_final_norm_hidden.clone()
        };
        Ok(Dsv41Dfly2TargetState {
            last_final_norm_hidden,
            layer_contexts,
        })
    }

    /// Graph-capturable Pre-Attention sub-segment: optional DSpark GPU tap + mHC mixes + mhc_pre
    /// + attn_norm + Q (`wq_a -> q_norm -> wq_b -> RoPE`) + SWA KV (`wkv -> kv_norm -> RoPE`).
    /// Contains zero host `pos`/`kv_len` scalar arguments (reads `pos_ids_gpu` from device memory).
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable pre-attention sub-segment"
    )]
    fn enqueue_layer_pre_attn_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        lw: &GpuLayerWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        dspark_target_idx: Option<usize>,
        h_gpu: &CudaSlice<u16>,
        pre_mix_gpu: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        self.enqueue_layer_pre_attn_parts(
            kernels,
            &lw.hc_attn,
            &lw.attn_norm,
            &lw.attn,
            cos_ptr,
            sin_ptr,
            seq_len,
            dspark_target_idx,
            h_gpu,
            pre_mix_gpu,
            scratch,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared pre-attention sub-segment reused by both Dsv41CudaEngine and Dsv41CudaStreamEval"
    )]
    fn enqueue_layer_pre_attn_parts(
        &self,
        kernels: &Dsv41CudaKernels,
        hc_attn: &GpuHcWeights,
        attn_norm: &CudaSlice<u16>,
        attn: &GpuAttentionWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        dspark_target_idx: Option<usize>,
        h_gpu: &CudaSlice<u16>,
        pre_mix_gpu: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let mut nodes = 0usize;

        if let Some(target_idx) = dspark_target_idx {
            kernels.launch_stream_mean_scatter_bf16(
                stream,
                h_gpu.device_ptr(stream).0,
                scratch.dspark_taps_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
                cfg.dspark_target_layer_ids.len(),
                target_idx,
            )?;
            nodes += 1;
        }

        kernels.run_hc_mixes_gpu(
            stream,
            &self.ones_hc_dim,
            h_gpu,
            hc_attn,
            &scratch.h_normed_gpu,
            &scratch.scratch_mixes_bf16,
            &scratch.scratch_mixes,
            &scratch.scratch_pre,
            &scratch.scratch_post,
            &scratch.scratch_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        nodes += 4;

        kernels.launch_mhc_pre(
            stream,
            h_gpu.device_ptr(stream).0,
            pre_mix_gpu.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            attn_norm.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            seq_len,
        )?;
        nodes += 2;

        // Query: wq_a -> q_norm -> wq_b -> RoPE.
        kernels.launch_linear(
            stream,
            &attn.wq_a,
            scratch.x_in_gpu.device_ptr(stream).0,
            scratch.scratch_qr_raw.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.scratch_qr_raw.device_ptr(stream).0,
            attn.q_norm.device_ptr(stream).0,
            scratch.scratch_qr.device_ptr(stream).0,
            cfg.rms_norm_eps,
            qr_dim,
            seq_len,
        )?;
        kernels.launch_linear(
            stream,
            &attn.wq_b,
            scratch.scratch_qr.device_ptr(stream).0,
            scratch.scratch_q.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rope_partial(
            stream,
            scratch.scratch_q.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            false,
        )?;
        nodes += 4;

        // SWA KV projections: wkv -> kv_norm -> RoPE.
        kernels.launch_linear(
            stream,
            &attn.wkv,
            scratch.x_in_gpu.device_ptr(stream).0,
            scratch.wkv_raw_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.wkv_raw_gpu.device_ptr(stream).0,
            attn.kv_norm.device_ptr(stream).0,
            scratch.wkv_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            hd,
            seq_len,
        )?;
        kernels.launch_rope_partial(
            stream,
            scratch.wkv_normed_gpu.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            1,
            hd,
            rope_dim,
            false,
        )?;
        nodes += 3;
        Ok(nodes)
    }

    /// Graph-capturable Attention Core for steady-state follower layers (`start_pos >= win`,
    /// `!is_kv_src && !is_idx_src`, and when `ratio > 0`: `comp_len > 0`). Reads `pos_ids_gpu`
    /// and `graph_ctrl_comp_len_gpu` directly from device memory with zero host scalar dependence.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "graph-capturable steady-state follower attention core covering M=1 and ring-wrapped M=2..8 for both BF16 and NVFP4 KV caches"
    )]
    fn enqueue_follower_attn_core_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        li: usize,
        ratio: usize,
        kv_src_local: usize,
        seq_len: usize,
        layer_states: &[GpuLayerKvState],
        win_undo_gpu: &[CudaSlice<u16>],
        scratch: &GpuScratchArena,
        record_rollback: bool,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;
        let undo_ptr = if record_rollback {
            win_undo_gpu[li].device_ptr(stream).0
        } else {
            0u64
        };
        let win_ring_ptr = layer_states[li].window_kv_gpu.device_ptr(stream).0;
        let wkv_ptr = scratch.wkv_normed_gpu.device_ptr(stream).0;
        let pos_ids_ptr = scratch.pos_ids_gpu.device_ptr(stream).0;
        let comp_len_ptr = scratch.graph_ctrl_comp_len_gpu.device_ptr(stream).0;
        let mut nodes = 0usize;

        if seq_len > 1 {
            // `start_pos >= win` + `seq_len > 1` -> ring wraps inside batch: snapshot pre-batch
            // ring on GPU, update persistent ring (+ undo), then replay causally per step `t`.
            launch_memcpy_dtod_bytes(
                stream,
                scratch.scratch_win_step.device_ptr(stream).0,
                win_ring_ptr,
                win * hd * size_of::<u16>(),
            )?;
            kernels.launch_write_swa_ring_pos_bf16(
                stream,
                wkv_ptr,
                win_ring_ptr,
                undo_ptr,
                pos_ids_ptr,
                seq_len,
                win,
                hd,
            )?;
            nodes += 2;

            let n_comp_slots = if ratio > 0 { cfg.index_topk } else { 0 };
            for t in 0..seq_len {
                let src_row_ptr = wkv_ptr + (t * hd * size_of::<u16>()) as u64;
                let pos_t_ptr = pos_ids_ptr + (t * size_of::<u32>()) as u64;
                kernels.launch_write_swa_ring_one_pos_bf16(
                    stream,
                    src_row_ptr,
                    scratch.scratch_win_step.device_ptr(stream).0,
                    pos_t_ptr,
                    win,
                    hd,
                )?;
                nodes += 1;

                let q_t_ptr = scratch.scratch_q.device_ptr(stream).0
                    + (t * nh * hd * size_of::<u16>()) as u64;
                let o_t_ptr = scratch.scratch_o.device_ptr(stream).0
                    + (t * nh * hd * size_of::<u16>()) as u64;

                if ratio == 0 {
                    kernels.launch_fill_dense_kv_idxs(
                        stream,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        1,
                        win,
                        win,
                        false,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        q_t_ptr,
                        scratch.scratch_win_step.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        o_t_ptr,
                        1,
                        nh,
                        hd,
                        win,
                        win,
                        scale,
                    )?;
                    nodes += 2;
                } else {
                    let kv_len_t = win + n_comp_slots;
                    let topk_t_ptr = scratch.active_topk_gpu.device_ptr(stream).0
                        + (t * cfg.index_topk * size_of::<i32>()) as u64;
                    kernels.launch_build_swa_plus_topk_idxs_i32_devlen(
                        stream,
                        topk_t_ptr,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        1,
                        win,
                        n_comp_slots,
                        comp_len_ptr,
                    )?;
                    nodes += 1;
                    if kv_nvfp4 {
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            scratch.scratch_win_step.device_ptr(stream).0,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            win,
                            hd,
                        )?;
                        kernels.launch_gather_rows_i32_nvfp4_devlen(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_q_gpu
                                .device_ptr(stream)
                                .0,
                            layer_states[kv_src_local]
                                .compress_kv_s_gpu
                                .device_ptr(stream)
                                .0,
                            topk_t_ptr,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            n_comp_slots,
                            hd,
                            win,
                            comp_len_ptr,
                        )?;
                        kernels.launch_sparse_kv_attn_sink_nvfp4(
                            stream,
                            q_t_ptr,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            scratch.scratch_topk_idxs.device_ptr(stream).0,
                            attn.attn_sink.device_ptr(stream).0,
                            o_t_ptr,
                            1,
                            nh,
                            hd,
                            kv_len_t,
                            kv_len_t,
                            scale,
                        )?;
                        nodes += 3;
                    } else {
                        launch_memcpy_dtod_bytes(
                            stream,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            scratch.scratch_win_step.device_ptr(stream).0,
                            win * hd * size_of::<u16>(),
                        )?;
                        kernels.launch_gather_rows_i32_bf16_devlen(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_gpu
                                .device_ptr(stream)
                                .0,
                            topk_t_ptr,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            n_comp_slots,
                            hd,
                            win,
                            comp_len_ptr,
                        )?;
                        kernels.launch_sparse_kv_attn_sink(
                            stream,
                            q_t_ptr,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            scratch.scratch_topk_idxs.device_ptr(stream).0,
                            attn.attn_sink.device_ptr(stream).0,
                            o_t_ptr,
                            1,
                            nh,
                            hd,
                            kv_len_t,
                            kv_len_t,
                            scale,
                        )?;
                        nodes += 3;
                    }
                }
            }
        } else {
            // `seq_len == 1` steady-state (`start_pos >= win`): zero ring wrap, fixed `win`!
            kernels.launch_write_swa_ring_pos_bf16(
                stream,
                wkv_ptr,
                win_ring_ptr,
                undo_ptr,
                pos_ids_ptr,
                1,
                win,
                hd,
            )?;
            nodes += 1;

            if ratio == 0 {
                kernels.launch_fill_dense_kv_idxs(
                    stream,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    1,
                    win,
                    win,
                    false,
                )?;
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    win_ring_ptr,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    1,
                    nh,
                    hd,
                    win,
                    win,
                    scale,
                )?;
                nodes += 2;
            } else {
                let n_comp_slots = cfg.index_topk;
                let kv_len_s = win + n_comp_slots;
                kernels.launch_build_swa_plus_topk_idxs_i32_devlen(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    1,
                    win,
                    n_comp_slots,
                    comp_len_ptr,
                )?;
                nodes += 1;
                if kv_nvfp4 {
                    kernels.launch_quant_pack_nvfp4_b16_bf16(
                        stream,
                        win_ring_ptr,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        win,
                        hd,
                    )?;
                    kernels.launch_gather_rows_i32_nvfp4_devlen(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_q_gpu
                            .device_ptr(stream)
                            .0,
                        layer_states[kv_src_local]
                            .compress_kv_s_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        n_comp_slots,
                        hd,
                        win,
                        comp_len_ptr,
                    )?;
                    kernels.launch_sparse_kv_attn_sink_nvfp4(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        kv_len_s,
                        kv_len_s,
                        scale,
                    )?;
                    nodes += 3;
                } else {
                    launch_memcpy_dtod_bytes(
                        stream,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        win_ring_ptr,
                        win * hd * size_of::<u16>(),
                    )?;
                    kernels.launch_gather_rows_i32_bf16_devlen(
                        stream,
                        layer_states[kv_src_local]
                            .compress_kv_gpu
                            .device_ptr(stream)
                            .0,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        n_comp_slots,
                        hd,
                        win,
                        comp_len_ptr,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        kv_len_s,
                        kv_len_s,
                        scale,
                    )?;
                    nodes += 3;
                }
            }
        }
        Ok(nodes)
    }

    /// Graph-capturable Post-Attention + FFN/MoE + mHC sub-segment: Inverse RoPE -> grouped
    /// `wo_a`/`wo_b` -> attn `mhc_post` (`h_gpu -> h_alt`) -> FFN mHC mixes -> FFN `mhc_pre` ->
    /// `ffn_norm` -> zero-sync MoE -> FFN `mhc_post` (`h_alt -> h_gpu`).
    /// Leaves updated hidden state back in `h_gpu` and next `pre_mix` in `next_pre_mix`.
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable post-attention + MoE sub-segment"
    )]
    fn enqueue_layer_post_attn_moe_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        lw: &GpuLayerWeights,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        h_gpu: &CudaSlice<u16>,
        h_alt: &CudaSlice<u16>,
        next_pre_mix: &CudaSlice<f32>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let inter = cfg.moe_intermediate_size;
        let mut nodes = 0usize;

        kernels.launch_rope_partial(
            stream,
            scratch.scratch_o.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            true,
        )?;
        kernels.run_grouped_wo_gpu(
            stream,
            &lw.attn.wo_a_groups,
            &lw.attn.wo_b,
            &scratch.scratch_o,
            &scratch.wo_proj_gpu,
            &scratch.wo_g_in_gpu,
            &scratch.wo_g_out_gpu,
            &scratch.scratch_ffn_out,
            seq_len,
            nh,
            hd,
            cfg.o_groups,
            cfg.o_lora_rank,
        )?;
        nodes += 1 + if seq_len == 1 {
            cfg.o_groups + 1
        } else {
            3 * cfg.o_groups + 1
        };

        // Attention residual `mhc_post`: writes `h_alt`.
        kernels.launch_mhc_post(
            stream,
            h_gpu.device_ptr(stream).0,
            scratch.scratch_ffn_out.device_ptr(stream).0,
            scratch.scratch_post.device_ptr(stream).0,
            scratch.scratch_comb.device_ptr(stream).0,
            h_alt.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        nodes += 1;

        // FFN/MoE sub-block: reads `h_alt`, writes updated hidden back into `h_gpu`!
        kernels.run_hc_mixes_gpu(
            stream,
            &self.ones_hc_dim,
            h_alt,
            &lw.hc_ffn,
            &scratch.h_normed_gpu,
            &scratch.scratch_mixes_bf16,
            &scratch.scratch_mixes,
            next_pre_mix,
            &scratch.scratch_ffn_post,
            &scratch.scratch_ffn_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        kernels.launch_mhc_pre(
            stream,
            h_alt.device_ptr(stream).0,
            scratch.scratch_pre.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            lw.ffn_norm.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            seq_len,
        )?;
        nodes += 6;

        let (_, topk_exp) = cfg.moe_counts_for_layer(lw.layer_id);
        kernels.run_moe_gpu(
            stream,
            &lw.ffn,
            &self.absvq_4d256_cb,
            &self.absvq_4096_cb,
            &scratch.x_in_gpu,
            &scratch.router_logits_bf16,
            &scratch.scratch_router_logits,
            &scratch.topk_ids,
            &scratch.topk_weights,
            &scratch.csr,
            &scratch.scratch_moe_hidden,
            &scratch.sh_gate,
            &scratch.sh_up,
            &scratch.sh_act,
            &scratch.sh_out,
            &scratch.scratch_ffn_out,
            seq_len,
            d,
            inter,
            topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
        )?;
        nodes += kernels.exact_moe_nodes(&lw.ffn, seq_len);

        kernels.launch_mhc_post(
            stream,
            h_alt.device_ptr(stream).0,
            scratch.scratch_ffn_out.device_ptr(stream).0,
            scratch.scratch_ffn_post.device_ptr(stream).0,
            scratch.scratch_ffn_comb.device_ptr(stream).0,
            h_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        nodes += 1;
        Ok(nodes)
    }

    /// Graph-capturable final stage head: collapse -> `final_norm` -> DFly-2 hidden copies ->
    /// `lm_head` -> optional GPU greedy `argmax`.
    #[expect(
        clippy::too_many_arguments,
        reason = "graph-capturable final head sub-segment"
    )]
    fn enqueue_final_head_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        norm_w: &CudaSlice<u16>,
        head_w: &GpuHeadWeight,
        seq_len: usize,
        want_all_rows: bool,
        run_argmax: bool,
        record_rollback: bool,
        last_final_norm_gpu: &CudaSlice<u16>,
        scratch: &GpuScratchArena,
    ) -> Result<usize> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let vocab = cfg.vocab_size;
        let n_logit_rows = if want_all_rows { seq_len } else { 1 };
        let mut nodes = 0usize;

        kernels.launch_mhc_pre(
            stream,
            scratch.h_gpu.device_ptr(stream).0,
            scratch.pre_mix_gpu.device_ptr(stream).0,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            scratch.pre_collapsed_gpu.device_ptr(stream).0,
            norm_w.device_ptr(stream).0,
            scratch.x_in_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            seq_len,
        )?;
        let x_in_ptr = scratch.x_in_gpu.device_ptr(stream).0;
        let last_row_ptr = x_in_ptr + ((seq_len - 1) * d * size_of::<u16>()) as u64;
        launch_memcpy_dtod_bytes(
            stream,
            last_final_norm_gpu.device_ptr(stream).0,
            last_row_ptr,
            d * size_of::<u16>(),
        )?;
        nodes += 3;
        if record_rollback {
            launch_memcpy_dtod_bytes(
                stream,
                scratch.final_norm_history_gpu.device_ptr(stream).0,
                x_in_ptr,
                seq_len * d * size_of::<u16>(),
            )?;
            nodes += 1;
        }

        let x_head_ptr = if want_all_rows {
            x_in_ptr
        } else {
            last_row_ptr
        };
        kernels.launch_head_to_f32(
            stream,
            head_w,
            x_head_ptr,
            scratch.logits_bf16.device_ptr(stream).0,
            scratch.logits_f32.device_ptr(stream).0,
            n_logit_rows,
        )?;
        nodes += match head_w {
            GpuHeadWeight::Int8Rowwise { .. } => 1,
            GpuHeadWeight::Linear(_) => 2,
        };
        if run_argmax {
            kernels.launch_argmax_f32(
                stream,
                scratch.logits_f32.device_ptr(stream).0,
                scratch.argmax_ids.device_ptr(stream).0,
                n_logit_rows,
                vocab,
            )?;
            nodes += 1;
        }
        Ok(nodes)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dynamic GPU attention core: SWA ring write + Compressor + GPU-TopK Indexer + NVFP4-or-BF16 SparseAttn"
    )]
    fn run_layer_attn_core_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [GpuLayerKvState],
        scratch: &mut GpuScratchArena,
        active_comp_len_max: &mut usize,
        cand_all_valid: &mut bool,
        cand_num_blocks: &mut usize,
        mut win_undo: Option<(&mut Vec<usize>, &mut CudaSlice<u16>)>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        // 2b. SWA ring write + GPU rollback undo (Q & SWA-KV projections already ran in Pre-Attn).
        // If the SWA ring wraps inside a multi-token batch, snapshot the pre-batch ring on GPU
        // (`memcpy_dtod`) BEFORE mutating `window_kv_gpu` so step 4 can replay causally with 0 DtoH!
        let ring_wrapped_in_batch = seq_len > 1 && (start_pos + seq_len) > win;
        if ring_wrapped_in_batch {
            stream.memcpy_dtod(
                &layer_states[li].window_kv_gpu.slice(0..win * hd),
                &mut scratch.scratch_win_step.slice_mut(0..win * hd),
            )?;
        }
        for t in 0..seq_len {
            let pos = start_pos + t;
            let slot = pos % win;
            if let Some((ref mut undo_slots, ref mut undo_gpu)) = win_undo {
                stream.memcpy_dtod(
                    &layer_states[li]
                        .window_kv_gpu
                        .slice(slot * hd..(slot + 1) * hd),
                    &mut undo_gpu.slice_mut(t * hd..(t + 1) * hd),
                )?;
                undo_slots.push(slot);
            }
            stream.memcpy_dtod(
                &scratch.wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                &mut layer_states[li]
                    .window_kv_gpu
                    .slice_mut(slot * hd..(slot + 1) * hd),
            )?;
        }

        // 3. Compressor + Indexer (when compress_ratio > 0).
        if ratio > 0 {
            let mut has_new_latents = false;
            let mut new_comp_pos_ids: Vec<u32> = Vec::new();

            if is_kv_src {
                let comp = attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                if ratio == 1 {
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.comp_raw.device_ptr(stream).0,
                        comp.norm_bf16.device_ptr(stream).0,
                        scratch.comp_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    )?;
                    for t in 0..seq_len {
                        new_comp_pos_ids.push((start_pos + t) as u32);
                    }
                    has_new_latents = true;
                } else {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_linear(
                        stream,
                        wgate,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_sc_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let kv_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_raw.slice(0..seq_len * hd))?,
                    );
                    let sc_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_sc_all.slice(0..seq_len * hd))?,
                    );
                    let mut pooled_bf16: Vec<u16> = Vec::new();
                    let mut pooled = vec![0.0f32; hd];
                    let mut normed = vec![0.0f32; hd];
                    let ls = &mut layer_states[li];
                    for t in 0..seq_len {
                        let pos = start_pos + t;
                        let c_slot = pos % ratio;
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&kv_h[t * hd..(t + 1) * hd]);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&sc_h[t * hd..(t + 1) * hd]);
                        if (pos + 1).is_multiple_of(ratio) {
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                            for &v in &normed {
                                pooled_bf16.push(bf16::from_f32(v).to_bits());
                            }
                            new_comp_pos_ids.push((pos + 1 - ratio) as u32);
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                    if !new_comp_pos_ids.is_empty() {
                        let n_new = new_comp_pos_ids.len();
                        stream.memcpy_htod(
                            &pooled_bf16,
                            &mut scratch.comp_normed.slice_mut(0..n_new * hd),
                        )?;
                        has_new_latents = true;
                    }
                }
            }

            let kv_src_local = active_kv_source_local.ok_or_else(|| {
                anyhow::anyhow!(
                    "layer {layer_id} has compress_ratio={ratio} without active KV source in stage"
                )
            })?;

            let cpos_ptr = if has_new_latents {
                if is_kv_src && ratio == 1 {
                    // For `ratio == 1`, `new_comp_pos_ids == [start_pos..start_pos + seq_len]`
                    // which is already resident in `scratch.pos_ids_gpu` (0 pageable HtoD sync!).
                    scratch.pos_ids_gpu.device_ptr(stream).0
                } else {
                    stream.memcpy_htod(
                        &new_comp_pos_ids,
                        &mut scratch.cpos_gpu.slice_mut(0..new_comp_pos_ids.len()),
                    )?;
                    scratch.cpos_gpu.device_ptr(stream).0
                }
            } else {
                scratch.cpos_gpu.device_ptr(stream).0
            };

            // Indexer runs BEFORE RoPE mutates `scratch.comp_normed`.
            if is_idx_src {
                let indexer = attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;

                if indexer.owns_k && has_new_latents {
                    let n_new = new_comp_pos_ids.len();
                    let wk = indexer.wk.as_ref().expect("indexer owns wk");
                    let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                    kernels.launch_linear(
                        stream,
                        wk,
                        scratch.comp_normed.device_ptr(stream).0,
                        scratch.idx_k_raw.device_ptr(stream).0,
                        n_new,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.idx_k_raw.device_ptr(stream).0,
                        kn.device_ptr(stream).0,
                        scratch.idx_k_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        idx_hd,
                        n_new,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_k_normed.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        cpos_ptr,
                        n_new,
                        1,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    let old_len = layer_states[kv_src_local].index_k_len;
                    layer_states[kv_src_local].ensure_index_k_cap(stream, old_len + n_new)?;
                    stream.memcpy_dtod(
                        &scratch.idx_k_normed.slice(0..n_new * idx_hd),
                        &mut layer_states[kv_src_local]
                            .index_k_gpu
                            .slice_mut(old_len * idx_hd..(old_len + n_new) * idx_hd),
                    )?;
                    layer_states[kv_src_local].index_k_len = old_len + n_new;
                }

                let comp_len_max = layer_states[kv_src_local].index_k_len;
                *active_comp_len_max = comp_len_max;
                if comp_len_max == 0 {
                    kernels.launch_fill_i32(
                        stream,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        seq_len * cfg.index_topk,
                        -1,
                    )?;
                    if is_cand_src {
                        *cand_all_valid = true;
                        *cand_num_blocks = 0;
                    }
                } else {
                    ensure!(
                        cfg.index_topk <= 512,
                        "GPU laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                        cfg.index_topk
                    );
                    kernels.launch_linear(
                        stream,
                        &indexer.wq_b,
                        scratch.scratch_qr.device_ptr(stream).0,
                        scratch.idx_q.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        scratch.pos_ids_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &indexer.weights_proj,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                    kernels.launch_bf16_to_f32_scale(
                        stream,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        seq_len * idx_nh,
                        iw_scale,
                    )?;

                    scratch.ensure_scores(stream, seq_len * comp_len_max)?;
                    kernels.launch_indexer_score(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        scratch.scratch_scores.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        comp_len_max,
                    )?;
                    if seq_len > 1 {
                        kernels.launch_indexer_causal_mask_f32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            seq_len,
                            comp_len_max,
                            start_pos,
                            ratio,
                        )?;
                    }

                    // Candidate block selection / filtering on GPU (zero host sync for
                    // num_blocks <= candidate_topk_blocks OR candidate_topk_blocks <= 512!).
                    let cand_bs = cfg.candidate_block_size;
                    let cand_topk = cfg.candidate_topk_blocks;
                    if is_cand_src {
                        if cand_bs == 0 || cand_topk == 0 {
                            *cand_all_valid = false;
                            *cand_num_blocks = 0;
                        } else {
                            let n_blocks = comp_len_max.div_ceil(cand_bs);
                            if n_blocks <= cand_topk {
                                *cand_all_valid = true;
                                *cand_num_blocks = n_blocks;
                            } else {
                                scratch.ensure_cand_buffers(
                                    stream,
                                    seq_len * n_blocks,
                                    seq_len * cand_topk,
                                )?;
                                kernels.launch_block_max_scores_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                    seq_len,
                                    comp_len_max,
                                    n_blocks,
                                    cand_bs,
                                    start_pos,
                                    ratio,
                                )?;
                                if cand_topk <= 512 {
                                    kernels.launch_topk_f32_i32(
                                        stream,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        seq_len,
                                        n_blocks,
                                        n_blocks,
                                        cand_topk,
                                        0,
                                    )?;
                                } else {
                                    // > 512 candidate blocks (>16K context on real DSV4.1):
                                    // rank compact block max scores once on host.
                                    let bscores = stream.clone_dtoh(
                                        &scratch.cand_block_scores_gpu.slice(0..seq_len * n_blocks),
                                    )?;
                                    let mut picked = vec![-1i32; seq_len * cand_topk];
                                    for t in 0..seq_len {
                                        let mut ranked: Vec<(usize, f32)> = bscores
                                            [t * n_blocks..(t + 1) * n_blocks]
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                            .collect();
                                        ranked.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        for (k, &(b, _)) in
                                            ranked.iter().take(cand_topk).enumerate()
                                        {
                                            picked[t * cand_topk + k] =
                                                i32::try_from(b).expect("block index fits i32");
                                        }
                                    }
                                    stream.memcpy_htod(
                                        &picked,
                                        &mut scratch
                                            .cand_topk_blocks_gpu
                                            .slice_mut(0..seq_len * cand_topk),
                                    )?;
                                }
                                stream.memset_zeros(
                                    &mut scratch.cand_mask_gpu.slice_mut(0..seq_len * n_blocks),
                                )?;
                                kernels.launch_mark_selected_blocks_u8(
                                    stream,
                                    scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                    scratch.cand_mask_gpu.device_ptr(stream).0,
                                    seq_len,
                                    cand_topk,
                                    n_blocks,
                                )?;
                                *cand_all_valid = false;
                                *cand_num_blocks = n_blocks;
                            }
                        }
                    } else if uses_cands && !*cand_all_valid {
                        if *cand_num_blocks == 0 || cand_bs == 0 {
                            kernels.launch_fill_i32(
                                stream,
                                scratch.active_topk_gpu.device_ptr(stream).0,
                                seq_len * cfg.index_topk,
                                -1,
                            )?;
                        } else {
                            kernels.launch_apply_block_mask_f32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                scratch.cand_mask_gpu.device_ptr(stream).0,
                                seq_len,
                                comp_len_max,
                                cand_bs,
                                *cand_num_blocks,
                            )?;
                        }
                    }

                    // Zero-host-sync GPU radix top-K (`laminar_topk_f32_i32`): selects exact
                    // top-`index_topk` indices sorted ascending with `-1` sentinel padding!
                    if !(uses_cands && !*cand_all_valid && (*cand_num_blocks == 0 || cand_bs == 0))
                    {
                        kernels.launch_topk_f32_i32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            seq_len,
                            comp_len_max,
                            comp_len_max,
                            cfg.index_topk,
                            0,
                        )?;
                    }
                }
            }

            // Append RoPE'd compressed latents into `compress_kv_gpu` (BF16) or
            // model-native block-16 NVFP4 (`compress_kv_{q,s}_gpu` via
            // `laminar_quant_pack_nvfp4_b16_bf16`, 3.56x smaller KV cache!).
            if has_new_latents {
                let n_new = new_comp_pos_ids.len();
                kernels.launch_rope_partial(
                    stream,
                    scratch.comp_normed.device_ptr(stream).0,
                    cos_ptr,
                    sin_ptr,
                    cpos_ptr,
                    n_new,
                    1,
                    hd,
                    rope_dim,
                    false,
                )?;
                let old_len = layer_states[kv_src_local].compress_len;
                layer_states[kv_src_local].ensure_compress_cap(stream, old_len + n_new)?;
                if kv_nvfp4 {
                    let half_d = hd / 2;
                    let n_blk = hd / 16;
                    let dst_nibbles_ptr = layer_states[kv_src_local]
                        .compress_kv_q_gpu
                        .device_ptr(stream)
                        .0
                        + (old_len * half_d) as u64;
                    let dst_scales_ptr = layer_states[kv_src_local]
                        .compress_kv_s_gpu
                        .device_ptr(stream)
                        .0
                        + (old_len * n_blk) as u64;
                    kernels.launch_quant_pack_nvfp4_b16_bf16(
                        stream,
                        scratch.comp_normed.device_ptr(stream).0,
                        dst_nibbles_ptr,
                        dst_scales_ptr,
                        n_new,
                        hd,
                    )?;
                } else {
                    stream.memcpy_dtod(
                        &scratch.comp_normed.slice(0..n_new * hd),
                        &mut layer_states[kv_src_local]
                            .compress_kv_gpu
                            .slice_mut(old_len * hd..(old_len + n_new) * hd),
                    )?;
                }
                layer_states[kv_src_local].compress_len = old_len + n_new;
            }
        }

        // 4. Zero-host-sync Sparse Shared-KV Attention (`laminar_sparse_kv_attn_sink_{bf16,nvfp4}`).
        if ring_wrapped_in_batch {
            // `scratch.scratch_win_step` already holds the exact pre-batch SWA ring on GPU!
            for t in 0..seq_len {
                let pos = start_pos + t;
                let slot = pos % win;
                stream.memcpy_dtod(
                    &scratch.wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                    &mut scratch
                        .scratch_win_step
                        .slice_mut(slot * hd..(slot + 1) * hd),
                )?;

                let valid = (pos + 1).min(win);
                let q_t_ptr = scratch.scratch_q.device_ptr(stream).0
                    + (t * nh * hd * size_of::<u16>()) as u64;
                let o_t_ptr = scratch.scratch_o.device_ptr(stream).0
                    + (t * nh * hd * size_of::<u16>()) as u64;

                if ratio == 0 {
                    scratch.ensure_topk_idxs(stream, valid.max(1))?;
                    kernels.launch_fill_dense_kv_idxs(
                        stream,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        1,
                        valid.max(1),
                        valid,
                        false,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        q_t_ptr,
                        scratch.scratch_win_step.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        o_t_ptr,
                        1,
                        nh,
                        hd,
                        valid,
                        valid.max(1),
                        scale,
                    )?;
                } else {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    let comp_len = layer_states[kv_src_local].compress_len;
                    let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                    let kv_len_t = valid + n_comp_slots;
                    let topk_t_ptr = scratch.active_topk_gpu.device_ptr(stream).0
                        + (t * cfg.index_topk * size_of::<i32>()) as u64;
                    scratch.ensure_topk_idxs(stream, kv_len_t.max(1))?;
                    kernels.launch_build_swa_plus_topk_idxs_i32(
                        stream,
                        topk_t_ptr,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        1,
                        valid.saturating_sub(1),
                        valid.max(1),
                        valid,
                        n_comp_slots,
                        comp_len,
                    )?;
                    if kv_nvfp4 {
                        scratch.ensure_kv_cat_nvfp4(stream, kv_len_t.max(1), hd)?;
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            scratch.scratch_win_step.device_ptr(stream).0,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            valid,
                            hd,
                        )?;
                        if n_comp_slots > 0 {
                            kernels.launch_gather_rows_i32_nvfp4(
                                stream,
                                layer_states[kv_src_local]
                                    .compress_kv_q_gpu
                                    .device_ptr(stream)
                                    .0,
                                layer_states[kv_src_local]
                                    .compress_kv_s_gpu
                                    .device_ptr(stream)
                                    .0,
                                topk_t_ptr,
                                scratch.scratch_kv_cat_q.device_ptr(stream).0,
                                scratch.scratch_kv_cat_s.device_ptr(stream).0,
                                n_comp_slots,
                                hd,
                                valid,
                                comp_len,
                            )?;
                        }
                        kernels.launch_sparse_kv_attn_sink_nvfp4(
                            stream,
                            q_t_ptr,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            scratch.scratch_topk_idxs.device_ptr(stream).0,
                            attn.attn_sink.device_ptr(stream).0,
                            o_t_ptr,
                            1,
                            nh,
                            hd,
                            kv_len_t,
                            kv_len_t.max(1),
                            scale,
                        )?;
                    } else {
                        scratch.ensure_kv_cat(stream, kv_len_t.max(1) * hd)?;
                        stream.memcpy_dtod(
                            &scratch.scratch_win_step.slice(0..valid * hd),
                            &mut scratch.scratch_kv_cat.slice_mut(0..valid * hd),
                        )?;
                        if n_comp_slots > 0 {
                            kernels.launch_gather_rows_i32_bf16(
                                stream,
                                layer_states[kv_src_local]
                                    .compress_kv_gpu
                                    .device_ptr(stream)
                                    .0,
                                topk_t_ptr,
                                scratch.scratch_kv_cat.device_ptr(stream).0,
                                n_comp_slots,
                                hd,
                                valid,
                                comp_len,
                            )?;
                        }
                        kernels.launch_sparse_kv_attn_sink(
                            stream,
                            q_t_ptr,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            scratch.scratch_topk_idxs.device_ptr(stream).0,
                            attn.attn_sink.device_ptr(stream).0,
                            o_t_ptr,
                            1,
                            nh,
                            hd,
                            kv_len_t,
                            kv_len_t.max(1),
                            scale,
                        )?;
                    }
                }
            }
        } else {
            let win_valid_max = (start_pos + seq_len).min(win);
            if ratio == 0 {
                let max_k = win_valid_max.max(1);
                scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                let base_valid = (start_pos + 1).min(win);
                kernels.launch_fill_dense_kv_idxs(
                    stream,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    max_k,
                    base_valid,
                    seq_len > 1,
                )?;
                kernels.launch_sparse_kv_attn_sink(
                    stream,
                    scratch.scratch_q.device_ptr(stream).0,
                    layer_states[li].window_kv_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    scratch.scratch_o.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    win_valid_max,
                    max_k,
                    scale,
                )?;
            } else {
                let kv_src_local = active_kv_source_local.expect("kv source active");
                let comp_len = layer_states[kv_src_local].compress_len;
                let n_comp_slots = if comp_len > 0 { cfg.index_topk } else { 0 };
                let total_comp_gather = seq_len * n_comp_slots;
                let kv_len_s = win_valid_max + total_comp_gather;
                let max_k = (win_valid_max + n_comp_slots).max(1);

                scratch.ensure_topk_idxs(stream, seq_len * max_k)?;
                kernels.launch_build_swa_plus_topk_idxs_i32(
                    stream,
                    scratch.active_topk_gpu.device_ptr(stream).0,
                    scratch.scratch_topk_idxs.device_ptr(stream).0,
                    seq_len,
                    start_pos,
                    win,
                    win_valid_max,
                    n_comp_slots,
                    comp_len,
                )?;

                if kv_nvfp4 {
                    scratch.ensure_kv_cat_nvfp4(stream, kv_len_s.max(1), hd)?;
                    if win_valid_max > 0 {
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            layer_states[li].window_kv_gpu.device_ptr(stream).0,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            win_valid_max,
                            hd,
                        )?;
                    }
                    if total_comp_gather > 0 {
                        kernels.launch_gather_rows_i32_nvfp4(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_q_gpu
                                .device_ptr(stream)
                                .0,
                            layer_states[kv_src_local]
                                .compress_kv_s_gpu
                                .device_ptr(stream)
                                .0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            scratch.scratch_kv_cat_q.device_ptr(stream).0,
                            scratch.scratch_kv_cat_s.device_ptr(stream).0,
                            total_comp_gather,
                            hd,
                            win_valid_max,
                            comp_len,
                        )?;
                    }
                    kernels.launch_sparse_kv_attn_sink_nvfp4(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat_s.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        seq_len,
                        nh,
                        hd,
                        kv_len_s,
                        max_k,
                        scale,
                    )?;
                } else {
                    scratch.ensure_kv_cat(stream, kv_len_s.max(1) * hd)?;
                    if win_valid_max > 0 {
                        stream.memcpy_dtod(
                            &layer_states[li].window_kv_gpu.slice(0..win_valid_max * hd),
                            &mut scratch.scratch_kv_cat.slice_mut(0..win_valid_max * hd),
                        )?;
                    }
                    if total_comp_gather > 0 {
                        kernels.launch_gather_rows_i32_bf16(
                            stream,
                            layer_states[kv_src_local]
                                .compress_kv_gpu
                                .device_ptr(stream)
                                .0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            scratch.scratch_kv_cat.device_ptr(stream).0,
                            total_comp_gather,
                            hd,
                            win_valid_max,
                            comp_len,
                        )?;
                    }
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        scratch.scratch_q.device_ptr(stream).0,
                        scratch.scratch_kv_cat.device_ptr(stream).0,
                        scratch.scratch_topk_idxs.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        scratch.scratch_o.device_ptr(stream).0,
                        seq_len,
                        nh,
                        hd,
                        kv_len_s,
                        max_k,
                        scale,
                    )?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-row sparse attention helper"
    )]
    fn run_single_row_sparse_attn_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        ratio: usize,
        active_kv_source_local: Option<usize>,
        row_idx: usize,
        valid_win: usize,
        comp_len_row: usize,
        layer_states: &[GpuLayerKvState],
        scratch: &mut GpuScratchArena,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let kv_nvfp4 = self.options.kv_nvfp4;

        let q_ptr =
            scratch.scratch_q.device_ptr(stream).0 + (row_idx * nh * hd * size_of::<u16>()) as u64;
        let o_ptr =
            scratch.scratch_o.device_ptr(stream).0 + (row_idx * nh * hd * size_of::<u16>()) as u64;

        if ratio == 0 {
            scratch.ensure_topk_idxs(stream, valid_win.max(1))?;
            kernels.launch_fill_dense_kv_idxs(
                stream,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                1,
                valid_win.max(1),
                valid_win,
                false,
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                q_ptr,
                scratch.scratch_win_step.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                valid_win,
                valid_win.max(1),
                scale,
            )?;
            return Ok(());
        }

        let kv_src_local = active_kv_source_local.expect("kv source active");
        let n_comp_slots = if comp_len_row > 0 { cfg.index_topk } else { 0 };
        let kv_len_t = valid_win + n_comp_slots;
        let topk_ptr = scratch.active_topk_gpu.device_ptr(stream).0
            + (row_idx * cfg.index_topk * size_of::<i32>()) as u64;
        scratch.ensure_topk_idxs(stream, kv_len_t.max(1))?;
        kernels.launch_build_swa_plus_topk_idxs_i32(
            stream,
            topk_ptr,
            scratch.scratch_topk_idxs.device_ptr(stream).0,
            1,
            valid_win.saturating_sub(1),
            valid_win.max(1),
            valid_win,
            n_comp_slots,
            comp_len_row,
        )?;
        if kv_nvfp4 {
            scratch.ensure_kv_cat_nvfp4(stream, kv_len_t.max(1), hd)?;
            kernels.launch_quant_pack_nvfp4_b16_bf16(
                stream,
                scratch.scratch_win_step.device_ptr(stream).0,
                scratch.scratch_kv_cat_q.device_ptr(stream).0,
                scratch.scratch_kv_cat_s.device_ptr(stream).0,
                valid_win,
                hd,
            )?;
            if n_comp_slots > 0 {
                kernels.launch_gather_rows_i32_nvfp4(
                    stream,
                    layer_states[kv_src_local]
                        .compress_kv_q_gpu
                        .device_ptr(stream)
                        .0,
                    layer_states[kv_src_local]
                        .compress_kv_s_gpu
                        .device_ptr(stream)
                        .0,
                    topk_ptr,
                    scratch.scratch_kv_cat_q.device_ptr(stream).0,
                    scratch.scratch_kv_cat_s.device_ptr(stream).0,
                    n_comp_slots,
                    hd,
                    valid_win,
                    comp_len_row,
                )?;
            }
            kernels.launch_sparse_kv_attn_sink_nvfp4(
                stream,
                q_ptr,
                scratch.scratch_kv_cat_q.device_ptr(stream).0,
                scratch.scratch_kv_cat_s.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                kv_len_t,
                kv_len_t.max(1),
                scale,
            )?;
        } else {
            scratch.ensure_kv_cat(stream, kv_len_t.max(1) * hd)?;
            stream.memcpy_dtod(
                &scratch.scratch_win_step.slice(0..valid_win * hd),
                &mut scratch.scratch_kv_cat.slice_mut(0..valid_win * hd),
            )?;
            if n_comp_slots > 0 {
                kernels.launch_gather_rows_i32_bf16(
                    stream,
                    layer_states[kv_src_local]
                        .compress_kv_gpu
                        .device_ptr(stream)
                        .0,
                    topk_ptr,
                    scratch.scratch_kv_cat.device_ptr(stream).0,
                    n_comp_slots,
                    hd,
                    valid_win,
                    comp_len_row,
                )?;
            }
            kernels.launch_sparse_kv_attn_sink(
                stream,
                q_ptr,
                scratch.scratch_kv_cat.device_ptr(stream).0,
                scratch.scratch_topk_idxs.device_ptr(stream).0,
                attn.attn_sink.device_ptr(stream).0,
                o_ptr,
                1,
                nh,
                hd,
                kv_len_t,
                kv_len_t.max(1),
                scale,
            )?;
        }
        Ok(())
    }

    /// Single-pass 2-branch tree Attention Core with 100% strict sibling isolation across SWA,
    /// Compressor (`r=1`/`r=2`), Indexer, and Candidate Blocks (ZERO cross-branch attention bleed!).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "exact single-pass 2-branch tree isolation across SWA, r=1/r=2 Compressor, Indexer, Candidate Blocks, and NVFP4/BF16 Sparse Attn"
    )]
    fn run_layer_attn_core_tree_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        attn: &GpuAttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        cos_ptr: u64,
        sin_ptr: u64,
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [GpuLayerKvState],
        scratch: &mut GpuScratchArena,
        active_comp_len_max: &mut usize,
        cand_all_valid: &mut bool,
        cand_num_blocks: &mut usize,
        mut win_undo: Option<(&mut Vec<usize>, &mut CudaSlice<u16>)>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
        alt_rec: &mut AltTreeRec,
    ) -> Result<()> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let kv_nvfp4 = self.options.kv_nvfp4;
        let primary_len = seq_len - 1;
        let alt_idx = alt_rec.alt_idx;
        let b = alt_rec.branch_slot;
        let pos_alt = alt_rec.branch_pos;

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        // 1. Save `alt`'s SWA KV row and snapshot pre-batch SWA ring; write ONLY primary chain
        //    `0..primary_len` into persistent `window_kv_gpu` (+ rollback undo).
        let mut alt_wkv_gpu = stream.alloc_zeros::<u16>(hd)?;
        stream.memcpy_dtod(
            &scratch
                .wkv_normed_gpu
                .slice(alt_idx * hd..(alt_idx + 1) * hd),
            &mut alt_wkv_gpu.slice_mut(0..hd),
        )?;
        stream.memcpy_dtod(
            &layer_states[li].window_kv_gpu.slice(0..win * hd),
            &mut scratch.scratch_win_step.slice_mut(0..win * hd),
        )?;
        for t in 0..primary_len {
            let pos = start_pos + t;
            let slot = pos % win;
            if let Some((ref mut undo_slots, ref mut undo_gpu)) = win_undo {
                stream.memcpy_dtod(
                    &layer_states[li]
                        .window_kv_gpu
                        .slice(slot * hd..(slot + 1) * hd),
                    &mut undo_gpu.slice_mut(t * hd..(t + 1) * hd),
                )?;
                undo_slots.push(slot);
            }
            stream.memcpy_dtod(
                &scratch.wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                &mut layer_states[li]
                    .window_kv_gpu
                    .slice_mut(slot * hd..(slot + 1) * hd),
            )?;
        }

        let mut alt_emits_comp = false;
        let mut alt_comp_idx = 0usize;
        let mut alt_comp_pos = 0usize;
        let mut alt_latent_row = 0usize;
        let mut alt_comp_state: Option<(Vec<f32>, Vec<f32>)> = None;
        let mut alt_index_k_gpu: Option<CudaSlice<u16>> = None;
        let mut alt_comp_kv_bf16: Option<CudaSlice<u16>> = None;
        let mut alt_comp_kv_q: Option<CudaSlice<u8>> = None;
        let mut alt_comp_kv_s: Option<CudaSlice<u8>> = None;

        // 2. Compressor + Indexer (when compress_ratio > 0).
        if ratio > 0 {
            let mut n_new_primary = 0usize;
            let mut new_comp_pos_ids: Vec<u32> = Vec::new();

            if is_kv_src {
                let comp = attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                if ratio == 1 {
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        scratch.comp_raw.device_ptr(stream).0,
                        comp.norm_bf16.device_ptr(stream).0,
                        scratch.comp_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    )?;
                    for t in 0..primary_len {
                        new_comp_pos_ids.push((start_pos + t) as u32);
                    }
                    n_new_primary = primary_len;
                    alt_emits_comp = true;
                    alt_comp_idx = pos_alt;
                    alt_comp_pos = pos_alt;
                    alt_latent_row = alt_idx;
                } else {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_linear(
                        stream,
                        wgate,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.comp_sc_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let kv_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_raw.slice(0..seq_len * hd))?,
                    );
                    let sc_h = bf16_bits_slice_to_f32(
                        &stream.clone_dtoh(&scratch.comp_sc_all.slice(0..seq_len * hd))?,
                    );
                    let mut pooled_bf16: Vec<u16> = Vec::new();
                    let mut pooled = vec![0.0f32; hd];
                    let mut normed = vec![0.0f32; hd];
                    let mut state_after_b: Option<(Vec<f32>, Vec<f32>)> = None;
                    let ls = &mut layer_states[li];
                    for t in 0..primary_len {
                        let pos = start_pos + t;
                        let c_slot = pos % ratio;
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&kv_h[t * hd..(t + 1) * hd]);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&sc_h[t * hd..(t + 1) * hd]);
                        if (pos + 1).is_multiple_of(ratio) {
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                            for &v in &normed {
                                pooled_bf16.push(bf16::from_f32(v).to_bits());
                            }
                            new_comp_pos_ids.push((pos + 1 - ratio) as u32);
                        }
                        if t == b {
                            state_after_b =
                                Some((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                    n_new_primary = new_comp_pos_ids.len();

                    // Compute `alt`'s exact isolated r>1 compressor state branching from `t == b`.
                    let (mut alt_kv_st, mut alt_sc_st) =
                        state_after_b.expect("b < primary_len always visits t == b");
                    let c_slot_alt = pos_alt % ratio;
                    alt_kv_st[c_slot_alt * hd..(c_slot_alt + 1) * hd]
                        .copy_from_slice(&kv_h[alt_idx * hd..(alt_idx + 1) * hd]);
                    alt_sc_st[c_slot_alt * hd..(c_slot_alt + 1) * hd]
                        .copy_from_slice(&sc_h[alt_idx * hd..(alt_idx + 1) * hd]);
                    if (pos_alt + 1).is_multiple_of(ratio) {
                        for j in 0..hd {
                            let mut m = f32::NEG_INFINITY;
                            for s in 0..ratio {
                                m = m.max(alt_sc_st[s * hd + j]);
                            }
                            let mut sum = 0.0f32;
                            let mut val = 0.0f32;
                            for s in 0..ratio {
                                let e = (alt_sc_st[s * hd + j] - m).exp();
                                sum += e;
                                val += e * alt_kv_st[s * hd + j];
                            }
                            pooled[j] = val / sum;
                        }
                        rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                        for &v in &normed {
                            pooled_bf16.push(bf16::from_f32(v).to_bits());
                        }
                        alt_emits_comp = true;
                        alt_comp_idx = (pos_alt + 1) / ratio - 1;
                        alt_comp_pos = pos_alt + 1 - ratio;
                        alt_latent_row = n_new_primary;
                    }
                    alt_comp_state = Some((alt_kv_st, alt_sc_st));

                    let total_pooled_rows = n_new_primary + usize::from(alt_emits_comp);
                    if total_pooled_rows > 0 {
                        stream.memcpy_htod(
                            &pooled_bf16,
                            &mut scratch.comp_normed.slice_mut(0..total_pooled_rows * hd),
                        )?;
                    }
                }
            }

            let kv_src_local = active_kv_source_local.ok_or_else(|| {
                anyhow::anyhow!(
                    "layer {layer_id} has compress_ratio={ratio} without active KV source in stage"
                )
            })?;

            // Prepare `cpos_gpu`: `[0..n_new_primary]` for primary, `[n_new_primary]` for `alt`.
            let (cpos_primary_ptr, cpos_alt_ptr) = if is_kv_src && ratio == 1 {
                let p = scratch.pos_ids_gpu.device_ptr(stream).0;
                (p, p + (alt_idx * size_of::<u32>()) as u64)
            } else {
                let mut cpos_all = new_comp_pos_ids.clone();
                if alt_emits_comp {
                    cpos_all.push(alt_comp_pos as u32);
                }
                if !cpos_all.is_empty() {
                    stream.memcpy_htod(
                        &cpos_all,
                        &mut scratch.cpos_gpu.slice_mut(0..cpos_all.len()),
                    )?;
                }
                let p = scratch.cpos_gpu.device_ptr(stream).0;
                (p, p + (n_new_primary * size_of::<u32>()) as u64)
            };

            // Indexer runs BEFORE RoPE mutates `scratch.comp_normed`.
            if is_idx_src {
                let indexer = attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;

                if indexer.owns_k {
                    let wk = indexer.wk.as_ref().expect("indexer owns wk");
                    let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                    if n_new_primary > 0 {
                        kernels.launch_linear(
                            stream,
                            wk,
                            scratch.comp_normed.device_ptr(stream).0,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            n_new_primary,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            kn.device_ptr(stream).0,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cfg.rms_norm_eps,
                            idx_hd,
                            n_new_primary,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cos_ptr,
                            sin_ptr,
                            cpos_primary_ptr,
                            n_new_primary,
                            1,
                            idx_hd,
                            rope_dim,
                            false,
                        )?;
                        let old_len = layer_states[kv_src_local].index_k_len;
                        layer_states[kv_src_local]
                            .ensure_index_k_cap(stream, old_len + n_new_primary)?;
                        stream.memcpy_dtod(
                            &scratch.idx_k_normed.slice(0..n_new_primary * idx_hd),
                            &mut layer_states[kv_src_local]
                                .index_k_gpu
                                .slice_mut(old_len * idx_hd..(old_len + n_new_primary) * idx_hd),
                        )?;
                        layer_states[kv_src_local].index_k_len = old_len + n_new_primary;
                    }
                    if alt_emits_comp {
                        let alt_comp_in_ptr = scratch.comp_normed.device_ptr(stream).0
                            + (alt_latent_row * hd * size_of::<u16>()) as u64;
                        kernels.launch_linear(
                            stream,
                            wk,
                            alt_comp_in_ptr,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            scratch.idx_k_raw.device_ptr(stream).0,
                            kn.device_ptr(stream).0,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cfg.rms_norm_eps,
                            idx_hd,
                            1,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            scratch.idx_k_normed.device_ptr(stream).0,
                            cos_ptr,
                            sin_ptr,
                            cpos_alt_ptr,
                            1,
                            1,
                            idx_hd,
                            rope_dim,
                            false,
                        )?;
                        let mut ik_buf = stream.alloc_zeros::<u16>(idx_hd)?;
                        stream.memcpy_dtod(
                            &scratch.idx_k_normed.slice(0..idx_hd),
                            &mut ik_buf.slice_mut(0..idx_hd),
                        )?;
                        alt_index_k_gpu = Some(ik_buf);
                    }
                }

                let comp_len_max = layer_states[kv_src_local].index_k_len;
                *active_comp_len_max = comp_len_max;
                if comp_len_max == 0 {
                    kernels.launch_fill_i32(
                        stream,
                        scratch.active_topk_gpu.device_ptr(stream).0,
                        seq_len * cfg.index_topk,
                        -1,
                    )?;
                    if is_cand_src {
                        *cand_all_valid = true;
                        *cand_num_blocks = 0;
                        alt_rec.alt_cand_all_valid = true;
                        alt_rec.alt_cand_num_blocks = 0;
                    }
                } else {
                    ensure!(
                        cfg.index_topk <= 512,
                        "GPU laminar_topk_f32_i32 requires index_topk <= 512 (got {})",
                        cfg.index_topk
                    );
                    kernels.launch_linear(
                        stream,
                        &indexer.wq_b,
                        scratch.scratch_qr.device_ptr(stream).0,
                        scratch.idx_q.device_ptr(stream).0,
                        seq_len,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        scratch.pos_ids_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &indexer.weights_proj,
                        scratch.x_in_gpu.device_ptr(stream).0,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                    kernels.launch_bf16_to_f32_scale(
                        stream,
                        scratch.idx_w_bf16.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        seq_len * idx_nh,
                        iw_scale,
                    )?;

                    // 2a. Primary chain (`0..primary_len`) indexer scoring + candidate mask + top-K.
                    scratch.ensure_scores(stream, primary_len * comp_len_max)?;
                    kernels.launch_indexer_score(
                        stream,
                        scratch.idx_q.device_ptr(stream).0,
                        layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                        scratch.idx_w_f32.device_ptr(stream).0,
                        scratch.scratch_scores.device_ptr(stream).0,
                        primary_len,
                        idx_nh,
                        idx_hd,
                        comp_len_max,
                    )?;
                    if primary_len > 1 {
                        kernels.launch_indexer_causal_mask_f32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            primary_len,
                            comp_len_max,
                            start_pos,
                            ratio,
                        )?;
                    }

                    let cand_bs = cfg.candidate_block_size;
                    let cand_topk = cfg.candidate_topk_blocks;
                    if is_cand_src {
                        if cand_bs == 0 || cand_topk == 0 {
                            *cand_all_valid = false;
                            *cand_num_blocks = 0;
                        } else {
                            let n_blocks = comp_len_max.div_ceil(cand_bs);
                            if n_blocks <= cand_topk {
                                *cand_all_valid = true;
                                *cand_num_blocks = n_blocks;
                            } else {
                                scratch.ensure_cand_buffers(
                                    stream,
                                    primary_len * n_blocks,
                                    primary_len * cand_topk,
                                )?;
                                kernels.launch_block_max_scores_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                    primary_len,
                                    comp_len_max,
                                    n_blocks,
                                    cand_bs,
                                    start_pos,
                                    ratio,
                                )?;
                                if cand_topk <= 512 {
                                    kernels.launch_topk_f32_i32(
                                        stream,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        primary_len,
                                        n_blocks,
                                        n_blocks,
                                        cand_topk,
                                        0,
                                    )?;
                                } else {
                                    let bscores = stream.clone_dtoh(
                                        &scratch
                                            .cand_block_scores_gpu
                                            .slice(0..primary_len * n_blocks),
                                    )?;
                                    let mut picked = vec![-1i32; primary_len * cand_topk];
                                    for t in 0..primary_len {
                                        let mut ranked: Vec<(usize, f32)> = bscores
                                            [t * n_blocks..(t + 1) * n_blocks]
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                            .collect();
                                        ranked.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        for (k, &(bk, _)) in
                                            ranked.iter().take(cand_topk).enumerate()
                                        {
                                            picked[t * cand_topk + k] =
                                                i32::try_from(bk).expect("block index fits i32");
                                        }
                                    }
                                    stream.memcpy_htod(
                                        &picked,
                                        &mut scratch
                                            .cand_topk_blocks_gpu
                                            .slice_mut(0..primary_len * cand_topk),
                                    )?;
                                }
                                stream.memset_zeros(
                                    &mut scratch.cand_mask_gpu.slice_mut(0..primary_len * n_blocks),
                                )?;
                                kernels.launch_mark_selected_blocks_u8(
                                    stream,
                                    scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                    scratch.cand_mask_gpu.device_ptr(stream).0,
                                    primary_len,
                                    cand_topk,
                                    n_blocks,
                                )?;
                                *cand_all_valid = false;
                                *cand_num_blocks = n_blocks;
                            }
                        }
                    } else if uses_cands && !*cand_all_valid {
                        if *cand_num_blocks == 0 || cand_bs == 0 {
                            kernels.launch_fill_i32(
                                stream,
                                scratch.active_topk_gpu.device_ptr(stream).0,
                                primary_len * cfg.index_topk,
                                -1,
                            )?;
                        } else {
                            kernels.launch_apply_block_mask_f32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                scratch.cand_mask_gpu.device_ptr(stream).0,
                                primary_len,
                                comp_len_max,
                                cand_bs,
                                *cand_num_blocks,
                            )?;
                        }
                    }

                    if !(uses_cands && !*cand_all_valid && (*cand_num_blocks == 0 || cand_bs == 0))
                    {
                        kernels.launch_topk_f32_i32(
                            stream,
                            scratch.scratch_scores.device_ptr(stream).0,
                            scratch.active_topk_gpu.device_ptr(stream).0,
                            primary_len,
                            comp_len_max,
                            comp_len_max,
                            cfg.index_topk,
                            0,
                        )?;
                    }

                    // 2b. Isolated `alt` row (`alt_idx`) indexer scoring + candidate mask + top-K.
                    let comp_len_alt = (pos_alt + 1) / ratio;
                    let topk_alt_ptr = scratch.active_topk_gpu.device_ptr(stream).0
                        + (alt_idx * cfg.index_topk * size_of::<i32>()) as u64;
                    if comp_len_alt == 0 {
                        kernels.launch_fill_i32(stream, topk_alt_ptr, cfg.index_topk, -1)?;
                        if is_cand_src {
                            alt_rec.alt_cand_all_valid = true;
                            alt_rec.alt_cand_num_blocks = 0;
                        }
                    } else {
                        // Temporarily patch `index_k_gpu[alt_comp_idx]` with `alt`'s key if emitted.
                        let (src_alt_emits, src_alt_cidx, src_alt_ik_ptr) = if li == kv_src_local {
                            (
                                alt_emits_comp,
                                alt_comp_idx,
                                alt_index_k_gpu.as_ref().map(|b| b.device_ptr(stream).0),
                            )
                        } else if let Some(ref kv_alt) = alt_rec.layers[kv_src_local] {
                            (
                                kv_alt.alt_emits_comp,
                                kv_alt.alt_comp_idx,
                                kv_alt
                                    .alt_index_k_gpu
                                    .as_ref()
                                    .map(|b| b.device_ptr(stream).0),
                            )
                        } else {
                            (false, 0, None)
                        };
                        let saved_ik = if src_alt_emits && let Some(ik_ptr) = src_alt_ik_ptr {
                            let mut tmp = stream.alloc_zeros::<u16>(idx_hd)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .index_k_gpu
                                    .slice(src_alt_cidx * idx_hd..(src_alt_cidx + 1) * idx_hd),
                                &mut tmp.slice_mut(0..idx_hd),
                            )?;
                            launch_memcpy_dtod_bytes(
                                stream,
                                layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0
                                    + (src_alt_cidx * idx_hd * size_of::<u16>()) as u64,
                                ik_ptr,
                                idx_hd * size_of::<u16>(),
                            )?;
                            Some((src_alt_cidx, tmp))
                        } else {
                            None
                        };

                        scratch.ensure_scores(stream, comp_len_alt)?;
                        let idx_q_alt_ptr = scratch.idx_q.device_ptr(stream).0
                            + (alt_idx * idx_nh * idx_hd * size_of::<u16>()) as u64;
                        let idx_w_alt_ptr = scratch.idx_w_f32.device_ptr(stream).0
                            + (alt_idx * idx_nh * size_of::<f32>()) as u64;
                        kernels.launch_indexer_score(
                            stream,
                            idx_q_alt_ptr,
                            layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                            idx_w_alt_ptr,
                            scratch.scratch_scores.device_ptr(stream).0,
                            1,
                            idx_nh,
                            idx_hd,
                            comp_len_alt,
                        )?;

                        if is_cand_src {
                            if cand_bs == 0 || cand_topk == 0 {
                                alt_rec.alt_cand_all_valid = false;
                                alt_rec.alt_cand_num_blocks = 0;
                            } else {
                                let n_blocks_alt = comp_len_alt.div_ceil(cand_bs);
                                if n_blocks_alt <= cand_topk {
                                    alt_rec.alt_cand_all_valid = true;
                                    alt_rec.alt_cand_num_blocks = n_blocks_alt;
                                } else {
                                    scratch.ensure_cand_buffers(stream, n_blocks_alt, cand_topk)?;
                                    if n_blocks_alt > alt_rec.alt_cand_mask_gpu.len() {
                                        alt_rec.alt_cand_mask_gpu = stream
                                            .alloc_zeros::<u8>(n_blocks_alt.next_power_of_two())?;
                                    }
                                    kernels.launch_block_max_scores_f32(
                                        stream,
                                        scratch.scratch_scores.device_ptr(stream).0,
                                        scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                        1,
                                        comp_len_alt,
                                        n_blocks_alt,
                                        cand_bs,
                                        pos_alt,
                                        ratio,
                                    )?;
                                    if cand_topk <= 512 {
                                        kernels.launch_topk_f32_i32(
                                            stream,
                                            scratch.cand_block_scores_gpu.device_ptr(stream).0,
                                            scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                            1,
                                            n_blocks_alt,
                                            n_blocks_alt,
                                            cand_topk,
                                            0,
                                        )?;
                                    } else {
                                        let bscores = stream.clone_dtoh(
                                            &scratch.cand_block_scores_gpu.slice(0..n_blocks_alt),
                                        )?;
                                        let mut ranked: Vec<(usize, f32)> = bscores
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(_, s)| s > f32::NEG_INFINITY)
                                            .collect();
                                        ranked.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        let mut picked = vec![-1i32; cand_topk];
                                        for (k, &(bk, _)) in
                                            ranked.iter().take(cand_topk).enumerate()
                                        {
                                            picked[k] =
                                                i32::try_from(bk).expect("block index fits i32");
                                        }
                                        stream.memcpy_htod(
                                            &picked,
                                            &mut scratch
                                                .cand_topk_blocks_gpu
                                                .slice_mut(0..cand_topk),
                                        )?;
                                    }
                                    stream.memset_zeros(
                                        &mut alt_rec.alt_cand_mask_gpu.slice_mut(0..n_blocks_alt),
                                    )?;
                                    kernels.launch_mark_selected_blocks_u8(
                                        stream,
                                        scratch.cand_topk_blocks_gpu.device_ptr(stream).0,
                                        alt_rec.alt_cand_mask_gpu.device_ptr(stream).0,
                                        1,
                                        cand_topk,
                                        n_blocks_alt,
                                    )?;
                                    alt_rec.alt_cand_all_valid = false;
                                    alt_rec.alt_cand_num_blocks = n_blocks_alt;
                                }
                            }
                        } else if uses_cands && !alt_rec.alt_cand_all_valid {
                            if alt_rec.alt_cand_num_blocks == 0 || cand_bs == 0 {
                                kernels.launch_fill_i32(
                                    stream,
                                    topk_alt_ptr,
                                    cfg.index_topk,
                                    -1,
                                )?;
                            } else {
                                kernels.launch_apply_block_mask_f32(
                                    stream,
                                    scratch.scratch_scores.device_ptr(stream).0,
                                    alt_rec.alt_cand_mask_gpu.device_ptr(stream).0,
                                    1,
                                    comp_len_alt,
                                    cand_bs,
                                    alt_rec.alt_cand_num_blocks,
                                )?;
                            }
                        }

                        if !(uses_cands
                            && !alt_rec.alt_cand_all_valid
                            && (alt_rec.alt_cand_num_blocks == 0 || cand_bs == 0))
                        {
                            kernels.launch_topk_f32_i32(
                                stream,
                                scratch.scratch_scores.device_ptr(stream).0,
                                topk_alt_ptr,
                                1,
                                comp_len_alt,
                                comp_len_alt,
                                cfg.index_topk,
                                0,
                            )?;
                        }

                        if let Some((cidx, tmp)) = saved_ik {
                            stream.memcpy_dtod(
                                &tmp.slice(0..idx_hd),
                                &mut layer_states[kv_src_local]
                                    .index_k_gpu
                                    .slice_mut(cidx * idx_hd..(cidx + 1) * idx_hd),
                            )?;
                        }
                    }
                }
            }

            // 3. Append primary RoPE'd compressed latents and save `alt`'s RoPE'd latent.
            if is_kv_src {
                if n_new_primary > 0 {
                    kernels.launch_rope_partial(
                        stream,
                        scratch.comp_normed.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        cpos_primary_ptr,
                        n_new_primary,
                        1,
                        hd,
                        rope_dim,
                        false,
                    )?;
                    let old_len = layer_states[kv_src_local].compress_len;
                    layer_states[kv_src_local]
                        .ensure_compress_cap(stream, old_len + n_new_primary)?;
                    if kv_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        let dst_q = layer_states[kv_src_local]
                            .compress_kv_q_gpu
                            .device_ptr(stream)
                            .0
                            + (old_len * half_d) as u64;
                        let dst_s = layer_states[kv_src_local]
                            .compress_kv_s_gpu
                            .device_ptr(stream)
                            .0
                            + (old_len * n_blk) as u64;
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            scratch.comp_normed.device_ptr(stream).0,
                            dst_q,
                            dst_s,
                            n_new_primary,
                            hd,
                        )?;
                    } else {
                        stream.memcpy_dtod(
                            &scratch.comp_normed.slice(0..n_new_primary * hd),
                            &mut layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice_mut(old_len * hd..(old_len + n_new_primary) * hd),
                        )?;
                    }
                    layer_states[kv_src_local].compress_len = old_len + n_new_primary;
                }
                if alt_emits_comp {
                    let alt_row_ptr = scratch.comp_normed.device_ptr(stream).0
                        + (alt_latent_row * hd * size_of::<u16>()) as u64;
                    kernels.launch_rope_partial(
                        stream,
                        alt_row_ptr,
                        cos_ptr,
                        sin_ptr,
                        cpos_alt_ptr,
                        1,
                        1,
                        hd,
                        rope_dim,
                        false,
                    )?;
                    if kv_nvfp4 {
                        let q_buf = stream.alloc_zeros::<u8>(hd / 2)?;
                        let s_buf = stream.alloc_zeros::<u8>(hd / 16)?;
                        kernels.launch_quant_pack_nvfp4_b16_bf16(
                            stream,
                            alt_row_ptr,
                            q_buf.device_ptr(stream).0,
                            s_buf.device_ptr(stream).0,
                            1,
                            hd,
                        )?;
                        alt_comp_kv_q = Some(q_buf);
                        alt_comp_kv_s = Some(s_buf);
                    } else {
                        let mut kv_buf = stream.alloc_zeros::<u16>(hd)?;
                        stream.memcpy_dtod(
                            &scratch
                                .comp_normed
                                .slice(alt_latent_row * hd..(alt_latent_row + 1) * hd),
                            &mut kv_buf.slice_mut(0..hd),
                        )?;
                        alt_comp_kv_bf16 = Some(kv_buf);
                    }
                }
            }
        }

        alt_rec.layers[li] = Some(GpuAltBranchLayerState {
            alt_wkv_gpu,
            alt_emits_comp,
            alt_comp_idx,
            alt_comp_kv_bf16,
            alt_comp_kv_q,
            alt_comp_kv_s,
            alt_index_k_gpu,
            alt_comp_state,
        });

        // 4. Isolated single-row Sparse Shared-KV Attention replay:
        //    primary `0..=b` -> `alt_idx` (zero bleed from `p_b..p_{K-1}`!) -> primary `b+1..primary_len`
        //    (immediately overwrites `pos_alt % win` with `p_b`, zero bleed from `alt`!).
        let primary_comp_len = if ratio > 0 {
            let kv_src_local = active_kv_source_local.expect("kv source active");
            layer_states[kv_src_local].compress_len
        } else {
            0
        };
        for t in 0..primary_len {
            let pos = start_pos + t;
            let slot = pos % win;
            stream.memcpy_dtod(
                &scratch.wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                &mut scratch
                    .scratch_win_step
                    .slice_mut(slot * hd..(slot + 1) * hd),
            )?;
            let valid = (pos + 1).min(win);
            self.run_single_row_sparse_attn_gpu(
                kernels,
                attn,
                ratio,
                active_kv_source_local,
                t,
                valid,
                primary_comp_len,
                layer_states,
                scratch,
            )?;

            if t == b {
                let slot_alt = pos_alt % win;
                let valid_alt = (pos_alt + 1).min(win);
                stream.memcpy_dtod(
                    &scratch
                        .wkv_normed_gpu
                        .slice(alt_idx * hd..(alt_idx + 1) * hd),
                    &mut scratch
                        .scratch_win_step
                        .slice_mut(slot_alt * hd..(slot_alt + 1) * hd),
                )?;
                let comp_len_alt = if ratio > 0 { (pos_alt + 1) / ratio } else { 0 };
                let patched = if ratio > 0 {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    if let Some(ref kv_alt) = alt_rec.layers[kv_src_local]
                        && kv_alt.alt_emits_comp
                    {
                        let cidx = kv_alt.alt_comp_idx;
                        if kv_nvfp4 {
                            let half_d = hd / 2;
                            let n_blk = hd / 16;
                            let mut saved_q = stream.alloc_zeros::<u8>(half_d)?;
                            let mut saved_s = stream.alloc_zeros::<u8>(n_blk)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_q_gpu
                                    .slice(cidx * half_d..(cidx + 1) * half_d),
                                &mut saved_q.slice_mut(0..half_d),
                            )?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_s_gpu
                                    .slice(cidx * n_blk..(cidx + 1) * n_blk),
                                &mut saved_s.slice_mut(0..n_blk),
                            )?;
                            if let (Some(aq), Some(as_)) =
                                (&kv_alt.alt_comp_kv_q, &kv_alt.alt_comp_kv_s)
                            {
                                stream.memcpy_dtod(
                                    &aq.slice(0..half_d),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_q_gpu
                                        .slice_mut(cidx * half_d..(cidx + 1) * half_d),
                                )?;
                                stream.memcpy_dtod(
                                    &as_.slice(0..n_blk),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_s_gpu
                                        .slice_mut(cidx * n_blk..(cidx + 1) * n_blk),
                                )?;
                            }
                            Some((kv_src_local, cidx, None, Some((saved_q, saved_s))))
                        } else {
                            let mut saved_bf16 = stream.alloc_zeros::<u16>(hd)?;
                            stream.memcpy_dtod(
                                &layer_states[kv_src_local]
                                    .compress_kv_gpu
                                    .slice(cidx * hd..(cidx + 1) * hd),
                                &mut saved_bf16.slice_mut(0..hd),
                            )?;
                            if let Some(ref akv) = kv_alt.alt_comp_kv_bf16 {
                                stream.memcpy_dtod(
                                    &akv.slice(0..hd),
                                    &mut layer_states[kv_src_local]
                                        .compress_kv_gpu
                                        .slice_mut(cidx * hd..(cidx + 1) * hd),
                                )?;
                            }
                            Some((kv_src_local, cidx, Some(saved_bf16), None))
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                self.run_single_row_sparse_attn_gpu(
                    kernels,
                    attn,
                    ratio,
                    active_kv_source_local,
                    alt_idx,
                    valid_alt,
                    comp_len_alt,
                    layer_states,
                    scratch,
                )?;

                if let Some((kv_src_local, cidx, saved_bf16, saved_nvfp4)) = patched {
                    if let Some(sb) = saved_bf16 {
                        stream.memcpy_dtod(
                            &sb.slice(0..hd),
                            &mut layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice_mut(cidx * hd..(cidx + 1) * hd),
                        )?;
                    }
                    if let Some((sq, ss)) = saved_nvfp4 {
                        let half_d = hd / 2;
                        let n_blk = hd / 16;
                        stream.memcpy_dtod(
                            &sq.slice(0..half_d),
                            &mut layer_states[kv_src_local]
                                .compress_kv_q_gpu
                                .slice_mut(cidx * half_d..(cidx + 1) * half_d),
                        )?;
                        stream.memcpy_dtod(
                            &ss.slice(0..n_blk),
                            &mut layer_states[kv_src_local]
                                .compress_kv_s_gpu
                                .slice_mut(cidx * n_blk..(cidx + 1) * n_blk),
                        )?;
                    }
                }
            }
        }

        Ok(())
    }
}

struct AltTreeRec {
    branch_slot: usize,
    branch_pos: usize,
    alt_tok: u32,
    alt_idx: usize,
    kv_nvfp4: bool,
    layers: Vec<Option<GpuAltBranchLayerState>>,
    alt_cand_all_valid: bool,
    alt_cand_num_blocks: usize,
    alt_cand_mask_gpu: CudaSlice<u8>,
}

// ---------------------------------------------------------------------------
// 6. GPU-Resident Built-in DSpark Drafter (`Dsv41CudaDSpark`)
// ---------------------------------------------------------------------------

struct GpuDsparkLayerWeights {
    attn_norm: CudaSlice<u16>,
    attn_sink: CudaSlice<f32>,
    wq_a: GpuLinearWeight,
    q_norm: CudaSlice<u16>,
    wq_b: GpuLinearWeight,
    wkv: GpuLinearWeight,
    kv_norm: CudaSlice<u16>,
    wo_a_groups: Vec<GpuLinearWeight>,
    wo_b: GpuLinearWeight,
    ffn_norm: CudaSlice<u16>,
    ffn: GpuMoeWeights,
    hc_attn: GpuHcWeights,
    hc_ffn: GpuHcWeights,
}

impl GpuDsparkLayerWeights {
    fn gpu_bytes(&self) -> u64 {
        ((self.attn_norm.len() + self.q_norm.len() + self.kv_norm.len() + self.ffn_norm.len())
            * size_of::<u16>()
            + self.attn_sink.len() * size_of::<f32>()) as u64
            + self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wkv.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self.ffn.gpu_bytes()
            + self.hc_attn.gpu_bytes()
            + self.hc_ffn.gpu_bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DSparkGraphKey {
    bsz: usize,
    anchor_ptr: u64,
    greedy: bool,
    h_ptr: u64,
    pre_mix_ptr: u64,
}

/// Per-`Dsv41CudaDSpark` CUDA Graph cache capturing all MTP layers + base LM head + greedy
/// autoregressive Markov walk into a single `cuGraphLaunch`. Automatically invalidated on
/// kernel hot-reload (`kernel_generation`) or `swa_rope` reallocation (`swa_rope_gen`).
struct Dsv41DSparkGraphCache {
    kernel_generation: u64,
    swa_rope_gen: u64,
    bound_kernels: Option<Arc<Dsv41CudaKernels>>,
    graphs: GraphCache<DSparkGraphKey>,
    nodes: HashMap<DSparkGraphKey, usize>,
    stats: Dsv41CudaGraphStats,
}

impl Dsv41DSparkGraphCache {
    fn new(kernel_generation: u64) -> Self {
        Self {
            kernel_generation,
            swa_rope_gen: 0,
            bound_kernels: None,
            graphs: GraphCache::default(),
            nodes: HashMap::new(),
            stats: Dsv41CudaGraphStats::default(),
        }
    }

    fn clear(&mut self, kernel_generation: u64, swa_rope_gen: u64) {
        self.graphs.clear();
        self.nodes.clear();
        self.stats.num_graphs = 0;
        self.stats.total_captured_nodes = 0;
        self.stats.super_segment_graphs = 0;
        self.kernel_generation = kernel_generation;
        self.swa_rope_gen = swa_rope_gen;
        self.bound_kernels = None;
    }

    fn sync_generations(
        &mut self,
        kernel_generation: u64,
        swa_rope_gen: u64,
        kernels: &Arc<Dsv41CudaKernels>,
    ) {
        if self.kernel_generation != kernel_generation || self.swa_rope_gen != swa_rope_gen {
            self.clear(kernel_generation, swa_rope_gen);
        }
        if self.bound_kernels.is_none() {
            self.bound_kernels = Some(Arc::clone(kernels));
        }
    }

    fn record_capture(&mut self, n_nodes: usize) {
        self.stats.num_graphs += 1;
        self.stats.total_captured_nodes += n_nodes;
        self.stats.super_segment_graphs += 1;
        self.stats.graph_captures += 1;
    }

    fn record_launch(&mut self, n_nodes: usize) {
        self.stats.graph_launches += 1;
        self.stats.nodes_replayed += n_nodes;
    }
}

impl Drop for Dsv41DSparkGraphCache {
    fn drop(&mut self) {
        self.clear(0, 0);
    }
}

/// 100% GPU-resident DeepSeek-V4.1 built-in DSpark drafter (`mtp.0..2`, `block_size = 5`,
/// 128-token SWA rings, 128-expert MXFP4/BF16 MoE, rank-256 Markov head, and confidence head).
///
/// Shares target `embed` (GPU or HostMmap), `head`, `swa_rope`, and canonical `laminar_*` kernels
/// with [`Dsv41CudaEngine`]; supports bit-exact CUDA Graph capture (collapsing ~150+ launches
/// into ONE `cuGraphLaunch`) and optional row-wise INT8 `markov_head` (`33.1 MB` vs `66.2 MB`).
pub struct Dsv41CudaDSpark {
    stream: Arc<CudaStream>,
    arch_caps: GpuArchCaps,
    bundle_spec: CanonicalBundleSpec,
    shared_kernels: Arc<RwLock<Arc<Dsv41CudaKernels>>>,
    main_proj: GpuLinearWeight,
    main_norm: CudaSlice<u16>,
    layers: Vec<GpuDsparkLayerWeights>,
    final_norm: CudaSlice<u16>,
    markov_embed: CudaSlice<u16>,
    markov_head: GpuHeadWeight,
    conf_proj: CudaSlice<f32>,
    /// Per-MTP-layer SWA ring buffer (`[window_size * head_dim]` BF16) kept 100% on GPU.
    window_kv_gpu: Vec<CudaSlice<u16>>,
    kv_len: usize,
    max_bsz: usize,
    cuda_graph_enabled: bool,
    local_kernel_gen: u64,
    graph_cache: Dsv41DSparkGraphCache,
    // Pre-allocated scratch buffers (zero allocations during steady-state rounds!).
    commit_cap: usize,
    commit_proj_raw: CudaSlice<u16>,
    commit_main_x: CudaSlice<u16>,
    commit_mkv_raw: CudaSlice<u16>,
    commit_mkv_normed: CudaSlice<u16>,
    commit_pos_ids: CudaSlice<u32>,
    tok_ids_gpu: CudaSlice<u32>,
    pos_ids_gpu: CudaSlice<u32>,
    h_gpu: CudaSlice<u16>,
    h_alt_gpu: CudaSlice<u16>,
    h_normed_gpu: CudaSlice<u16>,
    pre_mix_gpu: CudaSlice<f32>,
    mixes_bf16_gpu: CudaSlice<u16>,
    mixes_f32_gpu: CudaSlice<f32>,
    attn_pre_gpu: CudaSlice<f32>,
    attn_post_gpu: CudaSlice<f32>,
    attn_comb_gpu: CudaSlice<f32>,
    ffn_pre_gpu: CudaSlice<f32>,
    ffn_post_gpu: CudaSlice<f32>,
    ffn_comb_gpu: CudaSlice<f32>,
    pre_collapsed_gpu: CudaSlice<u16>,
    x_in_gpu: CudaSlice<u16>,
    sub_out_gpu: CudaSlice<u16>,
    qr_raw_gpu: CudaSlice<u16>,
    qr_gpu: CudaSlice<u16>,
    q_gpu: CudaSlice<u16>,
    draft_kv_raw_gpu: CudaSlice<u16>,
    draft_kv_gpu: CudaSlice<u16>,
    attn_o_gpu: CudaSlice<u16>,
    wo_proj_gpu: CudaSlice<u16>,
    wo_g_in_gpu: CudaSlice<u16>,
    wo_g_out_gpu: CudaSlice<u16>,
    kv_cat_gpu: CudaSlice<u16>,
    idxs_gpu: CudaSlice<i32>,
    router_logits_bf16: CudaSlice<u16>,
    router_logits_f32: CudaSlice<f32>,
    topk_ids_gpu: CudaSlice<u32>,
    topk_weights_gpu: CudaSlice<f32>,
    csr: GpuMoeCsrScratch,
    expert_hidden_gpu: CudaSlice<u16>,
    sh_gate_gpu: CudaSlice<u16>,
    sh_up_gpu: CudaSlice<u16>,
    sh_act_gpu: CudaSlice<u16>,
    sh_out_gpu: CudaSlice<u16>,
    x_slots_gpu: CudaSlice<u16>,
    x_normed_gpu: CudaSlice<u16>,
    base_logits_bf16_gpu: CudaSlice<u16>,
    base_logits_f32_gpu: CudaSlice<f32>,
    markov_emb_gpu: CudaSlice<u16>,
    markov_bias_bf16_gpu: CudaSlice<u16>,
    markov_bias_f32_gpu: CudaSlice<f32>,
    slot_logits_f32_gpu: CudaSlice<f32>,
    draft_toks_gpu: CudaSlice<u32>,
    conf_gpu: CudaSlice<f32>,
    top1_probs_gpu: CudaSlice<f32>,
    top2_toks_gpu: CudaSlice<u32>,
    top2_probs_gpu: CudaSlice<f32>,
}

impl Dsv41CudaDSpark {
    /// Uploads `mtp.0..N` weights onto the same CUDA device as `engine` (streaming 1 MTP layer
    /// at a time from disk when `engine` was created via [`Dsv41CudaEngine::load_dir_streaming`])
    /// and pre-allocates all SWA ring & draft scratch buffers.
    #[expect(
        clippy::too_many_lines,
        reason = "uploads all DSpark mtp layers (streaming or in-memory), Markov/confidence heads, and pre-allocated GPU scratch buffers"
    )]
    pub fn new(engine: &Dsv41CudaEngine) -> Result<Self> {
        let cfg = engine.config();
        let stream = Arc::clone(engine.gpu().stream());
        let dspark_src = engine
            .dspark_source
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires loaded mtp layers"))?;
        ensure!(
            cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0,
            "Dsv41CudaDSpark requires dspark_block_size > 0 and num_nextn_predict_layers > 0"
        );
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDSpark requires embed and GPU head on target engine"
        );

        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let win = cfg.sliding_window;
        let bsz = cfg
            .dspark_block_size
            .max(DEFAULT_TILE8_MAX_DRAFT)
            .min(DEFAULT_TILE8_MAX_DRAFT);
        let inter = cfg.moe_intermediate_size;
        let mix_hc = (2 + hc) * hc;
        let mrank = cfg.dspark_markov_rank;
        let vocab = cfg.vocab_size;
        let group_in = (nh / cfg.o_groups) * hd;

        let upload_mtp_layer = |mtp: &Dsv41MtpLayerWeights| -> Result<GpuDsparkLayerWeights> {
            Ok(GpuDsparkLayerWeights {
                attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn_norm))?,
                attn_sink: stream.clone_htod(&mtp.attn.attn_sink)?,
                wq_a: GpuLinearWeight::upload(&stream, &mtp.attn.wq_a)?,
                q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn.q_norm))?,
                wq_b: GpuLinearWeight::upload(&stream, &mtp.attn.wq_b)?,
                wkv: GpuLinearWeight::upload(&stream, &mtp.attn.wkv)?,
                kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.attn.kv_norm))?,
                wo_a_groups: upload_wo_a_groups(
                    &stream,
                    &mtp.attn.wo_a,
                    cfg.o_groups,
                    cfg.o_lora_rank,
                )?,
                wo_b: GpuLinearWeight::upload(&stream, &mtp.attn.wo_b)?,
                ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&mtp.ffn_norm))?,
                ffn: GpuMoeWeights::upload(&stream, &mtp.ffn)?,
                hc_attn: GpuHcWeights::upload(&stream, &mtp.hc_attn, hc, d)?,
                hc_ffn: GpuHcWeights::upload(&stream, &mtp.hc_ffn, hc, d)?,
            })
        };

        let mut main_proj_opt: Option<GpuLinearWeight> = None;
        let mut main_norm_opt: Option<CudaSlice<u16>> = None;
        let mut final_norm_opt: Option<CudaSlice<u16>> = None;
        let mut markov_embed_opt: Option<CudaSlice<u16>> = None;
        let mut markov_head_opt: Option<GpuHeadWeight> = None;
        let mut conf_proj_opt: Option<CudaSlice<f32>> = None;
        let mut layers: Vec<GpuDsparkLayerWeights> = Vec::new();
        let mut window_kv_gpu: Vec<CudaSlice<u16>> = Vec::new();
        let int8_markov = engine.options.int8_lm_head;

        let mut ingest_mtp = |mtp: &Dsv41MtpLayerWeights, m: usize, n_mtp: usize| -> Result<()> {
            if m == 0 {
                main_proj_opt = Some(GpuLinearWeight::upload(
                    &stream,
                    mtp.main_proj
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_proj"))?,
                )?);
                main_norm_opt = Some(
                    stream.clone_htod(&f32_slice_to_bf16_bits(
                        mtp.main_norm
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_norm"))?,
                    ))?,
                );
            }
            layers.push(upload_mtp_layer(mtp)?);
            window_kv_gpu.push(stream.alloc_zeros::<u16>(win * hd)?);
            if m + 1 == n_mtp {
                final_norm_opt = Some(
                    stream.clone_htod(&f32_slice_to_bf16_bits(
                        mtp.final_norm
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("last mtp layer missing norm"))?,
                    ))?,
                );
                let markov = mtp
                    .markov_head
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("last mtp layer missing markov_head"))?;
                markov_embed_opt = Some(upload_bf16_table(&stream, &markov.embed)?);
                markov_head_opt = Some(GpuHeadWeight::upload(&stream, &markov.head, int8_markov)?);
                let conf_head = mtp
                    .confidence_head
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("last mtp layer missing confidence_head"))?;
                conf_proj_opt = Some(stream.clone_htod(&conf_head.proj)?);
            }
            Ok(())
        };

        match dspark_src {
            Dsv41DsparkSource::InMemory(mtps) => {
                let n_mtp = mtps.len();
                for (m, mtp) in mtps.iter().enumerate() {
                    ingest_mtp(mtp, m, n_mtp)?;
                }
            }
            Dsv41DsparkSource::StreamingDir(dir) => {
                let mut reader = SafetensorsShardIndex::open(dir)?;
                let mut uploader = PinnedStreamUploader::new(&stream)?;
                let n_mtp = cfg.num_nextn_predict_layers;
                for m in 0..n_mtp {
                    let p = format!("mtp.{m}");
                    let (n_exp_m, _) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
                    if m == 0 {
                        main_proj_opt = Some(upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.main_proj"),
                        )?);
                        main_norm_opt = Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{p}.main_norm.weight"))?,
                        ))?);
                    }
                    layers.push(upload_draft_layer_from_reader(
                        &stream,
                        &mut uploader,
                        &mut reader,
                        &p,
                        n_exp_m,
                        cfg.o_groups,
                        cfg.o_lora_rank,
                        hc,
                        d,
                    )?);
                    window_kv_gpu.push(stream.alloc_zeros::<u16>(win * hd)?);
                    if m + 1 == n_mtp {
                        final_norm_opt = Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{p}.norm.weight"))?,
                        ))?);
                        markov_embed_opt = Some(upload_bf16_table_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.markov_head.embed"),
                        )?);
                        markov_head_opt = Some(upload_head_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{p}.markov_head.head"),
                            int8_markov,
                        )?);
                        conf_proj_opt = Some(stream.clone_htod(
                            &reader.load_f32_vec(&format!("{p}.confidence_head.proj.weight"))?,
                        )?);
                    }
                }
                uploader.flush()?;
                drop(uploader);
                stream.synchronize()?;
                reader.evict_all_shard_files();
            }
        }

        let main_proj = main_proj_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_proj"))?;
        let main_norm = main_norm_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_norm"))?;
        let final_norm =
            final_norm_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp final_norm"))?;
        let markov_embed =
            markov_embed_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_embed"))?;
        let markov_head =
            markov_head_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_head"))?;
        let conf_proj =
            conf_proj_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp conf_proj"))?;

        let (n_exp, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers);
        let commit_cap = bsz.max(16);
        let init_kgen = engine.kernel_generation.load(Ordering::Acquire);
        let markov_bias_f32_len = if matches!(markov_head, GpuHeadWeight::Int8Rowwise { .. }) {
            vocab
        } else {
            1
        };

        Ok(Self {
            main_proj,
            main_norm,
            layers,
            final_norm,
            markov_embed,
            markov_head,
            conf_proj,
            window_kv_gpu,
            kv_len: 0,
            max_bsz: bsz,
            cuda_graph_enabled: dsv41_cuda_graph_env_enabled(),
            local_kernel_gen: 0,
            graph_cache: Dsv41DSparkGraphCache::new(init_kgen),
            commit_cap,
            commit_proj_raw: stream.alloc_zeros::<u16>(commit_cap * d)?,
            commit_main_x: stream.alloc_zeros::<u16>(commit_cap * d)?,
            commit_mkv_raw: stream.alloc_zeros::<u16>(commit_cap * hd)?,
            commit_mkv_normed: stream.alloc_zeros::<u16>(commit_cap * hd)?,
            commit_pos_ids: stream.alloc_zeros::<u32>(commit_cap)?,
            tok_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(bsz + 1)?,
            h_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_alt_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            pre_mix_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            mixes_bf16_gpu: stream.alloc_zeros::<u16>(bsz * mix_hc)?,
            mixes_f32_gpu: stream.alloc_zeros::<f32>(bsz * mix_hc)?,
            attn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            ffn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            pre_collapsed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            sub_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            qr_raw_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            qr_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            q_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            draft_kv_raw_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            draft_kv_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            attn_o_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(bsz * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_lora_rank)?,
            kv_cat_gpu: stream.alloc_zeros::<u16>((win + bsz) * hd)?,
            idxs_gpu: stream.alloc_zeros::<i32>(bsz * (win + bsz))?,
            router_logits_bf16: stream.alloc_zeros::<u16>(bsz * n_exp.max(1))?,
            router_logits_f32: stream.alloc_zeros::<f32>(bsz * n_exp.max(1))?,
            topk_ids_gpu: stream.alloc_zeros::<u32>(bsz * topk_exp.max(1))?,
            topk_weights_gpu: stream.alloc_zeros::<f32>(bsz * topk_exp.max(1))?,
            csr: GpuMoeCsrScratch::new(&stream, bsz, topk_exp.max(1), d, inter)?,
            expert_hidden_gpu: stream.alloc_zeros::<u16>(bsz * topk_exp.max(1) * inter)?,
            sh_gate_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_up_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_act_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_slots_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_normed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            base_logits_bf16_gpu: stream.alloc_zeros::<u16>(bsz * vocab)?,
            base_logits_f32_gpu: stream.alloc_zeros::<f32>(bsz * vocab)?,
            markov_emb_gpu: stream.alloc_zeros::<u16>(mrank.max(1))?,
            markov_bias_bf16_gpu: stream.alloc_zeros::<u16>(vocab)?,
            markov_bias_f32_gpu: stream.alloc_zeros::<f32>(markov_bias_f32_len)?,
            slot_logits_f32_gpu: stream.alloc_zeros::<f32>(vocab)?,
            draft_toks_gpu: stream.alloc_zeros::<u32>(bsz + 1)?,
            conf_gpu: stream.alloc_zeros::<f32>(bsz)?,
            top1_probs_gpu: stream.alloc_zeros::<f32>(bsz)?,
            top2_toks_gpu: stream.alloc_zeros::<u32>(bsz)?,
            top2_probs_gpu: stream.alloc_zeros::<f32>(bsz)?,
            arch_caps: engine.gpu().arch_caps(),
            bundle_spec: engine.bundle_spec.clone(),
            shared_kernels: Arc::clone(&engine.kernels),
            stream,
        })
    }

    /// Returns `true` when `markov_head` is quantized to row-wise INT8 (`2x` lower DRAM bandwidth).
    #[must_use]
    pub const fn is_markov_head_int8(&self) -> bool {
        matches!(self.markov_head, GpuHeadWeight::Int8Rowwise { .. })
    }

    /// GPU bytes occupied by `markov_head` weights alone (BF16 or row-wise INT8).
    #[must_use]
    pub fn markov_head_gpu_bytes(&self) -> u64 {
        self.markov_head.gpu_bytes()
    }

    /// Returns whether CUDA Graph capture & replay is enabled on this DSpark drafter.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.cuda_graph_enabled
    }

    /// Enables or disables CUDA Graph capture & replay on this DSpark drafter.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.cuda_graph_enabled = enabled;
    }

    /// Clears all cached CUDA graphs on this DSpark drafter.
    pub fn clear_cuda_graphs(&mut self) {
        let kgen = self.graph_cache.kernel_generation;
        let rgen = self.graph_cache.swa_rope_gen;
        self.graph_cache.clear(kgen, rgen);
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this DSpark drafter.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.graph_cache.stats
    }

    /// Hot-reloads the shared Laminar CUDA kernels via `cuModuleLoadData` without touching any
    /// resident weights, invalidating all cached DSpark CUDA graphs cleanly.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.clear_cuda_graphs();
        self.stream.synchronize()?;
        let existing_glue = Arc::clone(&self.shared_kernels.read().expect("kernels rwlock").glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.stream.context(),
            &self.arch_caps,
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        let mut guard = self.shared_kernels.write().expect("kernels rwlock");
        let _old = std::mem::replace(&mut *guard, Arc::new(new_kernels));
        self.local_kernel_gen = self.local_kernel_gen.wrapping_add(1);
        Ok(())
    }

    /// Total GPU VRAM bytes occupied by DSpark weights, SWA rings, and scratch buffers.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        let weights = self.main_proj.gpu_bytes()
            + self.markov_head.gpu_bytes()
            + ((self.main_norm.len() + self.final_norm.len() + self.markov_embed.len())
                * size_of::<u16>()
                + self.conf_proj.len() * size_of::<f32>()) as u64
            + self
                .layers
                .iter()
                .map(GpuDsparkLayerWeights::gpu_bytes)
                .sum::<u64>();
        let rings: u64 = self
            .window_kv_gpu
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum();
        let scratch_u16 = ((self.commit_proj_raw.len()
            + self.commit_main_x.len()
            + self.commit_mkv_raw.len()
            + self.commit_mkv_normed.len()
            + self.h_gpu.len()
            + self.h_alt_gpu.len()
            + self.h_normed_gpu.len()
            + self.mixes_bf16_gpu.len()
            + self.pre_collapsed_gpu.len()
            + self.x_in_gpu.len()
            + self.sub_out_gpu.len()
            + self.qr_raw_gpu.len()
            + self.qr_gpu.len()
            + self.q_gpu.len()
            + self.draft_kv_raw_gpu.len()
            + self.draft_kv_gpu.len()
            + self.attn_o_gpu.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.kv_cat_gpu.len()
            + self.router_logits_bf16.len()
            + self.expert_hidden_gpu.len()
            + self.sh_gate_gpu.len()
            + self.sh_up_gpu.len()
            + self.sh_act_gpu.len()
            + self.sh_out_gpu.len()
            + self.x_slots_gpu.len()
            + self.x_normed_gpu.len()
            + self.base_logits_bf16_gpu.len()
            + self.markov_emb_gpu.len()
            + self.markov_bias_bf16_gpu.len())
            * size_of::<u16>()) as u64;
        let scratch_u32 = ((self.commit_pos_ids.len()
            + self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
            + self.pre_mix_gpu.len()
            + self.mixes_f32_gpu.len()
            + self.attn_pre_gpu.len()
            + self.attn_post_gpu.len()
            + self.attn_comb_gpu.len()
            + self.ffn_pre_gpu.len()
            + self.ffn_post_gpu.len()
            + self.ffn_comb_gpu.len()
            + self.idxs_gpu.len()
            + self.router_logits_f32.len()
            + self.topk_ids_gpu.len()
            + self.topk_weights_gpu.len()
            + self.base_logits_f32_gpu.len()
            + self.markov_bias_f32_gpu.len()
            + self.slot_logits_f32_gpu.len()
            + self.draft_toks_gpu.len()
            + self.conf_gpu.len()
            + self.top1_probs_gpu.len()
            + self.top2_toks_gpu.len()
            + self.top2_probs_gpu.len())
            * size_of::<u32>()) as u64;
        weights + rings + scratch_u16 + scratch_u32 + self.csr.gpu_bytes()
    }

    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Resets all GPU SWA ring buffers for a new sequence (zero host allocs).
    pub fn reset(&mut self) -> Result<()> {
        for buf in &mut self.window_kv_gpu {
            self.stream.memset_zeros(buf)?;
        }
        self.kv_len = 0;
        Ok(())
    }

    fn ensure_commit_cap(&mut self, cfg: &Dsv41Config, n_rows: usize) -> Result<()> {
        if n_rows <= self.commit_cap {
            return Ok(());
        }
        let next = n_rows.next_power_of_two().max(self.commit_cap * 2);
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        self.commit_proj_raw = self.stream.alloc_zeros::<u16>(next * d)?;
        self.commit_main_x = self.stream.alloc_zeros::<u16>(next * d)?;
        self.commit_mkv_raw = self.stream.alloc_zeros::<u16>(next * hd)?;
        self.commit_mkv_normed = self.stream.alloc_zeros::<u16>(next * hd)?;
        self.commit_pos_ids = self.stream.alloc_zeros::<u32>(next)?;
        self.commit_cap = next;
        Ok(())
    }

    /// Seeds all GPU `mtp` SWA rings from prefill target taps (`[seq_len, n_targets * d]` BF16).
    pub fn seed_prefill_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        main_hidden_gpu: &CudaSlice<u16>,
        seq_len: usize,
    ) -> Result<()> {
        self.reset()?;
        self.commit_accepted_gpu(engine, main_hidden_gpu, seq_len, 0)
    }

    /// Batched O(1)-launch multi-token commit directly from GPU target tap buffer
    /// (`[n_accepted, n_targets * d]` BF16) into every `mtp` SWA ring on GPU (ZERO DtoH!).
    pub fn commit_accepted_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        accepted_main_hiddens_gpu: &CudaSlice<u16>,
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n_accepted == 0 {
            return Ok(());
        }
        let cfg = engine.config();
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let win = cfg.sliding_window;
        let rope_dim = cfg.qk_rope_head_dim;
        let kernels = engine.kernels();

        self.ensure_commit_cap(cfg, n_accepted)?;
        let stream = &self.stream;
        engine
            .swa_rope
            .lock()
            .expect("swa_rope lock")
            .ensure_len(stream, start_pos + n_accepted + 1)?;
        let (cos_ptr, sin_ptr) = {
            let guard = engine.swa_rope.lock().expect("swa_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        let pos_ids: Vec<u32> = (0..n_accepted).map(|t| (start_pos + t) as u32).collect();
        stream.memcpy_htod(&pos_ids, &mut self.commit_pos_ids.slice_mut(0..n_accepted))?;

        kernels.launch_linear(
            stream,
            &self.main_proj,
            accepted_main_hiddens_gpu.device_ptr(stream).0,
            self.commit_proj_raw.device_ptr(stream).0,
            n_accepted,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.commit_proj_raw.device_ptr(stream).0,
            self.main_norm.device_ptr(stream).0,
            self.commit_main_x.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            n_accepted,
        )?;

        for (m, layer) in self.layers.iter().enumerate() {
            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.commit_main_x.device_ptr(stream).0,
                self.commit_mkv_raw.device_ptr(stream).0,
                n_accepted,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.commit_mkv_raw.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.commit_mkv_normed.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                n_accepted,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.commit_pos_ids.device_ptr(stream).0,
                n_accepted,
                1,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_write_swa_ring_bf16(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                start_pos,
                n_accepted,
                win,
                hd,
            )?;
        }
        self.kv_len = self.kv_len.max(start_pos + n_accepted);
        Ok(())
    }

    /// Runs one full DSpark parallel block draft round 100% on GPU (`mtp.0..N`, base LM head,
    /// rank-256 autoregressive Markov head, and confidence head).
    ///
    /// When `temperature <= 0.0` (greedy), runs `laminar_argmax_f32` on GPU across all `block_size`
    /// slots with ZERO intermediate host syncs and downloads ONLY `block_size * 4 B` tokens +
    /// `block_size * 4 B` confidence scores (**40 bytes total** for `block_size = 5`!).
    #[expect(
        clippy::too_many_arguments,
        reason = "full 100% GPU-resident DSpark forward: main_proj -> mtp layers -> base head -> Markov loop -> confidence head"
    )]
    pub fn draft_block_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        anchor_tok: u32,
        anchor_main_hidden_gpu: &CudaSlice<u16>,
        last_pos: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        self.draft_block_gpu_with_len(
            engine,
            anchor_tok,
            anchor_main_hidden_gpu,
            last_pos,
            engine.config().dspark_block_size,
            temperature,
            adaptive_conf_threshold,
            rng,
        )
    }

    fn enqueue_markov_bias_add_gpu(
        &self,
        kernels: &Dsv41CudaKernels,
        base_slot_ptr: u64,
        vocab: usize,
    ) -> Result<usize> {
        let stream = &self.stream;
        match &self.markov_head {
            GpuHeadWeight::Linear(lin) => {
                kernels.launch_linear(
                    stream,
                    lin,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.markov_bias_bf16_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_add_f32_bf16_to_f32(
                    stream,
                    base_slot_ptr,
                    self.markov_bias_bf16_gpu.device_ptr(stream).0,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    vocab,
                )?;
                Ok(2)
            }
            GpuHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => {
                kernels.launch_gemv_int8_rowwise_f32(
                    stream,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    weight.device_ptr(stream).0,
                    scale.device_ptr(stream).0,
                    self.markov_bias_f32_gpu.device_ptr(stream).0,
                    1,
                    *out_dim,
                    *in_dim,
                )?;
                kernels.launch_add_f32_f32_to_f32(
                    stream,
                    base_slot_ptr,
                    self.markov_bias_f32_gpu.device_ptr(stream).0,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    vocab,
                )?;
                Ok(2)
            }
        }
    }

    /// Graph-capturable DSpark execution body (`main_proj` -> all MTP layers -> `final_norm` ->
    /// base `lm_head` -> optional greedy autoregressive Markov walk + top2 + confidence head).
    ///
    /// Uses device-side `last_pos_ptr` (`launch_write_swa_ring_one_pos_bf16`) and explicit
    /// ping-pong `pre_mix` slices with zero host syncs so the ENTIRE ~150+ kernel sequence
    /// captures into ONE single `CUgraphExec` with bit-exact parity (`max_abs_diff == 0.0`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single graph-capturable DSpark body shared identically between eager and CUDA Graph capture"
    )]
    fn enqueue_draft_body_gpu(
        &self,
        engine: &Dsv41CudaEngine,
        kernels: &Dsv41CudaKernels,
        head_gpu: &GpuHeadWeight,
        cos_ptr: u64,
        sin_ptr: u64,
        anchor_main_hidden_ptr: u64,
        bsz: usize,
        valid_ring: usize,
        greedy_markov: bool,
    ) -> Result<usize> {
        let cfg = engine.config();
        let stream = &self.stream;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let hc = cfg.hc_mult;
        let win = cfg.sliding_window;
        let inter = cfg.moe_intermediate_size;
        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let scale = 1.0 / (hd as f32).sqrt();
        let last_pos_ptr = self.pos_ids_gpu.device_ptr(stream).0;
        let draft_pos_ptr = last_pos_ptr + size_of::<u32>() as u64;
        let total_kv = valid_ring + bsz;
        let mut nodes = 0usize;

        // 1. Project anchor target tap -> `main_x` (`[1, d]`) & init `pre_mix` + dense KV indices.
        kernels.launch_linear(
            stream,
            &self.main_proj,
            anchor_main_hidden_ptr,
            self.commit_proj_raw.device_ptr(stream).0,
            1,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.commit_proj_raw.device_ptr(stream).0,
            self.main_norm.device_ptr(stream).0,
            self.commit_main_x.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            1,
        )?;
        kernels.launch_init_pre_mix_f32(stream, self.pre_mix_gpu.device_ptr(stream).0, bsz, hc)?;
        kernels.launch_fill_dense_kv_idxs(
            stream,
            self.idxs_gpu.device_ptr(stream).0,
            bsz,
            total_kv,
            total_kv,
            false,
        )?;
        nodes += 4;

        // 2. All MTP layers with bidirectional `[ring_window, draft_block]` SWA + MoE.
        //    `h_gpu -> h_alt_gpu -> h_gpu` every layer; `pre_mix` ping-pongs cleanly on `m % 2`.
        for (m, layer) in self.layers.iter().enumerate() {
            let (cur_pm, next_pm) = if m.is_multiple_of(2) {
                (&self.pre_mix_gpu, &self.ffn_pre_gpu)
            } else {
                (&self.ffn_pre_gpu, &self.pre_mix_gpu)
            };

            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.commit_main_x.device_ptr(stream).0,
                self.commit_mkv_raw.device_ptr(stream).0,
                1,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.commit_mkv_raw.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.commit_mkv_normed.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                1,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                last_pos_ptr,
                1,
                1,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_write_swa_ring_one_pos_bf16(
                stream,
                self.commit_mkv_normed.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                last_pos_ptr,
                win,
                hd,
            )?;
            nodes += 4;

            kernels.run_hc_mixes_gpu(
                stream,
                &engine.ones_hc_dim,
                &self.h_gpu,
                &layer.hc_attn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                &self.attn_pre_gpu,
                &self.attn_post_gpu,
                &self.attn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            kernels.launch_mhc_pre(
                stream,
                self.h_gpu.device_ptr(stream).0,
                cur_pm.device_ptr(stream).0,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                layer.attn_norm.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                bsz,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_a,
                self.x_in_gpu.device_ptr(stream).0,
                self.qr_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.qr_raw_gpu.device_ptr(stream).0,
                layer.q_norm.device_ptr(stream).0,
                self.qr_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                qr_dim,
                bsz,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_b,
                self.qr_gpu.device_ptr(stream).0,
                self.q_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.q_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                nh,
                hd,
                rope_dim,
                false,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.x_in_gpu.device_ptr(stream).0,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.draft_kv_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.draft_kv_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                1,
                hd,
                rope_dim,
                false,
            )?;
            launch_memcpy_dtod_bytes(
                stream,
                self.kv_cat_gpu.device_ptr(stream).0,
                self.window_kv_gpu[m].device_ptr(stream).0,
                valid_ring * hd * size_of::<u16>(),
            )?;
            launch_memcpy_dtod_bytes(
                stream,
                self.kv_cat_gpu.device_ptr(stream).0 + (valid_ring * hd * size_of::<u16>()) as u64,
                self.draft_kv_gpu.device_ptr(stream).0,
                bsz * hd * size_of::<u16>(),
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                self.q_gpu.device_ptr(stream).0,
                self.kv_cat_gpu.device_ptr(stream).0,
                self.idxs_gpu.device_ptr(stream).0,
                layer.attn_sink.device_ptr(stream).0,
                self.attn_o_gpu.device_ptr(stream).0,
                bsz,
                nh,
                hd,
                total_kv,
                total_kv,
                scale,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.attn_o_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                draft_pos_ptr,
                bsz,
                nh,
                hd,
                rope_dim,
                true,
            )?;
            kernels.run_grouped_wo_gpu(
                stream,
                &layer.wo_a_groups,
                &layer.wo_b,
                &self.attn_o_gpu,
                &self.wo_proj_gpu,
                &self.wo_g_in_gpu,
                &self.wo_g_out_gpu,
                &self.sub_out_gpu,
                bsz,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.attn_post_gpu.device_ptr(stream).0,
                self.attn_comb_gpu.device_ptr(stream).0,
                self.h_alt_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            nodes += 20 + cfg.o_groups * 3;

            // FFN/MoE sub-block (`h_alt_gpu -> h_gpu`).
            kernels.run_hc_mixes_gpu(
                stream,
                &engine.ones_hc_dim,
                &self.h_alt_gpu,
                &layer.hc_ffn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                next_pm,
                &self.ffn_post_gpu,
                &self.ffn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            kernels.launch_mhc_pre(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.attn_pre_gpu.device_ptr(stream).0,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.pre_collapsed_gpu.device_ptr(stream).0,
                layer.ffn_norm.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                bsz,
            )?;
            let (_, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
            kernels.run_moe_gpu(
                stream,
                &layer.ffn,
                &engine.absvq_4d256_cb,
                &engine.absvq_4096_cb,
                &self.x_in_gpu,
                &self.router_logits_bf16,
                &self.router_logits_f32,
                &self.topk_ids_gpu,
                &self.topk_weights_gpu,
                &self.csr,
                &self.expert_hidden_gpu,
                &self.sh_gate_gpu,
                &self.sh_up_gpu,
                &self.sh_act_gpu,
                &self.sh_out_gpu,
                &self.sub_out_gpu,
                bsz,
                d,
                inter,
                topk_exp,
                cfg.scoring_func,
                cfg.gate_temp,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                cfg.swiglu_limit,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.ffn_post_gpu.device_ptr(stream).0,
                self.ffn_comb_gpu.device_ptr(stream).0,
                self.h_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            nodes += 16;
        }

        // 3. Final collapse + norm + batched base LM head (`[bsz, vocab]`).
        let final_pm = if self.layers.len().is_multiple_of(2) {
            &self.pre_mix_gpu
        } else {
            &self.ffn_pre_gpu
        };
        kernels.launch_mhc_pre(
            stream,
            self.h_gpu.device_ptr(stream).0,
            final_pm.device_ptr(stream).0,
            self.x_slots_gpu.device_ptr(stream).0,
            bsz,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.x_slots_gpu.device_ptr(stream).0,
            self.final_norm.device_ptr(stream).0,
            self.x_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            bsz,
        )?;
        kernels.launch_head_to_f32(
            stream,
            head_gpu,
            self.x_normed_gpu.device_ptr(stream).0,
            self.base_logits_bf16_gpu.device_ptr(stream).0,
            self.base_logits_f32_gpu.device_ptr(stream).0,
            bsz,
        )?;
        nodes += 4;

        // 4. Greedy autoregressive Markov walk + argmax + top2_softmax_probs + confidence head
        //    (captured inside the SAME CUDA Graph!).
        if greedy_markov {
            let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
            let base_logits_f32_base = self.base_logits_f32_gpu.device_ptr(stream).0;
            let x_slots_base = self.x_slots_gpu.device_ptr(stream).0;
            for s in 0..bsz {
                let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
                let next_tok_ptr = draft_toks_base + ((s + 1) * size_of::<u32>()) as u64;
                let base_slot_ptr = base_logits_f32_base + (s * vocab * size_of::<f32>()) as u64;
                let x_slot_ptr = x_slots_base + (s * d * size_of::<u16>()) as u64;

                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    self.markov_embed.device_ptr(stream).0,
                    prev_tok_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    1,
                    1,
                    mrank,
                )?;
                nodes += 1 + self.enqueue_markov_bias_add_gpu(kernels, base_slot_ptr, vocab)?;
                kernels.launch_argmax_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    next_tok_ptr,
                    1,
                    vocab,
                )?;
                kernels.launch_top2_softmax_probs_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    self.top1_probs_gpu.device_ptr(stream).0,
                    self.top2_toks_gpu.device_ptr(stream).0,
                    self.top2_probs_gpu.device_ptr(stream).0,
                    vocab,
                    s,
                )?;
                kernels.launch_dspark_confidence_dot(
                    stream,
                    x_slot_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.conf_proj.device_ptr(stream).0,
                    self.conf_gpu.device_ptr(stream).0,
                    d,
                    mrank,
                    s,
                )?;
                nodes += 3;
            }
        }

        Ok(nodes)
    }

    /// Runs one GPU-resident DSpark draft round proposing `draft_len` parallel slots (`1..=max_bsz`,
    /// supporting adaptive `T_TILE=8` draft lengths up to `K = 6`, bit-exact CUDA Graph capture,
    /// optional row-wise INT8 `markov_head`, and exact per-slot `top1`/`top2` probabilities).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "full 100% GPU-resident DSpark forward with CUDA Graph capture/replay, INT8 markov_head, and top1/top2 extraction"
    )]
    pub fn draft_block_gpu_with_len(
        &mut self,
        engine: &Dsv41CudaEngine,
        anchor_tok: u32,
        anchor_main_hidden_gpu: &CudaSlice<u16>,
        last_pos: usize,
        draft_len: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        let cfg = engine.config();
        let stream = &self.stream;
        let kernels = engine.kernels();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let win = cfg.sliding_window;
        let bsz = draft_len.clamp(1, self.max_bsz);
        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let is_greedy = temperature <= 0.0;

        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires embed"))?;
        let head_gpu = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDSpark requires GPU head"))?;

        let (cos_ptr, sin_ptr, swa_rope_gen) = {
            let mut guard = engine.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, last_pos + bsz + 2)?;
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
                guard.generation,
            )
        };

        // Canonicalize double-buffered scratch pointers so graph keys remain invariant.
        if self.h_gpu.device_ptr(stream).0 > self.h_alt_gpu.device_ptr(stream).0 {
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);
        }
        if self.pre_mix_gpu.device_ptr(stream).0 > self.ffn_pre_gpu.device_ptr(stream).0 {
            std::mem::swap(&mut self.pre_mix_gpu, &mut self.ffn_pre_gpu);
        }

        // Pre-graph tiny HtoD inputs: embed `[anchor_tok, noise, ...]`, `pos_ids`, `draft_toks[0]`.
        let mut tok_ids_h = vec![cfg.dspark_noise_token_id; bsz];
        tok_ids_h[0] = anchor_tok;
        embed.gather_expand_to_gpu(
            &kernels,
            stream,
            &tok_ids_h,
            &mut self.tok_ids_gpu,
            Some(&mut self.x_in_gpu),
            &mut self.h_gpu,
            hc,
            d,
        )?;
        let pos_ids_h: Vec<u32> = (0..=bsz).map(|s| (last_pos + s) as u32).collect();
        stream.memcpy_htod(&pos_ids_h, &mut self.pos_ids_gpu.slice_mut(0..=bsz))?;
        stream.memcpy_htod(&[anchor_tok], &mut self.draft_toks_gpu.slice_mut(0..1))?;

        let valid_ring = (last_pos + 1).min(win);
        let anchor_ptr = anchor_main_hidden_gpu.device_ptr(stream).0;
        let kgen = engine
            .kernel_generation
            .load(Ordering::Acquire)
            .wrapping_add(self.local_kernel_gen);
        if self.graph_cache.kernel_generation != kgen
            || self.graph_cache.swa_rope_gen != swa_rope_gen
        {
            self.graph_cache.clear(kgen, swa_rope_gen);
        }

        let can_graph = self.cuda_graph_enabled && valid_ring == win;
        if can_graph {
            self.graph_cache
                .sync_generations(kgen, swa_rope_gen, &kernels);
            let gkey = DSparkGraphKey {
                bsz,
                anchor_ptr,
                greedy: is_greedy,
                h_ptr: self.h_gpu.device_ptr(stream).0,
                pre_mix_ptr: self.pre_mix_gpu.device_ptr(stream).0,
            };
            if !self.graph_cache.graphs.contains_key(&gkey) {
                let label = format!("dsv41_dspark_k{bsz}_g{}", usize::from(is_greedy));
                let mut n_nodes = 0usize;
                let graph = capture_graph(stream, &label, || {
                    n_nodes = self.enqueue_draft_body_gpu(
                        engine, &kernels, head_gpu, cos_ptr, sin_ptr, anchor_ptr, bsz, valid_ring,
                        is_greedy,
                    )?;
                    Ok(())
                })?;
                self.graph_cache.graphs.insert(gkey, graph);
                self.graph_cache.nodes.insert(gkey, n_nodes);
                self.graph_cache.record_capture(n_nodes);
            }
            self.graph_cache.graphs.launch(&gkey)?;
            let n_nodes = self.graph_cache.nodes[&gkey];
            self.graph_cache.record_launch(n_nodes);
        } else {
            self.enqueue_draft_body_gpu(
                engine, &kernels, head_gpu, cos_ptr, sin_ptr, anchor_ptr, bsz, valid_ring,
                is_greedy,
            )?;
        }
        self.kv_len = self.kv_len.max(last_pos + 1);

        let (
            mut tokens,
            mut logits_out,
            confidence,
            mut top1_probs,
            mut top2_tokens,
            mut top2_probs,
        ) = if is_greedy {
            let toks = stream.clone_dtoh(&self.draft_toks_gpu.slice(1..=bsz))?;
            let conf = stream.clone_dtoh(&self.conf_gpu.slice(0..bsz))?;
            let p1 = stream.clone_dtoh(&self.top1_probs_gpu.slice(0..bsz))?;
            let t2 = stream.clone_dtoh(&self.top2_toks_gpu.slice(0..bsz))?;
            let p2 = stream.clone_dtoh(&self.top2_probs_gpu.slice(0..bsz))?;
            (toks, Vec::new(), conf, p1, t2, p2)
        } else {
            let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
            let base_logits_f32_base = self.base_logits_f32_gpu.device_ptr(stream).0;
            let x_slots_base = self.x_slots_gpu.device_ptr(stream).0;
            let sampling = SamplingParams {
                temperature,
                ..SamplingParams::default()
            };
            let mut toks = Vec::with_capacity(bsz);
            let mut logits_rows = Vec::with_capacity(bsz);
            for s in 0..bsz {
                let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
                let base_slot_ptr = base_logits_f32_base + (s * vocab * size_of::<f32>()) as u64;
                let x_slot_ptr = x_slots_base + (s * d * size_of::<u16>()) as u64;

                kernels.launch_embed_gather_expand_bf16(
                    stream,
                    self.markov_embed.device_ptr(stream).0,
                    prev_tok_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    1,
                    1,
                    mrank,
                )?;
                let _ = self.enqueue_markov_bias_add_gpu(&kernels, base_slot_ptr, vocab)?;
                kernels.launch_top2_softmax_probs_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    self.top1_probs_gpu.device_ptr(stream).0,
                    self.top2_toks_gpu.device_ptr(stream).0,
                    self.top2_probs_gpu.device_ptr(stream).0,
                    vocab,
                    s,
                )?;
                kernels.launch_dspark_confidence_dot(
                    stream,
                    x_slot_ptr,
                    self.markov_emb_gpu.device_ptr(stream).0,
                    self.conf_proj.device_ptr(stream).0,
                    self.conf_gpu.device_ptr(stream).0,
                    d,
                    mrank,
                    s,
                )?;
                let slot_logits = stream.clone_dtoh(&self.slot_logits_f32_gpu.slice(0..vocab))?;
                let tok = sample_logits_host(&slot_logits, &sampling, rng);
                stream.memcpy_htod(&[tok], &mut self.draft_toks_gpu.slice_mut(s + 1..s + 2))?;
                toks.push(tok);
                logits_rows.push(slot_logits);
            }
            let conf = stream.clone_dtoh(&self.conf_gpu.slice(0..bsz))?;
            let p1 = stream.clone_dtoh(&self.top1_probs_gpu.slice(0..bsz))?;
            let t2 = stream.clone_dtoh(&self.top2_toks_gpu.slice(0..bsz))?;
            let p2 = stream.clone_dtoh(&self.top2_probs_gpu.slice(0..bsz))?;
            (toks, logits_rows, conf, p1, t2, p2)
        };

        if let Some(thresh) = adaptive_conf_threshold {
            let mut keep = 1usize;
            while keep < tokens.len() && sigmoid_f32(confidence[keep]) >= thresh {
                keep += 1;
            }
            tokens.truncate(keep);
            if !logits_out.is_empty() {
                logits_out.truncate(keep);
            }
            top1_probs.truncate(keep);
            top2_tokens.truncate(keep);
            top2_probs.truncate(keep);
        }

        Ok(DSparkDraftOutput {
            tokens,
            logits: logits_out,
            confidence,
            top1_probs,
            top2_tokens,
            top2_probs,
        })
    }
}

// ---------------------------------------------------------------------------
// 7. GPU-Resident Zero-KV-Cache DFly-2 Drafter (`Dsv41CudaDfly2`)
// ---------------------------------------------------------------------------

struct GpuDfly2MtpFusionWeights {
    mode: u32,
    enorm: CudaSlice<u16>,
    hnorm: CudaSlice<u16>,
    eh_proj: GpuLinearWeight,
    gate: CudaSlice<f32>,
    mask_gate: Option<CudaSlice<f32>>,
}

impl GpuDfly2MtpFusionWeights {
    fn gpu_bytes(&self) -> u64 {
        ((self.enorm.len() + self.hnorm.len()) * size_of::<u16>()
            + (self.gate.len() + self.mask_gate.as_ref().map_or(0, CudaSlice::len))
                * size_of::<f32>()) as u64
            + self.eh_proj.gpu_bytes()
    }
}

struct GpuDfly2AttentiveCorrectionWeights {
    cfg: Dfly2AttentiveCorrectionConfig,
    q_in: GpuLinearWeight,
    q_norm: CudaSlice<u16>,
    wq_b: GpuLinearWeight,
    attn_sink: CudaSlice<f32>,
    wo_a_groups: Vec<GpuLinearWeight>,
    wo_b: GpuLinearWeight,
    kv_in: Option<GpuLinearWeight>,
    kv_norm: Option<CudaSlice<u16>>,
    block_sink: Option<CudaSlice<f32>>,
    block_rel_bias: Option<CudaSlice<f32>>,
    block_gate: Option<GpuLinearWeight>,
    block_gate_bias: Option<CudaSlice<f32>>,
}

impl GpuDfly2AttentiveCorrectionWeights {
    fn gpu_bytes(&self) -> u64 {
        let u16_b = (self.q_norm.len() + self.kv_norm.as_ref().map_or(0, CudaSlice::len))
            * size_of::<u16>();
        let f32_b = (self.attn_sink.len()
            + self.block_sink.as_ref().map_or(0, CudaSlice::len)
            + self.block_rel_bias.as_ref().map_or(0, CudaSlice::len)
            + self.block_gate_bias.as_ref().map_or(0, CudaSlice::len))
            * size_of::<f32>();
        (u16_b + f32_b) as u64
            + self.q_in.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self
                .wo_a_groups
                .iter()
                .map(GpuLinearWeight::gpu_bytes)
                .sum::<u64>()
            + self.wo_b.gpu_bytes()
            + self.kv_in.as_ref().map_or(0, GpuLinearWeight::gpu_bytes)
            + self
                .block_gate
                .as_ref()
                .map_or(0, GpuLinearWeight::gpu_bytes)
    }
}

struct GpuDfly2HiddenCorrectionWeights {
    hidden_norm: CudaSlice<u16>,
    embed_norm: CudaSlice<u16>,
    gate_proj: GpuLinearWeight,
    up_proj: GpuLinearWeight,
    down_proj: GpuLinearWeight,
    attention: Option<GpuDfly2AttentiveCorrectionWeights>,
}

impl GpuDfly2HiddenCorrectionWeights {
    fn gpu_bytes(&self) -> u64 {
        ((self.hidden_norm.len() + self.embed_norm.len()) * size_of::<u16>()) as u64
            + self.gate_proj.gpu_bytes()
            + self.up_proj.gpu_bytes()
            + self.down_proj.gpu_bytes()
            + self
                .attention
                .as_ref()
                .map_or(0, GpuDfly2AttentiveCorrectionWeights::gpu_bytes)
    }
}

/// 100% GPU-resident zero-KV-cache DFly-2 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`).
///
/// Reads target layers' already-resident GPU KV caches (`window_kv_gpu`, `compress_kv_gpu`),
/// cached `topk_idxs`, and post-`final_norm` hidden state directly on GPU (ZERO target KV
/// download to host!), runs `mtp_fusion`, all draft mHC + CSA2 + MoE layers, `final_norm`,
/// `hidden_correction`, gated `attentive_correction`, and shared GPU `head` + `laminar_argmax_f32`
/// — downloading only `block_size - 1` `u32` draft tokens (`20–24 bytes` DtoH!).
pub struct Dsv41CudaDfly2 {
    stream: Arc<CudaStream>,
    arch_caps: GpuArchCaps,
    bundle_spec: CanonicalBundleSpec,
    shares_engine_kernels: bool,
    config: Dfly2Config,
    kernels: Arc<Dsv41CudaKernels>,
    rope: Mutex<RopeTableGpu>,
    mtp_fusion: Option<GpuDfly2MtpFusionWeights>,
    layers: Vec<GpuDsparkLayerWeights>,
    final_norm: CudaSlice<u16>,
    hidden_correction: Option<GpuDfly2HiddenCorrectionWeights>,
    ones_hc_dim: CudaSlice<u16>,
    // Pre-allocated GPU scratch arena.
    tok_ids_gpu: CudaSlice<u32>,
    pos_ids_gpu: CudaSlice<u32>,
    draft_hidden_gpu: CudaSlice<u16>,
    eh_cat_gpu: CudaSlice<u16>,
    eh_fused_gpu: CudaSlice<u16>,
    h_gpu: CudaSlice<u16>,
    h_alt_gpu: CudaSlice<u16>,
    h_normed_gpu: CudaSlice<u16>,
    collapsed_gpu: CudaSlice<u16>,
    mixes_bf16_gpu: CudaSlice<u16>,
    mixes_f32_gpu: CudaSlice<f32>,
    attn_pre_gpu: CudaSlice<f32>,
    attn_post_gpu: CudaSlice<f32>,
    attn_comb_gpu: CudaSlice<f32>,
    ffn_pre_gpu: CudaSlice<f32>,
    ffn_post_gpu: CudaSlice<f32>,
    ffn_comb_gpu: CudaSlice<f32>,
    norm_tmp_gpu: CudaSlice<u16>,
    x_in_gpu: CudaSlice<u16>,
    sub_out_gpu: CudaSlice<u16>,
    qr_raw_gpu: CudaSlice<u16>,
    qr_gpu: CudaSlice<u16>,
    q_gpu: CudaSlice<u16>,
    draft_kv_raw_gpu: CudaSlice<u16>,
    draft_latents_gpu: CudaSlice<u16>,
    attn_o_gpu: CudaSlice<u16>,
    wo_proj_gpu: CudaSlice<u16>,
    wo_g_in_gpu: CudaSlice<u16>,
    wo_g_out_gpu: CudaSlice<u16>,
    target_kv_bufs: Vec<CudaSlice<u16>>,
    idxs_gpu: CudaSlice<i32>,
    router_logits_bf16: CudaSlice<u16>,
    router_logits_f32: CudaSlice<f32>,
    topk_ids_gpu: CudaSlice<u32>,
    topk_weights_gpu: CudaSlice<f32>,
    csr: GpuMoeCsrScratch,
    expert_hidden_gpu: CudaSlice<u16>,
    sh_gate_gpu: CudaSlice<u16>,
    sh_up_gpu: CudaSlice<u16>,
    sh_act_gpu: CudaSlice<u16>,
    sh_out_gpu: CudaSlice<u16>,
    hidden_final_gpu: CudaSlice<u16>,
    // Hidden-correction & attentive-correction scratch (`m = 1`).
    hc_prev_embed_gpu: CudaSlice<u16>,
    hc_inputs_gpu: CudaSlice<u16>,
    hc_gate_gpu: CudaSlice<u16>,
    hc_up_gpu: CudaSlice<u16>,
    hc_act_gpu: CudaSlice<u16>,
    hc_delta_gpu: CudaSlice<u16>,
    h_corr_gpu: CudaSlice<u16>,
    ac_qr_raw_gpu: CudaSlice<u16>,
    ac_qr_gpu: CudaSlice<u16>,
    ac_q_gpu: CudaSlice<u16>,
    ac_bk_raw_gpu: CudaSlice<u16>,
    ac_block_keys_gpu: CudaSlice<u16>,
    ac_read_gpu: CudaSlice<u16>,
    ac_gate_lin_gpu: CudaSlice<u16>,
    ac_wo_proj_gpu: CudaSlice<u16>,
    ac_out_gpu: CudaSlice<u16>,
    slot_logits_bf16_gpu: CudaSlice<u16>,
    slot_logits_f32_gpu: CudaSlice<f32>,
    draft_toks_gpu: CudaSlice<u32>,
}

impl Dsv41CudaDfly2 {
    /// Streams a DFly-2 checkpoint directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) **1 draft layer
    /// at a time** onto `engine`'s CUDA device, dropping each host draft layer immediately after
    /// GPU upload (zero host `Vec<u8>` retention!).
    #[expect(
        clippy::too_many_lines,
        reason = "zero-copy mmap -> CUDA streaming upload of DFly-2 mtp_fusion, draft layers, final_norm, and hidden_correction"
    )]
    pub fn load_dir_streaming(engine: &Dsv41CudaEngine, dir: &Path) -> Result<Self> {
        let (cfg, mut reader) = Dfly2Weights::open_streaming_reader(dir)?;
        let stream = Arc::clone(engine.gpu().stream());
        let mut uploader = PinnedStreamUploader::new(&stream)?;
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDfly2 requires embed and GPU head on target engine"
        );
        ensure!(
            cfg.block_size >= 2,
            "DFly-2 block_size ({}) must be >= 2",
            cfg.block_size
        );

        let mut has_bf16 = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4 = false;
        for l in 0..cfg.num_draft_layers {
            if reader.contains(&format!("model.layers.{l}.ffn.experts.0.w1.weight_scale")) {
                has_nvfp4 = true;
            } else if reader.contains(&format!("model.layers.{l}.ffn.experts.0.w1.scale")) {
                has_mxfp4 = true;
            } else {
                has_bf16 = true;
            }
        }
        let eng_kernels = engine.kernels();
        let (kernels, bundle_spec, shares_engine_kernels) =
            if eng_kernels.supports_moe_families(has_bf16, false, has_mxfp4, has_nvfp4) {
                (eng_kernels, engine.bundle_spec.clone(), true)
            } else {
                let mut spec = canonical_bundle_spec_for_dsv41(false, has_mxfp4, has_nvfp4);
                if has_bf16 && (has_mxfp4 || has_nvfp4) {
                    spec.moe = CanonicalMoeKind::All;
                }
                let k = Arc::new(Dsv41CudaKernels::compile_and_load(engine.gpu(), &spec)?);
                (k, spec, false)
            };

        let mtp_fusion = if let Some(ref mode_str) = cfg.mtp_fusion {
            let p = "model.mtp_fusion";
            let mode = match mode_str.as_str() {
                "slot0" => 0,
                "slot1" => 1,
                "broadcast" => 2,
                _ => 3,
            };
            Some(GpuDfly2MtpFusionWeights {
                mode,
                enorm: stream.clone_htod(&f32_slice_to_bf16_bits(
                    &reader.load_f32_vec(&format!("{p}.enorm.weight"))?,
                ))?,
                hnorm: stream.clone_htod(&f32_slice_to_bf16_bits(
                    &reader.load_f32_vec(&format!("{p}.hnorm.weight"))?,
                ))?,
                eh_proj: upload_linear_from_reader(
                    &stream,
                    &mut uploader,
                    &mut reader,
                    &format!("{p}.eh_proj"),
                )?,
                gate: stream.clone_htod(&reader.load_f32_vec(&format!("{p}.gate"))?)?,
                mask_gate: if reader.contains(&format!("{p}.mask_gate")) {
                    Some(stream.clone_htod(&reader.load_f32_vec(&format!("{p}.mask_gate"))?)?)
                } else {
                    None
                },
            })
        } else {
            None
        };

        let init_kv_rows = engine.config().sliding_window + cfg.index_topk + cfg.block_size + 8;
        let mut layers = Vec::with_capacity(cfg.num_draft_layers);
        let mut target_kv_bufs = Vec::with_capacity(cfg.num_draft_layers);
        for l in 0..cfg.num_draft_layers {
            layers.push(upload_draft_layer_from_reader(
                &stream,
                &mut uploader,
                &mut reader,
                &format!("model.layers.{l}"),
                cfg.n_routed_experts,
                cfg.o_groups,
                cfg.o_lora_rank,
                cfg.hc_mult,
                cfg.hidden_size,
            )?);
            target_kv_bufs.push(stream.alloc_zeros::<u16>(init_kv_rows * cfg.head_dim)?);
        }

        let final_norm = stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec("model.final_norm.weight")?,
        ))?;

        let (hidden_correction, hc_inter) =
            if cfg.hidden_correction_intermediate_size.is_some()
                && reader.contains("model.hidden_correction.gate_proj.weight")
            {
                let hp = "model.hidden_correction";
                let gate_proj = upload_linear_from_reader(
                    &stream,
                    &mut uploader,
                    &mut reader,
                    &format!("{hp}.gate_proj"),
                )?;
                let hc_inter_dim = gate_proj.out_dim();
                let attention =
                    if let Some(ref ac_cfg) = cfg.attentive_correction {
                        let ap = format!("{hp}.attention");
                        let gated = ac_cfg.block_keys && ac_cfg.block_mode == "gated";
                        Some(GpuDfly2AttentiveCorrectionWeights {
                            cfg: ac_cfg.clone(),
                            q_in: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.q_in"),
                            )?,
                            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                                &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
                            ))?,
                            wq_b: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wq_b"),
                            )?,
                            attn_sink: stream
                                .clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
                            wo_a_groups: upload_wo_a_groups_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wo_a"),
                                cfg.o_groups,
                                cfg.o_lora_rank,
                            )?,
                            wo_b: upload_linear_from_reader(
                                &stream,
                                &mut uploader,
                                &mut reader,
                                &format!("{ap}.wo_b"),
                            )?,
                            kv_in: if ac_cfg.block_keys {
                                Some(upload_linear_from_reader(
                                    &stream,
                                    &mut uploader,
                                    &mut reader,
                                    &format!("{ap}.kv_in"),
                                )?)
                            } else {
                                None
                            },
                            kv_norm: if ac_cfg.block_keys {
                                Some(stream.clone_htod(&f32_slice_to_bf16_bits(
                                    &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
                                ))?)
                            } else {
                                None
                            },
                            block_sink: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_sink"))?,
                                )?)
                            } else {
                                None
                            },
                            block_rel_bias: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_rel_bias"))?,
                                )?)
                            } else {
                                None
                            },
                            block_gate: if gated {
                                Some(upload_linear_from_reader(
                                    &stream,
                                    &mut uploader,
                                    &mut reader,
                                    &format!("{ap}.block_gate"),
                                )?)
                            } else {
                                None
                            },
                            block_gate_bias: if gated {
                                Some(stream.clone_htod(
                                    &reader.load_f32_vec(&format!("{ap}.block_gate_bias"))?,
                                )?)
                            } else {
                                None
                            },
                        })
                    } else {
                        None
                    };
                (
                    Some(GpuDfly2HiddenCorrectionWeights {
                        hidden_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{hp}.hidden_norm.weight"))?,
                        ))?,
                        embed_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
                            &reader.load_f32_vec(&format!("{hp}.embed_norm.weight"))?,
                        ))?,
                        gate_proj,
                        up_proj: upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{hp}.up_proj"),
                        )?,
                        down_proj: upload_linear_from_reader(
                            &stream,
                            &mut uploader,
                            &mut reader,
                            &format!("{hp}.down_proj"),
                        )?,
                        attention,
                    }),
                    hc_inter_dim,
                )
            } else {
                (None, 1)
            };
        uploader.flush()?;
        drop(uploader);
        stream.synchronize()?;
        reader.evict_all_shard_files();

        Self::finish_init(
            engine,
            stream,
            &cfg,
            kernels,
            bundle_spec,
            shares_engine_kernels,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            hc_inter,
            target_kv_bufs,
            init_kv_rows,
        )
    }

    /// Uploads `weights` onto `engine`'s CUDA device, sharing `engine.kernels` whenever all
    /// required expert formats are already compiled.
    pub fn new(engine: &Dsv41CudaEngine, weights: &Dfly2Weights) -> Result<Self> {
        let cfg = &weights.config;
        let stream = Arc::clone(engine.gpu().stream());
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41CudaDfly2 requires embed and GPU head on target engine"
        );
        ensure!(
            cfg.block_size >= 2,
            "DFly-2 block_size ({}) must be >= 2",
            cfg.block_size
        );

        let eng_kernels = engine.kernels();
        let need_compile = weights.layers.iter().any(|l| {
            !eng_kernels.supports_expert(&l.ffn.experts_w1)
                || !eng_kernels.supports_expert(&l.ffn.experts_w2)
                || !eng_kernels.supports_expert(&l.ffn.experts_w3)
        });
        let (kernels, bundle_spec, shares_engine_kernels) = if need_compile {
            let mut has_bf16 = false;
            let mut has_absvq = false;
            let mut has_mxfp4 = false;
            let mut has_nvfp4 = false;
            for l in &weights.layers {
                for ew in [&l.ffn.experts_w1, &l.ffn.experts_w2, &l.ffn.experts_w3] {
                    match ew {
                        Dsv41ExpertWeight::Bf16 { .. } => has_bf16 = true,
                        Dsv41ExpertWeight::AbsVq4d256 { .. }
                        | Dsv41ExpertWeight::AbsVq4096 { .. } => has_absvq = true,
                        Dsv41ExpertWeight::Mxfp4 { .. } => has_mxfp4 = true,
                        Dsv41ExpertWeight::Nvfp4 { .. } => has_nvfp4 = true,
                    }
                }
            }
            let mut spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4);
            if has_bf16 && (has_absvq || has_mxfp4 || has_nvfp4) {
                spec.moe = CanonicalMoeKind::All;
            }
            let k = Arc::new(Dsv41CudaKernels::compile_and_load(engine.gpu(), &spec)?);
            (k, spec, false)
        } else {
            (eng_kernels, engine.bundle_spec.clone(), true)
        };

        let mtp_fusion = weights
            .mtp_fusion
            .as_ref()
            .map(|mf| Self::upload_mtp_fusion(&stream, mf))
            .transpose()?;

        let init_kv_rows = engine.config().sliding_window + cfg.index_topk + cfg.block_size + 8;
        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut target_kv_bufs = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            layers.push(Self::upload_draft_layer(&stream, cfg, lw)?);
            target_kv_bufs.push(stream.alloc_zeros::<u16>(init_kv_rows * cfg.head_dim)?);
        }

        let final_norm = stream.clone_htod(&f32_slice_to_bf16_bits(&weights.final_norm))?;
        let hc_inter = weights
            .hidden_correction
            .as_ref()
            .map_or(1, |h| h.gate_proj.out_dim());
        let hidden_correction = weights
            .hidden_correction
            .as_ref()
            .map(|hc_mod| Self::upload_hidden_correction(&stream, cfg, hc_mod))
            .transpose()?;

        Self::finish_init(
            engine,
            stream,
            cfg,
            kernels,
            bundle_spec,
            shares_engine_kernels,
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            hc_inter,
            target_kv_bufs,
            init_kv_rows,
        )
    }

    fn upload_mtp_fusion(
        stream: &Arc<CudaStream>,
        mf: &crate::dsv41::dfly2::Dfly2MtpFusionWeights,
    ) -> Result<GpuDfly2MtpFusionWeights> {
        let mode = match mf.mode.as_str() {
            "slot0" => 0,
            "slot1" => 1,
            "broadcast" => 2,
            _ => 3,
        };
        Ok(GpuDfly2MtpFusionWeights {
            mode,
            enorm: stream.clone_htod(&f32_slice_to_bf16_bits(&mf.enorm))?,
            hnorm: stream.clone_htod(&f32_slice_to_bf16_bits(&mf.hnorm))?,
            eh_proj: GpuLinearWeight::upload(stream, &mf.eh_proj)?,
            gate: stream.clone_htod(&mf.gate)?,
            mask_gate: mf
                .mask_gate
                .as_ref()
                .map(|mg| stream.clone_htod(mg))
                .transpose()?,
        })
    }

    fn upload_draft_layer(
        stream: &Arc<CudaStream>,
        cfg: &Dfly2Config,
        lw: &crate::dsv41::dfly2::Dfly2LayerWeights,
    ) -> Result<GpuDsparkLayerWeights> {
        Ok(GpuDsparkLayerWeights {
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: GpuLinearWeight::upload(stream, &lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups: upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
            wo_b: GpuLinearWeight::upload(stream, &lw.attn.wo_b)?,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            ffn: GpuMoeWeights::upload(stream, &lw.ffn)?,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, cfg.hc_mult, cfg.hidden_size)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, cfg.hc_mult, cfg.hidden_size)?,
        })
    }

    fn upload_hidden_correction(
        stream: &Arc<CudaStream>,
        cfg: &Dfly2Config,
        hc_mod: &crate::dsv41::dfly2::Dfly2HiddenCorrectionWeights,
    ) -> Result<GpuDfly2HiddenCorrectionWeights> {
        let attention = if let Some(ref ac) = hc_mod.attention {
            Some(GpuDfly2AttentiveCorrectionWeights {
                cfg: ac.cfg.clone(),
                q_in: GpuLinearWeight::upload(stream, &ac.q_in)?,
                q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&ac.q_norm))?,
                wq_b: GpuLinearWeight::upload(stream, &ac.wq_b)?,
                attn_sink: stream.clone_htod(&ac.attn_sink)?,
                wo_a_groups: upload_wo_a_groups(stream, &ac.wo_a, cfg.o_groups, cfg.o_lora_rank)?,
                wo_b: GpuLinearWeight::upload(stream, &ac.wo_b)?,
                kv_in: ac
                    .kv_in
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                kv_norm: ac
                    .kv_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
                block_sink: ac
                    .block_sink
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
                block_rel_bias: ac
                    .block_rel_bias
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
                block_gate: ac
                    .block_gate
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                block_gate_bias: ac
                    .block_gate_bias
                    .as_ref()
                    .map(|v| stream.clone_htod(v))
                    .transpose()?,
            })
        } else {
            None
        };
        Ok(GpuDfly2HiddenCorrectionWeights {
            hidden_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&hc_mod.hidden_norm))?,
            embed_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&hc_mod.embed_norm))?,
            gate_proj: GpuLinearWeight::upload(stream, &hc_mod.gate_proj)?,
            up_proj: GpuLinearWeight::upload(stream, &hc_mod.up_proj)?,
            down_proj: GpuLinearWeight::upload(stream, &hc_mod.down_proj)?,
            attention,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "shared DFly-2 GPU finalizer")]
    fn finish_init(
        engine: &Dsv41CudaEngine,
        stream: Arc<CudaStream>,
        cfg: &Dfly2Config,
        kernels: Arc<Dsv41CudaKernels>,
        bundle_spec: CanonicalBundleSpec,
        shares_engine_kernels: bool,
        mtp_fusion: Option<GpuDfly2MtpFusionWeights>,
        layers: Vec<GpuDsparkLayerWeights>,
        final_norm: CudaSlice<u16>,
        hidden_correction: Option<GpuDfly2HiddenCorrectionWeights>,
        hc_inter: usize,
        target_kv_bufs: Vec<CudaSlice<u16>>,
        init_kv_rows: usize,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let bsz = cfg.block_size;
        let n_draft = bsz - 1;
        let inter = cfg.moe_intermediate_size;
        let mix_hc = (2 + hc) * hc;
        let vocab = cfg.vocab_size;
        let group_in = (nh / cfg.o_groups) * hd;

        let r = cfg.rope;
        let inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            r.theta,
            r.original_seq_len,
            r.factor,
            r.beta_fast,
            r.beta_slow,
        );
        let init_rope = engine.config().max_position_embeddings.clamp(256, 4096);
        let rope = RopeTableGpu::new(&stream, inv_freq, init_rope)?;
        let ones_hc_dim = stream.clone_htod(&vec![bf16::ONE.to_bits(); hc * d])?;

        Ok(Self {
            arch_caps: engine.gpu().arch_caps(),
            bundle_spec,
            shares_engine_kernels,
            config: cfg.clone(),
            kernels,
            rope: Mutex::new(rope),
            mtp_fusion,
            layers,
            final_norm,
            hidden_correction,
            ones_hc_dim,
            tok_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            pos_ids_gpu: stream.alloc_zeros::<u32>(bsz)?,
            draft_hidden_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            eh_cat_gpu: stream.alloc_zeros::<u16>(2 * d)?,
            eh_fused_gpu: stream.alloc_zeros::<u16>(d)?,
            h_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_alt_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            h_normed_gpu: stream.alloc_zeros::<u16>(bsz * hc * d)?,
            collapsed_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            mixes_bf16_gpu: stream.alloc_zeros::<u16>(bsz * mix_hc)?,
            mixes_f32_gpu: stream.alloc_zeros::<f32>(bsz * mix_hc)?,
            attn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            attn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            ffn_pre_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(bsz * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(bsz * hc * hc)?,
            norm_tmp_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            sub_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            qr_raw_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            qr_gpu: stream.alloc_zeros::<u16>(bsz * cfg.q_lora_rank)?,
            q_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            draft_kv_raw_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            draft_latents_gpu: stream.alloc_zeros::<u16>(bsz * hd)?,
            attn_o_gpu: stream.alloc_zeros::<u16>(bsz * nh * hd)?,
            wo_proj_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_groups * cfg.o_lora_rank)?,
            wo_g_in_gpu: stream.alloc_zeros::<u16>(bsz * group_in)?,
            wo_g_out_gpu: stream.alloc_zeros::<u16>(bsz * cfg.o_lora_rank)?,
            target_kv_bufs,
            idxs_gpu: stream.alloc_zeros::<i32>(bsz * init_kv_rows)?,
            router_logits_bf16: stream.alloc_zeros::<u16>(bsz * cfg.n_routed_experts.max(1))?,
            router_logits_f32: stream.alloc_zeros::<f32>(bsz * cfg.n_routed_experts.max(1))?,
            topk_ids_gpu: stream.alloc_zeros::<u32>(bsz * cfg.num_experts_per_tok.max(1))?,
            topk_weights_gpu: stream.alloc_zeros::<f32>(bsz * cfg.num_experts_per_tok.max(1))?,
            csr: GpuMoeCsrScratch::new(&stream, bsz, cfg.num_experts_per_tok.max(1), d, inter)?,
            expert_hidden_gpu: stream
                .alloc_zeros::<u16>(bsz * cfg.num_experts_per_tok.max(1) * inter)?,
            sh_gate_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_up_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_act_gpu: stream.alloc_zeros::<u16>(bsz * inter)?,
            sh_out_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            hidden_final_gpu: stream.alloc_zeros::<u16>(bsz * d)?,
            hc_prev_embed_gpu: stream.alloc_zeros::<u16>(d)?,
            hc_inputs_gpu: stream.alloc_zeros::<u16>(2 * d)?,
            hc_gate_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_up_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_act_gpu: stream.alloc_zeros::<u16>(hc_inter)?,
            hc_delta_gpu: stream.alloc_zeros::<u16>(d)?,
            h_corr_gpu: stream.alloc_zeros::<u16>(d)?,
            ac_qr_raw_gpu: stream.alloc_zeros::<u16>(cfg.q_lora_rank)?,
            ac_qr_gpu: stream.alloc_zeros::<u16>(cfg.q_lora_rank)?,
            ac_q_gpu: stream.alloc_zeros::<u16>(nh * hd)?,
            ac_bk_raw_gpu: stream.alloc_zeros::<u16>(hd)?,
            ac_block_keys_gpu: stream.alloc_zeros::<u16>(n_draft * hd)?,
            ac_read_gpu: stream.alloc_zeros::<u16>(nh * hd)?,
            ac_gate_lin_gpu: stream.alloc_zeros::<u16>(nh)?,
            ac_wo_proj_gpu: stream.alloc_zeros::<u16>(cfg.o_groups * cfg.o_lora_rank)?,
            ac_out_gpu: stream.alloc_zeros::<u16>(d)?,
            slot_logits_bf16_gpu: stream.alloc_zeros::<u16>(vocab)?,
            slot_logits_f32_gpu: stream.alloc_zeros::<f32>(vocab)?,
            draft_toks_gpu: stream.alloc_zeros::<u32>(bsz)?,
            stream,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Dfly2Config {
        &self.config
    }

    /// Hot-reloads DFly-2's Laminar CUDA kernels via `cuModuleLoadData` while keeping 100% of
    /// DFly-2 GPU weights resident.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.stream.synchronize()?;
        let existing_glue = Arc::clone(&self.kernels.glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.stream.context(),
            &self.arch_caps,
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        let _old = std::mem::replace(&mut self.kernels, Arc::new(new_kernels));
        Ok(())
    }

    fn rebind_kernels(&mut self, kernels: Arc<Dsv41CudaKernels>) {
        self.kernels = kernels;
    }

    /// Total GPU VRAM bytes occupied by DFly-2 weights, target-KV staging buffers, and scratch.
    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        let weights = self
            .mtp_fusion
            .as_ref()
            .map_or(0, GpuDfly2MtpFusionWeights::gpu_bytes)
            + self
                .layers
                .iter()
                .map(GpuDsparkLayerWeights::gpu_bytes)
                .sum::<u64>()
            + ((self.final_norm.len() + self.ones_hc_dim.len()) * size_of::<u16>()) as u64
            + self
                .hidden_correction
                .as_ref()
                .map_or(0, GpuDfly2HiddenCorrectionWeights::gpu_bytes)
            + self.rope.lock().expect("dfly2 rope lock").gpu_bytes();
        let kv_stage: u64 = self
            .target_kv_bufs
            .iter()
            .map(|b| (b.len() * size_of::<u16>()) as u64)
            .sum();
        let scratch_u16 = ((self.draft_hidden_gpu.len()
            + self.eh_cat_gpu.len()
            + self.eh_fused_gpu.len()
            + self.h_gpu.len()
            + self.h_alt_gpu.len()
            + self.h_normed_gpu.len()
            + self.collapsed_gpu.len()
            + self.mixes_bf16_gpu.len()
            + self.norm_tmp_gpu.len()
            + self.x_in_gpu.len()
            + self.sub_out_gpu.len()
            + self.qr_raw_gpu.len()
            + self.qr_gpu.len()
            + self.q_gpu.len()
            + self.draft_kv_raw_gpu.len()
            + self.draft_latents_gpu.len()
            + self.attn_o_gpu.len()
            + self.wo_proj_gpu.len()
            + self.wo_g_in_gpu.len()
            + self.wo_g_out_gpu.len()
            + self.router_logits_bf16.len()
            + self.expert_hidden_gpu.len()
            + self.sh_gate_gpu.len()
            + self.sh_up_gpu.len()
            + self.sh_act_gpu.len()
            + self.sh_out_gpu.len()
            + self.hidden_final_gpu.len()
            + self.hc_prev_embed_gpu.len()
            + self.hc_inputs_gpu.len()
            + self.hc_gate_gpu.len()
            + self.hc_up_gpu.len()
            + self.hc_act_gpu.len()
            + self.hc_delta_gpu.len()
            + self.h_corr_gpu.len()
            + self.ac_qr_raw_gpu.len()
            + self.ac_qr_gpu.len()
            + self.ac_q_gpu.len()
            + self.ac_bk_raw_gpu.len()
            + self.ac_block_keys_gpu.len()
            + self.ac_read_gpu.len()
            + self.ac_gate_lin_gpu.len()
            + self.ac_wo_proj_gpu.len()
            + self.ac_out_gpu.len()
            + self.slot_logits_bf16_gpu.len())
            * size_of::<u16>()) as u64;
        let scratch_u32 = ((self.tok_ids_gpu.len()
            + self.pos_ids_gpu.len()
            + self.mixes_f32_gpu.len()
            + self.attn_pre_gpu.len()
            + self.attn_post_gpu.len()
            + self.attn_comb_gpu.len()
            + self.ffn_pre_gpu.len()
            + self.ffn_post_gpu.len()
            + self.ffn_comb_gpu.len()
            + self.idxs_gpu.len()
            + self.router_logits_f32.len()
            + self.topk_ids_gpu.len()
            + self.topk_weights_gpu.len()
            + self.slot_logits_f32_gpu.len()
            + self.draft_toks_gpu.len())
            * size_of::<u32>()) as u64;
        weights + kv_stage + scratch_u16 + scratch_u32 + self.csr.gpu_bytes()
    }

    /// Runs one full DFly-2 draft round 100% on GPU, reading `target_state`'s already-resident
    /// `window_kv_gpu`, `compress_kv_gpu`, `dfly2_last_topk_idxs_gpu`, and `last_final_norm_gpu`
    /// directly on GPU (**0 bytes** target KV download to host!).
    ///
    /// When `temperature <= 0.0` (greedy), runs `laminar_argmax_f32` per slot directly on GPU
    /// with ZERO host sync between slots and downloads ONLY `(block_size - 1) * 4` bytes!
    #[expect(
        clippy::too_many_lines,
        reason = "100% GPU-resident DFly-2 forward: GPU target KV gather -> mtp_fusion -> draft layers -> final_norm -> hidden_correction + gated attentive_correction -> GPU argmax"
    )]
    pub fn draft_block_gpu(
        &mut self,
        engine: &Dsv41CudaEngine,
        target_state: &Dsv41CudaState,
        anchor_tok: u32,
        anchor_pos: usize,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dfly2DraftOutput> {
        let cfg = &self.config;
        let t_cfg = engine.config();
        let stream = &self.stream;
        let kernels = &self.kernels;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let hc = cfg.hc_mult;
        let bsz = cfg.block_size;
        let n_draft = bsz - 1;
        let inter = cfg.moe_intermediate_size;
        let vocab = cfg.vocab_size;
        let scale = 1.0 / (hd as f32).sqrt();

        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDfly2 requires embed"))?;
        let head_gpu = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41CudaDfly2 requires GPU head"))?;

        ensure!(
            cfg.target_kv_layers.len() == self.layers.len()
                && cfg.target_index_layers.len() == self.layers.len(),
            "DFly-2 target_kv_layers / target_index_layers len mismatch"
        );

        self.rope
            .lock()
            .expect("dfly2 rope lock")
            .ensure_len(stream, anchor_pos + bsz + 2)?;
        let (cos_ptr, sin_ptr) = {
            let guard = self.rope.lock().expect("dfly2 rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        // 0. Gather each target layer's `[ordered_win_kv, selected_compress_kv]` 100% on GPU
        //    (supporting both BF16 and packed NVFP4 target `compress_kv` with 0 host syncs!).
        //    Stores `(win_len, n_comp_slots, comp_len, topk_i32_ptr)` per draft layer.
        let mut target_kv_meta: Vec<(usize, usize, usize, u64)> =
            Vec::with_capacity(self.layers.len());
        for (l_idx, (&kv_layer, &idx_layer)) in cfg
            .target_kv_layers
            .iter()
            .zip(&cfg.target_index_layers)
            .enumerate()
        {
            ensure!(
                kv_layer >= target_state.stage_start && kv_layer < target_state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                target_state.stage_start,
                target_state.stage_end
            );
            let local_kv = kv_layer - target_state.stage_start;
            let ls = &target_state.layers[local_kv];
            let win_len = target_state.seq_len.min(ls.window_size);

            let (comp_src_opt, n_comp, comp_len, topk_ptr) = if let Some(kv_src_id) =
                t_cfg.kv_source_for_layer(kv_layer)
                && let Some((idx_buf, n_idx)) =
                    target_state.dfly2_last_topk_idxs_gpu.get(&idx_layer)
                && *n_idx > 0
            {
                let src_local = kv_src_id - target_state.stage_start;
                let src_ls = &target_state.layers[src_local];
                if src_ls.compress_len > 0 {
                    let ptr = idx_buf.device_ptr(stream).0;
                    (Some((src_ls, ptr)), *n_idx, src_ls.compress_len, ptr)
                } else {
                    (None, 0, 0, 0u64)
                }
            } else {
                (None, 0, 0, 0u64)
            };

            let nk = win_len + n_comp;
            let needed_rows = nk + bsz;
            if needed_rows * hd > self.target_kv_bufs[l_idx].len() {
                let next = (needed_rows * hd).next_power_of_two();
                self.target_kv_bufs[l_idx] = stream.alloc_zeros::<u16>(next)?;
            }
            kernels.launch_copy_swa_ring_ordered_bf16(
                stream,
                ls.window_kv_gpu.device_ptr(stream).0,
                self.target_kv_bufs[l_idx].device_ptr(stream).0,
                target_state.seq_len,
                ls.window_size,
                hd,
            )?;
            if let Some((src_ls, idx_ptr)) = comp_src_opt {
                if src_ls.kv_nvfp4 {
                    kernels.launch_gather_dequant_nvfp4_i32_bf16(
                        stream,
                        src_ls.compress_kv_q_gpu.device_ptr(stream).0,
                        src_ls.compress_kv_s_gpu.device_ptr(stream).0,
                        idx_ptr,
                        self.target_kv_bufs[l_idx].device_ptr(stream).0,
                        n_comp,
                        hd,
                        win_len,
                        comp_len,
                    )?;
                } else {
                    kernels.launch_gather_rows_i32_bf16(
                        stream,
                        src_ls.compress_kv_gpu.device_ptr(stream).0,
                        idx_ptr,
                        self.target_kv_bufs[l_idx].device_ptr(stream).0,
                        n_comp,
                        hd,
                        win_len,
                        comp_len,
                    )?;
                }
            }
            target_kv_meta.push((win_len, n_comp, comp_len, topk_ptr));
        }

        // 1. Embed `[anchor_tok, mask, mask, ...]` -> `draft_hidden` (`[bsz, d]`).
        let mut tok_ids_h = vec![cfg.mask_token_id; bsz];
        tok_ids_h[0] = anchor_tok;
        embed.gather_expand_to_gpu(
            kernels,
            stream,
            &tok_ids_h,
            &mut self.tok_ids_gpu,
            None,
            &mut self.draft_hidden_gpu,
            1,
            d,
        )?;

        // 2. Apply MTPFusion using `target_state.last_final_norm_gpu` (100% GPU!).
        if let Some(ref mf) = self.mtp_fusion {
            let eh_cat_ptr = self.eh_cat_gpu.device_ptr(stream).0;
            kernels.launch_rmsnorm(
                stream,
                self.draft_hidden_gpu.device_ptr(stream).0,
                mf.enorm.device_ptr(stream).0,
                eh_cat_ptr,
                cfg.rms_norm_eps,
                d,
                1,
            )?;
            kernels.launch_rmsnorm(
                stream,
                target_state.last_final_norm_gpu.device_ptr(stream).0,
                mf.hnorm.device_ptr(stream).0,
                eh_cat_ptr + (d * size_of::<u16>()) as u64,
                cfg.rms_norm_eps,
                d,
                1,
            )?;
            kernels.launch_linear(
                stream,
                &mf.eh_proj,
                eh_cat_ptr,
                self.eh_fused_gpu.device_ptr(stream).0,
                1,
            )?;
            let mg_ptr = mf
                .mask_gate
                .as_ref()
                .map_or(0u64, |mg| mg.device_ptr(stream).0);
            kernels.launch_dfly2_mtp_fusion(
                stream,
                self.draft_hidden_gpu.device_ptr(stream).0,
                self.eh_fused_gpu.device_ptr(stream).0,
                mf.gate.device_ptr(stream).0,
                mg_ptr,
                bsz,
                d,
                mf.mode,
            )?;
        }

        // 3. Expand `draft_hidden` -> `h` (`[bsz, hc, d]`), copy `draft_hidden` -> `collapsed`.
        kernels.launch_expand_hc_bf16(
            stream,
            self.draft_hidden_gpu.device_ptr(stream).0,
            self.h_gpu.device_ptr(stream).0,
            bsz,
            hc,
            d,
        )?;
        stream.memcpy_dtod(
            &self.draft_hidden_gpu.slice(0..bsz * d),
            &mut self.collapsed_gpu.slice_mut(0..bsz * d),
        )?;

        let pos_ids_h: Vec<u32> = (0..bsz).map(|s| (anchor_pos + s) as u32).collect();
        stream.memcpy_htod(&pos_ids_h, &mut self.pos_ids_gpu.slice_mut(0..bsz))?;

        // 4. Draft transformer stack (`mHC + DSV41DraftAttention + MoE`) 100% on GPU.
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (win_len, n_comp, comp_len, topk_ptr) = target_kv_meta[l_idx];
            let nk = win_len + n_comp;
            let total_kv = nk + bsz;

            kernels.run_hc_mixes_gpu(
                stream,
                &self.ones_hc_dim,
                &self.h_gpu,
                &layer.hc_attn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                &self.attn_pre_gpu,
                &self.attn_post_gpu,
                &self.attn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.collapsed_gpu.device_ptr(stream).0,
                layer.attn_norm.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                bsz,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_a,
                self.x_in_gpu.device_ptr(stream).0,
                self.qr_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.qr_raw_gpu.device_ptr(stream).0,
                layer.q_norm.device_ptr(stream).0,
                self.qr_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                qr_dim,
                bsz,
            )?;
            kernels.launch_linear(
                stream,
                &layer.wq_b,
                self.qr_gpu.device_ptr(stream).0,
                self.q_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.q_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.pos_ids_gpu.device_ptr(stream).0,
                bsz,
                nh,
                hd,
                rope_dim,
                false,
            )?;

            kernels.launch_linear(
                stream,
                &layer.wkv,
                self.x_in_gpu.device_ptr(stream).0,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                bsz,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.draft_kv_raw_gpu.device_ptr(stream).0,
                layer.kv_norm.device_ptr(stream).0,
                self.draft_latents_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                hd,
                bsz,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.draft_latents_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.pos_ids_gpu.device_ptr(stream).0,
                bsz,
                1,
                hd,
                rope_dim,
                false,
            )?;

            // Append `draft_latents` right after target KV context in `target_kv_bufs[l_idx]`.
            stream.memcpy_dtod(
                &self.draft_latents_gpu.slice(0..bsz * hd),
                &mut self.target_kv_bufs[l_idx].slice_mut(nk * hd..total_kv * hd),
            )?;
            if bsz * total_kv > self.idxs_gpu.len() {
                let next = (bsz * total_kv).next_power_of_two();
                self.idxs_gpu = stream.alloc_zeros::<i32>(next)?;
            }
            let extra_base_valid = if cfg.causal_block { 1 } else { bsz };
            kernels.launch_build_dfly2_kv_idxs_i32(
                stream,
                topk_ptr,
                self.idxs_gpu.device_ptr(stream).0,
                bsz,
                win_len,
                n_comp,
                comp_len,
                extra_base_valid,
                bsz,
                cfg.causal_block,
            )?;
            kernels.launch_sparse_kv_attn_sink(
                stream,
                self.q_gpu.device_ptr(stream).0,
                self.target_kv_bufs[l_idx].device_ptr(stream).0,
                self.idxs_gpu.device_ptr(stream).0,
                layer.attn_sink.device_ptr(stream).0,
                self.attn_o_gpu.device_ptr(stream).0,
                bsz,
                nh,
                hd,
                total_kv,
                total_kv,
                scale,
            )?;
            kernels.launch_rope_partial(
                stream,
                self.attn_o_gpu.device_ptr(stream).0,
                cos_ptr,
                sin_ptr,
                self.pos_ids_gpu.device_ptr(stream).0,
                bsz,
                nh,
                hd,
                rope_dim,
                true,
            )?;
            kernels.run_grouped_wo_gpu(
                stream,
                &layer.wo_a_groups,
                &layer.wo_b,
                &self.attn_o_gpu,
                &self.wo_proj_gpu,
                &self.wo_g_in_gpu,
                &self.wo_g_out_gpu,
                &self.sub_out_gpu,
                bsz,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.attn_post_gpu.device_ptr(stream).0,
                self.attn_comb_gpu.device_ptr(stream).0,
                self.h_alt_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);

            // FFN/MoE sub-block.
            kernels.run_hc_mixes_gpu(
                stream,
                &self.ones_hc_dim,
                &self.h_gpu,
                &layer.hc_ffn,
                &self.h_normed_gpu,
                &self.mixes_bf16_gpu,
                &self.mixes_f32_gpu,
                &self.ffn_pre_gpu,
                &self.ffn_post_gpu,
                &self.ffn_comb_gpu,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            )?;
            kernels.launch_mhc_pre(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.attn_pre_gpu.device_ptr(stream).0,
                self.norm_tmp_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            kernels.launch_rmsnorm(
                stream,
                self.norm_tmp_gpu.device_ptr(stream).0,
                layer.ffn_norm.device_ptr(stream).0,
                self.x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                bsz,
            )?;
            kernels.run_moe_gpu(
                stream,
                &layer.ffn,
                &engine.absvq_4d256_cb,
                &engine.absvq_4096_cb,
                &self.x_in_gpu,
                &self.router_logits_bf16,
                &self.router_logits_f32,
                &self.topk_ids_gpu,
                &self.topk_weights_gpu,
                &self.csr,
                &self.expert_hidden_gpu,
                &self.sh_gate_gpu,
                &self.sh_up_gpu,
                &self.sh_act_gpu,
                &self.sh_out_gpu,
                &self.sub_out_gpu,
                bsz,
                d,
                inter,
                cfg.num_experts_per_tok,
                cfg.scoring_func,
                1.0,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
                cfg.swiglu_limit,
            )?;
            kernels.launch_mhc_post(
                stream,
                self.h_gpu.device_ptr(stream).0,
                self.sub_out_gpu.device_ptr(stream).0,
                self.ffn_post_gpu.device_ptr(stream).0,
                self.ffn_comb_gpu.device_ptr(stream).0,
                self.h_alt_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            kernels.launch_mhc_pre(
                stream,
                self.h_alt_gpu.device_ptr(stream).0,
                self.ffn_pre_gpu.device_ptr(stream).0,
                self.collapsed_gpu.device_ptr(stream).0,
                bsz,
                hc,
                d,
            )?;
            std::mem::swap(&mut self.h_gpu, &mut self.h_alt_gpu);
        }

        // 5. Final RMSNorm -> `hidden_final_gpu` (`[bsz, d]`).
        kernels.launch_rmsnorm(
            stream,
            self.collapsed_gpu.device_ptr(stream).0,
            self.final_norm.device_ptr(stream).0,
            self.hidden_final_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            bsz,
        )?;

        // 6. Slot-by-slot `hidden_correction` + gated `attentive_correction` + shared GPU `head`
        //    + `laminar_argmax_f32` (ZERO host sync between slots in greedy mode!).
        stream.memcpy_htod(&[anchor_tok], &mut self.draft_toks_gpu.slice_mut(0..1))?;
        let draft_toks_base = self.draft_toks_gpu.device_ptr(stream).0;
        let pos_ids_base = self.pos_ids_gpu.device_ptr(stream).0;
        let hidden_final_base = self.hidden_final_gpu.device_ptr(stream).0;
        let sampling = SamplingParams {
            temperature,
            ..SamplingParams::default()
        };
        let mut stoch_tokens = Vec::new();
        let mut stoch_logits = Vec::new();
        if temperature > 0.0 {
            stoch_tokens.reserve(n_draft);
            stoch_logits.reserve(n_draft);
        }

        for s in 0..n_draft {
            let slot_pos_ptr = pos_ids_base + ((s + 1) * size_of::<u32>()) as u64;
            let prev_tok_ptr = draft_toks_base + (s * size_of::<u32>()) as u64;
            let next_tok_ptr = draft_toks_base + ((s + 1) * size_of::<u32>()) as u64;
            let base_h_ptr = hidden_final_base + ((s + 1) * d * size_of::<u16>()) as u64;

            stream.memcpy_dtod(
                &self.hidden_final_gpu.slice((s + 1) * d..(s + 2) * d),
                &mut self.h_corr_gpu.slice_mut(0..d),
            )?;

            if let Some(ref hc_mod) = self.hidden_correction {
                let known_prev_tok = if s == 0 {
                    Some(anchor_tok)
                } else if temperature > 0.0 {
                    stoch_tokens.get(s - 1).copied()
                } else {
                    None
                };
                embed.gather_single_row_to_gpu(
                    kernels,
                    stream,
                    known_prev_tok,
                    &self.draft_toks_gpu.slice(s..=s),
                    prev_tok_ptr,
                    &mut self.hc_prev_embed_gpu,
                    d,
                )?;
                let hc_inputs_ptr = self.hc_inputs_gpu.device_ptr(stream).0;
                kernels.launch_rmsnorm(
                    stream,
                    base_h_ptr,
                    hc_mod.hidden_norm.device_ptr(stream).0,
                    hc_inputs_ptr,
                    cfg.rms_norm_eps,
                    d,
                    1,
                )?;
                kernels.launch_rmsnorm(
                    stream,
                    self.hc_prev_embed_gpu.device_ptr(stream).0,
                    hc_mod.embed_norm.device_ptr(stream).0,
                    hc_inputs_ptr + (d * size_of::<u16>()) as u64,
                    cfg.rms_norm_eps,
                    d,
                    1,
                )?;
                let hc_inter = hc_mod.gate_proj.out_dim();
                kernels.launch_linear(
                    stream,
                    &hc_mod.gate_proj,
                    hc_inputs_ptr,
                    self.hc_gate_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_linear(
                    stream,
                    &hc_mod.up_proj,
                    hc_inputs_ptr,
                    self.hc_up_gpu.device_ptr(stream).0,
                    1,
                )?;
                kernels.launch_swiglu(
                    stream,
                    self.hc_gate_gpu.device_ptr(stream).0,
                    self.hc_up_gpu.device_ptr(stream).0,
                    self.hc_act_gpu.device_ptr(stream).0,
                    hc_inter,
                )?;
                kernels.launch_linear(
                    stream,
                    &hc_mod.down_proj,
                    self.hc_act_gpu.device_ptr(stream).0,
                    self.hc_delta_gpu.device_ptr(stream).0,
                    1,
                )?;

                if let Some(ref ac) = hc_mod.attention {
                    let src_idx = if ac.cfg.source_layer < 0 {
                        (self.layers.len().cast_signed() + ac.cfg.source_layer).cast_unsigned()
                    } else {
                        ac.cfg.source_layer.cast_unsigned()
                    };
                    let (src_win, src_n_comp, src_comp_len, src_topk_ptr) = target_kv_meta[src_idx];
                    let src_nk = src_win + src_n_comp;

                    kernels.launch_linear(
                        stream,
                        &ac.q_in,
                        hc_inputs_ptr,
                        self.ac_qr_raw_gpu.device_ptr(stream).0,
                        1,
                    )?;
                    kernels.launch_rmsnorm(
                        stream,
                        self.ac_qr_raw_gpu.device_ptr(stream).0,
                        ac.q_norm.device_ptr(stream).0,
                        self.ac_qr_gpu.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        qr_dim,
                        1,
                    )?;
                    kernels.launch_linear(
                        stream,
                        &ac.wq_b,
                        self.ac_qr_gpu.device_ptr(stream).0,
                        self.ac_q_gpu.device_ptr(stream).0,
                        1,
                    )?;
                    kernels.launch_rope_partial(
                        stream,
                        self.ac_q_gpu.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        slot_pos_ptr,
                        1,
                        nh,
                        hd,
                        rope_dim,
                        false,
                    )?;

                    let gated = ac.cfg.block_keys && ac.cfg.block_mode == "gated";
                    if ac.cfg.block_keys {
                        let kv_in = ac.kv_in.as_ref().expect("kv_in");
                        let kv_norm = ac.kv_norm.as_ref().expect("kv_norm");
                        let bk_dst_ptr = self.ac_block_keys_gpu.device_ptr(stream).0
                            + (s * hd * size_of::<u16>()) as u64;
                        // Both `"hidden_embed"` (`2*d`) and `"hidden"` (`d`) start at `hc_inputs_ptr`!
                        kernels.launch_linear(
                            stream,
                            kv_in,
                            hc_inputs_ptr,
                            self.ac_bk_raw_gpu.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_rmsnorm(
                            stream,
                            self.ac_bk_raw_gpu.device_ptr(stream).0,
                            kv_norm.device_ptr(stream).0,
                            bk_dst_ptr,
                            cfg.rms_norm_eps,
                            hd,
                            1,
                        )?;
                        kernels.launch_rope_partial(
                            stream,
                            bk_dst_ptr,
                            cos_ptr,
                            sin_ptr,
                            slot_pos_ptr,
                            1,
                            1,
                            hd,
                            rope_dim,
                            false,
                        )?;
                    }

                    // Attend over target KV context (and shared block keys if `!gated`).
                    let ac_extra = if ac.cfg.block_keys && !gated {
                        // Reuse slots `src_nk + s` after draft layers finished (zero extra alloc!).
                        stream.memcpy_dtod(
                            &self.ac_block_keys_gpu.slice(s * hd..(s + 1) * hd),
                            &mut self.target_kv_bufs[src_idx]
                                .slice_mut((src_nk + s) * hd..(src_nk + s + 1) * hd),
                        )?;
                        s + 1
                    } else {
                        0
                    };
                    let ac_kv_len = src_nk + ac_extra;
                    if ac_kv_len > self.idxs_gpu.len() {
                        self.idxs_gpu = stream.alloc_zeros::<i32>(ac_kv_len.next_power_of_two())?;
                    }
                    kernels.launch_build_dfly2_kv_idxs_i32(
                        stream,
                        src_topk_ptr,
                        self.idxs_gpu.device_ptr(stream).0,
                        1,
                        src_win,
                        src_n_comp,
                        src_comp_len,
                        ac_extra,
                        ac_extra,
                        false,
                    )?;
                    kernels.launch_sparse_kv_attn_sink(
                        stream,
                        self.ac_q_gpu.device_ptr(stream).0,
                        self.target_kv_bufs[src_idx].device_ptr(stream).0,
                        self.idxs_gpu.device_ptr(stream).0,
                        ac.attn_sink.device_ptr(stream).0,
                        self.ac_read_gpu.device_ptr(stream).0,
                        1,
                        nh,
                        hd,
                        ac_kv_len,
                        ac_kv_len.max(1),
                        scale,
                    )?;

                    if gated {
                        let block_sink = ac.block_sink.as_ref().expect("block_sink");
                        let rel_bias = ac.block_rel_bias.as_ref().expect("block_rel_bias");
                        let block_gate = ac.block_gate.as_ref().expect("block_gate");
                        let gate_bias = ac.block_gate_bias.as_ref().expect("block_gate_bias");
                        kernels.launch_linear(
                            stream,
                            block_gate,
                            hc_inputs_ptr,
                            self.ac_gate_lin_gpu.device_ptr(stream).0,
                            1,
                        )?;
                        kernels.launch_dfly2_gated_block_attn(
                            stream,
                            self.ac_q_gpu.device_ptr(stream).0,
                            self.ac_block_keys_gpu.device_ptr(stream).0,
                            block_sink.device_ptr(stream).0,
                            rel_bias.device_ptr(stream).0,
                            self.ac_gate_lin_gpu.device_ptr(stream).0,
                            gate_bias.device_ptr(stream).0,
                            self.ac_read_gpu.device_ptr(stream).0,
                            nh,
                            hd,
                            s + 1,
                            s,
                            ac.cfg.max_block_slots,
                            scale,
                        )?;
                    }

                    kernels.launch_rope_partial(
                        stream,
                        self.ac_read_gpu.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        slot_pos_ptr,
                        1,
                        nh,
                        hd,
                        rope_dim,
                        true,
                    )?;
                    kernels.run_grouped_wo_gpu(
                        stream,
                        &ac.wo_a_groups,
                        &ac.wo_b,
                        &self.ac_read_gpu,
                        &self.ac_wo_proj_gpu,
                        &self.wo_g_in_gpu,
                        &self.wo_g_out_gpu,
                        &self.ac_out_gpu,
                        1,
                        nh,
                        hd,
                        cfg.o_groups,
                        cfg.o_lora_rank,
                    )?;
                    kernels.launch_add_inplace(
                        stream,
                        self.hc_delta_gpu.device_ptr(stream).0,
                        self.ac_out_gpu.device_ptr(stream).0,
                        d,
                    )?;
                }

                kernels.launch_add_inplace(
                    stream,
                    self.h_corr_gpu.device_ptr(stream).0,
                    self.hc_delta_gpu.device_ptr(stream).0,
                    d,
                )?;
            }

            // Shared target LM head on GPU (supports both BF16/FP8 and fast row-wise INT8).
            kernels.launch_head_to_f32(
                stream,
                head_gpu,
                self.h_corr_gpu.device_ptr(stream).0,
                self.slot_logits_bf16_gpu.device_ptr(stream).0,
                self.slot_logits_f32_gpu.device_ptr(stream).0,
                1,
            )?;
            if temperature <= 0.0 {
                kernels.launch_argmax_f32(
                    stream,
                    self.slot_logits_f32_gpu.device_ptr(stream).0,
                    next_tok_ptr,
                    1,
                    vocab,
                )?;
            } else {
                let slot_logits = stream.clone_dtoh(&self.slot_logits_f32_gpu.slice(0..vocab))?;
                let tok = sample_logits_host(&slot_logits, &sampling, rng);
                stream.memcpy_htod(&[tok], &mut self.draft_toks_gpu.slice_mut(s + 1..s + 2))?;
                stoch_tokens.push(tok);
                stoch_logits.push(slot_logits);
            }
        }

        if temperature <= 0.0 {
            // Download ONLY `n_draft * 4` bytes (`20 B` for `block_size = 6`)!
            let tokens = stream.clone_dtoh(&self.draft_toks_gpu.slice(1..bsz))?;
            Ok(Dfly2DraftOutput {
                tokens,
                logits: Vec::new(),
            })
        } else {
            Ok(Dfly2DraftOutput {
                tokens: stoch_tokens,
                logits: stoch_logits,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 8. GPU Speculative Decoding Session (DSpark, DFly-2, DFlash-2, Prompt Lookup)
// ---------------------------------------------------------------------------

enum Dsv41Dfly2Source {
    StreamingDir(PathBuf),
    InMemory(Dfly2Weights),
}

/// Unified CUDA GPU speculative decoding session for DeepSeek-V4.1-Flash supporting Plain,
/// 100% GPU-resident Built-in DSpark, 100% GPU-resident DFly-2, DFlash-2, standalone Prompt
/// Lookup, and Hybrid modes with 100% lossless GPU cache rollback.
///
/// `dspark_gpu` and `dfly2_gpu` share an **exclusive GPU drafter slot**: switching between DSpark
/// and DFly-2 unloads the currently resident drafter and synchronizes/trims CUDA memory before
/// loading the target drafter so a 121 GiB unified-memory host (DGX Spark) never holds both
/// `~8.4 GiB` drafters simultaneously.
pub struct Dsv41CudaSpecSession {
    engine: Arc<Dsv41CudaEngine>,
    state: Dsv41CudaState,
    stage0_client: Option<Dsv41Stage0Client>,
    pipespec_enabled: bool,
    has_pending_pipespec: bool,
    history: Vec<u32>,
    mode: Dsv41SpecMode,
    dspark_gpu: Option<Dsv41CudaDSpark>,
    dfly2_gpu: Option<Result<Dsv41CudaDfly2>>,
    dfly2_source: Option<Dsv41Dfly2Source>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: PromptLookup,
    lookup_burst_max_draft: usize,
    sampling: SamplingParams,
    verify_policy: Dsv41VerifyPolicy,
    rng: u64,
    adaptive_conf_threshold: Option<f32>,
    dspark_next_k: usize,
    anchor_tok: Option<u32>,
    stats: Dsv41SpecStats,
}

impl Dsv41CudaSpecSession {
    /// Creates a new CUDA speculative session in `mode` with default greedy sampling and
    /// [`Dsv41VerifyPolicy::Exact`].
    pub fn new(engine: Arc<Dsv41CudaEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let lookup_enabled = mode.uses_lookup();
        let dspark_gpu = if mode.uses_dspark() {
            let mut dr = Dsv41CudaDSpark::new(&engine)?;
            dr.set_cuda_graph_enabled(state.cuda_graph_enabled());
            Some(dr)
        } else {
            None
        };
        let dspark_next_k = engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        Ok(Self {
            engine,
            state,
            stage0_client: None,
            pipespec_enabled: dsv41_pipespec_env_enabled(),
            has_pending_pipespec: false,
            history: Vec::new(),
            mode,
            dspark_gpu,
            dfly2_gpu: None,
            dfly2_source: None,
            dflash2: None,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT),
            lookup_burst_max_draft: PROMPT_LOOKUP_BURST_MAX_DRAFT,
            sampling: SamplingParams::default(),
            verify_policy: Dsv41VerifyPolicy::Exact,
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            dspark_next_k,
            anchor_tok: None,
            stats: Dsv41SpecStats::default(),
        })
    }

    /// Returns whether CUDA Graph capture & replay is enabled on this session's target state.
    #[must_use]
    pub const fn cuda_graph_enabled(&self) -> bool {
        self.state.cuda_graph_enabled()
    }

    /// Enables or disables CUDA Graph capture & replay on this session's target state and DSpark drafter.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.state.set_cuda_graph_enabled(enabled);
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.set_cuda_graph_enabled(enabled);
        }
    }

    /// Clears all cached CUDA graphs on this session's target state and DSpark drafter.
    pub fn clear_cuda_graphs(&mut self) {
        self.state.clear_cuda_graphs();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.clear_cuda_graphs();
        }
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for this session's target state.
    #[must_use]
    pub const fn cuda_graph_stats(&self) -> Dsv41CudaGraphStats {
        self.state.cuda_graph_stats()
    }

    /// Returns cumulative CUDA Graph capture & replay statistics for the GPU DSpark drafter, if loaded.
    #[must_use]
    pub fn dspark_cuda_graph_stats(&self) -> Option<Dsv41CudaGraphStats> {
        self.dspark_gpu
            .as_ref()
            .map(Dsv41CudaDSpark::cuda_graph_stats)
    }

    fn unload_dspark(&mut self) -> Result<()> {
        if let Some(old) = self.dspark_gpu.take() {
            self.engine.gpu().stream().synchronize()?;
            drop(old);
            self.engine.gpu().stream().synchronize()?;
            let _ = self.engine.gpu().trim_mem_pool();
        }
        Ok(())
    }

    fn unload_dfly2(&mut self) -> Result<()> {
        if let Some(old) = self.dfly2_gpu.take() {
            self.engine.gpu().stream().synchronize()?;
            drop(old);
            self.engine.gpu().stream().synchronize()?;
            let _ = self.engine.gpu().trim_mem_pool();
        }
        Ok(())
    }

    /// Returns `true` if GPU DSpark is currently resident in VRAM.
    #[must_use]
    pub const fn is_dspark_loaded(&self) -> bool {
        self.dspark_gpu.is_some()
    }

    /// Returns `true` if GPU DFly-2 is currently resident in VRAM.
    #[must_use]
    pub fn is_dfly2_loaded(&self) -> bool {
        matches!(self.dfly2_gpu, Some(Ok(_)))
    }

    /// Configured streaming DFly-2 checkpoint directory, if attached via [`Self::with_cuda_dfly2_dir`].
    #[must_use]
    pub fn dfly2_dir(&self) -> Option<&Path> {
        match self.dfly2_source.as_ref() {
            Some(Dsv41Dfly2Source::StreamingDir(p)) => Some(p.as_path()),
            _ => None,
        }
    }

    /// Attaches a remote Stage-0 TCP client ([`Dsv41Stage0Client`]) for 2-host pipeline-parallel
    /// CUDA execution (Host A = Stage 0 `[0..cut)` + NVMe Engram, Host B = local Stage 1 `[cut..N)`
    /// + `lm_head` + GPU `DSpark` / GPU `DFly-2` / `DFlash-2` / `PromptLookup`).
    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let cfg = self.engine.config();
        ensure!(
            info.stage_start == 0 && info.stage_end == self.engine.stage_start(),
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            self.engine.stage_start(),
            self.engine.stage_end()
        );
        ensure!(
            self.engine.stage_end() == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            self.engine.stage_end()
        );
        ensure!(
            info.hc_mult == cfg.hc_mult && info.hidden_size == cfg.hidden_size,
            "remote stage0 geometry (hc_mult={}, hidden_size={}) != local (hc_mult={}, hidden_size={})",
            info.hc_mult,
            info.hidden_size,
            cfg.hc_mult,
            cfg.hidden_size
        );
        self.stage0_client = Some(client);
        Ok(self)
    }

    /// Mutable reference to the attached remote Stage-0 client, if any.
    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.stage0_client.as_mut()
    }

    /// Returns whether asynchronous 2-stage `PipeSpec` pipeline overlap is enabled.
    #[must_use]
    pub const fn pipespec_enabled(&self) -> bool {
        self.pipespec_enabled
    }

    /// Enables or disables asynchronous 2-stage `PipeSpec` pipeline overlap on Remote-PP rounds.
    pub const fn set_pipespec_enabled(&mut self, enabled: bool) {
        self.pipespec_enabled = enabled;
    }

    /// Builder configuring asynchronous 2-stage `PipeSpec` pipeline overlap.
    #[must_use]
    pub const fn with_pipespec(mut self, enabled: bool) -> Self {
        self.pipespec_enabled = enabled;
        self
    }

    /// Attaches a DFly-2 drafter, uploading it onto the GPU immediately only when the active mode
    /// uses DFly-2 (otherwise keeping the exclusive GPU drafter slot free until `set_mode`).
    #[must_use]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "preserves Dsv41SpecSession::with_dfly2 ergonomic builder signature"
    )]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        self.dfly2_source = Some(Dsv41Dfly2Source::InMemory(drafter.weights().clone()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            let _ = self.unload_dspark();
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Dsv41CudaDfly2::new(&self.engine, drafter.weights()));
        }
        self
    }

    /// Fallible alternative to [`Self::with_dfly2`], uploading `weights` immediately only when
    /// the active mode uses DFly-2 so DSpark and DFly-2 are never simultaneously resident.
    pub fn with_cuda_dfly2(mut self, weights: &Dfly2Weights) -> Result<Self> {
        self.dfly2_source = Some(Dsv41Dfly2Source::InMemory(weights.clone()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.unload_dspark()?;
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Ok(Dsv41CudaDfly2::new(&self.engine, weights)?));
        }
        Ok(self)
    }

    /// Registers a streaming DFly-2 checkpoint directory and streams it onto GPU immediately only
    /// when the active mode uses DFly-2; otherwise keeps it ready for exclusive-slot lazy load
    /// when switching via [`Self::set_mode`].
    pub fn with_cuda_dfly2_dir(mut self, dir: &Path) -> Result<Self> {
        let _ = Dfly2Config::from_dir(dir)?;
        self.dfly2_source = Some(Dsv41Dfly2Source::StreamingDir(dir.to_path_buf()));
        if matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            self.unload_dspark()?;
            let dr = Dsv41CudaDfly2::load_dir_streaming(&self.engine, dir)?;
            if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
                self.lookup = PromptLookup::with_initial_cap(true, DEFAULT_TILE8_MAX_DRAFT);
            }
            self.dfly2_gpu = Some(Ok(dr));
        }
        Ok(self)
    }

    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.dflash2 = Some(bridge);
        self
    }

    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    /// Builder configuring the opt-in verification acceptance policy (default [`Dsv41VerifyPolicy::Exact`]).
    #[must_use]
    pub const fn with_verify_policy(mut self, policy: Dsv41VerifyPolicy) -> Self {
        self.verify_policy = policy;
        self
    }

    /// Sets the active verification acceptance policy (`Exact` or opt-in `Relaxed`).
    pub const fn set_verify_policy(&mut self, policy: Dsv41VerifyPolicy) {
        self.verify_policy = policy;
    }

    /// Returns the active verification acceptance policy.
    #[must_use]
    pub const fn verify_policy(&self) -> Dsv41VerifyPolicy {
        self.verify_policy
    }

    /// Configures the dynamic exact-span `PromptLookup` burst cap (clamped to `7..=24`, default `16`).
    pub fn set_lookup_burst_max_draft(&mut self, max_draft: usize) {
        self.lookup_burst_max_draft =
            max_draft.clamp(DEFAULT_TILE8_MAX_DRAFT, PROMPT_LOOKUP_BURST_CAP_LIMIT);
    }

    /// Returns the configured dynamic exact-span `PromptLookup` burst cap.
    #[must_use]
    pub const fn lookup_burst_max_draft(&self) -> usize {
        self.lookup_burst_max_draft
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    /// Switches speculative decoding mode while enforcing an **exclusive GPU drafter slot**:
    /// - Switching into `DSpark` / `DSparkWithLookup` / `DSparkTree` / `DSparkTreeWithLookup`
    ///   unloads any resident `dfly2_gpu` first (with `stream.synchronize()` + `trim_mem_pool()`)
    ///   before lazily loading `dspark_gpu`.
    /// - Switching into `DFly2` / `DFly2WithLookup` unloads any resident `dspark_gpu` first (with
    ///   `stream.synchronize()` + `trim_mem_pool()`) before lazily loading `dfly2_gpu` from
    ///   `dfly2_source`.
    pub fn set_mode(&mut self, mode: Dsv41SpecMode) -> Result<()> {
        if mode.uses_dspark() {
            self.unload_dfly2()?;
            if self.dspark_gpu.is_none() {
                let mut dr = Dsv41CudaDSpark::new(&self.engine)?;
                dr.set_cuda_graph_enabled(self.state.cuda_graph_enabled());
                self.dspark_gpu = Some(dr);
            }
        } else if matches!(mode, Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup) {
            self.unload_dspark()?;
            match self.dfly2_gpu.as_ref() {
                Some(Ok(_)) => {}
                Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                None => match self.dfly2_source.as_ref() {
                    Some(Dsv41Dfly2Source::StreamingDir(dir)) => {
                        let dr = Dsv41CudaDfly2::load_dir_streaming(&self.engine, dir)?;
                        self.dfly2_gpu = Some(Ok(dr));
                    }
                    Some(Dsv41Dfly2Source::InMemory(weights)) => {
                        let dr = Dsv41CudaDfly2::new(&self.engine, weights)?;
                        self.dfly2_gpu = Some(Ok(dr));
                    }
                    None => {
                        bail!("mode {mode:?} requires an attached DFly-2 drafter (`--dfly2`)")
                    }
                },
            }
        }
        debug_assert!(
            !(self.dspark_gpu.is_some() && self.dfly2_gpu.is_some()),
            "DSpark and DFly-2 must never both be resident on GPU simultaneously"
        );
        let lookup_enabled = mode.uses_lookup();
        self.mode = mode;
        self.lookup = PromptLookup::with_initial_cap(lookup_enabled, DEFAULT_TILE8_MAX_DRAFT);
        self.reset()
    }

    /// Hot-reloads Laminar CUDA kernels across Backbone, DSpark, and DFly-2 via `cuModuleLoadData`
    /// while keeping 100% of resident weights untouched (`< 50 ms`), invalidating all captured
    /// CUDA graphs so subsequent steps re-capture fresh graphs using the reloaded kernels.
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.state.clear_cuda_graphs();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.clear_cuda_graphs();
        }
        self.engine.reload_kernels_shared(jit_dir)?;
        if let Some(Ok(ref mut dfly)) = self.dfly2_gpu {
            if dfly.shares_engine_kernels {
                dfly.rebind_kernels(self.engine.kernels());
            } else {
                dfly.reload_kernels(jit_dir)?;
            }
        }
        Ok(())
    }

    /// Hot-reloads local Stage-1 (+ drafter) kernels AND remote Stage-0 kernels (when connected
    /// via [`Self::with_stage0_client`]), returning `(local_ms, remote_stage0_ms)`.
    pub fn reload_all_kernels(
        &mut self,
        local_jit_dir: Option<&Path>,
        remote_jit_dir: Option<&str>,
    ) -> Result<(f64, Option<f64>)> {
        let t_local = Instant::now();
        self.reload_kernels(local_jit_dir)?;
        let local_ms = t_local.elapsed().as_secs_f64() * 1e3;
        let remote_ms = if let Some(ref mut client) = self.stage0_client {
            Some(client.reload_kernels(remote_jit_dir)?)
        } else {
            None
        };
        Ok((local_ms, remote_ms))
    }

    /// Returns exact GPU & host memory residency breakdown across engine, KV/scratch state, and
    /// any loaded GPU drafters (DSpark / DFly-2).
    #[must_use]
    pub fn mem_stats(&self) -> Dsv41CudaMemStats {
        let dfly2 = self.dfly2_gpu.as_ref().and_then(|r| r.as_ref().ok());
        self.engine
            .mem_stats(Some(&self.state), self.dspark_gpu.as_ref(), dfly2)
    }

    /// Resets GPU caches (including remote Stage 0 if attached), drafter state, lookup index, and
    /// stats for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.state.reset()?;
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
            client.reset_pipespec_stats();
        }
        self.has_pending_pipespec = false;
        self.history.clear();
        if let Some(ref mut dspark) = self.dspark_gpu {
            dspark.reset()?;
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset();
        self.dspark_next_k = self
            .engine
            .config()
            .dspark_block_size
            .clamp(1, DEFAULT_TILE8_MAX_DRAFT);
        self.anchor_tok = None;
        self.stats = Dsv41SpecStats::default();
        Ok(())
    }

    fn forward_target_fast(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        record_decode_timing: bool,
    ) -> Result<FastStageResult> {
        self.forward_target_fast_with_tree(
            tokens,
            start_pos,
            opts,
            fwd_mode,
            record_decode_timing,
            None,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA stage forward helper unifying Remote-PP PipeSpec overlap and local single-pass tree verify"
    )]
    fn forward_target_fast_with_tree(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
        fwd_mode: GpuForwardMode,
        record_decode_timing: bool,
        tree_branch: Option<usize>,
        pipespec_prefetch: Option<(&[u32], usize, bool)>,
    ) -> Result<FastStageResult> {
        if let Some(ref mut client) = self.stage0_client {
            ensure!(
                tree_branch.is_none(),
                "single-pass tree_branch is only supported on local single-node CUDA stages"
            );
            let t_s0 = Instant::now();
            let boundary =
                if self.pipespec_enabled && record_decode_timing && self.has_pending_pipespec {
                    self.has_pending_pipespec = false;
                    let (b, was_hit) = client.consume_or_forward_tokens(
                        tokens,
                        start_pos,
                        opts.record_rollback_snapshot,
                    )?;
                    if was_hit {
                        self.stats.pipespec_hits += 1;
                    }
                    b
                } else {
                    self.has_pending_pipespec = false;
                    client.forward_tokens(tokens, start_pos, opts.record_rollback_snapshot)?
                };
            let s0_ms = t_s0.elapsed().as_secs_f64() * 1e3;
            if self.pipespec_enabled
                && record_decode_timing
                && let Some((pred_tokens, next_pos, pred_record_rollback)) = pipespec_prefetch
            {
                client.submit_spec_prefetch(pred_tokens, next_pos, pred_record_rollback)?;
                self.stats.pipespec_submitted += 1;
                self.has_pending_pipespec = true;
            }
            let t_s1 = Instant::now();
            let res = self.engine.forward_stage_cuda_internal(
                &mut self.state,
                Some(tokens),
                Some(&boundary),
                start_pos,
                opts,
                fwd_mode,
                None,
            )?;
            let s1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
            if record_decode_timing {
                self.stats.stage0_net_ms += s0_ms;
                self.stats.stage1_ms += s1_ms;
                self.stats.verify_ms += s0_ms + s1_ms;
            }
            Ok(res)
        } else {
            let t_v = Instant::now();
            let res = self.engine.forward_stage_cuda_internal(
                &mut self.state,
                Some(tokens),
                None,
                start_pos,
                opts,
                fwd_mode,
                tree_branch,
            )?;
            if record_decode_timing {
                self.stats.verify_ms += t_v.elapsed().as_secs_f64() * 1e3;
            }
            Ok(res)
        }
    }

    fn rollback_target(&mut self, new_len: usize) -> Result<()> {
        let needs_rollback = new_len < self.state.seq_len;
        self.state.rollback_to(new_len)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            let t_rb = Instant::now();
            client.rollback_to(new_len)?;
            self.has_pending_pipespec = false;
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;
            self.stats.stage0_net_ms += rb_ms;
            self.stats.verify_ms += rb_ms;
        }
        Ok(())
    }

    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        let use_dspark = self.mode.uses_dspark();
        let use_dfly2 = matches!(
            self.mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        );
        let capture_dspark_hidden = use_dspark && self.dspark_gpu.is_some();
        let dflash_tap_layers = self
            .dflash2
            .as_ref()
            .map(|b| b.tap_layer_ids().to_vec())
            .unwrap_or_default();
        let capture_dfly2_target_layers = if use_dfly2 {
            self.dfly2_gpu
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .map(|d| d.config().target_index_layers.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden,
            dflash_tap_layers,
            capture_dfly2_target_layers,
            record_rollback_snapshot: record_rollback,
        }
    }

    /// Prefills `prompt` on GPU, seeds GPU-resident drafters/lookup, and returns the first token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        if let Some(Err(ref err)) = self.dfly2_gpu {
            bail!("GPU DFly-2 initialization failed: {err:#}");
        }
        self.reset()?;
        let is_greedy = self.sampling.temperature <= 0.0;
        let opts = self.capture_opts(false, false);
        let fwd_mode = if is_greedy {
            GpuForwardMode::GpuArgmaxLast
        } else {
            GpuForwardMode::GpuLogitsLast
        };
        let res = self.forward_target_fast(prompt, 0, &opts, fwd_mode, false)?;
        let first_tok = if is_greedy {
            res.argmax_tokens[0]
        } else {
            let logits = res
                .output
                .logits
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
            sample_logits_host(logits, &self.sampling, &mut self.rng)
        };

        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = self.dspark_gpu
        {
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            dspark.seed_prefill_gpu(
                &self.engine,
                &self.state.scratch.dspark_taps_gpu,
                prompt.len(),
            )?;
            let last_off = (prompt.len() - 1) * row_dim;
            self.engine.gpu().stream().memcpy_dtod(
                &self
                    .state
                    .scratch
                    .dspark_taps_gpu
                    .slice(last_off..last_off + row_dim),
                &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
            )?;
        }
        if let Some(ref mut bridge) = self.dflash2 {
            bridge.observe_accepted_taps(&res.output.dflash_taps, prompt.len(), 0)?;
        }

        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        self.history.extend_from_slice(prompt);
        self.history.push(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    /// Runs one GPU decode/verify round and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 speculative modes on CUDA GPU with GPU-resident drafters, GPU greedy argmax, and lossless rollback"
    )]
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        let anchor_tok = self
            .anchor_tok
            .ok_or_else(|| anyhow::anyhow!("step_round called before prefill"))?;
        if max_remaining == 0 {
            return Ok(Vec::new());
        }
        let start_pos = self.state.seq_len;
        let vocab = self.engine.config().vocab_size;
        let is_greedy = self.sampling.temperature <= 0.0;

        if self.mode == Dsv41SpecMode::None || max_remaining == 1 {
            let opts = self.capture_opts(false, false);
            let fwd_mode = if is_greedy {
                GpuForwardMode::GpuArgmaxLast
            } else {
                GpuForwardMode::GpuLogitsLast
            };
            let res = self.forward_target_fast(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            if self.mode.uses_dspark()
                && let Some(ref mut dspark) = self.dspark_gpu
            {
                let row_dim = self.engine.config().dspark_target_layer_ids.len()
                    * self.engine.config().hidden_size;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    1,
                    start_pos,
                )?;
                self.engine.gpu().stream().memcpy_dtod(
                    &self.state.scratch.dspark_taps_gpu.slice(0..row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&res.output.dflash_taps, 1, start_pos)?;
            }
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let t_draft = Instant::now();
        let tile8_cap = (max_remaining - 1).min(DEFAULT_TILE8_MAX_DRAFT);
        let burst_cap = (max_remaining - 1).min(self.lookup_burst_max_draft);
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut dflash_step: Option<Dflash2DraftStep> = None;
        let mut tree_branch: Option<DSparkTreeBranch> = None;
        let mut dspark_pred_b: Option<u32> = None;
        let mut used_lookup = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let lk = self
                    .lookup
                    .draft_burst_with_meta(None, tile8_cap, burst_cap);
                if !lk.is_empty() {
                    draft_tokens = lk.tokens;
                    used_lookup = true;
                }
            }
            Dsv41SpecMode::DSpark
            | Dsv41SpecMode::DSparkWithLookup
            | Dsv41SpecMode::DSparkTree
            | Dsv41SpecMode::DSparkTreeWithLookup => {
                let with_lookup = self.mode.uses_lookup();
                let initial_lk = if with_lookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if with_lookup && should_use_lookup_direct(&initial_lk, tile8_cap) {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let base_bsz = self.engine.config().dspark_block_size;
                    let tree_max_primary = if self.mode.uses_dspark_tree() {
                        tile8_cap.min(DSPARK_ADAPTIVE_MAX_K)
                    } else {
                        tile8_cap
                    };
                    let req_k = self.dspark_next_k.min(tree_max_primary).max(1);
                    let want_pipespec_bonus = self.pipespec_enabled
                        && self.stage0_client.is_some()
                        && is_greedy
                        && self.verify_policy == Dsv41VerifyPolicy::Exact
                        && max_remaining > req_k + 1;
                    let draft_k = if want_pipespec_bonus {
                        (req_k + 1).min(DEFAULT_TILE8_MAX_DRAFT)
                    } else {
                        req_k
                    };
                    let dspark = self
                        .dspark_gpu
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("GPU DSpark drafter not initialized"))?;
                    let mut d_out = dspark.draft_block_gpu_with_len(
                        &self.engine,
                        anchor_tok,
                        &self.state.last_dspark_tap_gpu,
                        start_pos - 1,
                        draft_k,
                        self.sampling.temperature,
                        self.adaptive_conf_threshold,
                        &mut self.rng,
                    )?;
                    if want_pipespec_bonus {
                        dspark_pred_b = extract_high_conf_dspark_pred_b(&mut d_out, req_k);
                    }
                    self.dspark_next_k = apply_dspark_adaptive_tile8(
                        &mut d_out,
                        base_bsz,
                        tree_max_primary,
                        DSPARK_ADAPTIVE_STOP_PROB,
                        DSPARK_ADAPTIVE_EXTEND_PROB,
                    );
                    if d_out.tokens.len() < req_k {
                        dspark_pred_b = None;
                    }
                    let neural_logits_opt =
                        (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                    if with_lookup {
                        let (toks, logits, lk_used) = resolve_hybrid_lookup_and_neural_with_burst(
                            &self.lookup,
                            &initial_lk,
                            &d_out.tokens,
                            neural_logits_opt,
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        );
                        draft_tokens = toks;
                        draft_logits = logits;
                        used_lookup = lk_used;
                    } else {
                        let take = d_out.tokens.len().min(tree_max_primary);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        if !d_out.logits.is_empty() {
                            draft_logits = Some(d_out.logits[..take].to_vec());
                        }
                    }
                    if self.mode.uses_dspark_tree()
                        && !used_lookup
                        && is_greedy
                        && self.verify_policy == Dsv41VerifyPolicy::Exact
                    {
                        tree_branch = select_dspark_tree_branch(&d_out, draft_tokens.len());
                    }
                }
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let initial_lk = if self.mode == Dsv41SpecMode::DFly2WithLookup {
                    self.lookup
                        .draft_burst_with_meta(None, tile8_cap, burst_cap)
                } else {
                    PromptLookupDraft::empty()
                };
                if self.mode == Dsv41SpecMode::DFly2WithLookup
                    && should_use_lookup_direct(&initial_lk, tile8_cap)
                {
                    draft_tokens = initial_lk.tokens;
                    used_lookup = true;
                } else {
                    let dfly = match self.dfly2_gpu.as_mut() {
                        Some(Ok(dr)) => dr,
                        Some(Err(err)) => bail!("GPU DFly-2 initialization failed: {err:#}"),
                        None => bail!("DFly-2 drafter not attached"),
                    };
                    let d_out = dfly.draft_block_gpu(
                        &self.engine,
                        &self.state,
                        anchor_tok,
                        start_pos,
                        self.sampling.temperature,
                        &mut self.rng,
                    )?;
                    let neural_logits_opt =
                        (!d_out.logits.is_empty()).then_some(d_out.logits.as_slice());
                    if self.mode == Dsv41SpecMode::DFly2WithLookup {
                        let (toks, logits, lk_used) = resolve_hybrid_lookup_and_neural_with_burst(
                            &self.lookup,
                            &initial_lk,
                            &d_out.tokens,
                            neural_logits_opt,
                            tile8_cap,
                            burst_cap,
                            is_greedy,
                        );
                        draft_tokens = toks;
                        draft_logits = logits;
                        used_lookup = lk_used;
                    } else {
                        let take = d_out.tokens.len().min(tile8_cap);
                        draft_tokens = d_out.tokens[..take].to_vec();
                        if !d_out.logits.is_empty() {
                            draft_logits = Some(d_out.logits[..take].to_vec());
                        }
                    }
                }
            }
            Dsv41SpecMode::DFlash2 => {
                let dflash_cap = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step =
                    bridge.propose_draft(anchor_tok, start_pos, &self.sampling, &mut self.rng)?;
                if step.draft_tokens.len() > dflash_cap {
                    step.draft_tokens.truncate(dflash_cap);
                    step.proposal_q_rows.truncate(dflash_cap);
                }
                draft_tokens.clone_from(&step.draft_tokens);
                dflash_step = Some(step);
            }
        }
        self.stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1e3;

        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let fwd_mode = if is_greedy {
                GpuForwardMode::GpuArgmaxLast
            } else {
                GpuForwardMode::GpuLogitsLast
            };
            let res = self.forward_target_fast(&[anchor_tok], start_pos, &opts, fwd_mode, true)?;
            let next_tok = if is_greedy {
                res.argmax_tokens[0]
            } else {
                let logits = res.output.logits.as_ref().expect("logits");
                sample_logits_host(logits, &self.sampling, &mut self.rng)
            };
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.history.push(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let single_pass_tree = tree_branch.filter(|_| self.stage0_client.is_none());
        let primary_k = draft_tokens.len();
        let mut verify_ids =
            Vec::with_capacity(primary_k + 1 + usize::from(single_pass_tree.is_some()));
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        if let Some(br) = single_pass_tree {
            verify_ids.push(br.alt_token);
        }
        let pipespec_pred = if self.pipespec_enabled && self.stage0_client.is_some() {
            predict_pipespec_next_tokens(
                &self.history,
                &verify_ids,
                self.mode,
                max_remaining.saturating_sub(verify_ids.len()),
                self.lookup_burst_max_draft,
                if used_lookup { None } else { dspark_pred_b },
            )
        } else {
            None
        };
        let pipespec_arg = pipespec_pred
            .as_deref()
            .map(|toks| (toks, start_pos + verify_ids.len(), true));
        let opts = self.capture_opts(true, true);
        let verify_mode = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { .. } => GpuForwardMode::GpuLogitsAll,
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    GpuForwardMode::GpuArgmaxAll
                } else {
                    GpuForwardMode::GpuLogitsAll
                }
            }
        };
        let res = self.forward_target_fast_with_tree(
            &verify_ids,
            start_pos,
            &opts,
            verify_mode,
            true,
            single_pass_tree.map(|b| b.slot),
            pipespec_arg,
        )?;

        let mut outcome: Dflash2VerifyOutcome = match self.verify_policy {
            Dsv41VerifyPolicy::Relaxed { alpha, min_prob } => {
                let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                let drafts = dflash_step
                    .as_ref()
                    .map_or(draft_tokens.as_slice(), |s| s.draft_tokens.as_slice());
                verify_relaxed_acceptance(
                    verify_logits,
                    vocab,
                    drafts,
                    alpha,
                    min_prob,
                    &self.sampling,
                    &mut self.rng,
                )
            }
            Dsv41VerifyPolicy::Exact => {
                if is_greedy {
                    // Greedy verification uses GPU `laminar_argmax_f32` tokens directly (4–32 B DtoH)!
                    let drafts = dflash_step
                        .as_ref()
                        .map_or(draft_tokens.as_slice(), |s| s.draft_tokens.as_slice());
                    verify_dflash2_greedy(drafts, &res.argmax_tokens[..=primary_k])
                } else {
                    let verify_logits = res.output.logits.as_ref().expect("full verify logits");
                    if let Some(ref step) = dflash_step {
                        let bridge = self.dflash2.as_ref().expect("dflash2 bridge");
                        if let Some(cand_ids) = bridge.last_cand_ids() {
                            verify_dflash2_stochastic(
                                verify_logits,
                                cand_ids,
                                &step.draft_tokens,
                                &step.proposal_q_rows,
                                vocab,
                                bridge.spec().selector_top_k,
                                &self.sampling,
                                &mut self.rng,
                            )
                        } else {
                            verify_full_vocab_coupled(
                                verify_logits,
                                vocab,
                                &step.draft_tokens,
                                None,
                                &self.sampling,
                                &mut self.rng,
                            )
                        }
                    } else {
                        verify_full_vocab_coupled(
                            verify_logits,
                            vocab,
                            &draft_tokens,
                            draft_logits.as_deref(),
                            &self.sampling,
                            &mut self.rng,
                        )
                    }
                }
            }
        };

        let committed_primary = outcome.committed_tokens;
        let row_dim =
            self.engine.config().dspark_target_layer_ids.len() * self.engine.config().hidden_size;
        let mut committed_alt_single_pass = false;
        let mut committed_alt_remote_pp = false;

        if let Some(branch) = tree_branch {
            self.stats.tree_branches += 1;
            let hit = outcome.accepted_drafts == branch.slot
                && outcome.emitted.get(branch.slot) == Some(&branch.alt_token)
                && outcome.emitted.len() < max_remaining;
            if hit {
                if single_pass_tree.is_some() {
                    // Single-pass GPU tree hit! Zero extra target forward passes!
                    self.state.commit_alt_branch()?;
                    let bonus_alt = res.argmax_tokens[primary_k + 1];
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    committed_alt_single_pass = true;
                } else {
                    // Remote-PP fallback: commit primary DSpark taps BEFORE overwriting `dspark_taps_gpu`.
                    self.rollback_target(start_pos + committed_primary)?;
                    if self.mode.uses_dspark()
                        && let Some(ref mut dspark) = self.dspark_gpu
                    {
                        dspark.commit_accepted_gpu(
                            &self.engine,
                            &self.state.scratch.dspark_taps_gpu,
                            committed_primary,
                            start_pos,
                        )?;
                    }
                    let alt_opts = self.capture_opts(false, false);
                    let alt_res = self.forward_target_fast(
                        &[branch.alt_token],
                        start_pos + committed_primary,
                        &alt_opts,
                        GpuForwardMode::GpuArgmaxLast,
                        true,
                    )?;
                    let bonus_alt = alt_res.argmax_tokens[0];
                    outcome.emitted.push(bonus_alt);
                    outcome.accepted_drafts += 1;
                    outcome.committed_tokens += 1;
                    committed_alt_remote_pp = true;
                }
                self.stats.tree_hits += 1;
            } else {
                self.rollback_target(start_pos + committed_primary)?;
            }
        } else {
            self.rollback_target(start_pos + committed_primary)?;
        }

        if self.mode.uses_dspark()
            && let Some(ref mut dspark) = self.dspark_gpu
        {
            if committed_alt_single_pass {
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    committed_primary,
                    start_pos,
                )?;
                let alt_off = (primary_k + 1) * row_dim;
                self.engine.gpu().stream().memcpy_dtod(
                    &self
                        .state
                        .scratch
                        .dspark_taps_gpu
                        .slice(alt_off..alt_off + row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.last_dspark_tap_gpu,
                    1,
                    start_pos + committed_primary,
                )?;
            } else if committed_alt_remote_pp {
                self.engine.gpu().stream().memcpy_dtod(
                    &self.state.scratch.dspark_taps_gpu.slice(0..row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.last_dspark_tap_gpu,
                    1,
                    start_pos + committed_primary,
                )?;
            } else {
                dspark.commit_accepted_gpu(
                    &self.engine,
                    &self.state.scratch.dspark_taps_gpu,
                    committed_primary,
                    start_pos,
                )?;
                let last_off = (committed_primary - 1) * row_dim;
                self.engine.gpu().stream().memcpy_dtod(
                    &self
                        .state
                        .scratch
                        .dspark_taps_gpu
                        .slice(last_off..last_off + row_dim),
                    &mut self.state.last_dspark_tap_gpu.slice_mut(0..row_dim),
                )?;
            }
        }
        if let Some(ref mut bridge) = self.dflash2 {
            let d = self.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = res
                .output
                .dflash_taps
                .iter()
                .map(|t| t[..committed_primary * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed_primary, start_pos)?;
            self.stats.dflash2_stats.record(&outcome);
        }

        if used_lookup {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
            if outcome.proposed_drafts > tile8_cap {
                self.stats.lookup_bursts += 1;
            }
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);
        self.history.extend_from_slice(&outcome.emitted);

        self.anchor_tok = outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += outcome.proposed_drafts;
        self.stats.accepted += outcome.accepted_drafts;
        self.stats.total_tokens += outcome.emitted.len();

        Ok(outcome.emitted)
    }

    /// Generates `max_new_tokens` tokens on GPU following `prompt`.
    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let first = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(first);
        while out.len() < max_new_tokens {
            let rem = max_new_tokens - out.len();
            let chunk = self.step_round(rem)?;
            out.extend_from_slice(&chunk);
        }
        out.truncate(max_new_tokens);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 1-Layer-at-a-Time GPU Streaming Evaluator (Single & Multi-Recipe)
// ---------------------------------------------------------------------------

impl GpuLayerKvState {
    fn new_streaming_slot(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        is_kv_src: bool,
        init_comp_cap: usize,
    ) -> Result<Self> {
        let win = cfg.sliding_window;
        let hd = cfg.head_dim;
        let idx_hd = cfg.index_head_dim;
        let comp_cap = if is_kv_src { init_comp_cap.max(16) } else { 0 };
        Ok(Self {
            compress_ratio: 0,
            window_size: win,
            head_dim: hd,
            index_head_dim: idx_hd,
            is_kv_source: is_kv_src,
            kv_nvfp4: false,
            window_kv_gpu: stream.alloc_zeros::<u16>(win * hd)?,
            compress_kv_gpu: stream.alloc_zeros::<u16>((comp_cap * hd).max(1))?,
            compress_kv_q_gpu: stream.alloc_zeros::<u8>(1)?,
            compress_kv_s_gpu: stream.alloc_zeros::<u8>(1)?,
            compress_kv_cap: comp_cap,
            compress_len: 0,
            index_k_gpu: stream.alloc_zeros::<u16>((comp_cap * idx_hd).max(1))?,
            index_k_cap: comp_cap,
            index_k_len: 0,
            comp_kv_state: Vec::new(),
            comp_score_state: Vec::new(),
            generation: 0,
        })
    }
}

/// Uploaded dense (non-routed-expert) GPU weights for one decoder layer (`~0.23 GiB` on 748B).
pub(crate) struct Dsv41CudaStreamDenseLayer {
    layer_id: usize,
    engram: Option<GpuEngramWeights>,
    attn_norm: CudaSlice<u16>,
    attn: GpuAttentionWeights,
    ffn_norm: CudaSlice<u16>,
    gate_weight: GpuLinearWeight,
    gate_bias: CudaSlice<f32>,
    shared_w1: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    shared_w3: GpuLinearWeight,
    hc_attn: GpuHcWeights,
    hc_ffn: GpuHcWeights,
}

impl Dsv41CudaStreamDenseLayer {
    fn upload(
        stream: &Arc<CudaStream>,
        cfg: &Dsv41Config,
        lw: &Dsv41LayerWeights,
        dense_nvfp4: bool,
    ) -> Result<Self> {
        let hc = cfg.hc_mult;
        let d = cfg.hidden_size;
        let engram = if let Some(ref eng) = lw.engram {
            let wk = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, 0, hc * d)?;
            let wv = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, hc * d, d)?;
            let qk_prod: Vec<u16> = eng
                .q_weight
                .iter()
                .zip(&eng.k_weight)
                .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                .collect();
            Some(GpuEngramWeights {
                layer_hash_index: eng.layer_hash_index,
                table: eng.table.clone(),
                wk,
                wv,
                qk_weight: stream.clone_htod(&qk_prod)?,
                in_dim: eng.wkv.in_dim(),
            })
        } else {
            None
        };

        let upload_maybe_nvfp4 = |lin: &Dsv41LinearWeight| -> Result<GpuLinearWeight> {
            if dense_nvfp4 {
                let sim = crate::dsv41_eval::simulate_linear_nvfp4(lin);
                GpuLinearWeight::upload(stream, &sim)
            } else {
                GpuLinearWeight::upload(stream, lin)
            }
        };

        let wo_a_groups = if dense_nvfp4 {
            let sim_wo_a = crate::dsv41_eval::simulate_linear_nvfp4(&lw.attn.wo_a);
            upload_wo_a_groups(stream, &sim_wo_a, cfg.o_groups, cfg.o_lora_rank)?
        } else {
            upload_wo_a_groups(stream, &lw.attn.wo_a, cfg.o_groups, cfg.o_lora_rank)?
        };

        let compressor = if let Some(ref comp) = lw.attn.compressor {
            Some(GpuCompressorWeights {
                norm_bf16: stream.clone_htod(&f32_slice_to_bf16_bits(&comp.norm))?,
                norm_f32: comp.norm.clone(),
                wkv: GpuLinearWeight::upload(stream, &comp.wkv)?,
                wgate: comp
                    .wgate
                    .as_ref()
                    .map(|wg| GpuLinearWeight::upload(stream, wg))
                    .transpose()?,
            })
        } else {
            None
        };

        let indexer = if let Some(ref idx) = lw.attn.indexer {
            Some(GpuIndexerWeights {
                owns_k: idx.owns_k,
                wq_b: GpuLinearWeight::upload(stream, &idx.wq_b)?,
                weights_proj: GpuLinearWeight::upload(stream, &idx.weights_proj)?,
                wk: idx
                    .wk
                    .as_ref()
                    .map(|w| GpuLinearWeight::upload(stream, w))
                    .transpose()?,
                k_norm_bf16: idx
                    .k_norm
                    .as_ref()
                    .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                    .transpose()?,
            })
        } else {
            None
        };

        let attn = GpuAttentionWeights {
            attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
            wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
            q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
            wq_b: upload_maybe_nvfp4(&lw.attn.wq_b)?,
            wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
            kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
            wo_a_groups,
            wo_b: upload_maybe_nvfp4(&lw.attn.wo_b)?,
            compressor,
            indexer,
        };

        Ok(Self {
            layer_id: lw.layer_id,
            engram,
            attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
            attn,
            ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
            gate_weight: GpuLinearWeight::upload(stream, &lw.ffn.gate_weight)?,
            gate_bias: stream.clone_htod(&lw.ffn.gate_bias)?,
            shared_w1: upload_maybe_nvfp4(&lw.ffn.shared_w1)?,
            shared_w2: upload_maybe_nvfp4(&lw.ffn.shared_w2)?,
            shared_w3: upload_maybe_nvfp4(&lw.ffn.shared_w3)?,
            hc_attn: GpuHcWeights::upload(stream, &lw.hc_attn, hc, d)?,
            hc_ffn: GpuHcWeights::upload(stream, &lw.hc_ffn, hc, d)?,
        })
    }
}

/// Uploaded routed-expert slab (`w1`, `w3`, or `w2`) reusable across recipes at one layer.
pub(crate) struct Dsv41CudaStreamExpertSlab {
    weight: GpuExpertWeight,
}

/// Persistent per-recipe GPU activation & shared-KV state across 1-layer streaming evaluation
/// (`~7 MiB` for `T = 128`, `~22 MiB` for `T = 512`).
pub(crate) struct Dsv41CudaStreamRecipeState {
    h_gpu: CudaSlice<u16>,
    pre_mix_gpu: CudaSlice<f32>,
    kv_src_state: GpuLayerKvState,
    has_kv_src: bool,
    active_comp_len_max: usize,
    active_topk_gpu: CudaSlice<i32>,
    cand_all_valid: bool,
    cand_num_blocks: usize,
    cand_mask_gpu: CudaSlice<u8>,
    h_alt_gpu: CudaSlice<u16>,
    x_in_gpu: CudaSlice<u16>,
    next_pre_mix_gpu: CudaSlice<f32>,
    ffn_post_gpu: CudaSlice<f32>,
    ffn_comb_gpu: CudaSlice<f32>,
}

/// Reusable 1-layer-at-a-time CUDA evaluator sharing one compiled [`Dsv41CudaKernels`] bundle and
/// scratch arena across all 40 layers and all recipes in a single-pass sweep (`< 15 GiB` peak VRAM
/// for compact slabs, 100% reuse of verified [`Dsv41CudaEngine`] Laminar CUDA kernels).
pub(crate) struct Dsv41CudaStreamEval {
    engine: Dsv41CudaEngine,
    seq_len: usize,
    engram_hashes: Option<Vec<Vec<u64>>>,
    scratch: GpuScratchArena,
    kv_states: [GpuLayerKvState; 2],
}

impl Dsv41CudaStreamEval {
    /// Opens CUDA device `device_ordinal`, compiles/loads the full canonical `CanonicalMoeKind::All`
    /// bundle ONCE, and prepares reusable scratch + RoPE tables for `tokens`.
    pub(crate) fn new(
        cfg: &Dsv41Config,
        tokens: &[u32],
        engram_token_map: Option<&(Vec<i32>, usize)>,
        device_ordinal: usize,
    ) -> Result<Self> {
        let seq_len = tokens.len();
        ensure!(seq_len > 0, "tokens must be non-empty");

        let gpu = Gpu::new(device_ordinal).with_context(|| {
            format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1 streaming eval")
        })?;
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(true, true, true);
        bundle_spec.moe = CanonicalMoeKind::All;
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        // Keep BF16 compressed KV & BF16 LM head for maximum parity with the CPU reference.
        let opts = Dsv41CudaOptions {
            kv_nvfp4: false,
            int8_lm_head: false,
            host_embed: true,
        };
        let engine = Dsv41CudaEngine::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg.clone(),
            0,
            cfg.num_hidden_layers,
            opts,
            0,
            engram_token_map.cloned(),
            None,
            None,
            Vec::new(),
            None,
            None,
        )?;

        let engram_hashes = if let Some(layout) = cfg.engram_layout()? {
            let (token_map, compressed_vocab) = engram_token_map
                .ok_or_else(|| anyhow::anyhow!("engram layers configured without token map"))?;
            let mut hash_state = NgramHashState::new(
                layout,
                token_map.clone(),
                *compressed_vocab,
                cfg.engram_pad_token_id,
            )?;
            Some(hash_state.hash_tokens(tokens, 0, None)?)
        } else {
            None
        };

        let max_engram_in = if cfg.engram_layer_ids.is_empty() {
            0
        } else {
            cfg.engram_max_ngram_size
                .saturating_sub(1)
                .saturating_mul(cfg.engram_n_heads)
                .saturating_mul(cfg.engram_head_dim)
        };

        let stream = engine.gpu.stream();
        let scratch = GpuScratchArena::new(stream, cfg, max_engram_in, seq_len)?;
        let kernels_ref = engine.kernels();
        kernels_ref.launch_fill_pos_ids_u32(
            stream,
            scratch.pos_ids_gpu.device_ptr(stream).0,
            0,
            seq_len,
        )?;

        {
            let mut guard = engine.swa_rope.lock().expect("swa_rope lock");
            guard.ensure_len(stream, seq_len + 1)?;
        }
        {
            let mut guard = engine.compress_rope.lock().expect("compress_rope lock");
            guard.ensure_len(stream, seq_len + 1)?;
        }

        let kv_states = [
            GpuLayerKvState::new_streaming_slot(stream, cfg, true, seq_len)?,
            GpuLayerKvState::new_streaming_slot(stream, cfg, false, 0)?,
        ];

        Ok(Self {
            engine,
            seq_len,
            engram_hashes,
            scratch,
            kv_states,
        })
    }

    /// Allocates one per-recipe GPU state initialized from `init_h_bf16` (`[seq_len * hc * d]`).
    pub(crate) fn new_recipe_state(
        &self,
        init_h_bf16: &[u16],
    ) -> Result<Dsv41CudaStreamRecipeState> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let cap_seq = self.scratch.cap_seq;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        ensure!(
            init_h_bf16.len() == self.seq_len * hc * d,
            "init_h_bf16 len ({}) != seq_len * hc * d ({})",
            init_h_bf16.len(),
            self.seq_len * hc * d
        );

        let mut h_gpu = stream.alloc_zeros::<u16>(cap_seq * hc * d)?;
        stream.memcpy_htod(init_h_bf16, &mut h_gpu.slice_mut(0..init_h_bf16.len()))?;

        let pre_mix_gpu = stream.alloc_zeros::<f32>(cap_seq * hc)?;
        kernels.launch_init_pre_mix_f32(
            stream,
            pre_mix_gpu.device_ptr(stream).0,
            self.seq_len,
            hc,
        )?;

        Ok(Dsv41CudaStreamRecipeState {
            h_gpu,
            pre_mix_gpu,
            kv_src_state: GpuLayerKvState::new_streaming_slot(stream, cfg, true, self.seq_len)?,
            has_kv_src: false,
            active_comp_len_max: 0,
            active_topk_gpu: stream.alloc_zeros::<i32>((cap_seq * cfg.index_topk).max(1))?,
            cand_all_valid: true,
            cand_num_blocks: 0,
            cand_mask_gpu: stream.alloc_zeros::<u8>((cap_seq * 64).max(1))?,
            h_alt_gpu: stream.alloc_zeros::<u16>(cap_seq * hc * d)?,
            x_in_gpu: stream.alloc_zeros::<u16>(cap_seq * d)?,
            next_pre_mix_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            ffn_post_gpu: stream.alloc_zeros::<f32>(cap_seq * hc)?,
            ffn_comb_gpu: stream.alloc_zeros::<f32>(cap_seq * hc * hc)?,
        })
    }

    /// Uploads the dense (non-routed-expert) weights of `lw` (`~0.23 GiB` on 748B).
    pub(crate) fn upload_dense_layer(
        &self,
        lw: &Dsv41LayerWeights,
        dense_nvfp4: bool,
    ) -> Result<Dsv41CudaStreamDenseLayer> {
        Dsv41CudaStreamDenseLayer::upload(
            self.engine.gpu.stream(),
            &self.engine.config,
            lw,
            dense_nvfp4,
        )
    }

    /// Uploads one routed-expert slab (`w1`, `w3`, or `w2`) onto GPU.
    pub(crate) fn upload_expert_slab(
        &self,
        w: &Dsv41ExpertWeight,
    ) -> Result<Dsv41CudaStreamExpertSlab> {
        Ok(Dsv41CudaStreamExpertSlab {
            weight: GpuExpertWeight::upload(self.engine.gpu.stream(), w)?,
        })
    }

    /// Uploads compact `AbsVQ-8D-256` (`64 B/chunk`) or `AbsVQ-8D-16` (`48 B/chunk`) encoded
    /// bytes and dequantizes them directly on GPU into a `GpuExpertWeight::Bf16` slab (`~5 ms`
    /// at RTX 5090 bandwidth, avoiding both 9 GiB host BF16 allocation and 9 GiB PCIe upload).
    #[expect(
        clippy::too_many_arguments,
        reason = "uploads compact AbsVQ-8D codes/scales in VRAM-bounded batches and dequantizes straight to GPU BF16"
    )]
    pub(crate) fn upload_absvq8d_as_bf16(
        &self,
        codes: &[u8],
        scales_bytes: &[u8],
        is_16: bool,
        n_experts: usize,
        active_list: Option<&[usize]>,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    ) -> Result<Dsv41CudaStreamExpertSlab> {
        ensure!(
            in_dim.is_multiple_of(256),
            "in_dim ({in_dim}) must be a multiple of 256"
        );
        let stream = self.engine.gpu.stream();
        let mut data_gpu = stream.alloc_zeros::<u16>(n_experts * out_dim * in_dim)?;
        let ce = active_list.map_or(n_experts, <[usize]>::len);
        if ce == 0 || out_dim == 0 || in_dim == 0 {
            return Ok(Dsv41CudaStreamExpertSlab {
                weight: GpuExpertWeight::Bf16 { data: data_gpu },
            });
        }

        let n_chunks_row = in_dim / 256;
        let code_exp_bytes = out_dim * n_chunks_row * if is_16 { 48 } else { 64 };
        let scale_exp_bytes = out_dim * (in_dim >> group_shift) * 2;
        ensure!(codes.len() == ce * code_exp_bytes);
        ensure!(scales_bytes.len() == ce * scale_exp_bytes);

        let cb_host: &[u8] = if is_16 { ABSVQ_8D16_CB } else { ABSVQ_8D256_CB };
        let cb_gpu = stream.clone_htod(cb_host)?;
        let func = &self.engine.kernels().glue.dequant_absvq8d_to_bf16;

        // Bound temporary upload buffers to ~128 MiB so peak VRAM stays well inside 32 GiB.
        let bytes_per_exp = (code_exp_bytes + scale_exp_bytes).max(1);
        let exp_per_batch = (128 * 1024 * 1024 / bytes_per_exp).clamp(1, ce);

        for b0 in (0..ce).step_by(exp_per_batch) {
            let b1 = (b0 + exp_per_batch).min(ce);
            let b_ce = b1 - b0;
            let codes_gpu = stream.clone_htod(&codes[b0 * code_exp_bytes..b1 * code_exp_bytes])?;
            let scales_gpu =
                stream.clone_htod(&scales_bytes[b0 * scale_exp_bytes..b1 * scale_exp_bytes])?;
            let map_gpu: Option<CudaSlice<u32>> = match active_list {
                Some(active) => {
                    let slice: Vec<u32> = active[b0..b1].iter().map(|&e| e as u32).collect();
                    Some(stream.clone_htod(&slice)?)
                }
                None if b0 > 0 => {
                    let slice: Vec<u32> = (b0..b1).map(|e| e as u32).collect();
                    Some(stream.clone_htod(&slice)?)
                }
                None => None,
            };
            let map_ptr: u64 = map_gpu.as_ref().map_or(0u64, |m| m.device_ptr(stream).0);
            let total_chunks = b_ce * out_dim * n_chunks_row;
            let mut args = KernelArgs::default();
            args.arg(codes_gpu.device_ptr(stream).0)
                .arg(scales_gpu.device_ptr(stream).0)
                .arg(cb_gpu.device_ptr(stream).0)
                .arg(map_ptr)
                .arg(data_gpu.device_ptr_mut(stream).0)
                .arg(b_ce as u32)
                .arg(out_dim as u32)
                .arg(in_dim as u32)
                .arg(group_shift)
                .arg(u32::from(is_16));
            let cfg = lcfg(((total_chunks as u32).div_ceil(4), 1, 1), (128, 1, 1));
            // SAFETY: exact ABI match for `dsv41_dequant_absvq8d_to_bf16`.
            unsafe { args.launch(stream, func, cfg) }?;
        }
        stream.synchronize()?;

        Ok(Dsv41CudaStreamExpertSlab {
            weight: GpuExpertWeight::Bf16 { data: data_gpu },
        })
    }

    /// Synchronizes the CUDA stream before dropping temporary GPU weight slabs.
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.engine.gpu.stream().synchronize()?;
        Ok(())
    }

    /// Runs Engram + Pre-Attn + Attention Core + Post-Attn + FFN Pre-Norm + GPU Router for one
    /// recipe at `dense.layer_id`, returning the exact `active_experts: Vec<bool>` mask.
    #[expect(
        clippy::too_many_lines,
        reason = "executes exact 1-layer GPU pre-MoE pipeline (Engram, mHC, SWA/Compressor/Indexer/SparseAttn, grouped Wo, FFN pre-norm, router active mask)"
    )]
    pub(crate) fn run_layer_pre_moe(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        recipe: &mut Dsv41CudaStreamRecipeState,
    ) -> Result<Vec<bool>> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = self.seq_len;
        let layer_id = dense.layer_id;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let rope_dim = cfg.qk_rope_head_dim;
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let is_idx_src = cfg.is_index_source(layer_id);

        let (cos_ptr, sin_ptr) = if ratio > 0 {
            let guard = self
                .engine
                .compress_rope
                .lock()
                .expect("compress_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        } else {
            let guard = self.engine.swa_rope.lock().expect("swa_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        // O(1) swap recipe's persistent GPU slices into scratch (zero device copies).
        std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
        std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
        std::mem::swap(
            &mut self.scratch.active_topk_gpu,
            &mut recipe.active_topk_gpu,
        );
        std::mem::swap(&mut self.scratch.cand_mask_gpu, &mut recipe.cand_mask_gpu);
        std::mem::swap(&mut self.kv_states[0], &mut recipe.kv_src_state);

        let (li, active_kv_source_local) = if is_kv_src {
            self.kv_states[0].compress_ratio = ratio;
            if ratio > 1 && self.kv_states[0].comp_kv_state.len() != ratio * hd {
                self.kv_states[0].comp_kv_state = vec![0.0_f32; ratio * hd];
                self.kv_states[0].comp_score_state = vec![f32::NEG_INFINITY; ratio * hd];
            }
            self.kv_states[0].reset(stream)?;
            recipe.has_kv_src = true;
            (0usize, Some(0usize))
        } else {
            stream.memset_zeros(&mut self.kv_states[1].window_kv_gpu)?;
            (1usize, recipe.has_kv_src.then_some(0usize))
        };

        // 1. Engram injection (exact match to Dsv41CudaEngine).
        if let Some(ref eng) = dense.engram {
            let hashes = self.engram_hashes.as_ref().expect("engram_hashes present")
                [eng.layer_hash_index]
                .as_slice();
            let e_hd = cfg.engram_head_dim;
            let total_elems = hashes.len() * e_hd;
            let mut rows_bf16_u16 = vec![0u16; total_elems];
            match &eng.table {
                Dsv41EngramTable::Disk {
                    store,
                    store_layer_idx,
                    ..
                } => {
                    let mut tmp_bf16 = vec![bf16::ZERO; total_elems];
                    store.fetch_rows_bf16(*store_layer_idx, hashes, &mut tmp_bf16)?;
                    for (dst, &src) in rows_bf16_u16.iter_mut().zip(&tmp_bf16) {
                        *dst = src.to_bits();
                    }
                }
                Dsv41EngramTable::InMemory {
                    data,
                    num_rows,
                    head_dim,
                } => {
                    for (i, &r) in hashes.iter().enumerate() {
                        let row = usize::try_from(r)?;
                        ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                        rows_bf16_u16[i * *head_dim..(i + 1) * *head_dim]
                            .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                    }
                }
            }
            stream.memcpy_htod(
                &rows_bf16_u16,
                &mut self.scratch.eng_in_gpu.slice_mut(0..total_elems),
            )?;
            kernels.launch_linear(
                stream,
                &eng.wk,
                self.scratch.eng_in_gpu.device_ptr(stream).0,
                self.scratch.eng_key_gpu.device_ptr(stream).0,
                seq_len,
            )?;
            kernels.launch_linear(
                stream,
                &eng.wv,
                self.scratch.eng_in_gpu.device_ptr(stream).0,
                self.scratch.eng_val_gpu.device_ptr(stream).0,
                seq_len,
            )?;
            kernels.launch_gated_stream_inject(
                stream,
                self.scratch.h_gpu.device_ptr(stream).0,
                self.scratch.eng_key_gpu.device_ptr(stream).0,
                self.scratch.eng_val_gpu.device_ptr(stream).0,
                eng.qk_weight.device_ptr(stream).0,
                self.scratch.scratch_h_alt.device_ptr(stream).0,
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
                1.0e-6,
            )?;
            std::mem::swap(&mut self.scratch.h_gpu, &mut self.scratch.scratch_h_alt);
        }

        // 2. Pre-Attention (mHC + attn_norm + Q/RoPE + SWA-KV/RoPE).
        self.engine.enqueue_layer_pre_attn_parts(
            &kernels,
            &dense.hc_attn,
            &dense.attn_norm,
            &dense.attn,
            cos_ptr,
            sin_ptr,
            seq_len,
            None,
            &self.scratch.h_gpu,
            &self.scratch.pre_mix_gpu,
            &self.scratch,
        )?;

        // 3. Attention Core (SWA ring + Compressor + Indexer + Sparse Attn).
        self.engine.run_layer_attn_core_gpu(
            &kernels,
            &dense.attn,
            layer_id,
            li,
            ratio,
            is_kv_src,
            is_idx_src,
            active_kv_source_local,
            cos_ptr,
            sin_ptr,
            seq_len,
            0,
            &mut self.kv_states,
            &mut self.scratch,
            &mut recipe.active_comp_len_max,
            &mut recipe.cand_all_valid,
            &mut recipe.cand_num_blocks,
            None,
            None,
        )?;

        // 4. Post-Attention + FFN pre-norm (identical to first half of enqueue_layer_post_attn_moe_gpu).
        kernels.launch_rope_partial(
            stream,
            self.scratch.scratch_o.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            self.scratch.pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            true,
        )?;
        kernels.run_grouped_wo_gpu(
            stream,
            &dense.attn.wo_a_groups,
            &dense.attn.wo_b,
            &self.scratch.scratch_o,
            &self.scratch.wo_proj_gpu,
            &self.scratch.wo_g_in_gpu,
            &self.scratch.wo_g_out_gpu,
            &self.scratch.scratch_ffn_out,
            seq_len,
            nh,
            hd,
            cfg.o_groups,
            cfg.o_lora_rank,
        )?;
        kernels.launch_mhc_post(
            stream,
            self.scratch.h_gpu.device_ptr(stream).0,
            self.scratch.scratch_ffn_out.device_ptr(stream).0,
            self.scratch.scratch_post.device_ptr(stream).0,
            self.scratch.scratch_comb.device_ptr(stream).0,
            self.scratch.scratch_h_alt.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.run_hc_mixes_gpu(
            stream,
            &self.engine.ones_hc_dim,
            &self.scratch.scratch_h_alt,
            &dense.hc_ffn,
            &self.scratch.h_normed_gpu,
            &self.scratch.scratch_mixes_bf16,
            &self.scratch.scratch_mixes,
            &self.scratch.scratch_ffn_pre,
            &self.scratch.scratch_ffn_post,
            &self.scratch.scratch_ffn_comb,
            seq_len,
            hc,
            d,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_norm_eps,
        )?;
        kernels.launch_mhc_pre(
            stream,
            self.scratch.scratch_h_alt.device_ptr(stream).0,
            self.scratch.scratch_pre.device_ptr(stream).0,
            self.scratch.pre_collapsed_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        kernels.launch_rmsnorm(
            stream,
            self.scratch.pre_collapsed_gpu.device_ptr(stream).0,
            dense.ffn_norm.device_ptr(stream).0,
            self.scratch.x_in_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            d,
            seq_len,
        )?;

        // 5. GPU router active-expert mask (`~3 KiB` DtoH) so on-the-fly quantization skips
        //    unrouted experts!
        let n_exp = dense.gate_weight.out_dim();
        let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
        let top_n = topk_exp.min(n_exp);
        kernels.launch_linear(
            stream,
            &dense.gate_weight,
            self.scratch.x_in_gpu.device_ptr(stream).0,
            self.scratch.router_logits_bf16.device_ptr(stream).0,
            seq_len,
        )?;
        let inv_t = if (cfg.gate_temp - 1.0).abs() < 1e-7 {
            1.0
        } else {
            1.0 / cfg.gate_temp.max(1.0e-6)
        };
        kernels.launch_bf16_to_f32_scale(
            stream,
            self.scratch.router_logits_bf16.device_ptr(stream).0,
            self.scratch.scratch_router_logits.device_ptr(stream).0,
            seq_len * n_exp,
            inv_t,
        )?;
        kernels.launch_moe_router_group_topk(
            stream,
            self.scratch.scratch_router_logits.device_ptr(stream).0,
            dense.gate_bias.device_ptr(stream).0,
            self.scratch.topk_ids.device_ptr(stream).0,
            self.scratch.topk_weights.device_ptr(stream).0,
            seq_len,
            n_exp,
            top_n,
            cfg.scoring_func,
            cfg.norm_topk_prob && top_n > 1,
            cfg.routed_scaling_factor,
        )?;
        let topk_host = stream.clone_dtoh(&self.scratch.topk_ids.slice(0..seq_len * top_n))?;
        let mut active_mask = vec![false; n_exp];
        for &eid in &topk_host {
            if let Some(slot) = active_mask.get_mut(eid as usize) {
                *slot = true;
            }
        }

        // Swap persistent + intermediate buffers back into `recipe`.
        std::mem::swap(&mut self.kv_states[0], &mut recipe.kv_src_state);
        std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
        std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
        std::mem::swap(
            &mut self.scratch.active_topk_gpu,
            &mut recipe.active_topk_gpu,
        );
        std::mem::swap(&mut self.scratch.cand_mask_gpu, &mut recipe.cand_mask_gpu);
        std::mem::swap(&mut self.scratch.scratch_h_alt, &mut recipe.h_alt_gpu);
        std::mem::swap(&mut self.scratch.x_in_gpu, &mut recipe.x_in_gpu);
        std::mem::swap(
            &mut self.scratch.scratch_ffn_pre,
            &mut recipe.next_pre_mix_gpu,
        );
        std::mem::swap(&mut self.scratch.scratch_ffn_post, &mut recipe.ffn_post_gpu);
        std::mem::swap(&mut self.scratch.scratch_ffn_comb, &mut recipe.ffn_comb_gpu);

        Ok(active_mask)
    }

    /// Runs MoE + FFN residual `mhc_post` on GPU for `recipe` using shared dense + expert slabs.
    pub(crate) fn run_layer_moe(
        &mut self,
        dense: &Dsv41CudaStreamDenseLayer,
        w1: &Dsv41CudaStreamExpertSlab,
        w2: &Dsv41CudaStreamExpertSlab,
        w3: &Dsv41CudaStreamExpertSlab,
        recipe: &mut Dsv41CudaStreamRecipeState,
    ) -> Result<()> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let inter = cfg.moe_intermediate_size;
        let (_, topk_exp) = cfg.moe_counts_for_layer(dense.layer_id);

        let moe_ref = GpuMoeWeightsRef {
            gate_weight: &dense.gate_weight,
            gate_bias: &dense.gate_bias,
            experts_w1: &w1.weight,
            experts_w2: &w2.weight,
            experts_w3: &w3.weight,
            shared_w1: &dense.shared_w1,
            shared_w2: &dense.shared_w2,
            shared_w3: &dense.shared_w3,
        };
        kernels.run_moe_gpu_ref(
            stream,
            moe_ref,
            &self.engine.absvq_4d256_cb,
            &self.engine.absvq_4096_cb,
            &recipe.x_in_gpu,
            &self.scratch.router_logits_bf16,
            &self.scratch.scratch_router_logits,
            &self.scratch.topk_ids,
            &self.scratch.topk_weights,
            &self.scratch.csr,
            &self.scratch.scratch_moe_hidden,
            &self.scratch.sh_gate,
            &self.scratch.sh_up,
            &self.scratch.sh_act,
            &self.scratch.sh_out,
            &self.scratch.scratch_ffn_out,
            seq_len,
            d,
            inter,
            topk_exp,
            cfg.scoring_func,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.swiglu_limit,
        )?;
        kernels.launch_mhc_post(
            stream,
            recipe.h_alt_gpu.device_ptr(stream).0,
            self.scratch.scratch_ffn_out.device_ptr(stream).0,
            recipe.ffn_post_gpu.device_ptr(stream).0,
            recipe.ffn_comb_gpu.device_ptr(stream).0,
            recipe.h_gpu.device_ptr(stream).0,
            seq_len,
            hc,
            d,
        )?;
        std::mem::swap(&mut recipe.pre_mix_gpu, &mut recipe.next_pre_mix_gpu);
        Ok(())
    }

    /// Uploads `norm_w` + `head_w` ONCE and computes exact `[seq_len * vocab_size]` FP32 logits on
    /// GPU for every recipe state in `recipes`.
    pub(crate) fn finish_logits(
        &mut self,
        norm_w: &[f32],
        head_w: &Dsv41LinearWeight,
        recipes: &mut [Dsv41CudaStreamRecipeState],
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.engine.config;
        let stream = self.engine.gpu.stream();
        let kernels = self.engine.kernels();
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        let norm_gpu = stream.clone_htod(&f32_slice_to_bf16_bits(norm_w))?;
        let head_gpu = GpuHeadWeight::upload(stream, head_w, false)?;
        let last_final_norm_gpu = stream.alloc_zeros::<u16>(d)?;
        self.scratch.ensure_logits(stream, seq_len * vocab)?;

        let mut all_logits = Vec::with_capacity(recipes.len());
        for recipe in recipes {
            std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
            std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
            self.engine.enqueue_final_head_gpu(
                &kernels,
                &norm_gpu,
                &head_gpu,
                seq_len,
                true,
                false,
                false,
                &last_final_norm_gpu,
                &self.scratch,
            )?;
            let logits = stream.clone_dtoh(&self.scratch.logits_f32.slice(0..seq_len * vocab))?;
            std::mem::swap(&mut self.scratch.h_gpu, &mut recipe.h_gpu);
            std::mem::swap(&mut self.scratch.pre_mix_gpu, &mut recipe.pre_mix_gpu);
            all_logits.push(logits);
        }
        stream.synchronize()?;
        Ok(all_logits)
    }
}
