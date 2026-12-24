//! DeepSeek-V4.1 CUDA Hybrid GPU+CPU `T16` MoE execution delegating per-layer SLRU cache
//! metadata, pinned staging, and async HtoD prefetch worker pools to [`crate::moe_cache::cuda`].

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr as _, sys};
use half::bf16;

use super::kernels::{Dsv41CudaKernels, GpuMoeCsrScratch};
use super::weights::{GpuAbsVqCodebooks, GpuExpertWeight, GpuLayerWeights, GpuMoeWeights};
use crate::dsv41::Dsv41ScoringFunc;
use crate::gpu::PinnedBuf;
use crate::moe_cache::cuda::{
    CudaHybridMoePool, CudaLayerExpertCache, HybridPartitionOut,
    LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES, prefill_promote_limit,
};
use crate::moe_spec::{
    MoeSpecConfig, apply_cache_aware_moe_spec_budget_host, apply_moe_spec_budget_host,
};
use crate::nvfp4_host::bf16_bits_to_f32;
use crate::t16_simd::T16CpuPool;

pub use super::hybrid_store::Dsv41HybridMoeStats;
pub(super) use super::hybrid_store::{
    HostT16LayerStore, HostT16MmapPool, build_dsv41_t16_store_in_memory,
    open_dsv41_t16_store_from_reader, plan_hybrid_slots_from_reader, plan_hybrid_slots_in_memory,
};

const MAX_LOOKAHEAD_PREFETCH_DECODE: usize = 1;
const MAX_LOOKAHEAD_PREFETCH_VERIFY: usize = 2;
const MAX_LOOKAHEAD_SEQ_LEN: usize = 16;
const MAX_PROMOTE_PER_LAYER: usize = 1;

/// Delegates directly to [`CudaHybridMoePool`].
pub(super) type HybridPrefetchResources = CudaHybridMoePool;

/// Delegates directly to [`CudaLayerExpertCache`].
pub(super) type GpuT16ExpertCache = CudaLayerExpertCache;

fn make_t16_gpu_weight(
    k_bits: u32,
    codes: CudaSlice<u8>,
    scales: CudaSlice<u16>,
    group_shift: u32,
) -> Result<GpuExpertWeight> {
    Ok(match k_bits {
        2 => GpuExpertWeight::T16K2 {
            codes,
            scales,
            group_shift,
        },
        3 => GpuExpertWeight::T16K3 {
            codes,
            scales,
            group_shift,
        },
        4 => GpuExpertWeight::T16K4 {
            codes,
            scales,
            group_shift,
        },
        5 => GpuExpertWeight::T16K5 {
            codes,
            scales,
            group_shift,
        },
        6 => GpuExpertWeight::T16K6 {
            codes,
            scales,
            group_shift,
        },
        7 => GpuExpertWeight::T16K7 {
            codes,
            scales,
            group_shift,
        },
        8 => GpuExpertWeight::T16K8 {
            codes,
            scales,
            group_shift,
        },
        other => bail!("unsupported T16 K={other} in hybrid GPU expert cache"),
    })
}

/// Allocates a generic [`CudaLayerExpertCache`] and wraps its uploaded CUDA slab buffers as
/// DeepSeek-V4.1 [`GpuExpertWeight`]s `(w1, w2, w3)`.
pub(super) fn build_dsv41_gpu_t16_cache(
    stream: &Arc<CudaStream>,
    host: HostT16LayerStore,
    cap_slots: usize,
    initial_experts: Option<&[usize]>,
) -> Result<(
    GpuT16ExpertCache,
    GpuExpertWeight,
    GpuExpertWeight,
    GpuExpertWeight,
)> {
    let (cache, slabs) =
        CudaLayerExpertCache::new_with_slabs(stream, host, cap_slots, initial_experts)?;
    let (w1_k, w2_k, gs) = (cache.w1_k, cache.w2_k, cache.group_shift);
    let w1 = make_t16_gpu_weight(w1_k, slabs.w1_codes, slabs.w1_scales, gs)?;
    let w3 = make_t16_gpu_weight(w1_k, slabs.w3_codes, slabs.w3_scales, gs)?;
    let w2 = make_t16_gpu_weight(w2_k, slabs.w2_codes, slabs.w2_scales, gs)?;
    Ok((cache, w1, w2, w3))
}

/// Accumulates one [`CudaLayerExpertCache`]'s stats into [`Dsv41HybridMoeStats`].
pub(super) fn accumulate_dsv41_hybrid_stats(
    cache: &GpuT16ExpertCache,
    dst: &mut Dsv41HybridMoeStats,
) {
    let s = cache.stats();
    dst.num_hybrid_layers += 1;
    dst.slots_per_layer_min = dst.slots_per_layer_min.min(s.slots_per_layer_min);
    dst.slots_per_layer_max = dst.slots_per_layer_max.max(s.slots_per_layer_max);
    dst.total_experts_per_layer = dst.total_experts_per_layer.max(s.total_experts_per_layer);
    dst.gpu_cache_bytes += s.device_cache_bytes;
    dst.host_store_bytes += s.backing_store_bytes;
    dst.total_expert_calls += s.total_expert_calls;
    dst.gpu_hits += s.hits;
    dst.cpu_misses += s.misses;
    dst.prefetch_launched += s.prefetch_launched;
    dst.prefetch_hits += s.prefetch_hits;
    dst.promotions += s.promotions;
}

fn lookahead_prefetch_limit(seq_len: usize, nonblocking_large: bool) -> usize {
    if seq_len == 1 {
        static VAL: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let env = *VAL.get_or_init(|| {
            std::env::var("SIPHON_HYBRID_DECODE_LOOKAHEAD")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
        });
        env.unwrap_or(if nonblocking_large {
            0
        } else {
            MAX_LOOKAHEAD_PREFETCH_DECODE
        })
    } else {
        static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *VAL.get_or_init(|| {
            std::env::var("SIPHON_HYBRID_VERIFY_LOOKAHEAD")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(MAX_LOOKAHEAD_PREFETCH_VERIFY)
        })
    }
}

fn lookahead_after_cpu_mode() -> u8 {
    static VAL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("SIPHON_HYBRID_LOOKAHEAD_AFTER_CPU")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(1)
    })
}

fn hybrid_profile_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("SIPHON_HYBRID_PROFILE")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
    })
}

/// Converts BF16 bits to F32 using AVX-512 when available.
#[inline]
fn bf16_slice_to_f32_fast(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime AVX-512F check passed and `src.len() == dst.len()`.
            unsafe { bf16_slice_to_f32_avx512(src, dst) };
            return;
        }
    }
    for (d, &bits) in dst.iter_mut().zip(src) {
        *d = bf16_bits_to_f32(bits);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bf16_slice_to_f32_avx512(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_castsi512_ps, _mm512_cvtepu16_epi32, _mm512_slli_epi32,
        _mm512_storeu_ps,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let v16 = _mm256_loadu_si256(s_ptr.add(i).cast());
            let v32 = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(v16));
            _mm512_storeu_ps(d_ptr.add(i), _mm512_castsi512_ps(v32));
        }
        i += 16;
    }
    while i < n {
        dst[i] = bf16_bits_to_f32(src[i]);
        i += 1;
    }
}

/// Converts F32 to round-to-nearest-even BF16 bits using AVX-512F when available.
#[inline]
fn f32_slice_to_bf16_fast(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime AVX-512F check passed and `src.len() == dst.len()`.
            unsafe { f32_slice_to_bf16_avx512(src, dst) };
            return;
        }
    }
    for (d, &val) in dst.iter_mut().zip(src) {
        *d = bf16::from_f32(val).to_bits();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn f32_slice_to_bf16_avx512(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::{
        _mm256_storeu_si256, _mm512_add_epi32, _mm512_and_epi32, _mm512_castps_si512,
        _mm512_cvtepi32_epi16, _mm512_loadu_ps, _mm512_set1_epi32, _mm512_srli_epi32,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let v_bias = _mm512_set1_epi32(0x7FFF);
    let v_one = _mm512_set1_epi32(1);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let bits = _mm512_castps_si512(_mm512_loadu_ps(s_ptr.add(i)));
            let lsb = _mm512_and_epi32(_mm512_srli_epi32::<16>(bits), v_one);
            let rounded = _mm512_add_epi32(bits, _mm512_add_epi32(v_bias, lsb));
            let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(rounded));
            _mm256_storeu_si256(d_ptr.add(i).cast(), packed);
        }
        i += 16;
    }
    while i < n {
        dst[i] = bf16::from_f32(src[i]).to_bits();
        i += 1;
    }
}

struct HybridPhaseTimers {
    calls: AtomicU64,
    router_sync_ns: AtomicU64,
    gpu_launch_ns: AtomicU64,
    cpu_pool_ns: AtomicU64,
    cpu_htod_ns: AtomicU64,
    total_ns: AtomicU64,
}

static HYBRID_TIMERS: HybridPhaseTimers = HybridPhaseTimers {
    calls: AtomicU64::new(0),
    router_sync_ns: AtomicU64::new(0),
    gpu_launch_ns: AtomicU64::new(0),
    cpu_pool_ns: AtomicU64::new(0),
    cpu_htod_ns: AtomicU64::new(0),
    total_ns: AtomicU64::new(0),
};

// ---------------------------------------------------------------------------
// Per-State Pinned Host Scratch for Zero-Alloc Hybrid MoE Execution
// ---------------------------------------------------------------------------

/// Reusable pinned host buffers and scratch `Vec`s for hybrid GPU+CPU MoE layers, allocated only
/// when [`super::Dsv41CudaEngine::has_hybrid_moe`] is `true`.
pub(super) struct HybridHostScratch {
    cap_seq: usize,
    max_topk: usize,
    d: usize,
    topk_ids_pin: PinnedBuf<u32>,
    topk_weights_pin: PinnedBuf<f32>,
    prefetch_ids_pin: PinnedBuf<u32>,
    x_in_pin: PinnedBuf<u16>,
    cpu_out_pin: PinnedBuf<u16>,
    cpu_out_copy_done: CudaEvent,
    cpu_out_in_flight: bool,
    csr_unique_pin: PinnedBuf<u32>,
    csr_offsets_pin: PinnedBuf<u32>,
    csr_tok_slots_pin: PinnedBuf<u32>,
    csr_num_unique_pin: PinnedBuf<u32>,
    csr_htod_done: CudaEvent,
    csr_htod_in_flight: bool,
    x_f32: Vec<f32>,
    cpu_out_f32: Vec<f32>,
    resident_mask: Vec<bool>,
    partition: HybridPartitionOut,
}

impl Drop for HybridHostScratch {
    fn drop(&mut self) {
        if self.cpu_out_in_flight {
            let _ = self.cpu_out_copy_done.synchronize();
            self.cpu_out_in_flight = false;
        }
        if self.csr_htod_in_flight {
            let _ = self.csr_htod_done.synchronize();
            self.csr_htod_in_flight = false;
        }
    }
}

impl HybridHostScratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cap_seq: usize,
        max_topk: usize,
        d: usize,
    ) -> Result<Self> {
        let (cap_seq, max_topk) = (cap_seq.max(1), max_topk.max(1));
        let cap_slots = cap_seq * max_topk;
        let ctx = stream.context();
        Ok(Self {
            cap_seq,
            max_topk,
            d,
            topk_ids_pin: PinnedBuf::<u32>::zeros(stream, cap_slots)?,
            topk_weights_pin: PinnedBuf::<f32>::zeros(stream, cap_slots)?,
            prefetch_ids_pin: PinnedBuf::<u32>::zeros(stream, max_topk)?,
            x_in_pin: PinnedBuf::<u16>::zeros(stream, cap_seq * d)?,
            cpu_out_pin: PinnedBuf::<u16>::zeros(stream, cap_seq * d)?,
            cpu_out_copy_done: ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .context("creating hybrid cpu_out_copy_done event")?,
            cpu_out_in_flight: false,
            csr_unique_pin: PinnedBuf::<u32>::zeros(stream, cap_slots)?,
            csr_offsets_pin: PinnedBuf::<u32>::zeros(stream, cap_slots + 1)?,
            csr_tok_slots_pin: PinnedBuf::<u32>::zeros(stream, cap_slots)?,
            csr_num_unique_pin: PinnedBuf::<u32>::zeros(stream, 1)?,
            csr_htod_done: ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .context("creating hybrid csr_htod_done event")?,
            csr_htod_in_flight: false,
            x_f32: vec![0.0f32; cap_seq * d],
            cpu_out_f32: vec![0.0f32; cap_seq * d],
            resident_mask: Vec::new(),
            partition: HybridPartitionOut::default(),
        })
    }

    #[must_use]
    pub(super) const fn max_topk(&self) -> usize {
        self.max_topk
    }

    pub(super) fn ensure_seq_len(
        &mut self,
        stream: &Arc<CudaStream>,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len <= self.cap_seq {
            return Ok(());
        }
        self.wait_cpu_out_free()?;
        self.wait_csr_htod_free()?;
        let next = seq_len.next_power_of_two().max(self.cap_seq * 2);
        *self = Self::new(stream, next, self.max_topk, self.d)?;
        Ok(())
    }

    fn wait_cpu_out_free(&mut self) -> Result<()> {
        if self.cpu_out_in_flight {
            self.cpu_out_copy_done.synchronize()?;
            self.cpu_out_in_flight = false;
        }
        Ok(())
    }

    fn wait_csr_htod_free(&mut self) -> Result<()> {
        if self.csr_htod_in_flight {
            self.csr_htod_done.synchronize()?;
            self.csr_htod_in_flight = false;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Overlapped Hybrid GPU+CPU MoE Execution + Rung-0 Lookahead Prefetch
// ---------------------------------------------------------------------------

#[expect(clippy::too_many_arguments, reason = "GPU router helper")]
fn launch_router_gpu_ptr(
    kernels: &Dsv41CudaKernels,
    stream: &CudaStream,
    moe: &GpuMoeWeights,
    x_in_ptr: u64,
    router_bf16: &CudaSlice<u16>,
    router_f32: &CudaSlice<f32>,
    topk_ids_out: &CudaSlice<u32>,
    topk_weights_out: &CudaSlice<f32>,
    seq_len: usize,
    top_n: usize,
    inv_t: f32,
    scoring_func: Dsv41ScoringFunc,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<()> {
    let n_exp = moe.gate_weight.out_dim();
    kernels.launch_linear(
        stream,
        &moe.gate_weight,
        x_in_ptr,
        router_bf16.device_ptr(stream).0,
        seq_len,
    )?;
    kernels.launch_bf16_to_f32_scale(
        stream,
        router_bf16.device_ptr(stream).0,
        router_f32.device_ptr(stream).0,
        seq_len * n_exp,
        inv_t,
    )?;
    kernels.launch_moe_router_group_topk(
        stream,
        router_f32.device_ptr(stream).0,
        moe.gate_bias.device_ptr(stream).0,
        topk_ids_out.device_ptr(stream).0,
        topk_weights_out.device_ptr(stream).0,
        seq_len,
        n_exp,
        top_n,
        scoring_func,
        norm_topk_prob && top_n > 1,
        routed_scaling_factor,
    )
}

#[expect(clippy::too_many_arguments, reason = "GPU shared-expert helper")]
fn launch_shared_expert_gpu(
    kernels: &Dsv41CudaKernels,
    stream: &CudaStream,
    moe: &GpuMoeWeights,
    x_in_gpu: &CudaSlice<u16>,
    sh_gate: &CudaSlice<u16>,
    sh_up: &CudaSlice<u16>,
    sh_act: &CudaSlice<u16>,
    dst_gpu: &CudaSlice<u16>,
    seq_len: usize,
    inter: usize,
    swiglu_limit: f32,
) -> Result<()> {
    kernels.launch_linear(
        stream,
        &moe.shared_w1,
        x_in_gpu.device_ptr(stream).0,
        sh_gate.device_ptr(stream).0,
        seq_len,
    )?;
    kernels.launch_linear(
        stream,
        &moe.shared_w3,
        x_in_gpu.device_ptr(stream).0,
        sh_up.device_ptr(stream).0,
        seq_len,
    )?;
    kernels.launch_clipped_swiglu(
        stream,
        sh_gate.device_ptr(stream).0,
        sh_up.device_ptr(stream).0,
        sh_act.device_ptr(stream).0,
        seq_len * inter,
        swiglu_limit,
    )?;
    kernels.launch_linear(
        stream,
        &moe.shared_w2,
        sh_act.device_ptr(stream).0,
        dst_gpu.device_ptr(stream).0,
        seq_len,
    )
}

#[must_use]
pub(super) fn hybrid_lookahead_next_layer<'a>(
    cache: &GpuT16ExpertCache,
    next_layer: Option<&'a GpuLayerWeights>,
    prefetch_res: Option<&HybridPrefetchResources>,
    enable_prefetch: bool,
    seq_len: usize,
) -> Option<(&'a GpuLayerWeights, &'a Arc<GpuT16ExpertCache>)> {
    let nonblocking_large = cache.max_expert_bytes() >= LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES;
    let allow_lookahead = seq_len <= MAX_LOOKAHEAD_SEQ_LEN
        && lookahead_prefetch_limit(seq_len, nonblocking_large) > 0;
    if allow_lookahead && enable_prefetch && prefetch_res.is_some() {
        next_layer.and_then(|nl| nl.ffn.hybrid_cache.as_ref().map(|c| (nl, c)))
    } else {
        None
    }
}

/// Graph-capturable GPU router launch for a hybrid `T16` MoE layer.
#[expect(
    clippy::too_many_arguments,
    reason = "graph-capturable hybrid MoE router + lookahead router launcher"
)]
pub(super) fn enqueue_hybrid_routers_gpu(
    kernels: &Dsv41CudaKernels,
    stream: &CudaStream,
    moe: &GpuMoeWeights,
    cache: &GpuT16ExpertCache,
    next_layer: Option<&GpuLayerWeights>,
    prefetch_res: Option<&HybridPrefetchResources>,
    enable_prefetch: bool,
    x_in_gpu: &CudaSlice<u16>,
    router_logits_bf16_gpu: &CudaSlice<u16>,
    router_logits_f32_gpu: &CudaSlice<f32>,
    topk_ids_gpu: &CudaSlice<u32>,
    topk_weights_gpu: &CudaSlice<f32>,
    prefetch_topk_ids_gpu: &CudaSlice<u32>,
    prefetch_topk_weights_gpu: &CudaSlice<f32>,
    seq_len: usize,
    d: usize,
    topk_exp: usize,
    next_topk_exp: usize,
    max_topk: usize,
    scoring_func: Dsv41ScoringFunc,
    gate_temp: f32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> Result<usize> {
    let top_n = topk_exp.min(moe.gate_weight.out_dim());
    let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
        1.0
    } else {
        1.0 / gate_temp.max(1.0e-6)
    };
    let x_in_ptr = x_in_gpu.device_ptr(stream).0;
    launch_router_gpu_ptr(
        kernels,
        stream,
        moe,
        x_in_ptr,
        router_logits_bf16_gpu,
        router_logits_f32_gpu,
        topk_ids_gpu,
        topk_weights_gpu,
        seq_len,
        top_n,
        inv_t,
        scoring_func,
        norm_topk_prob,
        routed_scaling_factor,
    )?;
    let mut nodes = 3usize;

    if let Some((nl, _)) =
        hybrid_lookahead_next_layer(cache, next_layer, prefetch_res, enable_prefetch, seq_len)
    {
        let next_top_n_eff = next_topk_exp
            .min(nl.ffn.gate_weight.out_dim())
            .min(max_topk);
        let x_last_ptr = x_in_ptr + ((seq_len - 1) * d * size_of::<u16>()) as u64;
        launch_router_gpu_ptr(
            kernels,
            stream,
            &nl.ffn,
            x_last_ptr,
            router_logits_bf16_gpu,
            router_logits_f32_gpu,
            prefetch_topk_ids_gpu,
            prefetch_topk_weights_gpu,
            1,
            next_top_n_eff,
            inv_t,
            scoring_func,
            norm_topk_prob,
            routed_scaling_factor,
        )?;
        nodes += 3;
    }
    Ok(nodes)
}

/// Runs one hybrid `T16` MoE layer with 3-way hardware overlap (GPU CSR hits, async PCIe DMA
/// prefetch/promotion via [`CudaHybridMoePool`], and host CPU SIMD `T16CpuPool` misses).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "coordinates GPU router, 3-way overlapped GPU/DMA/CPU MoE execution, and pinned host buffers"
)]
pub(super) fn run_hybrid_moe_gpu(
    kernels: &Dsv41CudaKernels,
    stream: &Arc<CudaStream>,
    moe: &GpuMoeWeights,
    cache: &Arc<GpuT16ExpertCache>,
    next_layer: Option<&GpuLayerWeights>,
    prefetch_res: Option<&HybridPrefetchResources>,
    enable_prefetch: bool,
    absvq_cbs: &GpuAbsVqCodebooks,
    x_in_gpu: &CudaSlice<u16>,
    router_logits_bf16_gpu: &CudaSlice<u16>,
    router_logits_f32_gpu: &CudaSlice<f32>,
    topk_ids_gpu: &CudaSlice<u32>,
    topk_weights_gpu: &CudaSlice<f32>,
    prefetch_topk_ids_gpu: &CudaSlice<u32>,
    prefetch_topk_weights_gpu: &CudaSlice<f32>,
    csr: &GpuMoeCsrScratch,
    expert_hidden_gpu: &CudaSlice<u16>,
    sh_gate_gpu: &CudaSlice<u16>,
    sh_up_gpu: &CudaSlice<u16>,
    sh_act_gpu: &CudaSlice<u16>,
    sh_out_gpu: &CudaSlice<u16>,
    cpu_out_gpu: &CudaSlice<u16>,
    out_gpu: &CudaSlice<u16>,
    host_scratch: &mut HybridHostScratch,
    seq_len: usize,
    d: usize,
    inter: usize,
    topk_exp: usize,
    next_topk_exp: usize,
    scoring_func: Dsv41ScoringFunc,
    gate_temp: f32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    swiglu_limit: f32,
    routers_already_launched: bool,
) -> Result<()> {
    let prof = hybrid_profile_enabled();
    let t0 = prof.then(std::time::Instant::now);
    host_scratch.ensure_seq_len(stream, seq_len)?;
    let top_n = topk_exp.min(moe.gate_weight.out_dim());
    let cu_stream = stream.cu_stream();
    let x_in_ptr = x_in_gpu.device_ptr(stream).0;
    let next_hybrid_cache =
        hybrid_lookahead_next_layer(cache, next_layer, prefetch_res, enable_prefetch, seq_len);
    let next_top_n_eff = next_hybrid_cache.map_or(0, |(nl, _)| {
        next_topk_exp
            .min(nl.ffn.gate_weight.out_dim())
            .min(host_scratch.max_topk)
    });

    if !routers_already_launched {
        let _ = enqueue_hybrid_routers_gpu(
            kernels,
            stream,
            moe,
            cache,
            next_layer,
            prefetch_res,
            enable_prefetch,
            x_in_gpu,
            router_logits_bf16_gpu,
            router_logits_f32_gpu,
            topk_ids_gpu,
            topk_weights_gpu,
            prefetch_topk_ids_gpu,
            prefetch_topk_weights_gpu,
            seq_len,
            d,
            topk_exp,
            next_topk_exp,
            host_scratch.max_topk,
            scoring_func,
            gate_temp,
            norm_topk_prob,
            routed_scaling_factor,
        )?;
    }

    let n_slots_total = seq_len * top_n;
    let n_x_elems = seq_len * d;
    // SAFETY: pinned slices have capacity >= transfer lengths and are synchronized right below.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            host_scratch
                .topk_ids_pin
                .as_mut_slice()
                .as_mut_ptr()
                .cast::<c_void>(),
            topk_ids_gpu.device_ptr(stream).0,
            n_slots_total * size_of::<u32>(),
            cu_stream,
        )
        .result()
        .context("DtoH topk_ids in hybrid MoE")?;
        sys::cuMemcpyDtoHAsync_v2(
            host_scratch
                .topk_weights_pin
                .as_mut_slice()
                .as_mut_ptr()
                .cast::<c_void>(),
            topk_weights_gpu.device_ptr(stream).0,
            n_slots_total * size_of::<f32>(),
            cu_stream,
        )
        .result()
        .context("DtoH topk_weights in hybrid MoE")?;
        sys::cuMemcpyDtoHAsync_v2(
            host_scratch
                .x_in_pin
                .as_mut_slice()
                .as_mut_ptr()
                .cast::<c_void>(),
            x_in_ptr,
            n_x_elems * size_of::<u16>(),
            cu_stream,
        )
        .result()
        .context("DtoH x_in in hybrid MoE")?;
    }

    if next_hybrid_cache.is_some() && next_top_n_eff > 0 {
        // SAFETY: `prefetch_ids_pin` has capacity >= `next_top_n_eff`; synchronized right below.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host_scratch
                    .prefetch_ids_pin
                    .as_mut_slice()
                    .as_mut_ptr()
                    .cast::<c_void>(),
                prefetch_topk_ids_gpu.device_ptr(stream).0,
                next_top_n_eff * size_of::<u32>(),
                cu_stream,
            )
            .result()
            .context("DtoH prefetch_topk_ids in hybrid MoE")?;
        }
    }

    stream.synchronize()?;
    let t1 = prof.then(std::time::Instant::now);

    let moe_spec_cfg = MoeSpecConfig::from_env();
    let moe_spec_weights_dirty = if let Some(miss_budget) = moe_spec_cfg
        .miss_budget
        .filter(|_| moe_spec_cfg.should_apply_cache_aware(seq_len, top_n))
    {
        cache.fill_residency_mask(&mut host_scratch.resident_mask);
        let stats = apply_cache_aware_moe_spec_budget_host(
            &mut host_scratch.topk_ids_pin.as_mut_slice()[..n_slots_total],
            &mut host_scratch.topk_weights_pin.as_mut_slice()[..n_slots_total],
            &host_scratch.resident_mask[..cache.num_experts],
            seq_len,
            top_n,
            cache.num_experts,
            miss_budget,
            moe_spec_cfg.renorm,
        );
        stats.pruned_slots > 0
    } else if moe_spec_cfg.should_apply(seq_len, top_n) {
        let stats = apply_moe_spec_budget_host(
            &mut host_scratch.topk_ids_pin.as_mut_slice()[..n_slots_total],
            &mut host_scratch.topk_weights_pin.as_mut_slice()[..n_slots_total],
            seq_len,
            top_n,
            cache.num_experts,
            moe_spec_cfg.effective_budget(top_n),
            moe_spec_cfg.renorm,
        );
        stats.pruned_slots > 0
    } else {
        false
    };

    cache.lookup_and_partition(
        stream,
        &host_scratch.topk_ids_pin.as_slice()[..n_slots_total],
        &host_scratch.topk_weights_pin.as_slice()[..n_slots_total],
        seq_len,
        top_n,
        &mut host_scratch.partition,
    )?;

    let n_unique_gpu = host_scratch.partition.unique_slot_ids.len();
    let n_hits = host_scratch.partition.sorted_tok_slot.len();

    if n_unique_gpu > 0 {
        host_scratch.wait_csr_htod_free()?;
        host_scratch.csr_unique_pin.as_mut_slice()[..n_unique_gpu]
            .copy_from_slice(&host_scratch.partition.unique_slot_ids);
        host_scratch.csr_offsets_pin.as_mut_slice()[..=n_unique_gpu]
            .copy_from_slice(&host_scratch.partition.csr_offsets);
        host_scratch.csr_tok_slots_pin.as_mut_slice()[..n_hits]
            .copy_from_slice(&host_scratch.partition.sorted_tok_slot);
        host_scratch.csr_num_unique_pin.as_mut_slice()[0] = n_unique_gpu as u32;
        // SAFETY: pinned CSR buffers hold initialized values guarded by `csr_htod_done`.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                csr.unique_expert_ids.device_ptr(stream).0,
                host_scratch
                    .csr_unique_pin
                    .as_slice()
                    .as_ptr()
                    .cast::<c_void>(),
                n_unique_gpu * size_of::<u32>(),
                cu_stream,
            )
            .result()
            .context("HtoD csr.unique_expert_ids in hybrid MoE")?;
            sys::cuMemcpyHtoDAsync_v2(
                csr.csr_offsets.device_ptr(stream).0,
                host_scratch
                    .csr_offsets_pin
                    .as_slice()
                    .as_ptr()
                    .cast::<c_void>(),
                (n_unique_gpu + 1) * size_of::<u32>(),
                cu_stream,
            )
            .result()
            .context("HtoD csr.csr_offsets in hybrid MoE")?;
            sys::cuMemcpyHtoDAsync_v2(
                csr.sorted_tok_slot.device_ptr(stream).0,
                host_scratch
                    .csr_tok_slots_pin
                    .as_slice()
                    .as_ptr()
                    .cast::<c_void>(),
                n_hits * size_of::<u32>(),
                cu_stream,
            )
            .result()
            .context("HtoD csr.sorted_tok_slot in hybrid MoE")?;
            sys::cuMemcpyHtoDAsync_v2(
                csr.num_unique_out.device_ptr(stream).0,
                host_scratch
                    .csr_num_unique_pin
                    .as_slice()
                    .as_ptr()
                    .cast::<c_void>(),
                size_of::<u32>(),
                cu_stream,
            )
            .result()
            .context("HtoD csr.num_unique_out in hybrid MoE")?;
            if moe_spec_weights_dirty {
                sys::cuMemcpyHtoDAsync_v2(
                    topk_weights_gpu.device_ptr(stream).0,
                    host_scratch
                        .topk_weights_pin
                        .as_slice()
                        .as_ptr()
                        .cast::<c_void>(),
                    n_slots_total * size_of::<f32>(),
                    cu_stream,
                )
                .result()
                .context("HtoD moe_spec topk_weights in hybrid MoE")?;
            }
        }
        host_scratch.csr_htod_done.record(stream)?;
        host_scratch.csr_htod_in_flight = true;

        launch_shared_expert_gpu(
            kernels,
            stream,
            moe,
            x_in_gpu,
            sh_gate_gpu,
            sh_up_gpu,
            sh_act_gpu,
            sh_out_gpu,
            seq_len,
            inter,
            swiglu_limit,
        )?;
        kernels.launch_moe_t16_csr_raw_ptrs(
            stream,
            absvq_cbs,
            x_in_gpu,
            topk_weights_gpu,
            csr,
            expert_hidden_gpu,
            out_gpu,
            cache.w1_codes_ptr,
            cache.w1_scales_ptr,
            cache.w3_codes_ptr,
            cache.w3_scales_ptr,
            cache.w2_codes_ptr,
            cache.w2_scales_ptr,
            cache.w1_k,
            cache.w2_k,
            cache.group_shift,
            seq_len,
            top_n,
            n_unique_gpu,
            d,
            inter,
            swiglu_limit,
        )?;
        kernels.launch_add_inplace(
            stream,
            out_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            n_x_elems,
        )?;
        cache.record_compute_done(stream)?;
    } else {
        launch_shared_expert_gpu(
            kernels,
            stream,
            moe,
            x_in_gpu,
            sh_gate_gpu,
            sh_up_gpu,
            sh_act_gpu,
            out_gpu,
            seq_len,
            inter,
            swiglu_limit,
        )?;
    }

    let nonblocking_large = cache.max_expert_bytes() >= LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES;
    let max_lookahead = lookahead_prefetch_limit(seq_len, nonblocking_large);
    let after_mode = lookahead_after_cpu_mode();
    let defer_lookahead_after_cpu = after_mode >= 2 || (after_mode == 1 && seq_len > 1);
    let lookahead_job = if let Some((_, next_cache)) = next_hybrid_cache
        && next_top_n_eff > 0
        && max_lookahead > 0
    {
        let ids: Vec<usize> = host_scratch.prefetch_ids_pin.as_slice()[..next_top_n_eff]
            .iter()
            .map(|&id| id as usize)
            .collect();
        Some((Arc::clone(next_cache), ids))
    } else {
        None
    };
    let mut deferred_lookahead = if defer_lookahead_after_cpu {
        lookahead_job
    } else {
        if let Some(pref) = prefetch_res
            && let Some((next_cache, ids)) = lookahead_job
        {
            pref.submit(next_cache, ids.clone(), ids, max_lookahead, true, None);
        }
        None
    };

    let t2 = prof.then(std::time::Instant::now);
    let mut t3_opt = t2;
    if host_scratch.partition.has_cpu_misses {
        let x_bf16 = &host_scratch.x_in_pin.as_slice()[..n_x_elems];
        bf16_slice_to_f32_fast(x_bf16, &mut host_scratch.x_f32[..n_x_elems]);
        host_scratch.cpu_out_f32[..n_x_elems].fill(0.0);

        T16CpuPool::global().run_experts_indexed_batch_swiglu_accumulate(
            &host_scratch.x_f32[..n_x_elems],
            &host_scratch.partition.cpu_misses_per_tok[..seq_len],
            |exp_id| cache.host.expert_view(exp_id),
            d,
            inter,
            swiglu_limit,
            &mut host_scratch.cpu_out_f32[..n_x_elems],
        );
        t3_opt = prof.then(std::time::Instant::now);

        host_scratch.wait_cpu_out_free()?;
        let out_pin = &mut host_scratch.cpu_out_pin.as_mut_slice()[..n_x_elems];
        f32_slice_to_bf16_fast(&host_scratch.cpu_out_f32[..n_x_elems], out_pin);
        // SAFETY: `cpu_out_pin` holds `n_x_elems` initialized BF16 values guarded by `cpu_out_copy_done`.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                cpu_out_gpu.device_ptr(stream).0,
                host_scratch
                    .cpu_out_pin
                    .as_slice()
                    .as_ptr()
                    .cast::<c_void>(),
                n_x_elems * size_of::<u16>(),
                cu_stream,
            )
            .result()
            .context("HtoD cpu_out in hybrid MoE")?;
        }
        host_scratch.cpu_out_copy_done.record(stream)?;
        host_scratch.cpu_out_in_flight = true;

        kernels.launch_add_inplace(
            stream,
            out_gpu.device_ptr(stream).0,
            cpu_out_gpu.device_ptr(stream).0,
            n_x_elems,
        )?;
    }

    if let Some(pref) = prefetch_res {
        if let Some((next_cache, ids)) = deferred_lookahead.take() {
            pref.submit(next_cache, ids.clone(), ids, max_lookahead, true, None);
        }
        let max_prom = if seq_len > MAX_LOOKAHEAD_SEQ_LEN {
            prefill_promote_limit()
        } else {
            MAX_PROMOTE_PER_LAYER
        };
        if !host_scratch.partition.promote_candidates.is_empty() && max_prom > 0 {
            pref.submit(
                Arc::clone(cache),
                host_scratch.partition.promote_candidates.clone(),
                Vec::new(),
                max_prom,
                false,
                Some(host_scratch.partition.cur_tick),
            );
        }
    }
    if let (Some(ts0), Some(ts1), Some(ts2), Some(ts3)) = (t0, t1, t2, t3_opt) {
        let ts4 = std::time::Instant::now();
        let to_u64 = |d: std::time::Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        let rs_ns = to_u64(ts1.saturating_duration_since(ts0));
        let gl_ns = to_u64(ts2.saturating_duration_since(ts1));
        let cpu_ns = to_u64(ts3.saturating_duration_since(ts2));
        let htod_ns = to_u64(ts4.saturating_duration_since(ts3));
        let tot_ns = to_u64(ts4.saturating_duration_since(ts0));
        HYBRID_TIMERS
            .router_sync_ns
            .fetch_add(rs_ns, Ordering::Relaxed);
        HYBRID_TIMERS
            .gpu_launch_ns
            .fetch_add(gl_ns, Ordering::Relaxed);
        HYBRID_TIMERS
            .cpu_pool_ns
            .fetch_add(cpu_ns, Ordering::Relaxed);
        HYBRID_TIMERS
            .cpu_htod_ns
            .fetch_add(htod_ns, Ordering::Relaxed);
        HYBRID_TIMERS.total_ns.fetch_add(tot_ns, Ordering::Relaxed);
        let n = HYBRID_TIMERS.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if seq_len >= 64 && n.is_multiple_of(40) {
            let n_cpu_entries: usize = host_scratch.partition.cpu_misses_per_tok[..seq_len]
                .iter()
                .map(Vec::len)
                .sum();
            eprintln!(
                "[dsv41-hybrid-prefill-prof] seq_len={seq_len} gpu_uniq={n_unique_gpu} gpu_hits={n_hits} cpu_entries={n_cpu_entries} | rs={:.0}us gl={:.0}us cpu={:.0}us htod={:.0}us tot={:.0}us",
                rs_ns as f64 / 1e3,
                gl_ns as f64 / 1e3,
                cpu_ns as f64 / 1e3,
                htod_ns as f64 / 1e3,
                tot_ns as f64 / 1e3,
            );
        }
        if n.is_multiple_of(1600) {
            let nf = n as f64;
            let rs = HYBRID_TIMERS.router_sync_ns.load(Ordering::Relaxed) as f64 / (nf * 1e3);
            let gl = HYBRID_TIMERS.gpu_launch_ns.load(Ordering::Relaxed) as f64 / (nf * 1e3);
            let cp = HYBRID_TIMERS.cpu_pool_ns.load(Ordering::Relaxed) as f64 / (nf * 1e3);
            let ch = HYBRID_TIMERS.cpu_htod_ns.load(Ordering::Relaxed) as f64 / (nf * 1e3);
            let tot = HYBRID_TIMERS.total_ns.load(Ordering::Relaxed) as f64 / (nf * 1e3);
            eprintln!(
                "[dsv41-hybrid-prof] calls={n} avg/layer: router+attn_sync={rs:.0}us gpu_launch={gl:.0}us cpu_pool={cp:.0}us cpu_htod={ch:.0}us total={tot:.0}us"
            );
        }
    }
    Ok(())
}
