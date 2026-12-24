//! Generic NVIDIA CUDA Hybrid GPU+CPU `T16` MoE expert cache & async HtoD prefetch pool built
//! on [`ExpertSlruTracker`] and [`T16WeightStore`].

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr as _, sys};

use super::t16_store::T16WeightStore;
use super::{ExpertSlruTracker, MoeCacheStats};
use crate::gpu::PinnedBuf;
use crate::moe_spec::MOE_SPEC_PRUNED_ID;

const PREFETCH_STAGING_SLOTS: usize = 6;
/// Expert byte-size threshold above which DMA waits stay non-blocking (falling back to CPU SIMD
/// for the single in-flight step instead of stalling the GPU stream).
pub const LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES: usize = 512 * 1024;
const MAX_QUEUED_PREFETCH_JOBS: usize = 3;
const MAX_LOOKAHEAD_SEQ_LEN: usize = 16;
const DEFAULT_LARGE_PROMOTE_HITS: u16 = 2;

fn large_promote_hits_threshold() -> u16 {
    static VAL: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("SIPHON_HYBRID_PROMOTE_HITS")
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .unwrap_or(DEFAULT_LARGE_PROMOTE_HITS)
            .max(1)
    })
}

/// Prefill recurring-miss promotion limit per layer (`SIPHON_HYBRID_PREFILL_PROMOTE`, default `2`).
#[must_use]
pub fn prefill_promote_limit() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("SIPHON_HYBRID_PREFILL_PROMOTE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2)
    })
}

/// VRAM expert cache admission and replacement policy (`SIPHON_HYBRID_CACHE_POLICY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridCachePolicy {
    /// Legacy plain LRU: all tokens update recency and promotions.
    Lru,
    /// Anchor-only speculative admission: draft slots `tok >= 1` read VRAM hits freely without
    /// polluting recency or triggering PCIe DMA promotions.
    AnchorLru,
    /// Anchor-only speculative admission + aged-TinyLFU Zipf-protected eviction.
    AnchorLfu,
}

impl HybridCachePolicy {
    /// Reads `SIPHON_HYBRID_CACHE_POLICY=lru|anchor_lru|anchor_lfu` (default `AnchorLru`).
    #[must_use]
    pub fn from_env() -> Self {
        static VAL: std::sync::OnceLock<HybridCachePolicy> = std::sync::OnceLock::new();
        *VAL.get_or_init(|| {
            match std::env::var("SIPHON_HYBRID_CACHE_POLICY")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("lru") => Self::Lru,
                Some("anchor_lfu" | "anchor-lfu") => Self::AnchorLfu,
                _ => Self::AnchorLru,
            }
        })
    }

    #[inline]
    #[must_use]
    pub const fn anchor_only_verify_admission(self) -> bool {
        matches!(self, Self::AnchorLru | Self::AnchorLfu)
    }

    #[inline]
    #[must_use]
    pub const fn frequency_protected_eviction(self) -> bool {
        matches!(self, Self::AnchorLfu)
    }
}

/// Copies `src` into `dst` using non-temporal streaming stores (`vmovntdq`) on x86_64 AVX-512
/// when `len >= 4096` to avoid RFO DDR5 read traffic and L3 cache pollution.
#[inline]
pub fn copy_bytes_streaming_nt(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 4096 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime AVX-512F check passed and `dst.len() == src.len()`.
            unsafe { copy_bytes_streaming_nt_avx512(dst.as_mut_ptr(), src.as_ptr(), dst.len()) };
            return;
        }
    }
    dst.copy_from_slice(src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn copy_bytes_streaming_nt_avx512(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{_mm_sfence, _mm512_loadu_si512, _mm512_stream_si512};
    let mut off = 0usize;
    let align_rem = (dst as usize) & 63;
    if align_rem != 0 {
        let head = (64 - align_rem).min(len);
        // SAFETY: `head <= len`, non-overlapping slices.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        off = head;
    }
    while off + 256 <= len {
        // SAFETY: `dst.add(off)` is 64-byte aligned and `off + 256 <= len`.
        unsafe {
            let v0 = _mm512_loadu_si512(src.add(off).cast());
            let v1 = _mm512_loadu_si512(src.add(off + 64).cast());
            let v2 = _mm512_loadu_si512(src.add(off + 128).cast());
            let v3 = _mm512_loadu_si512(src.add(off + 192).cast());
            _mm512_stream_si512(dst.add(off).cast(), v0);
            _mm512_stream_si512(dst.add(off + 64).cast(), v1);
            _mm512_stream_si512(dst.add(off + 128).cast(), v2);
            _mm512_stream_si512(dst.add(off + 192).cast(), v3);
        }
        off += 256;
    }
    while off + 64 <= len {
        // SAFETY: `dst.add(off)` is 64-byte aligned and `off + 64 <= len`.
        unsafe {
            let v = _mm512_loadu_si512(src.add(off).cast());
            _mm512_stream_si512(dst.add(off).cast(), v);
        }
        off += 64;
    }
    if off < len {
        // SAFETY: remaining tail within bounds.
        unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off) };
    }
    _mm_sfence();
}

/// Uploads a little-endian `u16` byte slice to CUDA VRAM.
pub fn htod_le_u16_slice(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u16>> {
    ensure!(bytes.len().is_multiple_of(2));
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` accepts every bit pattern; `align_to` validates alignment.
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

/// Reusable GPU-hit CSR + CPU-miss partition buffer populated by
/// [`CudaLayerExpertCache::lookup_and_partition`].
#[derive(Default)]
pub struct HybridPartitionOut {
    pub unique_slot_ids: Vec<u32>,
    pub csr_offsets: Vec<u32>,
    pub sorted_tok_slot: Vec<u32>,
    slot_hits: Vec<(u32, u32)>,
    pub cpu_misses_per_tok: Vec<Vec<(usize, f32)>>,
    pub has_cpu_misses: bool,
    pub promote_candidates: Vec<usize>,
    pub cur_tick: u64,
}

struct CudaCacheMeta {
    tracker: ExpertSlruTracker,
    slot_ready_events: Vec<CudaEvent>,
    slot_pending: Vec<bool>,
    last_compute_done: CudaEvent,
    has_compute_done: bool,
}

#[derive(Default)]
struct LayerAtomicStats {
    total_expert_calls: AtomicU64,
    gpu_hits: AtomicU64,
    cpu_misses: AtomicU64,
    prefetch_launched: AtomicU64,
    prefetch_hits: AtomicU64,
    promotions: AtomicU64,
    evictions: AtomicU64,
    bytes_read: AtomicU64,
}

/// Generic per-layer CUDA VRAM `T16` expert cache backed by [`T16WeightStore`] and
/// [`ExpertSlruTracker`].
pub struct CudaLayerExpertCache {
    pub host: T16WeightStore,
    pub cap_slots: usize,
    pub num_experts: usize,
    pub w1_k: u32,
    pub w2_k: u32,
    pub group_shift: u32,
    pub w1_codes_ptr: u64,
    pub w1_scales_ptr: u64,
    pub w3_codes_ptr: u64,
    pub w3_scales_ptr: u64,
    pub w2_codes_ptr: u64,
    pub w2_scales_ptr: u64,
    gpu_cache_bytes: u64,
    meta: Mutex<CudaCacheMeta>,
    pending_jobs: (Mutex<usize>, Condvar),
    stats: LayerAtomicStats,
}

/// Uploaded CUDA device buffers for the cached `T16` expert slabs (`W1`, `W3`, `W2`).
pub struct CudaT16SlabBuffers {
    pub w1_codes: CudaSlice<u8>,
    pub w1_scales: CudaSlice<u16>,
    pub w3_codes: CudaSlice<u8>,
    pub w3_scales: CudaSlice<u16>,
    pub w2_codes: CudaSlice<u8>,
    pub w2_scales: CudaSlice<u16>,
}

impl CudaLayerExpertCache {
    /// Allocates and pre-warms `cap_slots` CUDA VRAM slabs for `(W1, W3, W2)` using `initial_experts`
    /// (or `0..cap_slots`), returning `(cache, slab_buffers)`.
    pub fn new_with_slabs(
        stream: &Arc<CudaStream>,
        host: T16WeightStore,
        cap_slots: usize,
        initial_experts: Option<&[usize]>,
    ) -> Result<(Self, CudaT16SlabBuffers)> {
        let num_experts = host.num_experts;
        ensure!(
            cap_slots >= 1 && cap_slots < num_experts,
            "hybrid T16 cache cap_slots ({cap_slots}) must satisfy 1 <= cap_slots < num_experts ({num_experts})"
        );
        let (tracker, selected) =
            ExpertSlruTracker::new_prewarmed(num_experts, cap_slots, initial_experts);
        let custom_order = selected.iter().enumerate().any(|(i, &e)| i != e);

        let (w1_c, w1_s, w3_c, w3_s, w2_c, w2_s) = if custom_order {
            let mut w1_codes_buf = Vec::with_capacity(cap_slots * host.w1_exp_code_bytes);
            let mut w1_scales_buf = Vec::with_capacity(cap_slots * host.w1_exp_scale_bytes);
            let mut w3_codes_buf = Vec::with_capacity(cap_slots * host.w3_exp_code_bytes);
            let mut w3_scales_buf = Vec::with_capacity(cap_slots * host.w3_exp_scale_bytes);
            let mut w2_codes_buf = Vec::with_capacity(cap_slots * host.w2_exp_code_bytes);
            let mut w2_scales_buf = Vec::with_capacity(cap_slots * host.w2_exp_scale_bytes);
            for &eid in &selected {
                let v = host.expert_view(eid);
                w1_codes_buf.extend_from_slice(v.w1_codes);
                w1_scales_buf.extend_from_slice(v.w1_scales_le);
                w3_codes_buf.extend_from_slice(v.w3_codes);
                w3_scales_buf.extend_from_slice(v.w3_scales_le);
                w2_codes_buf.extend_from_slice(v.w2_codes);
                w2_scales_buf.extend_from_slice(v.w2_scales_le);
            }
            (
                stream.clone_htod(&w1_codes_buf)?,
                htod_le_u16_slice(stream, &w1_scales_buf)?,
                stream.clone_htod(&w3_codes_buf)?,
                htod_le_u16_slice(stream, &w3_scales_buf)?,
                stream.clone_htod(&w2_codes_buf)?,
                htod_le_u16_slice(stream, &w2_scales_buf)?,
            )
        } else {
            let [
                gate_codes,
                gate_scales,
                up_codes,
                up_scales,
                down_codes,
                down_scales,
            ] = host.prefix_slices(cap_slots);
            (
                stream.clone_htod(gate_codes)?,
                htod_le_u16_slice(stream, gate_scales)?,
                stream.clone_htod(up_codes)?,
                htod_le_u16_slice(stream, up_scales)?,
                stream.clone_htod(down_codes)?,
                htod_le_u16_slice(stream, down_scales)?,
            )
        };

        let (w1_codes_ptr, w1_scales_ptr) = (w1_c.device_ptr(stream).0, w1_s.device_ptr(stream).0);
        let (w3_codes_ptr, w3_scales_ptr) = (w3_c.device_ptr(stream).0, w3_s.device_ptr(stream).0);
        let (w2_codes_ptr, w2_scales_ptr) = (w2_c.device_ptr(stream).0, w2_s.device_ptr(stream).0);
        let gpu_cache_bytes = (cap_slots as u64) * (host.bytes_per_expert() as u64);
        let (w1_k, w2_k, gs) = (host.w1_k, host.w2_k, host.group_shift);

        let ctx = stream.context();
        let mut slot_ready_events = Vec::with_capacity(cap_slots);
        for _ in 0..cap_slots {
            slot_ready_events.push(
                ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                    .context("creating hybrid cache slot_ready event")?,
            );
        }
        let last_compute_done = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .context("creating hybrid cache last_compute_done event")?;

        let cache = Self {
            host,
            cap_slots,
            num_experts,
            w1_k,
            w2_k,
            group_shift: gs,
            w1_codes_ptr,
            w1_scales_ptr,
            w3_codes_ptr,
            w3_scales_ptr,
            w2_codes_ptr,
            w2_scales_ptr,
            gpu_cache_bytes,
            meta: Mutex::new(CudaCacheMeta {
                tracker,
                slot_ready_events,
                slot_pending: vec![false; cap_slots],
                last_compute_done,
                has_compute_done: false,
            }),
            pending_jobs: (Mutex::new(0), Condvar::new()),
            stats: LayerAtomicStats::default(),
        };
        let slabs = CudaT16SlabBuffers {
            w1_codes: w1_c,
            w1_scales: w1_s,
            w3_codes: w3_c,
            w3_scales: w3_s,
            w2_codes: w2_c,
            w2_scales: w2_s,
        };
        Ok((cache, slabs))
    }

    #[must_use]
    pub const fn max_expert_bytes(&self) -> usize {
        self.host.bytes_per_expert()
    }

    #[must_use]
    pub fn host_store_bytes(&self) -> u64 {
        self.host.total_bytes()
    }

    fn begin_prefetch_job(&self) {
        let mut n = self.pending_jobs.0.lock().expect("pending_jobs lock");
        *n += 1;
    }

    fn finish_prefetch_job(&self) {
        let mut n = self.pending_jobs.0.lock().expect("pending_jobs lock");
        *n = n.saturating_sub(1);
        if *n == 0 {
            self.pending_jobs.1.notify_all();
        }
    }

    fn wait_pending_prefetch_jobs(&self) {
        let mut n = self.pending_jobs.0.lock().expect("pending_jobs lock");
        while *n > 0 {
            n = self.pending_jobs.1.wait(n).expect("pending_jobs condvar");
        }
    }

    /// Resets per-layer hit/miss/prefetch/promotion counters.
    pub fn reset_stats(&self) {
        self.stats.total_expert_calls.store(0, Ordering::Relaxed);
        self.stats.gpu_hits.store(0, Ordering::Relaxed);
        self.stats.cpu_misses.store(0, Ordering::Relaxed);
        self.stats.prefetch_launched.store(0, Ordering::Relaxed);
        self.stats.prefetch_hits.store(0, Ordering::Relaxed);
        self.stats.promotions.store(0, Ordering::Relaxed);
        self.stats.evictions.store(0, Ordering::Relaxed);
        self.stats.bytes_read.store(0, Ordering::Relaxed);
    }

    /// Returns a [`MoeCacheStats`] snapshot for this layer.
    #[must_use]
    pub fn stats(&self) -> MoeCacheStats {
        MoeCacheStats {
            num_layers: 1,
            slots_per_layer_min: self.cap_slots,
            slots_per_layer_max: self.cap_slots,
            total_slots: self.cap_slots,
            total_experts: self.num_experts,
            total_experts_per_layer: self.num_experts,
            device_cache_bytes: self.gpu_cache_bytes,
            backing_store_bytes: self.host.total_bytes(),
            total_expert_calls: self.stats.total_expert_calls.load(Ordering::Relaxed),
            hits: self.stats.gpu_hits.load(Ordering::Relaxed),
            misses: self.stats.cpu_misses.load(Ordering::Relaxed),
            prefetch_launched: self.stats.prefetch_launched.load(Ordering::Relaxed),
            prefetch_hits: self.stats.prefetch_hits.load(Ordering::Relaxed),
            promotions: self.stats.promotions.load(Ordering::Relaxed),
            evictions: self.stats.evictions.load(Ordering::Relaxed),
            bytes_read: self.stats.bytes_read.load(Ordering::Relaxed),
            io_wait_ns: 0,
        }
    }

    /// Fills `out[0..num_experts]` with `true` for experts currently resident and ready in VRAM.
    pub fn fill_residency_mask(&self, out: &mut Vec<bool>) {
        if out.len() < self.num_experts {
            out.resize(self.num_experts, false);
        }
        let nonblocking_large = self.max_expert_bytes() >= LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES;
        let meta = self.meta.lock().expect("hybrid cache meta lock");
        for (eid, dst) in out[..self.num_experts].iter_mut().enumerate() {
            *dst = if let Some(s) = meta.tracker.slot_of(eid) {
                !meta.slot_pending[s]
                    || !nonblocking_large
                    || meta.slot_ready_events[s].is_complete()
            } else {
                false
            };
        }
    }

    /// Partitions routed `(tok, slot)` assignments into GPU-resident CSR hits vs host CPU misses.
    #[expect(
        clippy::too_many_lines,
        reason = "zero-allocation GPU/CPU router hit partitioner and CSR builder under one cache lock"
    )]
    pub fn lookup_and_partition(
        &self,
        compute_stream: &CudaStream,
        topk_ids: &[u32],
        topk_weights: &[f32],
        seq_len: usize,
        top_n: usize,
        out: &mut HybridPartitionOut,
    ) -> Result<()> {
        let nonblocking_large = self.max_expert_bytes() >= LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES;
        if !nonblocking_large {
            self.wait_pending_prefetch_jobs();
        }
        out.unique_slot_ids.clear();
        out.csr_offsets.clear();
        out.sorted_tok_slot.clear();
        out.slot_hits.clear();
        out.promote_candidates.clear();
        out.has_cpu_misses = false;
        if out.cpu_misses_per_tok.len() < seq_len {
            out.cpu_misses_per_tok.resize_with(seq_len, Vec::new);
        }
        for v in &mut out.cpu_misses_per_tok[..seq_len] {
            v.clear();
        }

        let (mut hits, mut misses, mut pref_hits) = (0u64, 0u64, 0u64);
        let rank_by_chunk_freq = seq_len > MAX_LOOKAHEAD_SEQ_LEN;
        let policy = HybridCachePolicy::from_env();
        let is_spec_verify = (2..=MAX_LOOKAHEAD_SEQ_LEN).contains(&seq_len);
        let mut chunk_miss_counts = if rank_by_chunk_freq {
            vec![0u32; self.num_experts]
        } else {
            Vec::new()
        };
        {
            let mut meta = self.meta.lock().expect("hybrid cache meta lock");
            let cur_tick = meta
                .tracker
                .advance_tick(policy.frequency_protected_eviction());
            out.cur_tick = cur_tick;
            for tok in 0..seq_len {
                let admit_tok =
                    !is_spec_verify || !policy.anchor_only_verify_admission() || tok == 0;
                for slot_in_tok in 0..top_n {
                    let ts = tok * top_n + slot_in_tok;
                    let raw_id = topk_ids[ts];
                    if raw_id == MOE_SPEC_PRUNED_ID {
                        continue;
                    }
                    let exp_id = raw_id as usize;
                    let weight = topk_weights[ts];
                    ensure!(
                        exp_id < self.num_experts,
                        "router expert_id {exp_id} >= num_experts {}",
                        self.num_experts
                    );
                    if admit_tok && policy.frequency_protected_eviction() {
                        meta.tracker.record_freq(exp_id);
                    }
                    if let Some(s) = meta.tracker.slot_of(exp_id) {
                        let dma_ready = if meta.slot_pending[s] {
                            if nonblocking_large {
                                if meta.slot_ready_events[s].is_complete() {
                                    meta.slot_pending[s] = false;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                compute_stream.wait(&meta.slot_ready_events[s])?;
                                meta.slot_pending[s] = false;
                                true
                            }
                        } else {
                            true
                        };
                        if dma_ready {
                            if meta.tracker.touch_hit(s, exp_id, admit_tok, false, false) {
                                pref_hits += 1;
                            }
                            out.slot_hits.push((s as u32, ts as u32));
                            hits += 1;
                        } else {
                            if admit_tok {
                                // Still record recency without consuming prefetch flag while DMA lands.
                                meta.tracker.touch_recency(s, exp_id);
                            }
                            out.cpu_misses_per_tok[tok].push((exp_id, weight));
                            out.has_cpu_misses = true;
                            misses += 1;
                        }
                    } else {
                        if rank_by_chunk_freq {
                            chunk_miss_counts[exp_id] = chunk_miss_counts[exp_id].saturating_add(1);
                        } else if admit_tok {
                            let mh = meta.tracker.record_miss_hit(exp_id);
                            let promote_min = if nonblocking_large {
                                large_promote_hits_threshold()
                            } else {
                                2
                            };
                            if mh >= promote_min && !out.promote_candidates.contains(&exp_id) {
                                out.promote_candidates.push(exp_id);
                            }
                        }
                        out.cpu_misses_per_tok[tok].push((exp_id, weight));
                        out.has_cpu_misses = true;
                        misses += 1;
                    }
                }
            }
        }
        if rank_by_chunk_freq {
            let mut ranked: Vec<(u32, usize)> = chunk_miss_counts
                .into_iter()
                .enumerate()
                .filter_map(|(eid, cnt)| (cnt >= 2).then_some((cnt, eid)))
                .collect();
            ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let take = prefill_promote_limit().min(ranked.len());
            out.promote_candidates
                .extend(ranked.into_iter().take(take).map(|(_, eid)| eid));
        }

        out.slot_hits.sort_unstable();
        out.csr_offsets.push(0);
        let mut idx = 0usize;
        while idx < out.slot_hits.len() {
            let slot_id = out.slot_hits[idx].0;
            out.unique_slot_ids.push(slot_id);
            while idx < out.slot_hits.len() && out.slot_hits[idx].0 == slot_id {
                out.sorted_tok_slot.push(out.slot_hits[idx].1);
                idx += 1;
            }
            out.csr_offsets.push(out.sorted_tok_slot.len() as u32);
        }

        self.stats
            .total_expert_calls
            .fetch_add(hits + misses, Ordering::Relaxed);
        self.stats.gpu_hits.fetch_add(hits, Ordering::Relaxed);
        self.stats.cpu_misses.fetch_add(misses, Ordering::Relaxed);
        if pref_hits > 0 {
            self.stats
                .prefetch_hits
                .fetch_add(pref_hits, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Records the compute-stream completion event guarding future evictions on this layer.
    pub fn record_compute_done(&self, compute_stream: &CudaStream) -> Result<()> {
        let mut meta = self.meta.lock().expect("hybrid cache meta lock");
        meta.last_compute_done.record(compute_stream)?;
        meta.has_compute_done = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 2. Persistent Background CUDA Async HtoD Prefetch Pool
// ---------------------------------------------------------------------------

struct PrefetchStagingSlot {
    buf: PinnedBuf<u8>,
    copy_done: CudaEvent,
    in_flight: bool,
}

struct PrefetchJob {
    cache: Arc<CudaLayerExpertCache>,
    candidates: Vec<usize>,
    protected_experts: Vec<usize>,
    max_count: usize,
    is_lookahead: bool,
    max_evict_tick: Option<u64>,
}

struct WorkerQueue {
    jobs: VecDeque<PrefetchJob>,
    shutdown: bool,
}

struct PrefetchWorkerState {
    ctx: Arc<CudaContext>,
    prefetch_stream: Arc<CudaStream>,
    staging: Vec<PrefetchStagingSlot>,
    next_staging: usize,
}

impl PrefetchWorkerState {
    #[expect(
        clippy::too_many_lines,
        reason = "enqueues asynchronous pinned-host-to-device transfers across all 6 T16 slab projections with SLRU eviction"
    )]
    fn enqueue_experts(&mut self, job: &PrefetchJob) -> Result<usize> {
        let cache = &job.cache;
        if job.candidates.is_empty() || job.max_count == 0 {
            return Ok(0);
        }
        let mut waited_compute = false;
        let mut launched = 0usize;
        let mut evicted_count = 0u64;
        let mut bytes_sent = 0u64;

        for &exp_id in &job.candidates {
            if launched >= job.max_count {
                break;
            }
            let policy = HybridCachePolicy::from_env();
            let victim_slot = {
                let mut meta = cache.meta.lock().expect("hybrid cache meta lock");
                if exp_id >= cache.num_experts || meta.tracker.slot_of(exp_id).is_some() {
                    continue;
                }
                let Some(victim_slot) = meta.tracker.select_victim(
                    &job.protected_experts,
                    job.max_evict_tick,
                    policy.frequency_protected_eviction(),
                    None,
                ) else {
                    break;
                };
                if !waited_compute && meta.has_compute_done {
                    self.prefetch_stream.wait(&meta.last_compute_done)?;
                    waited_compute = true;
                }
                if meta.tracker.reserve_victim(victim_slot).is_some() {
                    evicted_count += 1;
                }
                meta.slot_pending[victim_slot] = false;
                victim_slot
            };

            let transfer_res: Result<u64> = (|| {
                let st_idx = self.next_staging;
                self.next_staging = (self.next_staging + 1) % self.staging.len();
                let stage = &mut self.staging[st_idx];
                if stage.in_flight {
                    stage.copy_done.synchronize()?;
                    stage.in_flight = false;
                }

                let h = &cache.host;
                let view = h.expert_view(exp_id);
                let slices: [(&[u8], u64, usize); 6] = [
                    (view.w1_codes, cache.w1_codes_ptr, h.w1_exp_code_bytes),
                    (view.w1_scales_le, cache.w1_scales_ptr, h.w1_exp_scale_bytes),
                    (view.w3_codes, cache.w3_codes_ptr, h.w3_exp_code_bytes),
                    (view.w3_scales_le, cache.w3_scales_ptr, h.w3_exp_scale_bytes),
                    (view.w2_codes, cache.w2_codes_ptr, h.w2_exp_code_bytes),
                    (view.w2_scales_le, cache.w2_scales_ptr, h.w2_exp_scale_bytes),
                ];
                let mut off = 0usize;
                let mut offsets = [0usize; 6];
                {
                    let dst = &mut stage.buf.as_mut_slice()[..h.bytes_per_expert()];
                    for (i, &(src, _, len)) in slices.iter().enumerate() {
                        offsets[i] = off;
                        copy_bytes_streaming_nt(&mut dst[off..off + len], src);
                        off += len;
                    }
                }
                let host_base = stage.buf.as_slice().as_ptr();
                let cu_stream = self.prefetch_stream.cu_stream();
                for (i, &(_, dev_base, len)) in slices.iter().enumerate() {
                    if len == 0 {
                        continue;
                    }
                    let dst_dev = dev_base + (victim_slot * len) as u64;
                    // SAFETY: `host_base + offsets[i]` points to `len` initialized bytes guarded by
                    // `stage.copy_done`; `dst_dev` targets `victim_slot` after `last_compute_done`.
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            dst_dev,
                            host_base.add(offsets[i]).cast::<c_void>(),
                            len,
                            cu_stream,
                        )
                    }
                    .result()
                    .context("cuMemcpyHtoDAsync_v2 hybrid T16 expert slot")?;
                }
                stage.copy_done.record(&self.prefetch_stream)?;
                stage.in_flight = true;

                let mut meta = cache.meta.lock().expect("hybrid cache meta lock");
                meta.slot_ready_events[victim_slot].record(&self.prefetch_stream)?;
                meta.tracker
                    .install_expert(victim_slot, exp_id, job.is_lookahead, false, false);
                meta.slot_pending[victim_slot] = true;
                Ok(h.bytes_per_expert() as u64)
            })();
            match transfer_res {
                Ok(n) => {
                    bytes_sent += n;
                    launched += 1;
                }
                Err(err) => {
                    // Release the reserved victim slot so a failed HtoD transfer never leaks it.
                    let mut meta = cache.meta.lock().expect("hybrid cache meta lock");
                    meta.tracker.set_slot_loading(victim_slot, false);
                    meta.slot_pending[victim_slot] = false;
                    return Err(err);
                }
            }
        }

        if launched > 0 {
            if job.is_lookahead {
                cache
                    .stats
                    .prefetch_launched
                    .fetch_add(launched as u64, Ordering::Relaxed);
            } else {
                cache
                    .stats
                    .promotions
                    .fetch_add(launched as u64, Ordering::Relaxed);
            }
        }
        if evicted_count > 0 {
            cache
                .stats
                .evictions
                .fetch_add(evicted_count, Ordering::Relaxed);
        }
        if bytes_sent > 0 {
            cache
                .stats
                .bytes_read
                .fetch_add(bytes_sent, Ordering::Relaxed);
        }
        Ok(launched)
    }
}

struct PendingJobGuard<'a>(&'a CudaLayerExpertCache);

impl Drop for PendingJobGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_prefetch_job();
    }
}

/// Persistent background CUDA prefetch worker owning the dedicated `prefetch_stream` and 6-slot
/// pinned host staging ring shared across all cached MoE layers of an engine.
pub struct CudaHybridMoePool {
    queue: Arc<(Mutex<WorkerQueue>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for CudaHybridMoePool {
    fn drop(&mut self) {
        {
            let mut q = self.queue.0.lock().expect("prefetch queue lock");
            q.shutdown = true;
            self.queue.1.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl CudaHybridMoePool {
    /// Creates a new background CUDA prefetch worker with `6` pinned staging slots of
    /// `max_expert_bytes` each.
    pub fn new(compute_stream: &Arc<CudaStream>, max_expert_bytes: usize) -> Result<Self> {
        let ctx = Arc::clone(compute_stream.context());
        let prefetch_stream = ctx
            .new_stream()
            .context("creating dedicated hybrid T16 prefetch CUDA stream")?;
        let alloc_bytes = max_expert_bytes.max(4096);
        let mut staging = Vec::with_capacity(PREFETCH_STAGING_SLOTS);
        for _ in 0..PREFETCH_STAGING_SLOTS {
            let buf = PinnedBuf::<u8>::zeros(&prefetch_stream, alloc_bytes)?;
            let copy_done = ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .context("creating prefetch staging copy_done event")?;
            staging.push(PrefetchStagingSlot {
                buf,
                copy_done,
                in_flight: false,
            });
        }
        let queue = Arc::new((
            Mutex::new(WorkerQueue {
                jobs: VecDeque::with_capacity(16),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_queue = Arc::clone(&queue);
        let mut state = PrefetchWorkerState {
            ctx,
            prefetch_stream,
            staging,
            next_staging: 0,
        };
        let handle = std::thread::Builder::new()
            .name("t16-prefetch".to_owned())
            .spawn(move || {
                let _ = state.ctx.bind_to_thread();
                loop {
                    let job = {
                        let mut q = worker_queue.0.lock().expect("prefetch queue lock");
                        while q.jobs.is_empty() && !q.shutdown {
                            q = worker_queue.1.wait(q).expect("prefetch queue condvar");
                        }
                        let Some(j) = q.jobs.pop_front() else {
                            break;
                        };
                        j
                    };
                    let _guard = PendingJobGuard(&job.cache);
                    if let Err(err) = state.enqueue_experts(&job) {
                        eprintln!("[moe-cache] async CUDA prefetch error: {err:#}");
                    }
                }
                let _ = state.prefetch_stream.synchronize();
                for s in &mut state.staging {
                    s.in_flight = false;
                }
            })
            .context("spawning background T16 prefetch worker")?;
        Ok(Self {
            queue,
            worker: Some(handle),
        })
    }

    /// Non-blocking `< 2 us` submission of a lookahead prefetch or 2-hit promotion job.
    pub fn submit(
        &self,
        cache: Arc<CudaLayerExpertCache>,
        candidates: Vec<usize>,
        protected_experts: Vec<usize>,
        max_count: usize,
        is_lookahead: bool,
        max_evict_tick: Option<u64>,
    ) {
        if candidates.is_empty() || max_count == 0 {
            return;
        }
        cache.begin_prefetch_job();
        let mut q = self.queue.0.lock().expect("prefetch queue lock");
        if q.shutdown {
            drop(q);
            cache.finish_prefetch_job();
            return;
        }
        if cache.max_expert_bytes() >= LARGE_EXPERT_NONBLOCKING_THRESHOLD_BYTES {
            while q.jobs.len() >= MAX_QUEUED_PREFETCH_JOBS {
                if let Some(stale) = q.jobs.pop_front() {
                    stale.cache.finish_prefetch_job();
                }
            }
        }
        q.jobs.push_back(PrefetchJob {
            cache,
            candidates,
            protected_experts,
            max_count,
            is_lookahead,
            max_evict_tick,
        });
        self.queue.1.notify_one();
    }
}
