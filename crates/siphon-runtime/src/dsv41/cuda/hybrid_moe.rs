//! Hybrid GPU+CPU `T16` MoE runtime: per-layer GPU VRAM LRU expert cache, persistent background
//! async HtoD prefetch worker (Rung-0 `+1`-lead lookahead + 2-hit promotion), pinned async CSR
//! uploads, and 3-way overlapped GPU / PCIe DMA / CPU SIMD execution with zero handwritten `.cu`.

use super::kernels::{Dsv41CudaKernels, GpuMoeCsrScratch};
use super::weights::{GpuAbsVqCodebooks, GpuExpertWeight, GpuLayerWeights, GpuMoeWeights};
use crate::dsv41::Dsv41ScoringFunc;
use crate::gpu::PinnedBuf;
use crate::nvfp4_host::bf16_bits_to_f32;
use crate::t16_simd::{T16CpuPool, T16HostExpertView};
use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr as _, sys};
use half::bf16;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub use super::hybrid_store::Dsv41HybridMoeStats;
pub(super) use super::hybrid_store::{
    HostT16LayerStore, HostT16MmapPool, plan_hybrid_slots_from_reader, plan_hybrid_slots_in_memory,
};

const PREFETCH_STAGING_SLOTS: usize = 6;
const MAX_LOOKAHEAD_PREFETCH_PER_LAYER: usize = 3;
const MAX_LOOKAHEAD_SEQ_LEN: usize = 16;
const MAX_PROMOTE_PER_LAYER: usize = 1;

// ---------------------------------------------------------------------------
// 1. Per-Layer GPU T16 Expert LRU Cache
// ---------------------------------------------------------------------------

struct CacheMeta {
    expert_to_slot: Vec<i16>,
    slot_to_expert: Vec<u16>,
    last_used: Vec<u64>,
    tick: u64,
    miss_hits: Vec<u16>,
    slot_ready_events: Vec<CudaEvent>,
    slot_pending: Vec<bool>,
    slot_prefetched_unused: Vec<bool>,
    last_compute_done: CudaEvent,
    has_compute_done: bool,
}

#[derive(Default)]
struct LayerHybridAtomicStats {
    total_expert_calls: AtomicU64,
    gpu_hits: AtomicU64,
    cpu_misses: AtomicU64,
    prefetch_launched: AtomicU64,
    prefetch_hits: AtomicU64,
    promotions: AtomicU64,
}

/// Per-layer GPU VRAM expert LRU cache (`cap_slots < num_experts`) paired with a zero-copy
/// [`HostT16LayerStore`] backing all `num_experts` routed experts.
pub(super) struct GpuT16ExpertCache {
    pub(super) host: HostT16LayerStore,
    pub(super) cap_slots: usize,
    pub(super) num_experts: usize,
    pub(super) w1_k: u32,
    pub(super) w2_k: u32,
    pub(super) group_shift: u32,
    pub(super) w1_codes_ptr: u64,
    pub(super) w1_scales_ptr: u64,
    pub(super) w3_codes_ptr: u64,
    pub(super) w3_scales_ptr: u64,
    pub(super) w2_codes_ptr: u64,
    pub(super) w2_scales_ptr: u64,
    gpu_cache_bytes: u64,
    meta: Mutex<CacheMeta>,
    pending_jobs: (Mutex<usize>, Condvar),
    stats: LayerHybridAtomicStats,
}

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

fn htod_le_u16_slice(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u16>> {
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

#[derive(Default)]
pub(super) struct HybridPartitionOut {
    pub(super) unique_slot_ids: Vec<u32>,
    pub(super) csr_offsets: Vec<u32>,
    pub(super) sorted_tok_slot: Vec<u32>,
    pub(super) cpu_misses_per_tok: Vec<Vec<(usize, f32)>>,
    pub(super) has_cpu_misses: bool,
    pub(super) promote_candidates: Vec<usize>,
    pub(super) cur_tick: u64,
}

impl GpuT16ExpertCache {
    /// Allocates `cap_slots` GPU VRAM buffers for `(W1, W3, W2)`, pre-warms experts `0..cap_slots`
    /// from `host`, and returns `(cache, w1_gpu, w2_gpu, w3_gpu)`.
    pub(super) fn new_with_gpu_buffers(
        stream: &Arc<CudaStream>,
        host: HostT16LayerStore,
        cap_slots: usize,
    ) -> Result<(Self, GpuExpertWeight, GpuExpertWeight, GpuExpertWeight)> {
        let num_experts = host.num_experts;
        ensure!(
            cap_slots >= 1 && cap_slots < num_experts,
            "hybrid T16 cache cap_slots ({cap_slots}) must satisfy 1 <= cap_slots < num_experts ({num_experts})"
        );
        ensure!(
            u16::try_from(num_experts).is_ok() && i16::try_from(cap_slots).is_ok(),
            "expert count ({num_experts}) or slot cap ({cap_slots}) exceeds index range"
        );

        let [
            w1_codes_prefix,
            w1_scales_prefix,
            w3_codes_prefix,
            w3_scales_prefix,
            w2_codes_prefix,
            w2_scales_prefix,
        ] = host.prefix_slices(cap_slots);
        let w1_c = stream.clone_htod(w1_codes_prefix)?;
        let w1_s = htod_le_u16_slice(stream, w1_scales_prefix)?;
        let w3_c = stream.clone_htod(w3_codes_prefix)?;
        let w3_s = htod_le_u16_slice(stream, w3_scales_prefix)?;
        let w2_c = stream.clone_htod(w2_codes_prefix)?;
        let w2_s = htod_le_u16_slice(stream, w2_scales_prefix)?;

        let (w1_codes_ptr, w1_scales_ptr) = (w1_c.device_ptr(stream).0, w1_s.device_ptr(stream).0);
        let (w3_codes_ptr, w3_scales_ptr) = (w3_c.device_ptr(stream).0, w3_s.device_ptr(stream).0);
        let (w2_codes_ptr, w2_scales_ptr) = (w2_c.device_ptr(stream).0, w2_s.device_ptr(stream).0);

        let gpu_cache_bytes = (cap_slots as u64) * (host.bytes_per_expert() as u64);
        let (w1_k, w2_k, gs) = (host.w1_k, host.w2_k, host.group_shift);
        let w1_gpu = make_t16_gpu_weight(w1_k, w1_c, w1_s, gs)?;
        let w3_gpu = make_t16_gpu_weight(w1_k, w3_c, w3_s, gs)?;
        let w2_gpu = make_t16_gpu_weight(w2_k, w2_c, w2_s, gs)?;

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

        let mut expert_to_slot = vec![-1i16; num_experts];
        let mut slot_to_expert = vec![0u16; cap_slots];
        for (s, dst) in slot_to_expert.iter_mut().enumerate() {
            expert_to_slot[s] = i16::try_from(s).expect("cap_slots validated <= i16::MAX");
            *dst = u16::try_from(s).expect("cap_slots validated <= u16::MAX");
        }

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
            meta: Mutex::new(CacheMeta {
                expert_to_slot,
                slot_to_expert,
                last_used: vec![0u64; cap_slots],
                tick: 0,
                miss_hits: vec![0u16; num_experts],
                slot_ready_events,
                slot_pending: vec![false; cap_slots],
                slot_prefetched_unused: vec![false; cap_slots],
                last_compute_done,
                has_compute_done: false,
            }),
            pending_jobs: (Mutex::new(0), Condvar::new()),
            stats: LayerHybridAtomicStats::default(),
        };
        Ok((cache, w1_gpu, w2_gpu, w3_gpu))
    }

    pub(super) const fn max_expert_bytes(&self) -> usize {
        self.host.bytes_per_expert()
    }

    pub(super) fn host_store_bytes(&self) -> u64 {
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

    pub(super) fn reset_stats(&self) {
        self.stats.total_expert_calls.store(0, Ordering::Relaxed);
        self.stats.gpu_hits.store(0, Ordering::Relaxed);
        self.stats.cpu_misses.store(0, Ordering::Relaxed);
        self.stats.prefetch_launched.store(0, Ordering::Relaxed);
        self.stats.prefetch_hits.store(0, Ordering::Relaxed);
        self.stats.promotions.store(0, Ordering::Relaxed);
    }

    pub(super) fn accumulate_stats(&self, dst: &mut Dsv41HybridMoeStats) {
        dst.num_hybrid_layers += 1;
        dst.slots_per_layer_min = dst.slots_per_layer_min.min(self.cap_slots);
        dst.slots_per_layer_max = dst.slots_per_layer_max.max(self.cap_slots);
        dst.total_experts_per_layer = dst.total_experts_per_layer.max(self.num_experts);
        dst.gpu_cache_bytes += self.gpu_cache_bytes;
        dst.host_store_bytes += self.host.total_bytes();
        dst.total_expert_calls += self.stats.total_expert_calls.load(Ordering::Relaxed);
        dst.gpu_hits += self.stats.gpu_hits.load(Ordering::Relaxed);
        dst.cpu_misses += self.stats.cpu_misses.load(Ordering::Relaxed);
        dst.prefetch_launched += self.stats.prefetch_launched.load(Ordering::Relaxed);
        dst.prefetch_hits += self.stats.prefetch_hits.load(Ordering::Relaxed);
        dst.promotions += self.stats.promotions.load(Ordering::Relaxed);
    }

    /// Waits for any queued background prefetch job targeting this layer to finish enqueueing its
    /// DMA, looks up all `seq_len * top_n` routed `(tok, slot)` pairs, waits GPU-side ONLY on
    /// hitting slots' pending prefetch events, and partitions into GPU CSR hits vs CPU misses.
    pub(super) fn lookup_and_partition(
        &self,
        compute_stream: &CudaStream,
        topk_ids: &[u32],
        topk_weights: &[f32],
        seq_len: usize,
        top_n: usize,
        out: &mut HybridPartitionOut,
    ) -> Result<()> {
        self.wait_pending_prefetch_jobs();
        out.unique_slot_ids.clear();
        out.csr_offsets.clear();
        out.sorted_tok_slot.clear();
        out.promote_candidates.clear();
        out.has_cpu_misses = false;
        if out.cpu_misses_per_tok.len() < seq_len {
            out.cpu_misses_per_tok.resize_with(seq_len, Vec::new);
        }
        for v in &mut out.cpu_misses_per_tok[..seq_len] {
            v.clear();
        }

        let mut slot_groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let (mut hits, mut misses, mut pref_hits) = (0u64, 0u64, 0u64);
        {
            let mut meta = self.meta.lock().expect("hybrid cache meta lock");
            meta.tick = meta.tick.wrapping_add(1);
            let cur_tick = meta.tick;
            out.cur_tick = cur_tick;
            for tok in 0..seq_len {
                for slot_in_tok in 0..top_n {
                    let ts = tok * top_n + slot_in_tok;
                    let exp_id = topk_ids[ts] as usize;
                    let weight = topk_weights[ts];
                    ensure!(
                        exp_id < self.num_experts,
                        "router expert_id {exp_id} >= num_experts {}",
                        self.num_experts
                    );
                    if let Ok(s) = usize::try_from(meta.expert_to_slot[exp_id]) {
                        meta.last_used[s] = cur_tick;
                        meta.miss_hits[exp_id] = 0;
                        if meta.slot_pending[s] {
                            compute_stream.wait(&meta.slot_ready_events[s])?;
                            meta.slot_pending[s] = false;
                        }
                        if meta.slot_prefetched_unused[s] {
                            pref_hits += 1;
                            meta.slot_prefetched_unused[s] = false;
                        }
                        slot_groups.entry(s as u32).or_default().push(ts as u32);
                        hits += 1;
                    } else {
                        let mh = meta.miss_hits[exp_id].saturating_add(1);
                        meta.miss_hits[exp_id] = mh;
                        if mh >= 2 && !out.promote_candidates.contains(&exp_id) {
                            out.promote_candidates.push(exp_id);
                        }
                        out.cpu_misses_per_tok[tok].push((exp_id, weight));
                        out.has_cpu_misses = true;
                        misses += 1;
                    }
                }
            }
        }

        out.csr_offsets.push(0);
        for (slot_id, ts_list) in slot_groups {
            out.unique_slot_ids.push(slot_id);
            out.sorted_tok_slot.extend_from_slice(&ts_list);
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

    pub(super) fn record_compute_done(&self, compute_stream: &CudaStream) -> Result<()> {
        let mut meta = self.meta.lock().expect("hybrid cache meta lock");
        meta.last_compute_done.record(compute_stream)?;
        meta.has_compute_done = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 2. Persistent Background Async Prefetch Worker + Pinned Staging Ring
// ---------------------------------------------------------------------------

struct PrefetchStagingSlot {
    buf: PinnedBuf<u8>,
    copy_done: CudaEvent,
    in_flight: bool,
}

struct PrefetchJob {
    cache: Arc<GpuT16ExpertCache>,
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
        reason = "LRU victim selection, pinned staging pack, and 6-tensor async HtoD DMA per expert"
    )]
    fn enqueue_experts(&mut self, job: &PrefetchJob) -> Result<usize> {
        let cache = &job.cache;
        if job.candidates.is_empty() || job.max_count == 0 {
            return Ok(0);
        }
        let mut meta = cache.meta.lock().expect("hybrid cache meta lock");
        let mut waited_compute = false;
        let mut launched = 0usize;

        for &exp_id in &job.candidates {
            if launched >= job.max_count {
                break;
            }
            if exp_id >= cache.num_experts || meta.expert_to_slot[exp_id] >= 0 {
                continue;
            }
            let mut best_slot: Option<(bool, u64, usize)> = None;
            for s in 0..cache.cap_slots {
                let resident = usize::from(meta.slot_to_expert[s]);
                if job.protected_experts.contains(&resident) {
                    continue;
                }
                if let Some(cutoff) = job.max_evict_tick
                    && meta.last_used[s] >= cutoff
                {
                    continue;
                }
                let key = (meta.slot_prefetched_unused[s], meta.last_used[s], s);
                if best_slot.is_none_or(|cur| key < cur) {
                    best_slot = Some(key);
                }
            }
            let Some((_, _, victim_slot)) = best_slot else {
                break;
            };
            if !waited_compute && meta.has_compute_done {
                self.prefetch_stream.wait(&meta.last_compute_done)?;
                waited_compute = true;
            }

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
                    dst[off..off + len].copy_from_slice(src);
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
            meta.slot_ready_events[victim_slot].record(&self.prefetch_stream)?;
            stage.copy_done.record(&self.prefetch_stream)?;
            stage.in_flight = true;

            let old_exp = usize::from(meta.slot_to_expert[victim_slot]);
            meta.expert_to_slot[old_exp] = -1;
            meta.expert_to_slot[exp_id] =
                i16::try_from(victim_slot).expect("victim_slot < cap_slots <= i16::MAX");
            meta.slot_to_expert[victim_slot] =
                u16::try_from(exp_id).expect("exp_id < num_experts <= u16::MAX");
            meta.slot_pending[victim_slot] = true;
            meta.slot_prefetched_unused[victim_slot] = job.is_lookahead;
            meta.miss_hits[exp_id] = 0;
            meta.last_used[victim_slot] = meta.tick;
            launched += 1;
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
        Ok(launched)
    }
}

struct PendingJobGuard<'a>(&'a GpuT16ExpertCache);

impl Drop for PendingJobGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_prefetch_job();
    }
}

/// Persistent background CUDA prefetch worker owning the dedicated `prefetch_stream` and 6-slot
/// pinned host staging ring shared across all hybrid layers of a [`super::Dsv41CudaEngine`].
///
/// Declared BEFORE `layers` on [`super::Dsv41CudaEngine`] so its [`Drop`] joins the worker thread
/// and synchronizes `prefetch_stream` before any per-layer GPU expert VRAM buffers are released.
pub(super) struct HybridPrefetchResources {
    queue: Arc<(Mutex<WorkerQueue>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for HybridPrefetchResources {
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

impl HybridPrefetchResources {
    pub(super) fn new(compute_stream: &Arc<CudaStream>, max_expert_bytes: usize) -> Result<Self> {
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
                        eprintln!("[dsv41-hybrid] async prefetch error: {err:#}");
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

    /// Non-blocking `< 2 us` submission of an async prefetch or 2-hit promotion job to the
    /// background worker thread so `mmap -> PinnedBuf` copies overlap 100% with `T16CpuPool`.
    pub(super) fn submit(
        &self,
        cache: Arc<GpuT16ExpertCache>,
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

// ---------------------------------------------------------------------------
// 3. Per-State Pinned Host Scratch for Zero-Alloc Hybrid MoE Execution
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
            partition: HybridPartitionOut::default(),
        })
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
// 4. Overlapped Hybrid GPU+CPU MoE Execution + Rung-0 Lookahead Prefetch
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

/// Runs one hybrid `T16` MoE layer with 3-way hardware overlap:
/// 1. GPU router (plus Rung-0 `+1` lookahead router on `next_layer` using the frontier token),
/// 2. Pinned async CSR upload + GPU shared expert + cached `T16` hits via canonical Laminar CSR,
/// 3. Non-blocking `< 2 us` background worker submission for `+1` lookahead & 2-hit promotions,
/// 4. Concurrent host CPU SIMD `T16CpuPool` execution of cache misses, followed by async HtoD add.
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
) -> Result<()> {
    host_scratch.ensure_seq_len(stream, seq_len)?;
    let top_n = topk_exp.min(moe.gate_weight.out_dim());
    let inv_t = if (gate_temp - 1.0).abs() < 1e-7 {
        1.0
    } else {
        1.0 / gate_temp.max(1.0e-6)
    };
    let cu_stream = stream.cu_stream();
    let x_in_ptr = x_in_gpu.device_ptr(stream).0;

    // 1. Run current layer's GPU router and queue tiny async DtoH transfers.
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

    // 1b. Optional Rung-0 `+1`-lead lookahead router on `next_layer` using the frontier token
    //     (`seq_len == 1` decode AND `seq_len <= 16` DSpark/DFly-2 verify rounds!).
    let next_hybrid_cache =
        if seq_len <= MAX_LOOKAHEAD_SEQ_LEN && enable_prefetch && prefetch_res.is_some() {
            next_layer.and_then(|nl| nl.ffn.hybrid_cache.as_ref().map(|c| (nl, c)))
        } else {
            None
        };
    let mut next_top_n_eff = 0usize;
    if let Some((nl, _)) = next_hybrid_cache {
        next_top_n_eff = next_topk_exp
            .min(nl.ffn.gate_weight.out_dim())
            .min(host_scratch.max_topk);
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

    // 2. Cache lookup + wait ONLY on hitting slots' pending prefetch events.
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

    // 3. Launch GPU compute work NON-BLOCKING on `stream` using pinned async CSR uploads.
    if n_unique_gpu > 0 {
        host_scratch.wait_csr_htod_free()?;
        host_scratch.csr_unique_pin.as_mut_slice()[..n_unique_gpu]
            .copy_from_slice(&host_scratch.partition.unique_slot_ids);
        host_scratch.csr_offsets_pin.as_mut_slice()[..=n_unique_gpu]
            .copy_from_slice(&host_scratch.partition.csr_offsets);
        host_scratch.csr_tok_slots_pin.as_mut_slice()[..n_hits]
            .copy_from_slice(&host_scratch.partition.sorted_tok_slot);
        host_scratch.csr_num_unique_pin.as_mut_slice()[0] = n_unique_gpu as u32;
        // SAFETY: pinned CSR buffers hold initialized values guarded by `csr_htod_done` before
        // any reuse or drop; target `GpuMoeCsrScratch` slices have capacity >= `cap_seq * top_n`.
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

    // 4. Submit Rung-0 `+1` lookahead prefetch + 2-hit recurring-miss promotion to the background
    //    worker thread (`< 2 us` on main thread — `mmap -> PinnedBuf` copies overlap with CPU!).
    if let Some(pref) = prefetch_res {
        if let Some((_, next_cache)) = next_hybrid_cache
            && next_top_n_eff > 0
        {
            let ids: Vec<usize> = host_scratch.prefetch_ids_pin.as_slice()[..next_top_n_eff]
                .iter()
                .map(|&id| id as usize)
                .collect();
            pref.submit(
                Arc::clone(next_cache),
                ids.clone(),
                ids,
                MAX_LOOKAHEAD_PREFETCH_PER_LAYER,
                true,
                None,
            );
        }
        if !host_scratch.partition.promote_candidates.is_empty() {
            pref.submit(
                Arc::clone(cache),
                host_scratch.partition.promote_candidates.clone(),
                Vec::new(),
                MAX_PROMOTE_PER_LAYER,
                false,
                Some(host_scratch.partition.cur_tick),
            );
        }
    }

    // 5. Execute CPU-miss experts in parallel on host DDR5 via `T16CpuPool::global()`.
    if host_scratch.partition.has_cpu_misses {
        let x_bf16 = &host_scratch.x_in_pin.as_slice()[..n_x_elems];
        for (dst, &bits) in host_scratch.x_f32[..n_x_elems].iter_mut().zip(x_bf16) {
            *dst = bf16_bits_to_f32(bits);
        }
        host_scratch.cpu_out_f32[..n_x_elems].fill(0.0);

        let token_views: Vec<Vec<(T16HostExpertView<'_>, f32)>> = host_scratch
            .partition
            .cpu_misses_per_tok
            .iter()
            .take(seq_len)
            .map(|tok_misses| {
                tok_misses
                    .iter()
                    .map(|&(exp_id, weight)| (cache.host.expert_view(exp_id), weight))
                    .collect()
            })
            .collect();
        T16CpuPool::global().run_experts_batch_swiglu_accumulate(
            &host_scratch.x_f32[..n_x_elems],
            &token_views,
            d,
            inter,
            swiglu_limit,
            &mut host_scratch.cpu_out_f32[..n_x_elems],
        );

        host_scratch.wait_cpu_out_free()?;
        let out_pin = &mut host_scratch.cpu_out_pin.as_mut_slice()[..n_x_elems];
        for (dst, &val) in out_pin
            .iter_mut()
            .zip(&host_scratch.cpu_out_f32[..n_x_elems])
        {
            *dst = bf16::from_f32(val).to_bits();
        }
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
    Ok(())
}
