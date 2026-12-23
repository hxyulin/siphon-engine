//! Budgeted Apple Silicon Metal GPU Expert SLRU/LFU Cache with direct-to-unified-memory NVMe
//! `pread` (`F_NOCACHE`) and a 2-tier priority async lookahead prefetcher.
//!
//! Enables Apple Silicon machines (e.g., 128 GiB M5 Max under macOS's stock `107.52 GiB` wired
//! limit) to execute checkpoints larger than wired GPU RAM (`124G`, `137G`, `167G`, `225G`)
//! with zero OS paging and zero changes to Laminar Metal CSR/Verify/Metal-4 kernels:
//! - Each MoE layer owns a fixed wired Metal slab of `n_slots < n_experts` physical slots.
//! - After `5e_router_topk`, `topk_ids` in unified memory are remapped in place from logical
//!   `expert_id` (`0..n_experts`) to physical `slot_id` (`0..n_slots`).
//! - Cold misses are read directly from safetensors shards into the unified-memory Metal slot
//!   buffers (`pread_exact_at`, zero extra memcpy) across a shared 6-thread NVMe worker pool.
//! - Eviction uses a Zipf-aware SLRU + exponentially decaying LFU score (`freq * 0.99^age`) so
//!   rare cold experts never evict hot Zipf experts.
//! - Layer-ahead lookahead prefetches layer `L+1`'s predicted experts on a lower-priority queue
//!   while GPU computes layer `L`'s MoE + layer `L+1`'s Attention.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_int;
use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::os::unix::io::AsRawFd as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};

use super::u16_slice_as_bytes;
use super::weights::{MetalExpertWeight, MetalSlice};
use crate::absvq::MoeMatrixFormat;
use crate::dsv41::Dsv41ExpertWeight;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41_pack::Dsv41LayerQuantSpec;
use crate::metal::device::{MetalBuffer, MetalDevice};

/// Default number of concurrent NVMe `pread` worker threads shared across all layers.
pub const DEFAULT_METAL_LRU_IO_WORKERS: usize = 6;
/// Maximum queued speculative prefetch jobs so prefetches never starve demand misses.
const MAX_PENDING_PREFETCH_JOBS: usize = 36;
/// macOS `<sys/fcntl.h>` `F_NOCACHE` constant (disables OS unified buffer cache for cold shards).
const F_NOCACHE: c_int = 48;

unsafe extern "C" {
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

fn open_nocache_file(path: &Path) -> Result<File> {
    let file = File::open(path).with_context(|| format!("opening shard {}", path.display()))?;
    // SAFETY: `F_NOCACHE` is a standard macOS `fcntl(fd, F_NOCACHE, 1)` hint on a valid open fd.
    let _ = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as c_int) };
    Ok(file)
}

/// Aggregate runtime telemetry across all Metal GPU Expert LRU layers.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalExpertLruStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
    pub prefetch_issued: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub io_wait_ns: u64,
    pub total_slots: usize,
    pub total_experts: usize,
    pub wired_bytes: u64,
}

impl MetalExpertLruStats {
    /// Fraction of expert lookups served without a cold miss (`hits + prefetch_hits`).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    /// Formats a compact human-readable telemetry summary for `siphon bench`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let gib_read = self.bytes_read as f64 / (1024.0 * 1024.0 * 1024.0);
        let gib_wired = self.wired_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let wait_ms = self.io_wait_ns as f64 / 1e6;
        format!(
            "Metal Expert SLRU: {}/{} slots ({gib_wired:.2} GiB wired) | hit={:.1}% ({} hits, {} pf-hits, {} misses, {} evict) | NVMe={gib_read:.2} GiB, io_wait={wait_ms:.1} ms",
            self.total_slots,
            self.total_experts,
            self.hit_rate() * 100.0,
            self.hits,
            self.prefetch_hits,
            self.misses,
            self.evictions,
        )
    }
}

/// Raw writable slice pointer into an `Arc<MetalBuffer>` unified-memory slab.
///
/// # Safety invariant
/// Concurrent worker threads only ever write to disjoint slot ranges `[slot * stride .. (slot+1) * stride]`
/// while `slots[slot].in_flight == true`, and the owning `MetalLayerExpertLru` keeps the
/// underlying `Arc<MetalBuffer>` alive until after every in-flight job completes.
#[derive(Clone, Copy)]
struct SlabWritePtr {
    ptr: *mut u8,
    len: usize,
    stride: usize,
}

// SAFETY: Disjoint slot ranges are synchronized exclusively via `LayerLruState::in_flight`.
unsafe impl Send for SlabWritePtr {}
// SAFETY: Disjoint slot ranges are synchronized exclusively via `LayerLruState::in_flight`.
unsafe impl Sync for SlabWritePtr {}

impl SlabWritePtr {
    fn from_buf(buf: &MetalBuffer, stride: usize) -> Self {
        Self {
            ptr: buf.as_bytes().as_ptr().cast_mut(),
            len: buf.len(),
            stride,
        }
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `slot` (`slots[slot].in_flight == true`).
    #[expect(
        clippy::mut_from_ref,
        reason = "disjoint slot writes into StorageModeShared MetalBuffer synchronized by per-slot in_flight lock"
    )]
    unsafe fn slot_slice_mut(&self, slot: usize) -> &mut [u8] {
        let start = slot * self.stride;
        debug_assert!(start + self.stride <= self.len);
        // SAFETY: `start + stride <= self.len` and slot is exclusively owned by this worker.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.stride) }
    }
}

/// Backing store for one projection (`w1`, `w2`, or `w3`) of a layer's routed experts.
enum ExpertProjBacking {
    Disk {
        codes_file: Arc<File>,
        codes_base_off: u64,
        codes_stride: usize,
        scales_file: Arc<File>,
        scales_base_off: u64,
        scales_stride: usize,
        gs2_file: Option<Arc<File>>,
        gs2_base_off: u64,
        gs2_stride: usize,
    },
    Memory {
        codes: Arc<[u8]>,
        codes_stride: usize,
        scales: Arc<[u8]>,
        scales_stride: usize,
        gs2: Option<Arc<[u8]>>,
        gs2_stride: usize,
    },
}

impl ExpertProjBacking {
    fn expert_bytes(&self) -> usize {
        match self {
            Self::Disk {
                codes_stride,
                scales_stride,
                gs2_stride,
                ..
            }
            | Self::Memory {
                codes_stride,
                scales_stride,
                gs2_stride,
                ..
            } => *codes_stride + *scales_stride + *gs2_stride,
        }
    }

    fn read_expert_into(
        &self,
        expert_id: usize,
        dst_codes: &mut [u8],
        dst_scales: &mut [u8],
        dst_gs2: Option<&mut [u8]>,
    ) -> Result<usize> {
        match self {
            Self::Disk {
                codes_file,
                codes_base_off,
                codes_stride,
                scales_file,
                scales_base_off,
                scales_stride,
                gs2_file,
                gs2_base_off,
                gs2_stride,
            } => {
                let c_off = *codes_base_off + (expert_id as u64) * (*codes_stride as u64);
                let s_off = *scales_base_off + (expert_id as u64) * (*scales_stride as u64);
                codes_file.read_exact_at(dst_codes, c_off)?;
                scales_file.read_exact_at(dst_scales, s_off)?;
                if let (Some(gf), Some(dg)) = (gs2_file, dst_gs2) {
                    let g_off = *gs2_base_off + (expert_id as u64) * (*gs2_stride as u64);
                    gf.read_exact_at(dg, g_off)?;
                }
                Ok(*codes_stride + *scales_stride + *gs2_stride)
            }
            Self::Memory {
                codes,
                codes_stride,
                scales,
                scales_stride,
                gs2,
                gs2_stride,
            } => {
                let cs = expert_id * *codes_stride;
                let ss = expert_id * *scales_stride;
                dst_codes.copy_from_slice(&codes[cs..cs + *codes_stride]);
                dst_scales.copy_from_slice(&scales[ss..ss + *scales_stride]);
                if let (Some(g), Some(dg)) = (gs2, dst_gs2) {
                    let gs = expert_id * *gs2_stride;
                    dg.copy_from_slice(&g[gs..gs + *gs2_stride]);
                }
                Ok(*codes_stride + *scales_stride + *gs2_stride)
            }
        }
    }
}

struct ProjTarget {
    backing: ExpertProjBacking,
    _codes_buf: Arc<MetalBuffer>,
    _scales_buf: Arc<MetalBuffer>,
    _gs2_buf: Option<Arc<MetalBuffer>>,
    codes_ptr: SlabWritePtr,
    scales_ptr: SlabWritePtr,
    gs2_ptr: Option<SlabWritePtr>,
}

impl ProjTarget {
    /// # Safety
    /// Caller must hold exclusive ownership of `slot` (`in_flight == true`).
    unsafe fn load_expert_into_slot(&self, expert_id: usize, slot: usize) -> Result<usize> {
        // SAFETY: caller guarantees exclusive slot ownership.
        let dst_c = unsafe { self.codes_ptr.slot_slice_mut(slot) };
        // SAFETY: caller guarantees exclusive slot ownership.
        let dst_s = unsafe { self.scales_ptr.slot_slice_mut(slot) };
        let dst_g = self
            .gs2_ptr
            .as_ref()
            // SAFETY: caller guarantees exclusive slot ownership.
            .map(|p| unsafe { p.slot_slice_mut(slot) });
        self.backing
            .read_expert_into(expert_id, dst_c, dst_s, dst_g)
    }
}

struct LruReadJob {
    layer: Arc<MetalLayerExpertLru>,
    expert_id: u32,
    slot: usize,
}

struct PoolQueue {
    demand: VecDeque<LruReadJob>,
    prefetch: VecDeque<LruReadJob>,
    shutdown: bool,
}

/// Shared 2-tier priority NVMe `pread` worker pool (demand misses strictly ahead of prefetches).
pub(super) struct MetalExpertLruPool {
    queue: Arc<(Mutex<PoolQueue>, Condvar)>,
    shards: Mutex<HashMap<PathBuf, Arc<File>>>,
    workers: Vec<JoinHandle<()>>,
}

impl MetalExpertLruPool {
    pub(super) fn new(num_workers: usize) -> Self {
        let n = num_workers.max(1);
        let queue = Arc::new((
            Mutex::new(PoolQueue {
                demand: VecDeque::new(),
                prefetch: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(n);
        for idx in 0..n {
            let q = Arc::clone(&queue);
            let handle = thread::Builder::new()
                .name(format!("metal-lru-io-{idx}"))
                .spawn(move || worker_loop(&q))
                .expect("spawn metal-lru-io worker");
            workers.push(handle);
        }
        Self {
            queue,
            shards: Mutex::new(HashMap::new()),
            workers,
        }
    }

    pub(super) fn open_shard(&self, path: &Path) -> Result<Arc<File>> {
        let mut map = self.shards.lock().unwrap();
        if let Some(f) = map.get(path) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(open_nocache_file(path)?);
        map.insert(path.to_path_buf(), Arc::clone(&f));
        Ok(f)
    }

    fn submit_demand(&self, job: LruReadJob) {
        let (lock, cv) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            q.demand.push_back(job);
        }
        cv.notify_one();
    }

    fn submit_prefetch(&self, job: LruReadJob) -> bool {
        let (lock, cv) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            if q.prefetch.len() >= MAX_PENDING_PREFETCH_JOBS {
                return false;
            }
            q.prefetch.push_back(job);
        }
        cv.notify_one();
        true
    }
}

impl Drop for MetalExpertLruPool {
    fn drop(&mut self) {
        let (lock, cv) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            q.shutdown = true;
            q.prefetch.clear();
        }
        cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker_loop(queue: &(Mutex<PoolQueue>, Condvar)) {
    let (lock, cv) = queue;
    loop {
        let job = {
            let mut q = lock.lock().unwrap();
            loop {
                if let Some(j) = q.demand.pop_front() {
                    break Some(j);
                }
                if let Some(j) = q.prefetch.pop_front() {
                    break Some(j);
                }
                if q.shutdown {
                    break None;
                }
                q = cv.wait(q).unwrap();
            }
        };
        let Some(job) = job else {
            break;
        };
        job.layer.execute_io_job(job.expert_id, job.slot);
    }
}

#[derive(Clone)]
struct SlotMeta {
    expert_id: u32,
    last_epoch: u64,
    pinned_epoch: u64,
    freq: f32,
    in_flight: bool,
    from_prefetch: bool,
    io_err: Option<String>,
}

struct LayerLruState {
    epoch: u64,
    expert_to_slot: Vec<u32>,
    slots: Vec<SlotMeta>,
    last_active: Vec<u32>,
}

/// Per-layer Metal GPU Expert SLRU/LFU Cache backed by direct unified-memory NVMe `pread`.
pub(super) struct MetalLayerExpertLru {
    layer_id: usize,
    n_experts: usize,
    n_slots: usize,
    wired_bytes: u64,
    prefetch_enabled: bool,
    pool: Arc<MetalExpertLruPool>,
    w1: ProjTarget,
    w2: ProjTarget,
    w3: ProjTarget,
    state: Mutex<LayerLruState>,
    io_done: Condvar,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetch_hits: AtomicU64,
    prefetch_issued: AtomicU64,
    evictions: AtomicU64,
    bytes_read: AtomicU64,
    io_wait_ns: AtomicU64,
}

impl MetalLayerExpertLru {
    #[inline]
    pub(super) fn n_slots(&self) -> usize {
        self.n_slots
    }

    pub(super) fn stats(&self) -> MetalExpertLruStats {
        MetalExpertLruStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            prefetch_issued: self.prefetch_issued.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            io_wait_ns: self.io_wait_ns.load(Ordering::Relaxed),
            total_slots: self.n_slots,
            total_experts: self.n_experts,
            wired_bytes: self.wired_bytes,
        }
    }

    /// Computes total byte size of 1 expert (`w1 + w2 + w3`) for a packed layer without loading it.
    pub(super) fn packed_expert_bytes(
        reader: &SafetensorsShardIndex,
        prefix: &str,
        n_experts: usize,
        spec: &Dsv41LayerQuantSpec,
    ) -> Result<usize> {
        let mut total = 0usize;
        for (proj, fmt) in [("w1", spec.w1), ("w2", spec.w2), ("w3", spec.w3)] {
            let base = format!("{prefix}.experts.{proj}");
            match fmt {
                MoeMatrixFormat::T16K2
                | MoeMatrixFormat::T16K3
                | MoeMatrixFormat::T16K4
                | MoeMatrixFormat::T16K5
                | MoeMatrixFormat::T16K6
                | MoeMatrixFormat::T16K7
                | MoeMatrixFormat::T16K8 => {
                    let wl = reader.tensor_loc(&format!("{base}.weight"))?;
                    let sl = reader.tensor_loc(&format!("{base}.scale"))?;
                    total += wl.byte_len / n_experts + sl.byte_len / n_experts;
                }
                MoeMatrixFormat::Nvfp4 => {
                    let wl = reader.tensor_loc(&format!("{base}.weight"))?;
                    let sl = reader.tensor_loc(&format!("{base}.weight_scale"))?;
                    let gl = reader.tensor_loc(&format!("{base}.weight_scale_2"))?;
                    total +=
                        wl.byte_len / n_experts + sl.byte_len / n_experts + gl.byte_len / n_experts;
                }
                other => {
                    bail!(
                        "Metal Expert LRU supports packed T16/NVFP4 slabs (got {other:?} on {base})"
                    );
                }
            }
        }
        Ok(total)
    }

    /// Builds a disk-backed Metal Expert LRU layer and returns `(lru, w1_view, w2_view, w3_view)`
    /// pointing directly at the `n_slots` wired GPU slot buffers.
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs wired GPU slot buffers and NVMe pread backing for w1/w2/w3"
    )]
    pub(super) fn from_packed_reader(
        dev: &MetalDevice,
        pool: Arc<MetalExpertLruPool>,
        reader: &SafetensorsShardIndex,
        prefix: &str,
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        spec: &Dsv41LayerQuantSpec,
        prefetch_enabled: bool,
    ) -> Result<(
        Arc<Self>,
        MetalExpertWeight,
        MetalExpertWeight,
        MetalExpertWeight,
    )> {
        ensure!(
            n_slots > 0 && n_slots <= n_experts,
            "invalid Metal Expert LRU slot count {n_slots} for {n_experts} experts (layer {layer_id})"
        );
        let (t1, w1) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w1",
            spec.w1,
            spec.effective_group_shift(spec.w1),
            n_experts,
            n_slots,
        )?;
        let (t2, w2) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w2",
            spec.w2,
            spec.effective_group_shift(spec.w2),
            n_experts,
            n_slots,
        )?;
        let (t3, w3) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w3",
            spec.w3,
            spec.effective_group_shift(spec.w3),
            n_experts,
            n_slots,
        )?;
        let wired_bytes = (n_slots
            * (t1.backing.expert_bytes() + t2.backing.expert_bytes() + t3.backing.expert_bytes()))
            as u64;
        let lru = Arc::new(Self::new_inner(
            layer_id,
            n_experts,
            n_slots,
            wired_bytes,
            prefetch_enabled,
            pool,
            t1,
            t2,
            t3,
        ));
        Ok((lru, w1, w2, w3))
    }

    /// Builds an in-memory-backed Metal Expert LRU layer (used for synthetic bit-exact parity tests).
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs wired GPU slot buffers and memory backing for w1/w2/w3"
    )]
    pub(super) fn from_host_weights(
        dev: &MetalDevice,
        pool: Arc<MetalExpertLruPool>,
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        w1_h: &Dsv41ExpertWeight,
        w2_h: &Dsv41ExpertWeight,
        w3_h: &Dsv41ExpertWeight,
        prefetch_enabled: bool,
    ) -> Result<(
        Arc<Self>,
        MetalExpertWeight,
        MetalExpertWeight,
        MetalExpertWeight,
    )> {
        ensure!(
            n_slots > 0 && n_slots <= n_experts,
            "invalid Metal Expert LRU slot count {n_slots} for {n_experts} experts (layer {layer_id})"
        );
        let (t1, w1) = build_mem_proj(dev, w1_h, n_experts, n_slots)?;
        let (t2, w2) = build_mem_proj(dev, w2_h, n_experts, n_slots)?;
        let (t3, w3) = build_mem_proj(dev, w3_h, n_experts, n_slots)?;
        let wired_bytes = (n_slots
            * (t1.backing.expert_bytes() + t2.backing.expert_bytes() + t3.backing.expert_bytes()))
            as u64;
        let lru = Arc::new(Self::new_inner(
            layer_id,
            n_experts,
            n_slots,
            wired_bytes,
            prefetch_enabled,
            pool,
            t1,
            t2,
            t3,
        ));
        Ok((lru, w1, w2, w3))
    }

    #[expect(clippy::too_many_arguments, reason = "internal constructor")]
    fn new_inner(
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        wired_bytes: u64,
        prefetch_enabled: bool,
        pool: Arc<MetalExpertLruPool>,
        w1: ProjTarget,
        w2: ProjTarget,
        w3: ProjTarget,
    ) -> Self {
        let slots = vec![
            SlotMeta {
                expert_id: u32::MAX,
                last_epoch: 0,
                pinned_epoch: 0,
                freq: 0.0,
                in_flight: false,
                from_prefetch: false,
                io_err: None,
            };
            n_slots
        ];
        Self {
            layer_id,
            n_experts,
            n_slots,
            wired_bytes,
            prefetch_enabled,
            pool,
            w1,
            w2,
            w3,
            state: Mutex::new(LayerLruState {
                epoch: 0,
                expert_to_slot: vec![u32::MAX; n_experts],
                slots,
                last_active: Vec::new(),
            }),
            io_done: Condvar::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            prefetch_issued: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            io_wait_ns: AtomicU64::new(0),
        }
    }

    fn execute_io_job(&self, expert_id: u32, slot: usize) {
        let eid = expert_id as usize;
        // SAFETY: `slots[slot].in_flight == true` guarantees exclusive ownership of `slot`.
        let res = unsafe {
            (|| -> Result<usize> {
                let b1 = self.w1.load_expert_into_slot(eid, slot)?;
                let b2 = self.w2.load_expert_into_slot(eid, slot)?;
                let b3 = self.w3.load_expert_into_slot(eid, slot)?;
                Ok(b1 + b2 + b3)
            })()
        };
        let mut st = self.state.lock().unwrap();
        let meta = &mut st.slots[slot];
        meta.in_flight = false;
        match res {
            Ok(nb) => {
                meta.io_err = None;
                self.bytes_read.fetch_add(nb as u64, Ordering::Relaxed);
            }
            Err(err) => {
                meta.io_err = Some(format!(
                    "Metal Expert LRU I/O error (layer {}, expert {expert_id}, slot {slot}): {err:#}",
                    self.layer_id
                ));
            }
        }
        self.io_done.notify_all();
    }

    fn pick_victim_slot(st: &LayerLruState, cur_epoch: u64) -> Option<usize> {
        // 1. Prefer any completely empty slot.
        for (i, s) in st.slots.iter().enumerate() {
            if s.expert_id == u32::MAX && !s.in_flight {
                return Some(i);
            }
        }
        // 2. SLRU + Decaying-LFU: evict lowest decayed frequency among unpinned, idle slots.
        let mut best_slot: Option<usize> = None;
        let mut best_score = f32::INFINITY;
        let mut best_epoch = u64::MAX;
        for (i, s) in st.slots.iter().enumerate() {
            if s.in_flight || s.pinned_epoch >= cur_epoch {
                continue;
            }
            let age = cur_epoch.saturating_sub(s.last_epoch).min(512) as i32;
            let decayed = s.freq * 0.99_f32.powi(age);
            if decayed < best_score
                || ((decayed - best_score).abs() <= 1e-6 && s.last_epoch < best_epoch)
            {
                best_score = decayed;
                best_epoch = s.last_epoch;
                best_slot = Some(i);
            }
        }
        best_slot
    }

    /// Ensures every unique logical expert ID in `topk_ids` is resident in this layer's wired
    /// Metal GPU slab, overwrites `topk_ids` in place with physical `slot_id`s, and fires
    /// non-blocking lookahead prefetch on `next_lru` (layer `L+1`) if enabled.
    #[expect(
        clippy::too_many_lines,
        reason = "two-pass pin-before-evict SLRU/LFU resolution, parallel NVMe demand wait, in-place remap, and layer-ahead prefetch"
    )]
    pub(super) fn resolve_and_remap_topk_ids(
        self: &Arc<Self>,
        topk_ids: &mut [u32],
        next_lru: Option<&Arc<Self>>,
    ) -> Result<()> {
        let mut unique: Vec<u32> = Vec::with_capacity(topk_ids.len().min(self.n_experts));
        for &eid in topk_ids.iter() {
            ensure!(
                (eid as usize) < self.n_experts,
                "router expert id {eid} out of bounds (< {}) on layer {}",
                self.n_experts,
                self.layer_id
            );
            if !unique.contains(&eid) {
                unique.push(eid);
            }
        }
        ensure!(
            unique.len() <= self.n_slots,
            "layer {} step requires {} unique experts > Metal LRU n_slots={}; reduce chunk seq_len or increase cache budget",
            self.layer_id,
            unique.len(),
            self.n_slots
        );

        let mut wait_slots: Vec<usize> = Vec::new();
        let mut mapping: Vec<(u32, u32)> = Vec::with_capacity(unique.len());
        let mut jobs: Vec<LruReadJob> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            st.epoch += 1;
            let ep = st.epoch;

            // Pass 1: pin all already-resident or in-flight hits BEFORE picking any victim slots!
            let mut missing: Vec<u32> = Vec::new();
            for &eid in &unique {
                let s = st.expert_to_slot[eid as usize];
                if s == u32::MAX {
                    missing.push(eid);
                } else {
                    let si = s as usize;
                    let meta = &mut st.slots[si];
                    meta.pinned_epoch = ep;
                    meta.last_epoch = ep;
                    meta.freq = meta.freq * 0.995 + 1.0;
                    if meta.from_prefetch {
                        meta.from_prefetch = false;
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    if meta.in_flight {
                        wait_slots.push(si);
                    }
                    mapping.push((eid, s));
                }
            }

            // Pass 2: allocate victim slots for cold misses (wait if an idle slot is busy in-flight).
            for eid in missing {
                let si = loop {
                    if let Some(v) = Self::pick_victim_slot(&st, ep) {
                        break v;
                    }
                    st = self.io_done.wait(st).unwrap();
                };
                let old_eid = st.slots[si].expert_id;
                if old_eid != u32::MAX {
                    st.expert_to_slot[old_eid as usize] = u32::MAX;
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
                st.expert_to_slot[eid as usize] = si as u32;
                st.slots[si] = SlotMeta {
                    expert_id: eid,
                    last_epoch: ep,
                    pinned_epoch: ep,
                    freq: 1.0,
                    in_flight: true,
                    from_prefetch: false,
                    io_err: None,
                };
                self.misses.fetch_add(1, Ordering::Relaxed);
                wait_slots.push(si);
                mapping.push((eid, si as u32));
                jobs.push(LruReadJob {
                    layer: Arc::clone(self),
                    expert_id: eid,
                    slot: si,
                });
            }
            st.last_active.clear();
            st.last_active.extend(unique.iter().copied().take(8));
        }

        // Submit all demand misses outside the layer lock so workers parallelize immediately.
        for job in jobs {
            self.pool.submit_demand(job);
        }

        // Wait ONLY if any needed slot is still in flight.
        if !wait_slots.is_empty() {
            let t0 = Instant::now();
            let mut st = self.state.lock().unwrap();
            while wait_slots.iter().any(|&si| st.slots[si].in_flight) {
                st = self.io_done.wait(st).unwrap();
            }
            for &si in &wait_slots {
                if let Some(ref msg) = st.slots[si].io_err {
                    bail!("{msg}");
                }
            }
            self.io_wait_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // Remap unified-memory `topk_ids` in place from logical expert_id -> physical slot_id.
        for id in topk_ids.iter_mut() {
            let slot = mapping
                .iter()
                .find_map(|&(e, s)| (e == *id).then_some(s))
                .expect("every expert_id in topk_ids was mapped");
            *id = slot;
        }

        // Fire non-blocking layer-ahead prefetch for layer L+1 while GPU computes layer L MoE!
        if self.prefetch_enabled
            && let Some(next) = next_lru
        {
            next.prefetch_recent();
        }
        Ok(())
    }

    /// Non-blocking lookahead prefetch of `expert_ids` into unpinned victim slots.
    pub(super) fn prefetch_experts(self: &Arc<Self>, expert_ids: &[u32]) {
        if !self.prefetch_enabled || expert_ids.is_empty() {
            return;
        }
        let mut jobs: Vec<LruReadJob> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            let ep = st.epoch;
            for &eid in expert_ids {
                if (eid as usize) >= self.n_experts || st.expert_to_slot[eid as usize] != u32::MAX {
                    continue;
                }
                let Some(si) = Self::pick_victim_slot(&st, ep) else {
                    break;
                };
                let old_eid = st.slots[si].expert_id;
                if old_eid != u32::MAX {
                    st.expert_to_slot[old_eid as usize] = u32::MAX;
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
                st.expert_to_slot[eid as usize] = si as u32;
                st.slots[si] = SlotMeta {
                    expert_id: eid,
                    last_epoch: ep,
                    pinned_epoch: 0,
                    freq: 0.75,
                    in_flight: true,
                    from_prefetch: true,
                    io_err: None,
                };
                jobs.push(LruReadJob {
                    layer: Arc::clone(self),
                    expert_id: eid,
                    slot: si,
                });
            }
        }
        for job in jobs {
            let eid = job.expert_id;
            let si = job.slot;
            if self.pool.submit_prefetch(job) {
                self.prefetch_issued.fetch_add(1, Ordering::Relaxed);
            } else {
                // Prefetch queue saturated: roll back slot reservation immediately so no demand
                // lookup ever waits on an unqueued `in_flight` slot!
                let mut st = self.state.lock().unwrap();
                if st.slots[si].in_flight && st.slots[si].expert_id == eid {
                    st.slots[si].in_flight = false;
                    st.slots[si].from_prefetch = false;
                    st.slots[si].expert_id = u32::MAX;
                    st.slots[si].freq = 0.0;
                    if st.expert_to_slot[eid as usize] == si as u32 {
                        st.expert_to_slot[eid as usize] = u32::MAX;
                    }
                    self.io_done.notify_all();
                }
            }
        }
    }

    pub(super) fn prefetch_recent(self: &Arc<Self>) {
        let recent = {
            let st = self.state.lock().unwrap();
            st.last_active.clone()
        };
        if !recent.is_empty() {
            self.prefetch_experts(&recent);
        }
    }
}

/// Returns total host payload bytes of one [`Dsv41ExpertWeight`] slab (for test slot planning).
pub(super) fn host_expert_weight_bytes(w: &Dsv41ExpertWeight) -> usize {
    match w {
        Dsv41ExpertWeight::T16K2 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K3 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K4 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K5 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K6 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K8 { codes, scales, .. } => {
            codes.len() + scales.len() * size_of::<u16>()
        }
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => weight.len() + weight_scale.len() + weight_scale_2.len() * size_of::<f32>(),
        _ => 0,
    }
}

/// Computes per-layer physical slot counts `n_slots` given an optional total wired byte budget
/// (`expert_cache_bytes`) or explicit fixed `slots_override`.
pub(super) fn plan_layer_slots(
    layer_expert_bytes: &[usize],
    layer_n_experts: &[usize],
    top_k: usize,
    budget_bytes: Option<u64>,
    slots_override: Option<usize>,
) -> Vec<usize> {
    let n_layers = layer_expert_bytes.len();
    if let Some(fixed) = slots_override {
        return (0..n_layers)
            .map(|i| fixed.clamp(top_k.max(1), layer_n_experts[i]))
            .collect();
    }
    let Some(budget) = budget_bytes else {
        return layer_n_experts.to_vec();
    };
    let total_full: u128 = layer_expert_bytes
        .iter()
        .zip(layer_n_experts)
        .map(|(&eb, &ne)| (eb as u128) * (ne as u128))
        .sum();
    if total_full == 0 || u128::from(budget) >= total_full {
        return layer_n_experts.to_vec();
    }
    let ratio = (budget as f64) / (total_full as f64);
    let min_safe = (top_k * 2).max(1);
    (0..n_layers)
        .map(|i| {
            let ne = layer_n_experts[i];
            #[expect(
                clippy::cast_sign_loss,
                reason = "budget and total_full are non-negative so ratio >= 0.0"
            )]
            let target = ((ne as f64) * ratio).floor() as usize;
            target.clamp(min_safe.min(ne), ne)
        })
        .collect()
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "builds one disk-backed T16 or NVFP4 projection with wired Metal slot buffers"
)]
fn build_disk_proj(
    dev: &MetalDevice,
    pool: &MetalExpertLruPool,
    reader: &SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    fmt: MoeMatrixFormat,
    group_shift: u32,
    n_experts: usize,
    n_slots: usize,
) -> Result<(ProjTarget, MetalExpertWeight)> {
    let base = format!("{prefix}.experts.{proj}");
    match fmt {
        MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
            let k_bits = match fmt {
                MoeMatrixFormat::T16K2 => 2,
                MoeMatrixFormat::T16K3 => 3,
                MoeMatrixFormat::T16K4 => 4,
                MoeMatrixFormat::T16K5 => 5,
                MoeMatrixFormat::T16K6 => 6,
                MoeMatrixFormat::T16K7 => 7,
                MoeMatrixFormat::T16K8 => 8,
                _ => unreachable!(),
            };
            let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
            let s_loc = reader.tensor_loc(&format!("{base}.scale"))?;
            ensure!(
                w_loc.byte_len.is_multiple_of(n_experts)
                    && s_loc.byte_len.is_multiple_of(n_experts),
                "packed slab {base} not divisible by n_experts={n_experts}"
            );
            let codes_stride = w_loc.byte_len / n_experts;
            let scales_stride = s_loc.byte_len / n_experts;
            let is_ue4m4 = s_loc.dtype == "U8";
            let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
            let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
            let codes_ptr = SlabWritePtr::from_buf(&codes_buf, codes_stride);
            let scales_ptr = SlabWritePtr::from_buf(&scales_buf, scales_stride);
            let backing = ExpertProjBacking::Disk {
                codes_file: pool.open_shard(&w_loc.shard_path)?,
                codes_base_off: w_loc.abs_offset,
                codes_stride,
                scales_file: pool.open_shard(&s_loc.shard_path)?,
                scales_base_off: s_loc.abs_offset,
                scales_stride,
                gs2_file: None,
                gs2_base_off: 0,
                gs2_stride: 0,
            };
            let group_shift_flags = if is_ue4m4 {
                group_shift | siphon_kernels::T16_SCALE_UE4M4_FLAG
            } else {
                group_shift
            };
            let view = MetalExpertWeight::T16 {
                k_bits,
                codes: MetalSlice {
                    buf: Arc::clone(&codes_buf),
                    offset: 0,
                    len: codes_buf.len(),
                },
                scales: MetalSlice {
                    buf: Arc::clone(&scales_buf),
                    offset: 0,
                    len: scales_buf.len(),
                },
                group_shift: group_shift_flags,
            };
            let target = ProjTarget {
                backing,
                _codes_buf: codes_buf,
                _scales_buf: scales_buf,
                _gs2_buf: None,
                codes_ptr,
                scales_ptr,
                gs2_ptr: None,
            };
            Ok((target, view))
        }
        MoeMatrixFormat::Nvfp4 => {
            let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
            let s_loc = reader.tensor_loc(&format!("{base}.weight_scale"))?;
            let g_loc = reader.tensor_loc(&format!("{base}.weight_scale_2"))?;
            let codes_stride = w_loc.byte_len / n_experts;
            let scales_stride = s_loc.byte_len / n_experts;
            let gs2_stride = g_loc.byte_len / n_experts;
            ensure!(
                g_loc.dtype == "F32",
                "NVFP4 LRU expects F32 weight_scale_2 for {base} (got {})",
                g_loc.dtype
            );
            let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
            let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
            let gs2_buf = Arc::new(dev.alloc_buffer(n_slots * gs2_stride)?);
            let codes_ptr = SlabWritePtr::from_buf(&codes_buf, codes_stride);
            let scales_ptr = SlabWritePtr::from_buf(&scales_buf, scales_stride);
            let gs2_ptr = Some(SlabWritePtr::from_buf(&gs2_buf, gs2_stride));
            let backing = ExpertProjBacking::Disk {
                codes_file: pool.open_shard(&w_loc.shard_path)?,
                codes_base_off: w_loc.abs_offset,
                codes_stride,
                scales_file: pool.open_shard(&s_loc.shard_path)?,
                scales_base_off: s_loc.abs_offset,
                scales_stride,
                gs2_file: Some(pool.open_shard(&g_loc.shard_path)?),
                gs2_base_off: g_loc.abs_offset,
                gs2_stride,
            };
            let view = MetalExpertWeight::Nvfp4Pe {
                weight: MetalSlice {
                    buf: Arc::clone(&codes_buf),
                    offset: 0,
                    len: codes_buf.len(),
                },
                scale: MetalSlice {
                    buf: Arc::clone(&scales_buf),
                    offset: 0,
                    len: scales_buf.len(),
                },
                gs2: MetalSlice {
                    buf: Arc::clone(&gs2_buf),
                    offset: 0,
                    len: gs2_buf.len(),
                },
            };
            let target = ProjTarget {
                backing,
                _codes_buf: codes_buf,
                _scales_buf: scales_buf,
                _gs2_buf: Some(gs2_buf),
                codes_ptr,
                scales_ptr,
                gs2_ptr,
            };
            Ok((target, view))
        }
        other => bail!("Metal Expert LRU does not support {other:?} on {base}"),
    }
}

fn build_mem_proj(
    dev: &MetalDevice,
    w: &Dsv41ExpertWeight,
    n_experts: usize,
    n_slots: usize,
) -> Result<(ProjTarget, MetalExpertWeight)> {
    match w {
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            group_shift,
            ..
        }
        | Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            group_shift,
            ..
        } => {
            let k_bits = match w {
                Dsv41ExpertWeight::T16K2 { .. } => 2,
                Dsv41ExpertWeight::T16K3 { .. } => 3,
                Dsv41ExpertWeight::T16K4 { .. } => 4,
                Dsv41ExpertWeight::T16K5 { .. } => 5,
                Dsv41ExpertWeight::T16K6 { .. } => 6,
                Dsv41ExpertWeight::T16K7 { .. } => 7,
                Dsv41ExpertWeight::T16K8 { .. } => 8,
                _ => unreachable!(),
            };
            let codes_bytes: Arc<[u8]> = Arc::from(codes.as_slice());
            let scales_bytes: Arc<[u8]> = Arc::from(u16_slice_as_bytes(scales));
            let codes_stride = codes_bytes.len() / n_experts;
            let scales_stride = scales_bytes.len() / n_experts;
            let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
            let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
            let codes_ptr = SlabWritePtr::from_buf(&codes_buf, codes_stride);
            let scales_ptr = SlabWritePtr::from_buf(&scales_buf, scales_stride);
            let view = MetalExpertWeight::T16 {
                k_bits,
                codes: MetalSlice {
                    buf: Arc::clone(&codes_buf),
                    offset: 0,
                    len: codes_buf.len(),
                },
                scales: MetalSlice {
                    buf: Arc::clone(&scales_buf),
                    offset: 0,
                    len: scales_buf.len(),
                },
                group_shift: *group_shift,
            };
            let target = ProjTarget {
                backing: ExpertProjBacking::Memory {
                    codes: codes_bytes,
                    codes_stride,
                    scales: scales_bytes,
                    scales_stride,
                    gs2: None,
                    gs2_stride: 0,
                },
                _codes_buf: codes_buf,
                _scales_buf: scales_buf,
                _gs2_buf: None,
                codes_ptr,
                scales_ptr,
                gs2_ptr: None,
            };
            Ok((target, view))
        }
        _ => bail!("in-memory Metal Expert LRU test backing currently supports T16 weights"),
    }
}
