//! Generic Apple Silicon Metal Wired GPU Expert SLRU Cache backed by [`ExpertSlruTracker`] and
//! a 2-tier priority NVMe `pread` (`F_NOCACHE`) / in-memory worker pool.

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

use super::{ExpertSlruTracker, MoeCacheStats};
use crate::metal::device::MetalBuffer;

/// Default number of concurrent NVMe `pread` worker threads shared across all layers.
pub const DEFAULT_METAL_SLRU_IO_WORKERS: usize = 6;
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

/// Raw writable slice pointer into an `Arc<MetalBuffer>` unified-memory slab.
///
/// # Safety invariant
/// Concurrent worker threads only ever write to disjoint slot ranges `[slot * stride .. (slot+1) * stride]`
/// while `tracker.is_slot_loading(slot) == true`, and the owning [`MetalLayerExpertSlruCache`] keeps
/// the underlying `Arc<MetalBuffer>` alive until after every in-flight job completes.
#[derive(Clone, Copy)]
pub struct SlabWritePtr {
    ptr: *mut u8,
    len: usize,
    stride: usize,
}

// SAFETY: Disjoint slot ranges are synchronized exclusively via `ExpertSlruTracker::slot_loading`.
unsafe impl Send for SlabWritePtr {}
// SAFETY: Disjoint slot ranges are synchronized exclusively via `ExpertSlruTracker::slot_loading`.
unsafe impl Sync for SlabWritePtr {}

impl SlabWritePtr {
    /// Creates a slot writer over a `StorageModeShared` Metal buffer.
    #[must_use]
    pub fn from_buf(buf: &MetalBuffer, stride: usize) -> Self {
        Self {
            ptr: buf.as_bytes().as_ptr().cast_mut(),
            len: buf.len(),
            stride,
        }
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `slot` (`slot_loading[slot] == true`).
    #[expect(
        clippy::mut_from_ref,
        reason = "disjoint slot writes into StorageModeShared MetalBuffer synchronized by per-slot loading lock"
    )]
    unsafe fn slot_slice_mut(&self, slot: usize) -> &mut [u8] {
        let start = slot * self.stride;
        debug_assert!(start + self.stride <= self.len);
        // SAFETY: `start + stride <= self.len` and slot is exclusively owned by this worker.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.stride) }
    }
}

/// Backing store for one projection (`w1`, `w2`, or `w3`) of a layer's routed experts.
pub enum MetalProjBacking {
    /// Direct `F_NOCACHE` NVMe `pread_exact_at` from immutable `.safetensors` shards.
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
    /// In-memory byte slices (used by synthetic tests and in-RAM checkpoints).
    Memory {
        codes: Arc<[u8]>,
        codes_stride: usize,
        scales: Arc<[u8]>,
        scales_stride: usize,
        gs2: Option<Arc<[u8]>>,
        gs2_stride: usize,
    },
}

impl MetalProjBacking {
    /// Byte size of one expert for this projection.
    #[must_use]
    pub const fn expert_bytes(&self) -> usize {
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

/// Destination wired Metal slab buffers paired with their backing store for one projection.
pub struct MetalProjTarget {
    backing: MetalProjBacking,
    _codes_buf: Arc<MetalBuffer>,
    _scales_buf: Arc<MetalBuffer>,
    _gs2_buf: Option<Arc<MetalBuffer>>,
    codes_ptr: SlabWritePtr,
    scales_ptr: SlabWritePtr,
    gs2_ptr: Option<SlabWritePtr>,
}

impl MetalProjTarget {
    /// Constructs a [`MetalProjTarget`] from backing store + wired Metal buffers + per-expert strides.
    #[must_use]
    pub fn new(
        backing: MetalProjBacking,
        codes_buf: Arc<MetalBuffer>,
        codes_stride: usize,
        scales_buf: Arc<MetalBuffer>,
        scales_stride: usize,
        gs2: Option<(Arc<MetalBuffer>, usize)>,
    ) -> Self {
        let codes_ptr = SlabWritePtr::from_buf(&codes_buf, codes_stride);
        let scales_ptr = SlabWritePtr::from_buf(&scales_buf, scales_stride);
        let (gs2_buf, gs2_ptr) = match gs2 {
            Some((buf, stride)) => {
                let ptr = SlabWritePtr::from_buf(&buf, stride);
                (Some(buf), Some(ptr))
            }
            None => (None, None),
        };
        Self {
            backing,
            _codes_buf: codes_buf,
            _scales_buf: scales_buf,
            _gs2_buf: gs2_buf,
            codes_ptr,
            scales_ptr,
            gs2_ptr,
        }
    }

    /// Byte size of one expert for this projection.
    #[must_use]
    pub const fn expert_bytes(&self) -> usize {
        self.backing.expert_bytes()
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `slot` (`slot_loading[slot] == true`).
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

struct SlruReadJob {
    layer: Arc<MetalLayerExpertSlruCache>,
    expert_id: u32,
    slot: usize,
}

struct PoolQueue {
    demand: VecDeque<SlruReadJob>,
    prefetch: VecDeque<SlruReadJob>,
    shutdown: bool,
}

/// Shared 2-tier priority NVMe `pread` worker pool (demand misses strictly ahead of prefetches).
pub struct MetalExpertSlruPool {
    queue: Arc<(Mutex<PoolQueue>, Condvar)>,
    shards: Mutex<HashMap<PathBuf, Arc<File>>>,
    workers: Vec<JoinHandle<()>>,
}

impl MetalExpertSlruPool {
    /// Spawns `num_workers` background I/O threads serving demand misses ahead of prefetches.
    #[must_use]
    pub fn new(num_workers: usize) -> Self {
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
                .name(format!("metal-slru-io-{idx}"))
                .spawn(move || worker_loop(&q))
                .expect("spawn metal-slru-io worker");
            workers.push(handle);
        }
        Self {
            queue,
            shards: Mutex::new(HashMap::new()),
            workers,
        }
    }

    /// Opens `path` with `F_NOCACHE` once and caches the `Arc<File>` across all layers.
    pub fn open_shard(&self, path: &Path) -> Result<Arc<File>> {
        let mut map = self.shards.lock().unwrap();
        if let Some(f) = map.get(path) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(open_nocache_file(path)?);
        map.insert(path.to_path_buf(), Arc::clone(&f));
        Ok(f)
    }

    fn submit_demand(&self, job: SlruReadJob) {
        let (lock, cv) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            q.demand.push_back(job);
        }
        cv.notify_one();
    }

    fn submit_prefetch(&self, job: SlruReadJob) -> bool {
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

impl Drop for MetalExpertSlruPool {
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

struct MetalLayerState {
    tracker: ExpertSlruTracker,
    slot_io_err: Vec<Option<String>>,
}

/// Generic per-layer Metal Wired GPU Expert SLRU/TinyLFU Cache backed by direct unified-memory
/// NVMe `pread` (or in-memory slices).
pub struct MetalLayerExpertSlruCache {
    layer_id: usize,
    n_experts: usize,
    n_slots: usize,
    wired_bytes: u64,
    backing_bytes: u64,
    prefetch_enabled: bool,
    pool: Arc<MetalExpertSlruPool>,
    w1: MetalProjTarget,
    w2: MetalProjTarget,
    w3: MetalProjTarget,
    state: Mutex<MetalLayerState>,
    io_done: Condvar,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetch_hits: AtomicU64,
    prefetch_issued: AtomicU64,
    evictions: AtomicU64,
    bytes_read: AtomicU64,
    io_wait_ns: AtomicU64,
}

impl MetalLayerExpertSlruCache {
    /// Constructs a new Metal SLRU layer cache over pre-built `(w1, w2, w3)` [`MetalProjTarget`]s.
    #[expect(clippy::too_many_arguments, reason = "generic layer cache constructor")]
    pub fn new(
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        prefetch_enabled: bool,
        pool: Arc<MetalExpertSlruPool>,
        w1: MetalProjTarget,
        w2: MetalProjTarget,
        w3: MetalProjTarget,
    ) -> Arc<Self> {
        let per_exp = (w1.expert_bytes() + w2.expert_bytes() + w3.expert_bytes()) as u64;
        let wired_bytes = (n_slots as u64) * per_exp;
        let backing_bytes = (n_experts as u64) * per_exp;
        Arc::new(Self {
            layer_id,
            n_experts,
            n_slots,
            wired_bytes,
            backing_bytes,
            prefetch_enabled,
            pool,
            w1,
            w2,
            w3,
            state: Mutex::new(MetalLayerState {
                tracker: ExpertSlruTracker::new_empty(n_experts, n_slots),
                slot_io_err: vec![None; n_slots],
            }),
            io_done: Condvar::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            prefetch_issued: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            io_wait_ns: AtomicU64::new(0),
        })
    }

    #[inline]
    #[must_use]
    pub const fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Returns a unified [`MoeCacheStats`] snapshot for this layer.
    #[must_use]
    pub fn stats(&self) -> MoeCacheStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        MoeCacheStats {
            num_layers: 1,
            slots_per_layer_min: self.n_slots,
            slots_per_layer_max: self.n_slots,
            total_slots: self.n_slots,
            total_experts: self.n_experts,
            total_experts_per_layer: self.n_experts,
            device_cache_bytes: self.wired_bytes,
            backing_store_bytes: self.backing_bytes,
            total_expert_calls: hits + misses,
            hits,
            misses,
            prefetch_launched: self.prefetch_issued.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            promotions: 0,
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            io_wait_ns: self.io_wait_ns.load(Ordering::Relaxed),
        }
    }

    fn execute_io_job(&self, expert_id: u32, slot: usize) {
        let eid = expert_id as usize;
        // SAFETY: `tracker.is_slot_loading(slot) == true` guarantees exclusive ownership of `slot`.
        let res = unsafe {
            (|| -> Result<usize> {
                let b1 = self.w1.load_expert_into_slot(eid, slot)?;
                let b2 = self.w2.load_expert_into_slot(eid, slot)?;
                let b3 = self.w3.load_expert_into_slot(eid, slot)?;
                Ok(b1 + b2 + b3)
            })()
        };
        let mut st = self.state.lock().unwrap();
        match res {
            Ok(nb) => {
                st.tracker.set_slot_loading(slot, false);
                st.slot_io_err[slot] = None;
                self.bytes_read.fetch_add(nb as u64, Ordering::Relaxed);
            }
            Err(err) => {
                // Roll back the failed slot reservation so neither demand retries nor failed
                // prefetches can treat an uninitialized/corrupted slot as a valid cache hit.
                st.tracker.rollback_loading_slot(slot, eid);
                st.slot_io_err[slot] = Some(format!(
                    "Metal Expert SLRU I/O error (layer {}, expert {expert_id}, slot {slot}): {err:#}",
                    self.layer_id
                ));
            }
        }
        self.io_done.notify_all();
    }

    /// Ensures every unique logical expert ID in `topk_ids` is resident in this layer's wired
    /// Metal GPU slab, overwrites `topk_ids` in place with physical `slot_id`s, and fires
    /// non-blocking layer-ahead prefetch on `next_lru` if enabled.
    pub fn resolve_and_remap_topk_ids(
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
            "layer {} step requires {} unique experts > Metal SLRU n_slots={}; reduce chunk seq_len or increase cache budget",
            self.layer_id,
            unique.len(),
            self.n_slots
        );

        let mut wait_slots: Vec<usize> = Vec::new();
        let mut mapping: Vec<(u32, u32)> = Vec::with_capacity(unique.len());
        let mut jobs: Vec<SlruReadJob> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            let ep = st.tracker.advance_tick(true);

            // Pass 1: pin all already-resident or in-flight hits BEFORE picking any victim slots.
            let mut missing: Vec<u32> = Vec::new();
            for &eid in &unique {
                if let Some(si) = st.tracker.slot_of(eid as usize) {
                    let was_pf = st.tracker.touch_hit(si, eid as usize, true, true, true);
                    if was_pf {
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    if st.tracker.is_slot_loading(si) {
                        wait_slots.push(si);
                    }
                    mapping.push((eid, si as u32));
                } else {
                    missing.push(eid);
                }
            }

            // Pass 2: allocate victim slots for cold misses (wait if all unpinned slots are busy).
            for eid in missing {
                let si = loop {
                    if let Some(v) = st.tracker.select_victim(&[], None, true, Some(ep)) {
                        break v;
                    }
                    st = self.io_done.wait(st).unwrap();
                };
                if st.tracker.reserve_victim(si).is_some() {
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
                st.tracker
                    .install_expert(si, eid as usize, false, true, true);
                st.slot_io_err[si] = None;
                self.misses.fetch_add(1, Ordering::Relaxed);
                wait_slots.push(si);
                mapping.push((eid, si as u32));
                jobs.push(SlruReadJob {
                    layer: Arc::clone(self),
                    expert_id: eid,
                    slot: si,
                });
            }
            st.tracker.set_last_active(&unique, 8);
        }

        for job in jobs {
            self.pool.submit_demand(job);
        }

        if !wait_slots.is_empty() {
            let t0 = Instant::now();
            let mut st = self.state.lock().unwrap();
            while wait_slots.iter().any(|&si| st.tracker.is_slot_loading(si)) {
                st = self.io_done.wait(st).unwrap();
            }
            for &si in &wait_slots {
                if let Some(ref msg) = st.slot_io_err[si] {
                    bail!("{msg}");
                }
            }
            self.io_wait_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        for id in topk_ids.iter_mut() {
            let slot = mapping
                .iter()
                .find_map(|&(e, s)| (e == *id).then_some(s))
                .expect("every expert_id in topk_ids was mapped");
            *id = slot;
        }

        if self.prefetch_enabled
            && let Some(next) = next_lru
        {
            next.prefetch_recent();
        }
        Ok(())
    }

    /// Non-blocking lookahead prefetch of `expert_ids` into unpinned victim slots.
    pub fn prefetch_experts(self: &Arc<Self>, expert_ids: &[u32]) {
        if !self.prefetch_enabled || expert_ids.is_empty() {
            return;
        }
        let mut jobs: Vec<SlruReadJob> = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            let ep = st.tracker.tick();
            for &eid in expert_ids {
                if (eid as usize) >= self.n_experts || st.tracker.slot_of(eid as usize).is_some() {
                    continue;
                }
                let Some(si) = st.tracker.select_victim(&[], None, true, Some(ep)) else {
                    break;
                };
                if st.tracker.reserve_victim(si).is_some() {
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
                st.tracker
                    .install_expert(si, eid as usize, true, true, false);
                st.slot_io_err[si] = None;
                jobs.push(SlruReadJob {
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
                let mut st = self.state.lock().unwrap();
                st.tracker.rollback_loading_slot(si, eid as usize);
                self.io_done.notify_all();
            }
        }
    }

    /// Prefetches this layer's most recently active experts (used for layer-ahead overlap).
    pub fn prefetch_recent(self: &Arc<Self>) {
        let recent = {
            let st = self.state.lock().unwrap();
            st.tracker.last_active().to_vec()
        };
        if !recent.is_empty() {
            self.prefetch_experts(&recent);
        }
    }
}
