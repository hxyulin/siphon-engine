//! OS-level PLE n-gram table I/O: lock-free `pread` shard indexing, persistent futex-woken
//! worker pool, direct-mapped hot-row host cache, and unpinned SSD/mmap PLE gather paths.

use std::{
    collections::HashMap,
    fs::File,
    io::Read as _,
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering},
    },
};

use half::bf16;
use siphon::MmapSlice;

use super::weights::PleWeights;
use crate::{
    gpu::HostMapped,
    nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32},
    ops::hint4::lut::decode_ple_hint4xl_row_to_bf16_bytes,
};

/// Direct `pread` descriptor for one memory-mapped PLE shard inside a `.safetensors` file.
///
/// Linux `mmap` page faults serialize on the process-wide `mmap_lock` across threads, capping
/// 32–64-thread cold NVMe gather at ~18K IOPS. `pread` (`FileExt::read_exact_at`) bypasses
/// `mmap_lock` and page tables completely, scaling to 700K+ IOPS across persistent workers.
#[cfg(unix)]
#[derive(Debug, Clone)]
pub(super) struct PreadShard {
    file: Arc<File>,
    byte_offset: u64,
}

/// Scans `*.safetensors` headers in `dir` and returns `(file, data_byte_offset)` for every
/// PLE n-gram shard tensor, advising `POSIX_FADV_RANDOM` on Linux so cold lookups do not
/// trigger 128 KiB kernel readahead.
#[cfg(unix)]
pub(super) fn build_ple_pread_index(dir: &Path) -> HashMap<String, PreadShard> {
    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    let mut out = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            continue;
        }
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        let mut len_buf = [0u8; 8];
        if file.read_exact(&mut len_buf).is_err() {
            continue;
        }
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            continue;
        }
        let Ok(header_len_usize) = usize::try_from(header_len) else {
            continue;
        };
        let mut hdr = vec![0u8; header_len_usize];
        if file.read_exact(&mut hdr).is_err() {
            continue;
        }
        let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(&hdr) else {
            continue;
        };
        let mut matches: Vec<(String, u64)> = Vec::new();
        for (name, val) in &map {
            if !name.contains(".ple_embedding.ngram_embedding.") {
                continue;
            }
            if let Some(start) = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(serde_json::Value::as_u64)
            {
                matches.push((name.clone(), 8 + header_len + start));
            }
        }
        if matches.is_empty() {
            continue;
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd as _;
            const POSIX_FADV_RANDOM: i32 = 1;
            // SAFETY: `file.as_raw_fd()` is a valid open read-only file descriptor; advising
            // random access across the whole file (`len = 0`) is advisory and side-effect-free.
            unsafe {
                let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
            }
        }
        let shared = Arc::new(file);
        for (name, byte_offset) in matches {
            out.insert(
                name,
                PreadShard {
                    file: Arc::clone(&shared),
                    byte_offset,
                },
            );
        }
    }
    out
}

/// Persistent lock-free work-stealing thread pool for parallel `pread` PLE gathers.
///
/// Avoids per-step OS thread creation (~200–400 µs) during decode while keeping 64 NVMe queue
/// depth during 8K prefill chunks and 16–64 concurrent reads during `B=1` / `B=4` decode.
/// On Linux (`x86_64` / `aarch64`), workers wake directly from a single `futex(FUTEX_WAKE_PRIVATE)`
/// syscall with zero mutex serialization on the hot path.
pub(super) struct PleIoPool {
    dispatch_lock: Mutex<()>,
    workers: usize,
    inner: Arc<PleIoInner>,
}

struct PleIoInner {
    generation: AtomicU32,
    total: AtomicUsize,
    chunk: AtomicUsize,
    fn_data: AtomicPtr<()>,
    fn_call: AtomicPtr<()>,
    next: AtomicUsize,
    done: AtomicUsize,
    active: AtomicUsize,
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    wake_lock: Mutex<()>,
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    wake_cv: std::sync::Condvar,
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn futex_wait(word: &AtomicU32, expected: u32) {
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: std::ffi::c_long = 202;
    #[cfg(target_arch = "aarch64")]
    const SYS_FUTEX: std::ffi::c_long = 98;
    const FUTEX_WAIT_PRIVATE: i32 = 128;
    unsafe extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    // SAFETY: `word` is an aligned `AtomicU32` living inside an `Arc`; `FUTEX_WAIT_PRIVATE`
    // atomically sleeps iff `*word == expected` with null timeout/uaddr2.
    unsafe {
        let _ = syscall(
            SYS_FUTEX,
            word.as_ptr(),
            FUTEX_WAIT_PRIVATE,
            expected,
            std::ptr::null::<std::ffi::c_void>(),
            std::ptr::null::<std::ffi::c_void>(),
            0u32,
        );
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn futex_wake(word: &AtomicU32, count: i32) {
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: std::ffi::c_long = 202;
    #[cfg(target_arch = "aarch64")]
    const SYS_FUTEX: std::ffi::c_long = 98;
    const FUTEX_WAKE_PRIVATE: i32 = 129;
    unsafe extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    // SAFETY: `word` is an aligned `AtomicU32` living inside an `Arc`.
    unsafe {
        let _ = syscall(
            SYS_FUTEX,
            word.as_ptr(),
            FUTEX_WAKE_PRIVATE,
            count,
            std::ptr::null::<std::ffi::c_void>(),
            std::ptr::null::<std::ffi::c_void>(),
            0u32,
        );
    }
}

impl PleIoPool {
    pub(super) fn global() -> &'static Self {
        static POOL: OnceLock<PleIoPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let workers = std::thread::available_parallelism()
            .map_or(32, |n| n.get().saturating_mul(3))
            .clamp(16, 96);
        let inner = Arc::new(PleIoInner {
            generation: AtomicU32::new(0),
            total: AtomicUsize::new(0),
            chunk: AtomicUsize::new(1),
            fn_data: AtomicPtr::new(std::ptr::null_mut()),
            fn_call: AtomicPtr::new(std::ptr::null_mut()),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            wake_lock: Mutex::new(()),
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            wake_cv: std::sync::Condvar::new(),
        });
        for idx in 0..workers {
            let shared = Arc::clone(&inner);
            let _ = std::thread::Builder::new()
                .name(format!("siphon-ple-io-{idx}"))
                .spawn(move || {
                    let mut my_gen = 0u32;
                    loop {
                        #[cfg(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        loop {
                            let cur = shared.generation.load(Ordering::Acquire);
                            if cur != my_gen {
                                my_gen = cur;
                                break;
                            }
                            futex_wait(&shared.generation, my_gen);
                        }
                        #[cfg(not(all(
                            target_os = "linux",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        )))]
                        {
                            let mut g = shared
                                .wake_lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                let cur = shared.generation.load(Ordering::Acquire);
                                if cur != my_gen {
                                    my_gen = cur;
                                    break;
                                }
                                g = shared
                                    .wake_cv
                                    .wait(g)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        }

                        // Dekker SeqCst pair with dispatcher's `total.store(0, SeqCst)` +
                        // `active.load(SeqCst) == 0` guarantees `fn_data`/`fn_call` stay valid.
                        shared.active.fetch_add(1, Ordering::SeqCst);
                        let total = shared.total.load(Ordering::SeqCst);
                        if total > 0 {
                            let chunk = shared.chunk.load(Ordering::Acquire);
                            let fn_data = shared.fn_data.load(Ordering::Acquire).cast_const();
                            let fn_call_ptr = shared.fn_call.load(Ordering::Acquire);
                            // SAFETY: `fn_call_ptr` was stored from `call_erased::<F>` before
                            // `generation` was incremented with `Release`.
                            let fn_call: fn(*const (), usize, usize) =
                                unsafe { std::mem::transmute(fn_call_ptr) };
                            loop {
                                let start = shared.next.fetch_add(chunk, Ordering::Relaxed);
                                if start >= total {
                                    break;
                                }
                                let end = (start + chunk).min(total);
                                fn_call(fn_data, start, end);
                                shared.done.fetch_add(end - start, Ordering::Release);
                            }
                        }
                        shared.active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
        }
        Self {
            dispatch_lock: Mutex::new(()),
            workers,
            inner,
        }
    }

    fn dispatch<F: Fn(usize, usize) + Sync>(&self, total: usize, chunk: usize, work: F) {
        fn call_erased<F: Fn(usize, usize) + Sync>(ptr: *const (), start: usize, end: usize) {
            // SAFETY: `ptr` points to a live `F` on the dispatcher's stack; dispatcher waits
            // until `active == 0` after storing `total = 0` before returning.
            let f = unsafe { &*ptr.cast::<F>() };
            f(start, end);
        }

        if total == 0 {
            return;
        }
        let chunk = chunk.max(1);
        let tasks = total.div_ceil(chunk);
        if tasks <= 1 {
            work(0, total);
            return;
        }

        let _serial = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.inner.next.store(0, Ordering::Relaxed);
        self.inner.done.store(0, Ordering::Relaxed);
        self.inner.chunk.store(chunk, Ordering::Relaxed);
        self.inner.fn_data.store(
            std::ptr::from_ref(&work).cast_mut().cast::<()>(),
            Ordering::Relaxed,
        );
        self.inner.fn_call.store(
            (call_erased::<F> as *const ()).cast_mut(),
            Ordering::Relaxed,
        );
        self.inner.total.store(total, Ordering::Release);
        self.inner.generation.fetch_add(1, Ordering::AcqRel);

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let wake_n = i32::try_from(tasks.saturating_sub(1).min(self.workers)).unwrap_or(64);
            futex_wake(&self.inner.generation, wake_n);
        }
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            let _g = self
                .inner
                .wake_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.inner.wake_cv.notify_all();
        }

        // Calling thread participates immediately alongside woken workers.
        loop {
            let start = self.inner.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            work(start, end);
            self.inner.done.fetch_add(end - start, Ordering::Release);
        }

        while self.inner.done.load(Ordering::Acquire) < total {
            std::hint::spin_loop();
        }
        self.inner.total.store(0, Ordering::SeqCst);
        while self.inner.active.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

/// Non-aliasing raw byte pointer wrapper for parallel disjoint-slice writes.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);

// SAFETY: Callers guarantee every parallel worker writes to strictly disjoint byte ranges.
unsafe impl Sync for SendMutPtr {}
// SAFETY: Same disjoint-range invariant as `Sync`.
unsafe impl Send for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    unsafe fn slice_mut(self, off: usize, len: usize) -> &'static mut [u8] {
        // SAFETY: Caller guarantees `off..off + len` is in-bounds and uniquely owned.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

/// Direct-mapped unpinned host RAM cache for hot decoded PLE n-gram rows (`<= 32 MiB` for FP8).
///
/// Consulted only on small decode/batch/verify gathers (`rows <= 32`) so repeated bigrams and
/// trigrams return in `< 1 µs` with zero syscalls, while large prefill chunks bypass the cache
/// to stream straight from the 64-thread `pread` pool without cache pollution.
const PLE_CACHE_BITS: u32 = 18;
const PLE_CACHE_SLOTS: usize = 1 << PLE_CACHE_BITS;

pub(super) struct PleRowCache {
    row_bytes: usize,
    tags: Vec<u32>,
    data: Vec<u8>,
}

impl std::fmt::Debug for PleRowCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleRowCache")
            .field("slots", &PLE_CACHE_SLOTS)
            .field("row_bytes", &self.row_bytes)
            .finish_non_exhaustive()
    }
}

impl PleRowCache {
    fn new(row_bytes: usize) -> Self {
        Self {
            row_bytes,
            tags: vec![u32::MAX; PLE_CACHE_SLOTS],
            data: vec![0u8; PLE_CACHE_SLOTS * row_bytes],
        }
    }

    #[inline]
    const fn slot(row_id: usize) -> usize {
        (row_id.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as usize) >> (usize::BITS - PLE_CACHE_BITS))
            & (PLE_CACHE_SLOTS - 1)
    }

    #[inline]
    fn get(&self, row_id: usize, dst: &mut [u8]) -> bool {
        let Ok(tag) = u32::try_from(row_id) else {
            return false;
        };
        if tag == u32::MAX {
            return false;
        }
        let s = Self::slot(row_id);
        if self.tags[s] == tag {
            let off = s * self.row_bytes;
            dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
            return true;
        }
        false
    }

    #[inline]
    fn insert(&mut self, row_id: usize, src: &[u8]) {
        let Ok(tag) = u32::try_from(row_id) else {
            return;
        };
        if tag == u32::MAX {
            return;
        }
        let s = Self::slot(row_id);
        self.tags[s] = tag;
        let off = s * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(src);
    }
}

/// Unpinned memory-mapped shard table for SSD-backed PLE n-gram lookups.
///
/// Retains `Arc<Mmap>` views directly into the checkpoint's `.safetensors` files with `0` bytes
/// of pinned host RAM, plus Unix `pread` file handles that bypass Linux `mmap_lock` contention
/// across worker threads.
#[derive(Debug, Clone)]
pub struct MmapPleShards {
    pub(super) shards: Vec<MmapSlice>,
    #[cfg(unix)]
    pub(super) pread_shards: Vec<Option<PreadShard>>,
    /// Cumulative row offsets per shard (`len == shards.len() + 1`).
    pub(super) row_starts: Vec<usize>,
    /// Stored bytes per row (`ple_head_dim` for FP8, `ple_head_dim * 2` for BF16).
    pub(super) row_bytes: usize,
}

impl MmapPleShards {
    /// Borrows the raw bytes of row `row_id` directly from its memory-mapped shard.
    #[inline]
    #[must_use]
    pub fn row_bytes(&self, row_id: usize) -> &[u8] {
        let s = self.row_starts.partition_point(|&start| start <= row_id) - 1;
        let local = row_id - self.row_starts[s];
        let off = local * self.row_bytes;
        &self.shards[s].as_bytes()[off..off + self.row_bytes]
    }

    /// Reads the raw bytes of row `row_id` into `dst`, using lock-free `pread` on Unix when
    /// available and falling back to the memory-mapped slice otherwise.
    #[inline]
    pub fn read_row_into(&self, row_id: usize, dst: &mut [u8]) {
        let s = self.row_starts.partition_point(|&start| start <= row_id) - 1;
        let local = row_id - self.row_starts[s];
        let off = local * self.row_bytes;
        #[cfg(unix)]
        if let Some(ps) = self.pread_shards.get(s).and_then(Option::as_ref) {
            use std::os::unix::fs::FileExt as _;
            if let Ok(off_u64) = u64::try_from(off)
                && ps.file.read_exact_at(dst, ps.byte_offset + off_u64).is_ok()
            {
                return;
            }
        }
        dst.copy_from_slice(&self.shards[s].as_bytes()[off..off + self.row_bytes]);
    }

    /// Total bytes across all mapped PLE shards.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.shards.iter().map(MmapSlice::len).sum()
    }
}

/// Host-mapped or SSD-mmap'd PLE n-gram embedding table (FP8-E4M3 + scalar scale or BF16).
#[derive(Debug)]
pub enum PleNgramTable {
    /// Quantized FP8-E4M3 table (`[total_ngram_vocab, ple_head_dim]`) in pinned `HostMapped` RAM.
    Fp8 {
        /// Concatenated 128-shard E4M3 bytes in pinned, device-mapped host RAM.
        data: HostMapped<u8>,
        /// Scalar FP8 dequantization multiplier (`ngram_embedding.weight_scale`).
        weight_scale: f32,
    },
    /// Full BF16 table (`[total_ngram_vocab, ple_head_dim]`) in pinned `HostMapped` RAM.
    Bf16 {
        /// Concatenated 128-shard BF16 elements in pinned, device-mapped host RAM.
        data: HostMapped<bf16>,
    },
    /// Quantized FP8-E4M3 table backed by unpinned OS `mmap` shards on SSD/NVMe (`0` pinned RAM).
    MmapFp8 {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised).
        shards: MmapPleShards,
        /// Scalar FP8 dequantization multiplier (`ngram_embedding.weight_scale`).
        weight_scale: f32,
    },
    /// Full BF16 table backed by unpinned OS `mmap` shards on SSD/NVMe (`0` pinned RAM).
    MmapBf16 {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised).
        shards: MmapPleShards,
    },
    /// TurboNAX HINT4XL (`L4G16M8-B128F`, `76 B/row`) table backed by unpinned OS `mmap` shards
    /// (`0` pinned RAM; decoded on CPU into BF16 staging rows during PLE gather).
    MmapHint4XL {
        /// Memory-mapped shard slices (`MADV_RANDOM` advised, `row_bytes == 76`).
        shards: MmapPleShards,
    },
    /// ModelOpt NVFP4 (`group_size=16`, `64 B` packed E2M1 + `8 B` E4M3 scales per 128-dim row,
    /// shared scalar `weight_scale_2`) table backed by unpinned OS `mmap` shards (`0` pinned RAM;
    /// decoded on CPU into BF16 staging rows during PLE gather).
    MmapNvfp4 {
        /// Memory-mapped packed E2M1 weight shards (`row_bytes == head_dim / 2`).
        shards: MmapPleShards,
        /// Memory-mapped E4M3 group-16 scale shards (`row_bytes == head_dim / 16`).
        scale_shards: MmapPleShards,
        /// Shared global F32 outer scale (`ngram_embedding.weight_scale_2`).
        weight_scale_2: f32,
    },
}

impl PleNgramTable {
    /// Returns `true` if this PLE table uses unpinned SSD/OS-page-cache `mmap` residency.
    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        matches!(
            self,
            Self::MmapFp8 { .. }
                | Self::MmapBf16 { .. }
                | Self::MmapHint4XL { .. }
                | Self::MmapNvfp4 { .. }
        )
    }

    /// Short human-readable residency + format label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Fp8 { .. } => "fp8-pinned",
            Self::Bf16 { .. } => "bf16-pinned",
            Self::MmapFp8 { .. } => "fp8-mmap",
            Self::MmapBf16 { .. } => "bf16-mmap",
            Self::MmapHint4XL { .. } => "hint4xl-mmap",
            Self::MmapNvfp4 { .. } => "nvfp4-mmap",
        }
    }
}

/// Decodes one NVFP4 PLE row (`head_dim / 2` packed E2M1 bytes + `head_dim / 16` E4M3 group-16
/// scales + scalar `weight_scale_2`) into `head_dim * 2` little-endian BF16 bytes.
pub(super) fn decode_ple_nvfp4_row_to_bf16_bytes(
    packed: &[u8],
    scales: &[u8],
    weight_scale_2: f32,
    dst: &mut [u8],
) {
    for (g, &sb) in scales.iter().enumerate() {
        let sc = fp8_e4m3_to_f32(sb) * weight_scale_2;
        let p_base = g * 8;
        let d_base = g * 32;
        for j in 0..8 {
            let byte = packed[p_base + j];
            let lo = bf16::from_f32(E2M1_LUT[usize::from(byte & 0x0F)] * sc).to_le_bytes();
            let hi = bf16::from_f32(E2M1_LUT[usize::from(byte >> 4)] * sc).to_le_bytes();
            dst[d_base + j * 4..d_base + j * 4 + 2].copy_from_slice(&lo);
            dst[d_base + j * 4 + 2..d_base + j * 4 + 4].copy_from_slice(&hi);
        }
    }
}

impl PleWeights {
    #[inline]
    fn compute_row_id(&self, t0: i64, t1: i64, t2: i64, heads_per_ngram: usize, h: usize) -> usize {
        let m0 = self.layer_multipliers_host[0];
        let m1 = self.layer_multipliers_host[1];
        let m2 = self.layer_multipliers_host[2];
        let bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mixed = if h < heads_per_ngram {
            bigram
        } else {
            bigram ^ t2.wrapping_mul(m2)
        };
        let modulo = self.head_vocab_sizes_host[h];
        let mut rem = mixed % modulo;
        if rem < 0 {
            rem += modulo;
        }
        usize::try_from(rem + self.head_offsets_host[h]).expect("non-negative PLE row id")
    }

    #[inline]
    fn read_decoded_row(&self, shards: &MmapPleShards, row_id: usize, dst: &mut [u8]) {
        match &self.ngram_table {
            PleNgramTable::MmapHint4XL { .. } => {
                let mut raw = [0u8; 76];
                shards.read_row_into(row_id, &mut raw);
                decode_ple_hint4xl_row_to_bf16_bytes(&raw, dst);
            }
            PleNgramTable::MmapNvfp4 {
                scale_shards,
                weight_scale_2,
                ..
            } => {
                let mut w_buf = [0u8; 128];
                let mut s_buf = [0u8; 16];
                let w_len = shards.row_bytes;
                let s_len = scale_shards.row_bytes;
                if w_len <= w_buf.len() && s_len <= s_buf.len() {
                    shards.read_row_into(row_id, &mut w_buf[..w_len]);
                    scale_shards.read_row_into(row_id, &mut s_buf[..s_len]);
                    decode_ple_nvfp4_row_to_bf16_bytes(
                        &w_buf[..w_len],
                        &s_buf[..s_len],
                        *weight_scale_2,
                        dst,
                    );
                } else {
                    decode_ple_nvfp4_row_to_bf16_bytes(
                        shards.row_bytes(row_id),
                        scale_shards.row_bytes(row_id),
                        *weight_scale_2,
                        dst,
                    );
                }
            }
            _ => shards.read_row_into(row_id, dst),
        }
    }

    /// Gathers `rows * 2 * heads_per_ngram` PLE head rows using `triple_for(r)` via either
    /// the hot-row RAM cache + parallel `pread` miss-fetch (`rows <= 32`) or direct 64-thread
    /// `pread` streaming (`rows > 32`).
    fn gather_mmap_with<F>(
        &self,
        rows: usize,
        heads_per_ngram: usize,
        dst_bytes: &mut [u8],
        triple_for: F,
    ) where
        F: Fn(usize) -> (i64, i64, i64) + Sync,
    {
        let Some((shards, out_rb)) = self.mmap_shards() else {
            return;
        };
        if rows == 0 {
            return;
        }
        let ngram_heads = 2 * heads_per_ngram;
        let row_stride = ngram_heads * out_rb;
        debug_assert!(dst_bytes.len() >= rows * row_stride);

        if rows <= 32 {
            // Decode / batch / verify path: consult hot-row RAM cache first so repeated n-grams
            // complete in < 1 us with zero syscalls; fetch all cache misses in parallel via pread.
            let total = rows * ngram_heads;
            let mut misses: Vec<(usize, usize)> = Vec::new();
            {
                let mut guard = self
                    .mmap_row_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let cache = guard.get_or_insert_with(|| PleRowCache::new(out_rb));
                for r in 0..rows {
                    let (t0, t1, t2) = triple_for(r);
                    let m0 = self.layer_multipliers_host[0];
                    let m1 = self.layer_multipliers_host[1];
                    let m2 = self.layer_multipliers_host[2];
                    let bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
                    let trigram = bigram ^ t2.wrapping_mul(m2);
                    for h in 0..ngram_heads {
                        let mixed = if h < heads_per_ngram { bigram } else { trigram };
                        let modulo = self.head_vocab_sizes_host[h];
                        let mut rem = mixed % modulo;
                        if rem < 0 {
                            rem += modulo;
                        }
                        let row_id = usize::try_from(rem + self.head_offsets_host[h])
                            .expect("non-negative PLE row id");
                        let dst_off = r * row_stride + h * out_rb;
                        if !cache.get(row_id, &mut dst_bytes[dst_off..dst_off + out_rb]) {
                            misses.push((dst_off, row_id));
                        }
                    }
                }
            }
            if misses.is_empty() {
                return;
            }
            if misses.len() <= 2 {
                for &(dst_off, row_id) in &misses {
                    self.read_decoded_row(
                        shards,
                        row_id,
                        &mut dst_bytes[dst_off..dst_off + out_rb],
                    );
                }
            } else {
                let dst_ptr = SendMutPtr(dst_bytes.as_mut_ptr());
                let misses_slice = misses.as_slice();
                PleIoPool::global().dispatch(misses_slice.len(), 1, |start, end| {
                    for &(dst_off, row_id) in &misses_slice[start..end] {
                        // SAFETY: Each `(r, h)` produces a distinct `dst_off` within
                        // `dst_bytes[..total * out_rb]`.
                        let dst = unsafe { dst_ptr.slice_mut(dst_off, out_rb) };
                        self.read_decoded_row(shards, row_id, dst);
                    }
                });
            }
            let mut guard = self
                .mmap_row_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cache) = guard.as_mut() {
                for &(dst_off, row_id) in &misses {
                    cache.insert(row_id, &dst_bytes[dst_off..dst_off + out_rb]);
                }
            }
            let _ = total;
            return;
        }

        // Prefill path (`rows > 32`): stream all `rows * ngram_heads` reads across the persistent
        // 64-thread `pread` pool with zero cache pollution and zero `mmap_lock` contention.
        let total = rows * ngram_heads;
        let dst_ptr = SendMutPtr(dst_bytes.as_mut_ptr());
        let chunk = if total <= 256 { 1 } else { 4 };
        PleIoPool::global().dispatch(total, chunk, |start, end| {
            for idx in start..end {
                let r = idx / ngram_heads;
                let h = idx - r * ngram_heads;
                let (t0, t1, t2) = triple_for(r);
                let row_id = self.compute_row_id(t0, t1, t2, heads_per_ngram, h);
                // SAFETY: `idx` is unique across all workers and `idx * out_rb + out_rb <= dst_bytes.len()`.
                let dst = unsafe { dst_ptr.slice_mut(idx * out_rb, out_rb) };
                self.read_decoded_row(shards, row_id, dst);
            }
        });
    }

    fn mmap_shards(&self) -> Option<(&MmapPleShards, usize)> {
        match &self.ngram_table {
            PleNgramTable::MmapFp8 { shards, .. } | PleNgramTable::MmapBf16 { shards } => {
                Some((shards, shards.row_bytes))
            }
            PleNgramTable::MmapHint4XL { shards } => Some((shards, 256)),
            PleNgramTable::MmapNvfp4 { shards, .. } => Some((shards, shards.row_bytes * 4)),
            PleNgramTable::Fp8 { .. } | PleNgramTable::Bf16 { .. } => None,
        }
    }

    /// Gathers sequential single-stream or verify-tree PLE rows from unpinned `mmap` shards
    /// directly into `dst_bytes` (`rows * ngram_heads * row_bytes`), matching `qwen4_ple_gather_*`
    /// bit-for-bit.
    pub fn gather_mmap_single_into(
        &self,
        tokens: &[u32],
        hist: [i64; 2],
        branch_parent: Option<usize>,
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let rows = tokens.len();
        let hist_at = |idx: usize| -> i64 {
            if idx < 2 {
                hist[idx]
            } else {
                i64::from(tokens[idx - 2])
            }
        };
        let triple_for = |r: usize| -> (i64, i64, i64) {
            let p = r + 2;
            let t0 = hist_at(p);
            if let Some(bp) = branch_parent
                && r == rows - 1
            {
                let t1 = hist_at(bp + 2);
                let t2 = if t1 == eos_id {
                    eos_id
                } else {
                    hist_at(bp + 1)
                };
                (t0, t1, t2)
            } else {
                let t1 = hist_at(p - 1);
                let t2 = if t1 == eos_id { eos_id } else { hist_at(p - 2) };
                (t0, t1, t2)
            }
        };
        self.gather_mmap_with(rows, heads_per_ngram, dst_bytes, triple_for);
    }

    /// Gathers batched single-token PLE rows (`1` token per slot) from unpinned `mmap` shards
    /// directly into `dst_bytes`, matching `qwen4_ple_gather_*_batch` bit-for-bit.
    pub fn gather_mmap_batch_into(
        &self,
        tokens: &[u32],
        slot_hists: &[[i64; 2]],
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let batch = tokens.len();
        debug_assert_eq!(batch, slot_hists.len());
        self.gather_mmap_with(batch, heads_per_ngram, dst_bytes, |r| {
            let t0 = i64::from(tokens[r]);
            let t1 = slot_hists[r][1];
            let t2 = if t1 == eos_id {
                eos_id
            } else {
                slot_hists[r][0]
            };
            (t0, t1, t2)
        });
    }

    /// Gathers batched speculative-verify PLE rows (`batch` streams × `w` sequential tokens)
    /// from unpinned `mmap` shards directly into `dst_bytes`, matching
    /// `qwen4_ple_gather_*_batch_verify` bit-for-bit.
    pub fn gather_mmap_batch_verify_into(
        &self,
        tokens: &[u32],
        slot_hists: &[[i64; 2]],
        w: usize,
        heads_per_ngram: usize,
        eos_id: i64,
        dst_bytes: &mut [u8],
    ) {
        let batch = slot_hists.len();
        let rows = batch * w;
        debug_assert_eq!(tokens.len(), rows);
        self.gather_mmap_with(rows, heads_per_ngram, dst_bytes, |r| {
            let b = r / w;
            let j = r - b * w;
            let base = b * w;
            let h = slot_hists[b];
            let t0 = i64::from(tokens[base + j]);
            let t1 = if j == 0 {
                h[1]
            } else {
                i64::from(tokens[base + j - 1])
            };
            let t2 = if t1 == eos_id {
                eos_id
            } else if j == 0 {
                h[0]
            } else if j == 1 {
                h[1]
            } else {
                i64::from(tokens[base + j - 2])
            };
            (t0, t1, t2)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::decode_ple_nvfp4_row_to_bf16_bytes;
    use half::bf16;

    #[test]
    fn nvfp4_ple_row_dequant_matches_ocp_spec() {
        // NVFP4 PLE row: 16 elems = 8 packed bytes, 1 E4M3 scale = 1.0, outer = 0.25.
        let mut packed = [0u8; 8];
        packed[0] = 0x24; // lo=4 (2.0), hi=2 (1.0)
        let mut dst = [0u8; 32];
        decode_ple_nvfp4_row_to_bf16_bytes(&packed, &[0x38u8], 0.25, &mut dst);
        let v0 = bf16::from_le_bytes([dst[0], dst[1]]).to_f32();
        let v1 = bf16::from_le_bytes([dst[2], dst[3]]).to_f32();
        assert!((v0 - 0.5).abs() < 1e-3);
        assert!((v1 - 0.25).abs() < 1e-3);
    }
}
