//! MFlashKV-inspired NVMe block-sparse KV cache tier with lookahead async prefetching,
//! 4 KiB-aligned direct `pread`/`pwrite` I/O, `POSIX_FADV_RANDOM`, and a striped RAM LRU cache.
//!
//! Designed to unlock 10M–100M+ aggregate sparse KV tokens on consumer NVMe drives across
//! DeepSeek-V4.1 (Layer-20 `candidate_topk_blocks` lookahead before Layers 24/28/32/36),
//! Mistral 5 DSA, and Qwen 4 QSA with zero external crate dependencies.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

#[cfg(unix)]
use std::os::unix::fs::FileExt as _;

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32};
use crate::turboquant::{TurboQuantFormat, decode_turboquant_f32, encode_turboquant_f32};

/// NVMe 4 KiB disk sector/page alignment in bytes.
pub const NVME_BLOCK_ALIGN: usize = 4096;
/// Default number of KV tokens packed per NVMe block (`8`, matching DeepSeek-V4.1
/// `candidate_block_size = 8`).
pub const DEFAULT_NVME_KV_BLOCK_TOKENS: usize = 8;
/// Default striped RAM LRU cache budget (`2 GiB`).
pub const DEFAULT_NVME_KV_RAM_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Default number of concurrent background NVMe `pread` worker threads.
pub const DEFAULT_NVME_KV_IO_WORKERS: usize = 4;
/// Maximum number of independent RAM LRU stripes (power of 2) to minimize lock contention.
const MAX_CACHE_STRIPES: usize = 64;
/// Sentinel index for empty intrusive LRU pointers.
const LRU_NONE: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// 1. Block Format & Encoding / Decoding Helpers
// ---------------------------------------------------------------------------

/// Compressed or uncompressed KV token format stored inside 4 KiB-aligned NVMe blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeKvBlockFormat {
    /// Raw FP32 (`head_dim * 4` bytes/token) — lossless CPU reference / FP32 KV tier.
    Fp32 { head_dim: usize },
    /// Raw BF16 (`head_dim * 2` bytes/token; e.g., `512` dims = `1024 B/tok`,
    /// `4` tokens/block = `4096 B`).
    Bf16 { head_dim: usize },
    /// Model-native NVFP4 block-16 (`head_dim / 2` bytes packed E2M1 + `head_dim / 16` bytes
    /// FP8 E4M3FN block scales; e.g., DeepSeek-V4.1 `512` dims = `256 + 32 = 288 B/tok`,
    /// `14` tokens/block = `4032 B` -> `4096 B` aligned NVMe block).
    Nvfp4B16 { head_dim: usize },
    /// FP8 E4M3FN (`head_dim` bytes/token; e.g., `512 B/tok`, `8` tokens/block = `4096 B`).
    Fp8E4m3 { head_dim: usize },
    /// `TurboQuant` 3-bit RHT + Gaussian Lloyd-Max (`196 B/tok` at `d=512`, `3.0625 bpp`,
    /// `20` tokens per 4 KiB NVMe page — `+43%` denser than NVFP4).
    TurboQuant3 { head_dim: usize },
    /// `TurboQuant` 2-bit RHT + Gaussian Lloyd-Max + 1-bit QJL unbiased residual (`200 B/tok`
    /// at `d=512`, `3.125 bpp`, `20` tokens per 4 KiB NVMe page).
    TurboQuant2Qjl { head_dim: usize },
    /// `TurboQuant` 3-bit RHT + Gaussian Lloyd-Max + 1-bit QJL unbiased residual (`264 B/tok`
    /// at `d=512`, `4.125 bpp`, `15` tokens per 4 KiB NVMe page).
    TurboQuant3Qjl { head_dim: usize },
}

impl NvmeKvBlockFormat {
    /// Logical KV vector dimension per token.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match *self {
            Self::Fp32 { head_dim }
            | Self::Bf16 { head_dim }
            | Self::Nvfp4B16 { head_dim }
            | Self::Fp8E4m3 { head_dim }
            | Self::TurboQuant3 { head_dim }
            | Self::TurboQuant2Qjl { head_dim }
            | Self::TurboQuant3Qjl { head_dim } => head_dim,
        }
    }

    /// Packed byte size of a single token in this format.
    #[must_use]
    pub const fn token_bytes(&self) -> usize {
        match *self {
            Self::Fp32 { head_dim } => head_dim * 4,
            Self::Bf16 { head_dim } => head_dim * 2,
            Self::Nvfp4B16 { head_dim } => (head_dim / 2) + (head_dim / 16),
            Self::Fp8E4m3 { head_dim } => head_dim,
            Self::TurboQuant3 { head_dim } => TurboQuantFormat::Tq3.token_bytes(head_dim),
            Self::TurboQuant2Qjl { head_dim } => TurboQuantFormat::Tq2Qjl.token_bytes(head_dim),
            Self::TurboQuant3Qjl { head_dim } => TurboQuantFormat::Tq3Qjl.token_bytes(head_dim),
        }
    }

    /// Validates format invariants (`head_dim > 0`, multiple of 16 for `Nvfp4B16`, multiple of 64
    /// for `TurboQuant*`).
    pub fn validate(&self) -> Result<()> {
        let hd = self.head_dim();
        ensure!(hd > 0, "NvmeKvBlockFormat head_dim must be positive");
        if matches!(self, Self::Nvfp4B16 { .. }) {
            ensure!(
                hd.is_multiple_of(16),
                "NvmeKvBlockFormat::Nvfp4B16 head_dim ({hd}) must be a multiple of 16"
            );
        }
        if matches!(
            self,
            Self::TurboQuant3 { .. } | Self::TurboQuant2Qjl { .. } | Self::TurboQuant3Qjl { .. }
        ) {
            TurboQuantFormat::validate_head_dim(hd)?;
        }
        Ok(())
    }

    /// Encodes one FP32 KV vector (`src.len() == self.head_dim()`) into packed bytes
    /// (`dst.len() == self.token_bytes()`).
    pub fn encode_f32_token(&self, src: &[f32], dst: &mut [u8]) {
        let hd = self.head_dim();
        debug_assert_eq!(src.len(), hd);
        debug_assert_eq!(dst.len(), self.token_bytes());
        match *self {
            Self::Fp32 { .. } => {
                for (i, &v) in src.iter().enumerate() {
                    dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            Self::Bf16 { .. } => {
                for (i, &v) in src.iter().enumerate() {
                    dst[i * 2..(i + 1) * 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            Self::Fp8E4m3 { .. } => {
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = f32_to_fp8_e4m3(v);
                }
            }
            Self::Nvfp4B16 { .. } => {
                let q_bytes = hd / 2;
                let n_groups = hd / 16;
                let (q_dst, s_dst) = dst.split_at_mut(q_bytes);
                for g in 0..n_groups {
                    let group = &src[g * 16..(g + 1) * 16];
                    let mut amax = 0.0f32;
                    for &v in group {
                        amax = amax.max(v.abs());
                    }
                    let sb = f32_to_fp8_e4m3((amax / 6.0).max(1.0 / 512.0)).clamp(1, 0x7E);
                    s_dst[g] = sb;
                    let inv_sc = 1.0 / fp8_e4m3_to_f32(sb);
                    let q_grp = &mut q_dst[g * 8..(g + 1) * 8];
                    for j in 0..8 {
                        let lo = encode_e2m1_nibble(group[2 * j] * inv_sc);
                        let hi = encode_e2m1_nibble(group[2 * j + 1] * inv_sc);
                        q_grp[j] = lo | (hi << 4);
                    }
                }
            }
            Self::TurboQuant3 { .. } => encode_turboquant_f32(TurboQuantFormat::Tq3, src, dst),
            Self::TurboQuant2Qjl { .. } => {
                encode_turboquant_f32(TurboQuantFormat::Tq2Qjl, src, dst);
            }
            Self::TurboQuant3Qjl { .. } => {
                encode_turboquant_f32(TurboQuantFormat::Tq3Qjl, src, dst);
            }
        }
    }

    /// Decodes one packed token (`src.len() == self.token_bytes()`) back into FP32
    /// (`dst.len() == self.head_dim()`).
    pub fn decode_f32_token(&self, src: &[u8], dst: &mut [f32]) {
        let hd = self.head_dim();
        debug_assert_eq!(src.len(), self.token_bytes());
        debug_assert_eq!(dst.len(), hd);
        match *self {
            Self::Fp32 { .. } => {
                for (d, &chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                    *d = f32::from_le_bytes(chunk);
                }
            }
            Self::Bf16 { .. } => {
                for (d, &chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *d = bf16::from_le_bytes(chunk).to_f32();
                }
            }
            Self::Fp8E4m3 { .. } => {
                for (d, &b) in dst.iter_mut().zip(src) {
                    *d = fp8_e4m3_to_f32(b);
                }
            }
            Self::Nvfp4B16 { .. } => {
                let q_bytes = hd / 2;
                let n_groups = hd / 16;
                let (q_src, s_src) = src.split_at(q_bytes);
                for g in 0..n_groups {
                    let sc = fp8_e4m3_to_f32(s_src[g]);
                    let q_grp = &q_src[g * 8..(g + 1) * 8];
                    let out_grp = &mut dst[g * 16..(g + 1) * 16];
                    for j in 0..8 {
                        let byte = q_grp[j];
                        out_grp[2 * j] = E2M1_LUT[usize::from(byte & 0xF)] * sc;
                        out_grp[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
                    }
                }
            }
            Self::TurboQuant3 { .. } => decode_turboquant_f32(TurboQuantFormat::Tq3, src, dst),
            Self::TurboQuant2Qjl { .. } => {
                decode_turboquant_f32(TurboQuantFormat::Tq2Qjl, src, dst);
            }
            Self::TurboQuant3Qjl { .. } => {
                decode_turboquant_f32(TurboQuantFormat::Tq3Qjl, src, dst);
            }
        }
    }
}

/// Compile-time table of all 127 finite non-negative FP8 E4M3FN magnitudes (`0x00..=0x7E`),
/// strictly sorted in ascending order.
const FP8_E4M3_POS_LUT: [f32; 127] = {
    let mut table = [0.0f32; 127];
    let mut b = 0usize;
    while b < 127 {
        let exp4 = (b >> 3) & 0xF;
        let mant = b & 0x7;
        table[b] = if exp4 == 0 {
            (mant as f32) * 0.001_953_125
        } else {
            f32::from_bits((((exp4 as u32) + 120) << 23) | ((mant as u32) << 20))
        };
        b += 1;
    }
    table
};

/// Rounds an `f32` to the nearest finite IEEE FP8 E4M3FN byte (`0x7F`/`0xFF` NaN never emitted).
#[inline]
#[must_use]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let av = v.abs();
    if av >= 448.0 {
        return sign | 0x7E;
    }
    let mut lo = 0usize;
    let mut hi = FP8_E4M3_POS_LUT.len() - 1;
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if FP8_E4M3_POS_LUT[mid] < av {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let idx = if lo > 0 && (av - FP8_E4M3_POS_LUT[lo - 1]) <= (FP8_E4M3_POS_LUT[lo] - av) {
        lo - 1
    } else {
        lo
    };
    sign | (idx as u8)
}

#[inline]
fn encode_e2m1_nibble(v: f32) -> u8 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
    let av = v.abs();
    let mut best = 0u8;
    let mut best_d = f32::INFINITY;
    for (i, &m) in MAGS.iter().enumerate() {
        let d = (av - m).abs();
        if d < best_d {
            best_d = d;
            best = i as u8;
        }
    }
    sign | best
}

// ---------------------------------------------------------------------------
// 2. Configuration & Statistics
// ---------------------------------------------------------------------------

/// Configuration for [`NvmeSparseKvPool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmeSparseKvConfig {
    /// Directory storing one 4 KiB-aligned backing file per KV-source layer (`kv_layer_{id}.bin`).
    pub backing_dir: PathBuf,
    /// Number of KV tokens packed per NVMe block (default `8`, matching DeepSeek-V4.1
    /// `candidate_block_size = 8`). On disk, every block is rounded up to a 4 KiB multiple.
    pub block_tokens: usize,
    /// Total RAM LRU cache budget in bytes across all stripes (default `2 GiB`).
    pub ram_lru_budget_bytes: usize,
    /// Number of concurrent background `pread` worker threads (default `4`).
    pub io_workers: usize,
    /// Compressed/uncompressed token representation stored in each block.
    pub format: NvmeKvBlockFormat,
}

impl NvmeSparseKvConfig {
    /// Constructs a configuration with sensible defaults (`block_tokens = 8`, `2 GiB` RAM LRU,
    /// `4` I/O workers).
    #[must_use]
    pub fn new(backing_dir: impl Into<PathBuf>, format: NvmeKvBlockFormat) -> Self {
        Self {
            backing_dir: backing_dir.into(),
            block_tokens: DEFAULT_NVME_KV_BLOCK_TOKENS,
            ram_lru_budget_bytes: DEFAULT_NVME_KV_RAM_BUDGET_BYTES,
            io_workers: DEFAULT_NVME_KV_IO_WORKERS,
            format,
        }
    }

    /// Unpadded payload byte size of one block (`block_tokens * format.token_bytes()`).
    #[must_use]
    pub const fn payload_block_bytes(&self) -> usize {
        self.block_tokens * self.format.token_bytes()
    }

    /// Disk-aligned byte size of one block (rounded up to a multiple of [`NVME_BLOCK_ALIGN`]).
    #[must_use]
    pub const fn aligned_block_bytes(&self) -> usize {
        self.payload_block_bytes().div_ceil(NVME_BLOCK_ALIGN) * NVME_BLOCK_ALIGN
    }

    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<()> {
        self.format.validate()?;
        ensure!(
            self.block_tokens > 0,
            "NvmeSparseKvConfig block_tokens must be positive"
        );
        ensure!(
            self.io_workers > 0,
            "NvmeSparseKvConfig io_workers must be positive"
        );
        ensure!(
            self.payload_block_bytes() > 0,
            "NvmeSparseKvConfig payload_block_bytes must be positive"
        );
        Ok(())
    }
}

/// Cumulative I/O and lookahead cache statistics for [`NvmeSparseKvPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvmeSparseKvStats {
    /// Block lookups served directly from RAM (active tail buffer or striped LRU; 0 syscalls).
    pub ram_hits: u64,
    /// Total 4 KiB-aligned NVMe `pread` block reads (background prefetch + foreground misses).
    pub nvme_reads: u64,
    /// Total cold blocks loaded into the RAM LRU by background lookahead prefetch workers.
    pub prefetched_blocks: u64,
    /// Prefetched blocks subsequently consumed by `gather_tokens` directly from RAM.
    pub prefetch_hits: u64,
    /// Total bytes read from NVMe backing files via `pread`.
    pub bytes_read: u64,
    /// Total bytes written to NVMe backing files via `pwrite`.
    pub bytes_written: u64,
}

// ---------------------------------------------------------------------------
// 3. Striped Intrusive RAM LRU Cache with Prefetch-Hit Attribution
// ---------------------------------------------------------------------------

struct LruStripe {
    capacity: usize,
    block_bytes: usize,
    index: HashMap<u64, u32>,
    keys: Vec<u64>,
    prev: Vec<u32>,
    next: Vec<u32>,
    prefetched: Vec<bool>,
    free_slots: Vec<u32>,
    data: Vec<u8>,
    head: u32, // MRU
    tail: u32, // LRU
}

impl LruStripe {
    fn new(capacity: usize, block_bytes: usize) -> Self {
        Self {
            capacity,
            block_bytes,
            index: HashMap::new(),
            keys: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            prefetched: Vec::new(),
            free_slots: Vec::new(),
            data: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
        }
    }

    fn len(&self) -> usize {
        self.index.len()
    }

    fn contains(&self, key: u64) -> bool {
        self.index.contains_key(&key)
    }

    fn clear(&mut self) {
        self.index.clear();
        self.keys.clear();
        self.prev.clear();
        self.next.clear();
        self.prefetched.clear();
        self.free_slots.clear();
        self.data.clear();
        self.head = LRU_NONE;
        self.tail = LRU_NONE;
    }

    fn unlink(&mut self, slot: u32) {
        let s = slot as usize;
        let p = self.prev[s];
        let n = self.next[s];
        if p == LRU_NONE {
            self.head = n;
        } else {
            self.next[p as usize] = n;
        }
        if n == LRU_NONE {
            self.tail = p;
        } else {
            self.prev[n as usize] = p;
        }
        self.prev[s] = LRU_NONE;
        self.next[s] = LRU_NONE;
    }

    fn link_at_head(&mut self, slot: u32) {
        let s = slot as usize;
        self.prev[s] = LRU_NONE;
        self.next[s] = self.head;
        if self.head == LRU_NONE {
            self.tail = slot;
        } else {
            self.prev[self.head as usize] = slot;
        }
        self.head = slot;
    }

    fn move_to_head(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        self.unlink(slot);
        self.link_at_head(slot);
    }

    /// Reads `key` into `dst`, promotes it to MRU, and returns `Some(was_prefetched)` on hit
    /// (clearing the `prefetched` flag once consumed) or `None` on miss.
    fn get_into(&mut self, key: u64, dst: &mut [u8]) -> Option<bool> {
        let &slot = self.index.get(&key)?;
        let s = slot as usize;
        let start = s * self.block_bytes;
        dst.copy_from_slice(&self.data[start..start + self.block_bytes]);
        let was_prefetched = self.prefetched[s];
        self.prefetched[s] = false;
        self.move_to_head(slot);
        Some(was_prefetched)
    }

    /// Reads `key` into `dst` without touching LRU order or prefetch-hit flags (used by rollback).
    fn peek_into(&self, key: u64, dst: &mut [u8]) -> bool {
        let Some(&slot) = self.index.get(&key) else {
            return false;
        };
        let start = (slot as usize) * self.block_bytes;
        dst.copy_from_slice(&self.data[start..start + self.block_bytes]);
        true
    }

    fn insert(&mut self, key: u64, src: &[u8], is_prefetched: bool) {
        if self.capacity == 0 {
            return;
        }
        debug_assert_eq!(src.len(), self.block_bytes);
        if let Some(&slot) = self.index.get(&key) {
            let s = slot as usize;
            let start = s * self.block_bytes;
            self.data[start..start + self.block_bytes].copy_from_slice(src);
            if !is_prefetched {
                self.prefetched[s] = false;
            }
            self.move_to_head(slot);
            return;
        }

        if let Some(slot) = self.free_slots.pop() {
            let s = slot as usize;
            self.keys[s] = key;
            self.prefetched[s] = is_prefetched;
            let start = s * self.block_bytes;
            self.data[start..start + self.block_bytes].copy_from_slice(src);
            self.link_at_head(slot);
            self.index.insert(key, slot);
        } else if self.keys.len() < self.capacity {
            let slot = u32::try_from(self.keys.len()).expect("stripe slot fits u32");
            self.keys.push(key);
            self.prev.push(LRU_NONE);
            self.next.push(LRU_NONE);
            self.prefetched.push(is_prefetched);
            self.data.extend_from_slice(src);
            self.link_at_head(slot);
            self.index.insert(key, slot);
        } else {
            // O(1) eviction of the LRU tail slot.
            let slot = self.tail;
            let s = slot as usize;
            let old_key = self.keys[s];
            self.index.remove(&old_key);
            self.keys[s] = key;
            self.prefetched[s] = is_prefetched;
            let start = s * self.block_bytes;
            self.data[start..start + self.block_bytes].copy_from_slice(src);
            self.index.insert(key, slot);
            self.move_to_head(slot);
        }
    }

    fn remove(&mut self, key: u64) -> bool {
        let Some(slot) = self.index.remove(&key) else {
            return false;
        };
        let s = slot as usize;
        self.unlink(slot);
        self.prefetched[s] = false;
        self.free_slots.push(slot);
        true
    }

    fn remove_layer_from(&mut self, layer_id: usize, min_block_id: u32) {
        let layer_tag = layer_id as u64;
        let to_remove: Vec<u64> = self
            .index
            .keys()
            .copied()
            .filter(|&k| (k >> 32) == layer_tag && (k as u32) >= min_block_id)
            .collect();
        for k in to_remove {
            self.remove(k);
        }
    }
}

#[inline]
const fn block_cache_key(layer_id: usize, block_id: u32) -> u64 {
    ((layer_id as u64) << 32) | (block_id as u64)
}

#[inline]
const fn key_layer_id(key: u64) -> usize {
    (key >> 32) as usize
}

#[inline]
const fn stripe_for_key(key: u64, stripe_mask: usize) -> usize {
    let mut h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 33;
    (h as usize) & stripe_mask
}

// ---------------------------------------------------------------------------
// 4. Direct 4 KiB-Aligned Per-Layer NVMe Backing & `POSIX_FADV_RANDOM`
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn advise_random_access(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // POSIX_FADV_RANDOM = 1 across Linux architectures; suppresses 128 KiB kernel readahead
    // wasted on random block-sparse KV gathers.
    const POSIX_FADV_RANDOM: i32 = 1;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor; `offset = 0, len = 0` applies
    // the hint to the entire file; return value is best-effort and ignored on unsupported FSes.
    let _ = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM) };
}

#[cfg(not(target_os = "linux"))]
fn advise_random_access(_file: &File) {}

struct LayerWriteState {
    /// Total logical tokens currently stored in this layer (`0..num_tokens`).
    num_tokens: usize,
    /// Block ID of the currently filling (incomplete) tail block (`num_tokens / block_tokens`).
    active_block_id: u32,
    /// Number of valid tokens currently staged inside `active_buf` (`0..block_tokens`).
    active_len: usize,
    /// Unpadded staging buffer (`payload_block_bytes`) for the incomplete tail block.
    active_buf: Vec<u8>,
    /// Number of complete blocks (`0..flushed_blocks`) safely written to the NVMe backing file.
    flushed_blocks: u32,
}

struct LayerBacking {
    layer_id: usize,
    file_path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    aligned_block_bytes: usize,
    /// Monotonic epoch bumped on `truncate` / `reset` so in-flight prefetches never insert stale
    /// blocks back into the RAM LRU.
    epoch: AtomicU64,
    write_state: Mutex<LayerWriteState>,
}

impl LayerBacking {
    fn create(
        backing_dir: &Path,
        layer_id: usize,
        payload_block_bytes: usize,
        aligned_block_bytes: usize,
    ) -> Result<Self> {
        let file_path = backing_dir.join(format!("kv_layer_{layer_id}.bin"));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&file_path)
            .with_context(|| format!("creating NVMe KV backing file {}", file_path.display()))?;
        advise_random_access(&file);
        Ok(Self {
            layer_id,
            file_path,
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            aligned_block_bytes,
            epoch: AtomicU64::new(0),
            write_state: Mutex::new(LayerWriteState {
                num_tokens: 0,
                active_block_id: 0,
                active_len: 0,
                active_buf: vec![0u8; payload_block_bytes],
                flushed_blocks: 0,
            }),
        })
    }

    #[inline]
    fn block_offset(&self, block_id: u32) -> u64 {
        u64::from(block_id) * (self.aligned_block_bytes as u64)
    }

    /// Writes one 4 KiB-aligned block to NVMe via `pwrite` (`write_all_at`).
    fn write_block_aligned(&self, block_id: u32, aligned_buf: &[u8]) -> Result<()> {
        debug_assert_eq!(aligned_buf.len(), self.aligned_block_bytes);
        let offset = self.block_offset(block_id);
        debug_assert_eq!(offset % (NVME_BLOCK_ALIGN as u64), 0);
        #[cfg(unix)]
        {
            self.file
                .write_all_at(aligned_buf, offset)
                .with_context(|| {
                    format!(
                        "pwrite {} bytes at offset {offset} to {}",
                        aligned_buf.len(),
                        self.file_path.display()
                    )
                })
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek as _, SeekFrom, Write as _};
            let mut guard = self.file.lock().expect("layer file mutex poisoned");
            guard.seek(SeekFrom::Start(offset))?;
            guard.write_all(aligned_buf)?;
            Ok(())
        }
    }

    /// Reads one 4 KiB-aligned block from NVMe via `pread` (`read_exact_at`).
    fn read_block_aligned(&self, block_id: u32, aligned_buf: &mut [u8]) -> Result<()> {
        debug_assert_eq!(aligned_buf.len(), self.aligned_block_bytes);
        let offset = self.block_offset(block_id);
        debug_assert_eq!(offset % (NVME_BLOCK_ALIGN as u64), 0);
        #[cfg(unix)]
        {
            self.file
                .read_exact_at(aligned_buf, offset)
                .with_context(|| {
                    format!(
                        "pread {} bytes at offset {offset} from {}",
                        aligned_buf.len(),
                        self.file_path.display()
                    )
                })
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut guard = self.file.lock().expect("layer file mutex poisoned");
            guard.seek(SeekFrom::Start(offset))?;
            guard.read_exact(aligned_buf)?;
            Ok(())
        }
    }

    fn set_len_blocks(&self, num_blocks: u32) -> Result<()> {
        let byte_len = self.block_offset(num_blocks);
        #[cfg(unix)]
        {
            self.file.set_len(byte_len).with_context(|| {
                format!(
                    "truncating {} to {byte_len} bytes",
                    self.file_path.display()
                )
            })
        }
        #[cfg(not(unix))]
        {
            let guard = self.file.lock().expect("layer file mutex poisoned");
            guard.set_len(byte_len).with_context(|| {
                format!(
                    "truncating {} to {byte_len} bytes",
                    self.file_path.display()
                )
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Prefetch Queue & Shared Pool State
// ---------------------------------------------------------------------------

struct PrefetchJob {
    layer: Arc<LayerBacking>,
    epoch: u64,
    block_ids: Vec<u32>,
}

struct PrefetchState {
    tasks: VecDeque<PrefetchJob>,
    /// Keys currently queued or being read by background prefetch workers.
    pending: HashSet<u64>,
    in_flight_jobs: usize,
    shutdown: bool,
}

struct PoolSharedState {
    config: NvmeSparseKvConfig,
    token_bytes: usize,
    payload_block_bytes: usize,
    aligned_block_bytes: usize,
    capacity_blocks: usize,
    stripe_mask: usize,
    stripes: Vec<Mutex<LruStripe>>,
    layers: RwLock<HashMap<usize, Arc<LayerBacking>>>,
    ram_hits: AtomicU64,
    nvme_reads: AtomicU64,
    prefetched_blocks: AtomicU64,
    prefetch_hits: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    prefetch_mu: Mutex<PrefetchState>,
    prefetch_cv: Condvar,
    pending_cv: Condvar,
}

impl PoolSharedState {
    fn get_layer(&self, layer_id: usize) -> Option<Arc<LayerBacking>> {
        self.layers
            .read()
            .expect("layers rwlock poisoned")
            .get(&layer_id)
            .cloned()
    }

    fn get_or_create_layer(&self, layer_id: usize) -> Result<Arc<LayerBacking>> {
        if let Some(existing) = self.get_layer(layer_id) {
            return Ok(existing);
        }
        let mut map = self.layers.write().expect("layers rwlock poisoned");
        if let Some(existing) = map.get(&layer_id) {
            return Ok(Arc::clone(existing));
        }
        let created = Arc::new(LayerBacking::create(
            &self.config.backing_dir,
            layer_id,
            self.payload_block_bytes,
            self.aligned_block_bytes,
        )?);
        map.insert(layer_id, Arc::clone(&created));
        Ok(created)
    }

    fn lru_contains(&self, key: u64) -> bool {
        let s = stripe_for_key(key, self.stripe_mask);
        self.stripes[s]
            .lock()
            .expect("lru stripe poisoned")
            .contains(key)
    }

    fn lru_get_into(&self, key: u64, dst: &mut [u8]) -> Option<bool> {
        let s = stripe_for_key(key, self.stripe_mask);
        self.stripes[s]
            .lock()
            .expect("lru stripe poisoned")
            .get_into(key, dst)
    }

    fn lru_peek_into(&self, key: u64, dst: &mut [u8]) -> bool {
        let s = stripe_for_key(key, self.stripe_mask);
        self.stripes[s]
            .lock()
            .expect("lru stripe poisoned")
            .peek_into(key, dst)
    }

    fn lru_insert(&self, key: u64, src: &[u8], is_prefetched: bool) {
        let s = stripe_for_key(key, self.stripe_mask);
        self.stripes[s]
            .lock()
            .expect("lru stripe poisoned")
            .insert(key, src, is_prefetched);
    }

    fn invalidate_layer_blocks(&self, layer_id: usize, from_block: u32, to_block_excl: u32) {
        if from_block >= to_block_excl {
            return;
        }
        let span = (to_block_excl - from_block) as usize;
        let cached: usize = self
            .stripes
            .iter()
            .map(|s| s.lock().expect("lru stripe poisoned").len())
            .sum();
        if span <= cached.saturating_mul(2).max(256) {
            for b in from_block..to_block_excl {
                let key = block_cache_key(layer_id, b);
                let s = stripe_for_key(key, self.stripe_mask);
                self.stripes[s]
                    .lock()
                    .expect("lru stripe poisoned")
                    .remove(key);
            }
        } else {
            for stripe in &self.stripes {
                stripe
                    .lock()
                    .expect("lru stripe poisoned")
                    .remove_layer_from(layer_id, from_block);
            }
        }
    }

    fn wait_pending_layer(&self, layer_id: usize) {
        let mut q = self.prefetch_mu.lock().expect("prefetch mutex poisoned");
        while q.pending.iter().any(|&k| key_layer_id(k) == layer_id) {
            q = self.pending_cv.wait(q).expect("pending condvar poisoned");
        }
    }

    fn wait_pending_blocks(&self, layer_id: usize, block_ids: &[u32]) {
        if block_ids.is_empty() {
            return;
        }
        let mut q = self.prefetch_mu.lock().expect("prefetch mutex poisoned");
        while !q.pending.is_empty()
            && block_ids
                .iter()
                .any(|&b| q.pending.contains(&block_cache_key(layer_id, b)))
        {
            q = self.pending_cv.wait(q).expect("pending condvar poisoned");
        }
    }

    fn prefetch_one_block(
        &self,
        layer: &LayerBacking,
        epoch: u64,
        block_id: u32,
        aligned_scratch: &mut [u8],
    ) {
        let key = block_cache_key(layer.layer_id, block_id);
        if layer.epoch.load(Ordering::Acquire) == epoch
            && !self.lru_contains(key)
            && layer.read_block_aligned(block_id, aligned_scratch).is_ok()
        {
            self.nvme_reads.fetch_add(1, Ordering::Relaxed);
            self.bytes_read
                .fetch_add(self.aligned_block_bytes as u64, Ordering::Relaxed);
            self.prefetched_blocks.fetch_add(1, Ordering::Relaxed);
            if layer.epoch.load(Ordering::Acquire) == epoch {
                self.lru_insert(key, &aligned_scratch[..self.payload_block_bytes], true);
            }
        }

        let mut q = self.prefetch_mu.lock().expect("prefetch mutex poisoned");
        q.pending.remove(&key);
        self.pending_cv.notify_all();
    }

    fn truncate_layer_locked(
        &self,
        layer: &LayerBacking,
        ws: &mut LayerWriteState,
        new_len: usize,
    ) -> Result<()> {
        ensure!(
            new_len <= ws.num_tokens,
            "cannot truncate layer {} to {new_len} > current len {}",
            layer.layer_id,
            ws.num_tokens
        );
        if new_len == ws.num_tokens {
            return Ok(());
        }
        let block_tokens = self.config.block_tokens;
        let target_block =
            u32::try_from(new_len / block_tokens).context("block index exceeds u32")?;
        let target_rem = new_len % block_tokens;

        if target_block == ws.active_block_id {
            ws.active_len = target_rem;
            ws.active_buf[target_rem * self.token_bytes..].fill(0);
            ws.num_tokens = new_len;
            return Ok(());
        }

        let old_flushed = ws.flushed_blocks;
        if target_rem > 0 {
            let key = block_cache_key(layer.layer_id, target_block);
            if !self.lru_peek_into(key, &mut ws.active_buf) {
                let mut aligned = vec![0u8; self.aligned_block_bytes];
                layer.read_block_aligned(target_block, &mut aligned)?;
                self.nvme_reads.fetch_add(1, Ordering::Relaxed);
                self.bytes_read
                    .fetch_add(self.aligned_block_bytes as u64, Ordering::Relaxed);
                ws.active_buf
                    .copy_from_slice(&aligned[..self.payload_block_bytes]);
            }
            ws.active_buf[target_rem * self.token_bytes..].fill(0);
        } else {
            ws.active_buf.fill(0);
        }

        self.invalidate_layer_blocks(layer.layer_id, target_block, old_flushed);
        layer.set_len_blocks(target_block)?;
        ws.active_block_id = target_block;
        ws.active_len = target_rem;
        ws.flushed_blocks = target_block;
        ws.num_tokens = new_len;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 6. Public `NvmeSparseKvPool` API
// ---------------------------------------------------------------------------

/// Generic, zero-external-dep NVMe block-sparse KV cache tier with MFlashKV-style lookahead
/// async prefetching, 4 KiB-aligned `pread`/`pwrite` I/O, `POSIX_FADV_RANDOM`, and a striped
/// RAM LRU cache.
pub struct NvmeSparseKvPool {
    shared: Arc<PoolSharedState>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for NvmeSparseKvPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvmeSparseKvPool")
            .field("config", &self.shared.config)
            .field("capacity_blocks", &self.shared.capacity_blocks)
            .field("cached_blocks", &self.cached_blocks())
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl NvmeSparseKvPool {
    /// Opens (and creates `config.backing_dir` if needed) a new [`NvmeSparseKvPool`] and spawns
    /// `config.io_workers` background lookahead `pread` threads.
    pub fn open(config: NvmeSparseKvConfig) -> Result<Self> {
        config.validate()?;
        fs::create_dir_all(&config.backing_dir).with_context(|| {
            format!(
                "creating NVMe sparse KV backing directory {}",
                config.backing_dir.display()
            )
        })?;

        let token_bytes = config.format.token_bytes();
        let payload_block_bytes = config.payload_block_bytes();
        let aligned_block_bytes = config.aligned_block_bytes();
        let capacity_blocks = config
            .ram_lru_budget_bytes
            .checked_div(payload_block_bytes)
            .unwrap_or(0);

        // Use all 64 stripes whenever the cache holds >= 64 blocks (production budgets);
        // fall back to a single exact-LRU stripe for tiny test budgets (< 64 blocks) so
        // no stripe is ever left with capacity 0.
        let num_stripes = if capacity_blocks >= MAX_CACHE_STRIPES {
            MAX_CACHE_STRIPES
        } else {
            1
        };
        let stripe_mask = num_stripes - 1;
        let per_stripe = capacity_blocks / num_stripes;
        let remainder = capacity_blocks % num_stripes;
        let stripes: Vec<Mutex<LruStripe>> = (0..num_stripes)
            .map(|i| {
                let cap = per_stripe + usize::from(i < remainder);
                Mutex::new(LruStripe::new(cap, payload_block_bytes))
            })
            .collect();

        let io_workers = config.io_workers;
        let shared = Arc::new(PoolSharedState {
            config,
            token_bytes,
            payload_block_bytes,
            aligned_block_bytes,
            capacity_blocks,
            stripe_mask,
            stripes,
            layers: RwLock::new(HashMap::new()),
            ram_hits: AtomicU64::new(0),
            nvme_reads: AtomicU64::new(0),
            prefetched_blocks: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            prefetch_mu: Mutex::new(PrefetchState {
                tasks: VecDeque::new(),
                pending: HashSet::new(),
                in_flight_jobs: 0,
                shutdown: false,
            }),
            prefetch_cv: Condvar::new(),
            pending_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(io_workers);
        for _ in 0..io_workers {
            let st = Arc::clone(&shared);
            let handle = thread::spawn(move || {
                let mut aligned_scratch = vec![0u8; st.aligned_block_bytes];
                loop {
                    let job = {
                        let mut q = st.prefetch_mu.lock().expect("prefetch mutex poisoned");
                        while q.tasks.is_empty() && !q.shutdown {
                            q = st.prefetch_cv.wait(q).expect("prefetch condvar poisoned");
                        }
                        if q.shutdown && q.tasks.is_empty() {
                            return;
                        }
                        let item = q.tasks.pop_front().expect("non-empty prefetch queue");
                        q.in_flight_jobs += 1;
                        item
                    };

                    for block_id in job.block_ids {
                        st.prefetch_one_block(
                            &job.layer,
                            job.epoch,
                            block_id,
                            &mut aligned_scratch,
                        );
                    }

                    let mut q = st.prefetch_mu.lock().expect("prefetch mutex poisoned");
                    q.in_flight_jobs -= 1;
                    if q.tasks.is_empty() && q.in_flight_jobs == 0 {
                        st.pending_cv.notify_all();
                    }
                }
            });
            workers.push(handle);
        }

        Ok(Self { shared, workers })
    }

    /// Pool configuration.
    #[must_use]
    pub fn config(&self) -> &NvmeSparseKvConfig {
        &self.shared.config
    }

    /// Token storage format.
    #[must_use]
    pub fn format(&self) -> NvmeKvBlockFormat {
        self.shared.config.format
    }

    /// Number of tokens packed per NVMe block.
    #[must_use]
    pub fn block_tokens(&self) -> usize {
        self.shared.config.block_tokens
    }

    /// Unpadded payload byte size per block.
    #[must_use]
    pub fn payload_block_bytes(&self) -> usize {
        self.shared.payload_block_bytes
    }

    /// 4 KiB-aligned disk byte size per block.
    #[must_use]
    pub fn aligned_block_bytes(&self) -> usize {
        self.shared.aligned_block_bytes
    }

    /// Maximum number of blocks resident in the striped RAM LRU cache.
    #[must_use]
    pub fn capacity_blocks(&self) -> usize {
        self.shared.capacity_blocks
    }

    /// Current number of blocks resident in the striped RAM LRU cache.
    #[must_use]
    pub fn cached_blocks(&self) -> usize {
        self.shared
            .stripes
            .iter()
            .map(|s| s.lock().expect("lru stripe poisoned").len())
            .sum()
    }

    /// Current logical token count stored for `layer_id` (`0` if not yet written).
    #[must_use]
    pub fn layer_len(&self, layer_id: usize) -> usize {
        self.shared.get_layer(layer_id).map_or(0, |layer| {
            layer
                .write_state
                .lock()
                .expect("layer write_state poisoned")
                .num_tokens
        })
    }

    /// Pre-creates the NVMe backing file for `layer_id` (optional; `append_tokens` also creates
    /// layers lazily).
    pub fn ensure_layer(&self, layer_id: usize) -> Result<()> {
        let _ = self.shared.get_or_create_layer(layer_id)?;
        Ok(())
    }

    /// Appends one or more packed tokens (`token_bytes.len() == n_tokens * format.token_bytes()`)
    /// to `layer_id` starting at `start_pos`.
    ///
    /// Whenever a block fills (`block_tokens` tokens), writes the 4 KiB-aligned block to NVMe via
    /// `pwrite` (`FileExt::write_all_at`) and retains a hot copy in the striped RAM LRU cache.
    /// Passing `start_pos < current_len` cleanly truncates the speculative suffix first.
    pub fn append_tokens(
        &self,
        layer_id: usize,
        start_pos: usize,
        token_bytes: &[u8],
    ) -> Result<()> {
        let tok_b = self.shared.token_bytes;
        ensure!(
            token_bytes.len().is_multiple_of(tok_b),
            "append_tokens byte len ({}) is not a multiple of token_bytes ({tok_b})",
            token_bytes.len()
        );
        let n_tokens = token_bytes.len() / tok_b;
        let layer = self.shared.get_or_create_layer(layer_id)?;

        // Check if we need to overwrite a speculative suffix first.
        let needs_truncate = {
            let ws = layer
                .write_state
                .lock()
                .expect("layer write_state poisoned");
            ensure!(
                start_pos <= ws.num_tokens,
                "append_tokens start_pos ({start_pos}) > current layer {layer_id} len ({})",
                ws.num_tokens
            );
            start_pos < ws.num_tokens
        };
        if needs_truncate {
            self.truncate(layer_id, start_pos)?;
        }
        if n_tokens == 0 {
            return Ok(());
        }

        let block_tokens = self.shared.config.block_tokens;
        let mut aligned_buf = vec![0u8; self.shared.aligned_block_bytes];
        let mut ws = layer
            .write_state
            .lock()
            .expect("layer write_state poisoned");
        ensure!(
            start_pos == ws.num_tokens,
            "concurrent write race: expected start_pos ({start_pos}) == len ({})",
            ws.num_tokens
        );

        let mut consumed = 0usize;
        while consumed < n_tokens {
            let take = (block_tokens - ws.active_len).min(n_tokens - consumed);
            let dst_off = ws.active_len * tok_b;
            let src_off = consumed * tok_b;
            let copy_bytes = take * tok_b;
            ws.active_buf[dst_off..dst_off + copy_bytes]
                .copy_from_slice(&token_bytes[src_off..src_off + copy_bytes]);
            ws.active_len += take;
            ws.num_tokens += take;
            consumed += take;

            if ws.active_len == block_tokens {
                let block_id = ws.active_block_id;
                aligned_buf[..self.shared.payload_block_bytes].copy_from_slice(&ws.active_buf);
                aligned_buf[self.shared.payload_block_bytes..].fill(0);
                layer.write_block_aligned(block_id, &aligned_buf)?;
                self.shared
                    .bytes_written
                    .fetch_add(self.shared.aligned_block_bytes as u64, Ordering::Relaxed);

                let key = block_cache_key(layer_id, block_id);
                self.shared.lru_insert(key, &ws.active_buf, false);

                ws.active_block_id = block_id
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("NVMe KV block_id overflow"))?;
                ws.active_len = 0;
                ws.flushed_blocks = ws.flushed_blocks.max(ws.active_block_id);
            }
        }

        Ok(())
    }

    /// MFlashKV-style lookahead asynchronous prefetch: deduplicates and sorts cold `block_ids`
    /// by ascending NVMe file offset, then dispatches parallel `pread` reads across worker threads
    /// into the striped RAM LRU cache.
    pub fn prefetch_blocks(&self, layer_id: usize, block_ids: &[u32]) {
        if block_ids.is_empty() || self.shared.capacity_blocks == 0 {
            return;
        }
        let Some(layer) = self.shared.get_layer(layer_id) else {
            return;
        };
        let (flushed_blocks, epoch) = {
            let ws = layer
                .write_state
                .lock()
                .expect("layer write_state poisoned");
            (ws.flushed_blocks, layer.epoch.load(Ordering::Acquire))
        };
        if flushed_blocks == 0 {
            return;
        }

        let mut sorted: Vec<u32> = block_ids
            .iter()
            .copied()
            .filter(|&b| b < flushed_blocks)
            .collect();
        if sorted.is_empty() {
            return;
        }
        sorted.sort_unstable();
        sorted.dedup();

        // Retain only blocks that are genuinely cold (not in RAM LRU) and not already queued.
        let mut q = self
            .shared
            .prefetch_mu
            .lock()
            .expect("prefetch mutex poisoned");
        let mut cold = Vec::with_capacity(sorted.len());
        for b in sorted {
            let key = block_cache_key(layer_id, b);
            if !self.shared.lru_contains(key) && q.pending.insert(key) {
                cold.push(b);
            }
        }
        if cold.is_empty() {
            return;
        }

        let n_workers = self.shared.config.io_workers.min(cold.len()).max(1);
        let chunk_len = cold.len().div_ceil(n_workers);
        for chunk in cold.chunks(chunk_len) {
            q.tasks.push_back(PrefetchJob {
                layer: Arc::clone(&layer),
                epoch,
                block_ids: chunk.to_vec(),
            });
        }
        self.shared.prefetch_cv.notify_all();
    }

    /// Blocks until all queued lookahead prefetch jobs across all layers have completed.
    pub fn wait_prefetch(&self) {
        let mut q = self
            .shared
            .prefetch_mu
            .lock()
            .expect("prefetch mutex poisoned");
        while !q.tasks.is_empty() || q.in_flight_jobs > 0 || !q.pending.is_empty() {
            q = self
                .shared
                .pending_cv
                .wait(q)
                .expect("pending condvar poisoned");
        }
    }

    /// Gathers packed KV token bytes for `token_positions` from `layer_id` into `out_buf`.
    ///
    /// - Serves active tail-block tokens directly from RAM (0 syscalls).
    /// - Waits for any in-flight lookahead prefetch covering requested blocks.
    /// - Reads RAM LRU hits with 0 syscalls (attributing `prefetch_hits` for prefetched blocks).
    /// - Issues deduplicated, offset-sorted parallel `pread`s for any remaining cold misses,
    ///   and scatters exact token slices into `out_buf` in the caller's requested order.
    pub fn gather_tokens(
        &self,
        layer_id: usize,
        token_positions: &[u32],
        out_buf: &mut [u8],
    ) -> Result<()> {
        let tok_b = self.shared.token_bytes;
        ensure!(
            out_buf.len() == token_positions.len() * tok_b,
            "gather_tokens out_buf len ({}) != token_positions.len() * token_bytes ({})",
            out_buf.len(),
            token_positions.len() * tok_b
        );
        if token_positions.is_empty() {
            return Ok(());
        }

        let layer = self
            .shared
            .get_layer(layer_id)
            .ok_or_else(|| anyhow::anyhow!("NVMe KV layer {layer_id} has no stored tokens"))?;
        let block_tokens = self.shared.config.block_tokens;
        let payload_b = self.shared.payload_block_bytes;

        // 1. Validate bounds and copy any tokens residing in the active incomplete tail block.
        let mut needed_blocks = Vec::new();
        let mut active_block_used = false;
        let (active_block_id, active_len, epoch) = {
            let ws = layer
                .write_state
                .lock()
                .expect("layer write_state poisoned");
            for (out_idx, &pos_u32) in token_positions.iter().enumerate() {
                let pos = pos_u32 as usize;
                ensure!(
                    pos < ws.num_tokens,
                    "gather_tokens position {pos} out of bounds for layer {layer_id} (len={})",
                    ws.num_tokens
                );
                let block_id = (pos / block_tokens) as u32;
                if ws.active_len > 0 && block_id == ws.active_block_id {
                    let in_block = pos % block_tokens;
                    let src_off = in_block * tok_b;
                    out_buf[out_idx * tok_b..(out_idx + 1) * tok_b]
                        .copy_from_slice(&ws.active_buf[src_off..src_off + tok_b]);
                    active_block_used = true;
                } else {
                    needed_blocks.push(block_id);
                }
            }
            (
                ws.active_block_id,
                ws.active_len,
                layer.epoch.load(Ordering::Acquire),
            )
        };
        if active_block_used {
            self.shared.ram_hits.fetch_add(1, Ordering::Relaxed);
        }
        if needed_blocks.is_empty() {
            return Ok(());
        }

        // 2. Deduplicate and sort requested completed blocks by ascending NVMe file offset.
        needed_blocks.sort_unstable();
        needed_blocks.dedup();

        // 3. Wait for any in-flight lookahead prefetches targeting these exact blocks.
        self.shared.wait_pending_blocks(layer_id, &needed_blocks);

        // 4. Probe the striped RAM LRU cache first; collect remaining cold misses (already sorted).
        let n_unique = needed_blocks.len();
        let mut block_bufs = vec![0u8; n_unique * payload_b];
        let mut misses: Vec<(usize, u32)> = Vec::new();
        for (bi, &block_id) in needed_blocks.iter().enumerate() {
            let key = block_cache_key(layer_id, block_id);
            let dst = &mut block_bufs[bi * payload_b..(bi + 1) * payload_b];
            if let Some(was_prefetched) = self.shared.lru_get_into(key, dst) {
                self.shared.ram_hits.fetch_add(1, Ordering::Relaxed);
                if was_prefetched {
                    self.shared.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                misses.push((bi, block_id));
            }
        }

        // 5. Issue sorted parallel `pread`s for cold misses and populate the RAM LRU.
        if !misses.is_empty() {
            self.read_cold_misses_into(layer_id, &layer, epoch, &misses, &mut block_bufs)?;
        }

        // 6. Scatter exact token slices into `out_buf` in caller order.
        for (out_idx, &pos_u32) in token_positions.iter().enumerate() {
            let pos = pos_u32 as usize;
            let block_id = (pos / block_tokens) as u32;
            if active_len > 0 && block_id == active_block_id {
                continue;
            }
            let bi = needed_blocks
                .binary_search(&block_id)
                .expect("block present in deduplicated list");
            let in_block = pos % block_tokens;
            let src_off = bi * payload_b + in_block * tok_b;
            out_buf[out_idx * tok_b..(out_idx + 1) * tok_b]
                .copy_from_slice(&block_bufs[src_off..src_off + tok_b]);
        }

        Ok(())
    }

    fn read_cold_misses_into(
        &self,
        layer_id: usize,
        layer: &LayerBacking,
        epoch: u64,
        misses: &[(usize, u32)],
        block_bufs: &mut [u8],
    ) -> Result<()> {
        let payload_b = self.shared.payload_block_bytes;
        let aligned_b = self.shared.aligned_block_bytes;
        let shared = &self.shared;
        if misses.len() >= 2 && shared.config.io_workers > 1 {
            let n_workers = shared.config.io_workers.min(misses.len());
            let chunk_len = misses.len().div_ceil(n_workers);
            let mut miss_payloads = vec![0u8; misses.len() * payload_b];
            thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(n_workers);
                for (m_chunk, dst_chunk) in misses
                    .chunks(chunk_len)
                    .zip(miss_payloads.chunks_mut(chunk_len * payload_b))
                {
                    handles.push(scope.spawn(move || -> Result<()> {
                        let mut aligned = vec![0u8; aligned_b];
                        for (local_i, &(_, block_id)) in m_chunk.iter().enumerate() {
                            layer.read_block_aligned(block_id, &mut aligned)?;
                            shared.nvme_reads.fetch_add(1, Ordering::Relaxed);
                            shared
                                .bytes_read
                                .fetch_add(aligned_b as u64, Ordering::Relaxed);
                            let payload = &aligned[..payload_b];
                            dst_chunk[local_i * payload_b..(local_i + 1) * payload_b]
                                .copy_from_slice(payload);
                            if layer.epoch.load(Ordering::Acquire) == epoch {
                                let key = block_cache_key(layer_id, block_id);
                                shared.lru_insert(key, payload, false);
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().expect("NVMe KV gather worker panicked")?;
                }
                Ok(())
            })?;
            for (mi, &(bi, _)) in misses.iter().enumerate() {
                block_bufs[bi * payload_b..(bi + 1) * payload_b]
                    .copy_from_slice(&miss_payloads[mi * payload_b..(mi + 1) * payload_b]);
            }
        } else {
            let mut aligned = vec![0u8; aligned_b];
            for &(bi, block_id) in misses {
                layer.read_block_aligned(block_id, &mut aligned)?;
                shared.nvme_reads.fetch_add(1, Ordering::Relaxed);
                shared
                    .bytes_read
                    .fetch_add(aligned_b as u64, Ordering::Relaxed);
                let payload = &aligned[..payload_b];
                block_bufs[bi * payload_b..(bi + 1) * payload_b].copy_from_slice(payload);
                if layer.epoch.load(Ordering::Acquire) == epoch {
                    let key = block_cache_key(layer_id, block_id);
                    shared.lru_insert(key, payload, false);
                }
            }
        }
        Ok(())
    }

    /// Truncates `layer_id` back to `new_len` tokens for lossless speculative verify rollback.
    ///
    /// Cancels/drains any in-flight prefetches for `layer_id`, restores the partial tail block
    /// if rolling back across a block boundary, invalidates discarded blocks in the RAM LRU,
    /// and truncates the NVMe backing file.
    pub fn truncate(&self, layer_id: usize, new_len: usize) -> Result<()> {
        let Some(layer) = self.shared.get_layer(layer_id) else {
            ensure!(
                new_len == 0,
                "cannot truncate unknown NVMe KV layer {layer_id} to {new_len}"
            );
            return Ok(());
        };
        layer.epoch.fetch_add(1, Ordering::AcqRel);
        self.shared.wait_pending_layer(layer_id);

        let mut ws = layer
            .write_state
            .lock()
            .expect("layer write_state poisoned");
        self.shared.truncate_layer_locked(&layer, &mut ws, new_len)
    }

    /// Resets all layers in the pool to length 0 and clears the RAM LRU cache.
    pub fn reset(&self) -> Result<()> {
        let layers: Vec<Arc<LayerBacking>> = self
            .shared
            .layers
            .read()
            .expect("layers rwlock poisoned")
            .values()
            .cloned()
            .collect();
        for layer in &layers {
            layer.epoch.fetch_add(1, Ordering::AcqRel);
        }
        self.wait_prefetch();

        for stripe in &self.shared.stripes {
            stripe.lock().expect("lru stripe poisoned").clear();
        }
        for layer in &layers {
            let mut ws = layer
                .write_state
                .lock()
                .expect("layer write_state poisoned");
            ws.num_tokens = 0;
            ws.active_block_id = 0;
            ws.active_len = 0;
            ws.active_buf.fill(0);
            ws.flushed_blocks = 0;
            layer.set_len_blocks(0)?;
        }
        Ok(())
    }

    /// Returns cumulative RAM hit, NVMe read, lookahead prefetch, and byte I/O counters.
    #[must_use]
    pub fn stats(&self) -> NvmeSparseKvStats {
        NvmeSparseKvStats {
            ram_hits: self.shared.ram_hits.load(Ordering::Relaxed),
            nvme_reads: self.shared.nvme_reads.load(Ordering::Relaxed),
            prefetched_blocks: self.shared.prefetched_blocks.load(Ordering::Relaxed),
            prefetch_hits: self.shared.prefetch_hits.load(Ordering::Relaxed),
            bytes_read: self.shared.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.shared.bytes_written.load(Ordering::Relaxed),
        }
    }
}

impl Drop for NvmeSparseKvPool {
    fn drop(&mut self) {
        {
            let mut q = self
                .shared
                .prefetch_mu
                .lock()
                .expect("prefetch mutex poisoned");
            q.shutdown = true;
            self.shared.prefetch_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Comprehensive Unit & End-to-End DeepSeek-V4.1 Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dsv41::{Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41ModelWeights},
        host_sampling::argmax_f32,
    };

    fn make_pattern_bytes(token_idx: usize, token_bytes: usize, salt: u8) -> Vec<u8> {
        let mut out = vec![0u8; token_bytes];
        for (i, dst) in out.iter_mut().enumerate() {
            let mixed = (token_idx
                .wrapping_mul(131)
                .wrapping_add(i.wrapping_mul(17))
                .wrapping_add(usize::from(salt) * 29)) as u8;
            *dst = mixed ^ ((token_idx >> 3) as u8);
        }
        out
    }

    #[test]
    fn format_sizes_4k_alignment_and_fp8_lut_match_spec() {
        // Verify compile-time FP8_E4M3_POS_LUT matches nvfp4_host::fp8_e4m3_to_f32 bit-for-bit.
        for (b, &v) in FP8_E4M3_POS_LUT.iter().enumerate() {
            assert_eq!(v.to_bits(), fp8_e4m3_to_f32(b as u8).to_bits());
        }

        let dir = tempfile::tempdir().unwrap();

        // BF16: 512 dims * 2 B = 1024 B/tok, 4 tok/block = exact 4096 B!
        let bf16_cfg = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens: 4,
            ram_lru_budget_bytes: 64 * 1024,
            io_workers: 2,
            format: NvmeKvBlockFormat::Bf16 { head_dim: 512 },
        };
        assert_eq!(bf16_cfg.format.token_bytes(), 1024);
        assert_eq!(bf16_cfg.payload_block_bytes(), 4096);
        assert_eq!(bf16_cfg.aligned_block_bytes(), 4096);

        // NVFP4 block-16: 512 dims -> 256 B E2M1 + 32 B E4M3 = 288 B/tok!
        // 14 tok/block = 4032 B -> 4096 B; 16 tok/block = 4608 B -> 8192 B (2 * 4 KiB).
        let nvfp4_14 = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens: 14,
            ram_lru_budget_bytes: 64 * 1024,
            io_workers: 2,
            format: NvmeKvBlockFormat::Nvfp4B16 { head_dim: 512 },
        };
        assert_eq!(nvfp4_14.format.token_bytes(), 288);
        assert_eq!(nvfp4_14.payload_block_bytes(), 4032);
        assert_eq!(nvfp4_14.aligned_block_bytes(), 4096);

        let nvfp4_16 = NvmeSparseKvConfig {
            block_tokens: 16,
            ..nvfp4_14
        };
        assert_eq!(nvfp4_16.payload_block_bytes(), 4608);
        assert_eq!(nvfp4_16.aligned_block_bytes(), 8192);

        // FP8 E4M3: 512 B/tok, 8 tok/block = exact 4096 B!
        let fp8_cfg =
            NvmeSparseKvConfig::new(dir.path(), NvmeKvBlockFormat::Fp8E4m3 { head_dim: 512 });
        assert_eq!(fp8_cfg.format.token_bytes(), 512);
        assert_eq!(fp8_cfg.payload_block_bytes(), 4096);
        assert_eq!(fp8_cfg.aligned_block_bytes(), 4096);

        // Round-trip encode/decode fidelity across all formats.
        let src: Vec<f32> = (0..64)
            .map(|i| (((i as f32) - 31.5) * 0.125).sin() * 2.5)
            .collect();
        for (fmt, tol) in [
            (NvmeKvBlockFormat::Fp32 { head_dim: 64 }, 0.0f32),
            (NvmeKvBlockFormat::Bf16 { head_dim: 64 }, 0.02f32),
            (NvmeKvBlockFormat::Fp8E4m3 { head_dim: 64 }, 0.2f32),
            (NvmeKvBlockFormat::Nvfp4B16 { head_dim: 64 }, 0.5f32),
        ] {
            let mut enc = vec![0u8; fmt.token_bytes()];
            let mut dec = vec![0.0f32; 64];
            fmt.encode_f32_token(&src, &mut enc);
            fmt.decode_f32_token(&enc, &mut dec);
            let max_err = src
                .iter()
                .zip(&dec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "format {fmt:?} max round-trip err {max_err} > {tol}"
            );
        }
    }

    #[test]
    fn bf16_nvfp4_fp8_append_evict_and_gather_bit_exact() {
        let cases = [
            (NvmeKvBlockFormat::Bf16 { head_dim: 512 }, 4usize, 1u8),
            (NvmeKvBlockFormat::Nvfp4B16 { head_dim: 512 }, 14usize, 2u8),
            (NvmeKvBlockFormat::Fp8E4m3 { head_dim: 512 }, 8usize, 3u8),
        ];

        for (format, block_tokens, salt) in cases {
            let dir = tempfile::tempdir().unwrap();
            let tok_b = format.token_bytes();
            let payload_b = tok_b * block_tokens;

            // Budget holds only 3 blocks -> appending 12 full blocks + 3 tail tokens forces real
            // NVMe eviction of blocks 0..9!
            let cfg = NvmeSparseKvConfig {
                backing_dir: dir.path().to_path_buf(),
                block_tokens,
                ram_lru_budget_bytes: payload_b * 3,
                io_workers: 4,
                format,
            };
            let pool = NvmeSparseKvPool::open(cfg).unwrap();
            assert_eq!(pool.capacity_blocks(), 3);

            let total_tokens = block_tokens * 12 + 3;
            let mut reference = Vec::with_capacity(total_tokens);
            // Append in mixed single-token and multi-token chunks crossing block boundaries.
            let mut pos = 0usize;
            while pos < total_tokens {
                let chunk_toks = ((pos % 5) + 1).min(total_tokens - pos);
                let mut buf = Vec::with_capacity(chunk_toks * tok_b);
                for t in pos..pos + chunk_toks {
                    let pat = make_pattern_bytes(t, tok_b, salt);
                    buf.extend_from_slice(&pat);
                    reference.push(pat);
                }
                pool.append_tokens(20, pos, &buf).unwrap();
                pos += chunk_toks;
            }

            assert_eq!(pool.layer_len(20), total_tokens);
            assert_eq!(pool.cached_blocks(), 3);
            let backing_file = dir.path().join("kv_layer_20.bin");
            let file_len = fs::metadata(&backing_file).unwrap().len();
            assert_eq!(file_len, (12 * pool.aligned_block_bytes()) as u64);
            assert_eq!(file_len % (NVME_BLOCK_ALIGN as u64), 0);

            // Gather unsorted + duplicate positions spanning cold NVMe blocks, hot LRU blocks,
            // and the partial active tail block!
            let query: Vec<u32> = vec![
                (total_tokens - 1) as u32,     // active tail
                0,                             // cold block 0
                (block_tokens * 5 + 2) as u32, // cold block 5
                0,                             // duplicate cold block 0
                (block_tokens * 2 + 1) as u32, // cold block 2
                (block_tokens * 11) as u32,    // hot block 11 (in LRU)
                (block_tokens * 7 + 3) as u32, // cold block 7
                (total_tokens - 2) as u32,     // active tail
            ];
            let mut out = vec![0u8; query.len() * tok_b];
            pool.gather_tokens(20, &query, &mut out).unwrap();

            for (i, &p) in query.iter().enumerate() {
                assert_eq!(
                    &out[i * tok_b..(i + 1) * tok_b],
                    reference[p as usize].as_slice(),
                    "format {format:?} mismatch at gathered query[{i}] (pos={p})"
                );
            }

            let stats = pool.stats();
            assert_eq!(
                stats.bytes_written,
                (12 * pool.aligned_block_bytes()) as u64
            );
            assert!(
                stats.nvme_reads >= 4,
                "expected >= 4 cold NVMe reads for {format:?}, got {stats:?}"
            );
            assert_eq!(
                stats.bytes_read,
                stats.nvme_reads * (pool.aligned_block_bytes() as u64)
            );
            assert!(
                stats.ram_hits >= 2,
                "expected hot LRU + active tail RAM hits"
            );
        }
    }

    #[test]
    fn lookahead_prefetch_hits_sorted_dedup_and_mixed_gather() {
        let dir = tempfile::tempdir().unwrap();
        let format = NvmeKvBlockFormat::Nvfp4B16 { head_dim: 512 };
        let block_tokens = 8;
        let tok_b = format.token_bytes();
        let payload_b = tok_b * block_tokens;

        // RAM LRU holds 5 blocks; write 16 full blocks + 2 tail tokens so blocks 0..11 are cold.
        let cfg = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens,
            ram_lru_budget_bytes: payload_b * 5,
            io_workers: 4,
            format,
        };
        let pool = NvmeSparseKvPool::open(cfg).unwrap();

        let total_tokens = 16 * block_tokens + 2;
        let mut ref_tokens = Vec::with_capacity(total_tokens);
        let mut all_bytes = Vec::with_capacity(total_tokens * tok_b);
        for t in 0..total_tokens {
            let pat = make_pattern_bytes(t, tok_b, 9);
            all_bytes.extend_from_slice(&pat);
            ref_tokens.push(pat);
        }
        pool.append_tokens(20, 0, &all_bytes).unwrap();

        // Dispatch lookahead prefetch with unsorted + duplicate cold block IDs [7, 1, 4, 1, 7]
        // plus one hot block (15) and one active tail block (16) that must be skipped.
        pool.prefetch_blocks(20, &[7, 1, 4, 1, 7, 15, 16]);

        // Immediately gather tokens from prefetched blocks (1, 4, 7) WITHOUT manual wait_prefetch:
        // gather_tokens must synchronize on pending prefetches and score 3 prefetch_hits with 0
        // foreground miss reads!
        let query = vec![
            (7 * block_tokens + 5) as u32,
            (block_tokens + 2) as u32,
            (4 * block_tokens + 7) as u32,
            (block_tokens + 6) as u32,
            (15 * block_tokens + 1) as u32, // already hot in RAM LRU
            (16 * block_tokens + 1) as u32, // active tail buffer
        ];
        let mut out = vec![0u8; query.len() * tok_b];
        pool.gather_tokens(20, &query, &mut out).unwrap();

        for (i, &p) in query.iter().enumerate() {
            assert_eq!(
                &out[i * tok_b..(i + 1) * tok_b],
                ref_tokens[p as usize].as_slice(),
                "prefetched gather mismatch at pos={p}"
            );
        }

        let s1 = pool.stats();
        assert_eq!(
            s1.prefetched_blocks, 3,
            "deduplicated cold blocks [1, 4, 7]"
        );
        assert_eq!(
            s1.prefetch_hits, 3,
            "all 3 prefetched blocks consumed from RAM"
        );
        assert_eq!(
            s1.nvme_reads, 3,
            "zero foreground miss reads for prefetched/hot/active blocks"
        );
        assert_eq!(s1.ram_hits, 5, "3 prefetched + 1 hot LRU + 1 active tail");

        // Now gather 2 un-prefetched cold blocks (0 and 2) to verify parallel foreground `pread`.
        let cold_query = vec![(2 * block_tokens + 3) as u32, 4u32];
        let mut cold_out = vec![0u8; cold_query.len() * tok_b];
        pool.gather_tokens(20, &cold_query, &mut cold_out).unwrap();
        for (i, &p) in cold_query.iter().enumerate() {
            assert_eq!(
                &cold_out[i * tok_b..(i + 1) * tok_b],
                ref_tokens[p as usize].as_slice()
            );
        }
        let s2 = pool.stats();
        assert_eq!(s2.nvme_reads, 5, "2 additional foreground cold reads");
        assert_eq!(
            s2.prefetch_hits, 3,
            "foreground misses are not prefetch hits"
        );
    }

    #[test]
    fn speculative_truncate_rollback_and_reset_are_lossless() {
        let dir = tempfile::tempdir().unwrap();
        let format = NvmeKvBlockFormat::Fp8E4m3 { head_dim: 128 };
        let block_tokens = 4;
        let tok_b = format.token_bytes();
        let payload_b = tok_b * block_tokens;

        // Tiny 2-block LRU so block 1 is evicted to NVMe before we roll back into it!
        let cfg = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens,
            ram_lru_budget_bytes: payload_b * 2,
            io_workers: 2,
            format,
        };
        let pool = NvmeSparseKvPool::open(cfg).unwrap();

        // Append 22 tokens (blocks 0..5 flushed, block 5 has 2 active tokens).
        let mut truth: Vec<Vec<u8>> = (0..22).map(|t| make_pattern_bytes(t, tok_b, 11)).collect();
        let flat: Vec<u8> = truth.iter().flatten().copied().collect();
        pool.append_tokens(8, 0, &flat).unwrap();
        assert_eq!(pool.layer_len(8), 22);

        // 1. Roll back within active partial block (22 -> 21).
        pool.truncate(8, 21).unwrap();
        truth.truncate(21);
        assert_eq!(pool.layer_len(8), 21);

        // 2. Roll back across multiple blocks into an NVMe-evicted block (21 -> 6: block 1, rem 2).
        pool.prefetch_blocks(8, &[1, 2, 3]);
        pool.truncate(8, 6).unwrap();
        truth.truncate(6);
        assert_eq!(pool.layer_len(8), 6);
        let file_len = fs::metadata(dir.path().join("kv_layer_8.bin"))
            .unwrap()
            .len();
        assert_eq!(file_len, pool.aligned_block_bytes() as u64);

        // 3. Append new divergent speculative tokens at positions 6..15 with a different salt!
        let mut suffix_bytes = Vec::new();
        for t in 6..15 {
            let pat = make_pattern_bytes(t, tok_b, 99);
            suffix_bytes.extend_from_slice(&pat);
            truth.push(pat);
        }
        pool.append_tokens(8, 6, &suffix_bytes).unwrap();
        assert_eq!(pool.layer_len(8), 15);

        // Verify EVERY token 0..15 matches the new post-rollback ground truth bit-for-bit!
        let positions: Vec<u32> = (0..15).collect();
        let mut gathered = vec![0u8; 15 * tok_b];
        pool.gather_tokens(8, &positions, &mut gathered).unwrap();
        for t in 0..15 {
            assert_eq!(
                &gathered[t * tok_b..(t + 1) * tok_b],
                truth[t].as_slice(),
                "stale or corrupted token at pos={t} after rollback"
            );
        }

        // 4. Truncate to an exact block boundary (15 -> 8) and check.
        pool.truncate(8, 8).unwrap();
        assert_eq!(pool.layer_len(8), 8);
        assert!(pool.gather_tokens(8, &[8], &mut vec![0u8; tok_b]).is_err());

        // 5. Full reset clears all layers, LRU, and backing files.
        pool.reset().unwrap();
        assert_eq!(pool.layer_len(8), 0);
        assert_eq!(pool.cached_blocks(), 0);
        assert_eq!(
            fs::metadata(dir.path().join("kv_layer_8.bin"))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end DeepSeek-V4.1 prefill, decode, rollback, and NVMe lookahead stats check"
    )]
    fn dsv41_end_to_end_nvme_sparse_kv_with_lookahead_matches_ram_bit_exact() {
        // Synthetic DeepSeek-V4.1 config exercising SWA + r=2 (layer 2) + r=1 (layer 4) +
        // candidate_source_layer_id = Some(4) firing MFlashKV lookahead prefetch before layer 5!
        let cfg = Dsv41Config::synthetic_small();
        let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 777));
        let engine = Dsv41CpuEngine::new(weights).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let format = NvmeKvBlockFormat::Fp32 {
            head_dim: cfg.head_dim,
        };
        let block_tokens = cfg.candidate_block_size; // 4 tokens/block
        let payload_b = format.token_bytes() * block_tokens;

        // Small RAM LRU (only 4 blocks across both KV source layers 2 and 4!) so 36+ tokens
        // (9+ blocks on layer 4 and 4+ blocks on layer 2) force genuine NVMe spills + lookahead
        // prefetches!
        let nvme_cfg = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens,
            ram_lru_budget_bytes: payload_b * 4,
            io_workers: 4,
            format,
        };
        let pool = Arc::new(NvmeSparseKvPool::open(nvme_cfg).unwrap());

        let mut ram_state = engine.new_state().unwrap();
        let mut nvme_state = engine.new_state().unwrap();
        nvme_state.attach_nvme_kv_pool(Arc::clone(&pool));

        // 1. Prefill 35 tokens (> sliding_window=8, > 8 blocks on layer 4, odd for r=2).
        let prompt: Vec<u32> = (0..35)
            .map(|i| (i * 11 + 5) % (cfg.vocab_size as u32))
            .collect();
        let opts = Dsv41CaptureOpts {
            full_logits: true,
            ..Dsv41CaptureOpts::default()
        };
        let ram_pre = engine
            .forward_tokens(&mut ram_state, &prompt, 0, &opts)
            .unwrap();
        let nvme_pre = engine
            .forward_tokens(&mut nvme_state, &prompt, 0, &opts)
            .unwrap();

        let ram_l = ram_pre.logits.as_ref().unwrap();
        let nvme_l = nvme_pre.logits.as_ref().unwrap();
        let pre_diff = ram_l
            .iter()
            .zip(nvme_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(pre_diff, 0.0, "prefill logits diff = {pre_diff}");

        // 2. Autoregressive decode for 12 steps — Layer 4 computes `select_candidate_blocks`,
        // fires `pool.prefetch_blocks(4, &selected_blocks)` into the small RAM LRU, and Layer 5
        // gathers from the prefetched NVMe blocks!
        let mut next_tok = argmax_f32(&ram_l[(prompt.len() - 1) * cfg.vocab_size..]);
        for step in 0..12 {
            let pos = prompt.len() + step;
            let r_out = engine
                .forward_tokens(
                    &mut ram_state,
                    &[next_tok],
                    pos,
                    &Dsv41CaptureOpts::default(),
                )
                .unwrap();
            let n_out = engine
                .forward_tokens(
                    &mut nvme_state,
                    &[next_tok],
                    pos,
                    &Dsv41CaptureOpts::default(),
                )
                .unwrap();
            let rl = r_out.logits.as_ref().unwrap();
            let nl = n_out.logits.as_ref().unwrap();
            let diff = rl
                .iter()
                .zip(nl)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(diff, 0.0, "decode step {step} logits diff = {diff}");
            next_tok = argmax_f32(rl);
        }

        // 3. Speculative verify + rollback_to + replay: verify 100% lossless NVMe truncation!
        let commit_pos = ram_state.seq_len;
        let draft = vec![next_tok, 7, 13, 29, 41, 53];
        let snap_opts = Dsv41CaptureOpts {
            full_logits: true,
            record_rollback_snapshot: true,
            ..Dsv41CaptureOpts::default()
        };
        let _ = engine
            .forward_tokens(&mut ram_state, &draft, commit_pos, &snap_opts)
            .unwrap();
        let _ = engine
            .forward_tokens(&mut nvme_state, &draft, commit_pos, &snap_opts)
            .unwrap();

        // Roll back to commit_pos + 2 (crossing a block boundary!) and replay 3 fresh tokens.
        let rollback_pos = commit_pos + 2;
        ram_state.rollback_to(rollback_pos).unwrap();
        nvme_state.rollback_to(rollback_pos).unwrap();
        assert_eq!(pool.layer_len(4), rollback_pos);
        assert_eq!(pool.layer_len(2), rollback_pos / 2);

        let replay = vec![19u32, 31, 47];
        let r_rep = engine
            .forward_tokens(&mut ram_state, &replay, rollback_pos, &opts)
            .unwrap();
        let n_rep = engine
            .forward_tokens(&mut nvme_state, &replay, rollback_pos, &opts)
            .unwrap();
        let rep_diff = r_rep
            .logits
            .as_ref()
            .unwrap()
            .iter()
            .zip(n_rep.logits.as_ref().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            rep_diff, 0.0,
            "post-rollback replay logits diff = {rep_diff}"
        );

        // 4. Verify real NVMe spills AND MFlashKV lookahead prefetch hits actually happened!
        let stats = pool.stats();
        assert!(
            stats.bytes_written > 0,
            "expected NVMe block writes, got {stats:?}"
        );
        assert!(
            stats.nvme_reads > 0,
            "expected cold NVMe reads after small-LRU eviction, got {stats:?}"
        );
        assert!(
            stats.prefetched_blocks > 0,
            "expected Layer-4 candidate lookahead prefetches, got {stats:?}"
        );
        assert!(
            stats.prefetch_hits > 0,
            "expected lookahead prefetch hits from RAM LRU, got {stats:?}"
        );
    }

    #[test]
    fn striped_64_lru_multi_layer_prefetch_and_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let format = NvmeKvBlockFormat::Fp8E4m3 { head_dim: 64 };
        let block_tokens = 8;
        let tok_b = format.token_bytes();
        let payload_b = tok_b * block_tokens;

        // 80 blocks >= 64 activates all 64 independent LRU stripes.
        let cfg = NvmeSparseKvConfig {
            backing_dir: dir.path().to_path_buf(),
            block_tokens,
            ram_lru_budget_bytes: payload_b * 80,
            io_workers: 4,
            format,
        };
        let pool = NvmeSparseKvPool::open(cfg).unwrap();
        assert_eq!(pool.capacity_blocks(), 80);

        // Append 140 blocks across two KV-source layers (layers 2 and 20) to force eviction
        // across all 64 stripes.
        let blocks_per_layer = 70usize;
        let toks_per_layer = blocks_per_layer * block_tokens;
        let mut refs: HashMap<usize, Vec<Vec<u8>>> = HashMap::new();
        for (layer_id, salt) in [(2usize, 5u8), (20usize, 17u8)] {
            let mut layer_ref = Vec::with_capacity(toks_per_layer);
            let mut flat = Vec::with_capacity(toks_per_layer * tok_b);
            for t in 0..toks_per_layer {
                let pat = make_pattern_bytes(t, tok_b, salt);
                flat.extend_from_slice(&pat);
                layer_ref.push(pat);
            }
            pool.append_tokens(layer_id, 0, &flat).unwrap();
            refs.insert(layer_id, layer_ref);
        }

        // Prefetch early cold blocks on layer 20 and gather across both layers.
        let prefetch_ids: Vec<u32> = (0..16u32).rev().collect();
        pool.prefetch_blocks(20, &prefetch_ids);

        let query: Vec<u32> = (0..16u32).map(|b| b * (block_tokens as u32) + 3).collect();
        let mut out = vec![0u8; query.len() * tok_b];
        pool.gather_tokens(20, &query, &mut out).unwrap();
        for (i, &pos) in query.iter().enumerate() {
            assert_eq!(
                &out[i * tok_b..(i + 1) * tok_b],
                refs[&20][pos as usize].as_slice()
            );
        }

        let stats = pool.stats();
        assert!(stats.nvme_reads > 0);
        assert!(stats.prefetched_blocks > 0);
        assert!(stats.prefetch_hits > 0);
    }

    #[test]
    fn turboquant_nvme_4k_page_density_evict_gather_and_quality() {
        // Verify 4 KiB page packing densities at head_dim = 512:
        // - Tq3:    196 B/tok -> 20 tokens/page (3920 B <= 4096 B, +42.9% vs NVFP4's 14 tok/page)
        // - Tq2Qjl: 200 B/tok -> 20 tokens/page (4000 B <= 4096 B)
        // - Tq3Qjl: 264 B/tok -> 15 tokens/page (3960 B <= 4096 B)
        let cases = [
            (
                NvmeKvBlockFormat::TurboQuant3 { head_dim: 512 },
                196usize,
                20usize,
                0.96f64,
            ),
            (
                NvmeKvBlockFormat::TurboQuant2Qjl { head_dim: 512 },
                200usize,
                20usize,
                0.90f64,
            ),
            (
                NvmeKvBlockFormat::TurboQuant3Qjl { head_dim: 512 },
                264usize,
                15usize,
                0.96f64,
            ),
        ];

        for (format, expected_tok_b, block_tokens, min_cos) in cases {
            assert_eq!(format.token_bytes(), expected_tok_b);
            assert!(block_tokens * expected_tok_b <= 4096);
            assert!((block_tokens + 1) * expected_tok_b > 4096);

            let dir = tempfile::tempdir().unwrap();
            let cfg = NvmeSparseKvConfig {
                backing_dir: dir.path().to_path_buf(),
                block_tokens,
                ram_lru_budget_bytes: 2 * block_tokens * expected_tok_b, // force NVMe spills
                io_workers: 2,
                format,
            };
            assert_eq!(cfg.aligned_block_bytes(), 4096);
            let pool = NvmeSparseKvPool::open(cfg).unwrap();

            let n_toks = block_tokens * 5 + 7;
            let mut orig = vec![0.0f32; n_toks * 512];
            let mut state = 0x5451_4E56_4D45_0001u64;
            for t in 0..n_toks {
                for d in 0..512 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let mut v = (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0;
                    if d % 64 == 5 {
                        v *= 25.0; // heavy outlier channel
                    }
                    orig[t * 512 + d] = v;
                }
            }
            let mut packed = vec![0u8; n_toks * expected_tok_b];
            for t in 0..n_toks {
                format.encode_f32_token(
                    &orig[t * 512..(t + 1) * 512],
                    &mut packed[t * expected_tok_b..(t + 1) * expected_tok_b],
                );
            }
            pool.append_tokens(2, 0, &packed).unwrap();
            assert_eq!(pool.layer_len(2), n_toks);

            // Cold gather from evicted early blocks + warm tail block.
            let query: Vec<u32> = vec![0, 3, (block_tokens as u32) + 2, (n_toks - 1) as u32];
            let mut gathered = vec![0u8; query.len() * expected_tok_b];
            pool.gather_tokens(2, &query, &mut gathered).unwrap();
            let mut decoded = vec![0.0f32; 512];
            for (qi, &pos) in query.iter().enumerate() {
                let src = &orig[pos as usize * 512..(pos as usize + 1) * 512];
                format.decode_f32_token(
                    &gathered[qi * expected_tok_b..(qi + 1) * expected_tok_b],
                    &mut decoded,
                );
                let (mut dot, mut ns, mut nd) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in src.iter().zip(&decoded) {
                    dot += f64::from(a) * f64::from(b);
                    ns += f64::from(a) * f64::from(a);
                    nd += f64::from(b) * f64::from(b);
                }
                let cos = dot / (ns.sqrt() * nd.sqrt());
                assert!(
                    cos >= min_cos,
                    "{format:?} pos={pos} decoded cosine {cos:.5} < {min_cos}"
                );
            }

            // Truncate across a block boundary and verify exact rollback length.
            let trunc = block_tokens * 2 + 3;
            pool.truncate(2, trunc).unwrap();
            assert_eq!(pool.layer_len(2), trunc);
            assert!(pool.stats().nvme_reads > 0);
        }
    }
}
