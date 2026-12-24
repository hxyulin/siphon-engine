//! Generic zero-copy `mmap` and owned-RAM packed `T16` MoE expert storage decoupled from any
//! model-specific checkpoint or weight types.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use memmap2::Mmap;

use super::{ExpertBackingStore, MoeLayerGeometry, load_hot_order_optional};
use crate::t16::t16_chunk_bytes;
use crate::t16_simd::T16HostExpertView;

// ---------------------------------------------------------------------------
// 1. Generic Shard Reader Abstraction
// ---------------------------------------------------------------------------

/// Byte location and dtype of one packed tensor inside a `.safetensors` shard.
#[derive(Debug, Clone)]
pub struct ExpertTensorLoc {
    pub shard_path: PathBuf,
    pub dtype: String,
    pub abs_offset: u64,
    pub byte_len: usize,
}

/// Minimal header-only shard reader interface consumed by [`T16WeightStore::from_reader`].
pub trait ExpertShardReader {
    /// Looks up a tensor by its full checkpoint key name.
    fn tensor_loc(&self, name: &str) -> Result<ExpertTensorLoc>;
}

/// Quantization and dimensional specification of one layer's packed `T16` routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTensorSpec {
    /// Bit-width `K` (`2..=8`) of `W1` (gate).
    pub w1_k: u32,
    /// Bit-width `K` (`2..=8`) of `W3` (up).
    pub w3_k: u32,
    /// Bit-width `K` (`2..=8`) of `W2` (down).
    pub w2_k: u32,
    /// Effective `group_shift` (including any `T16` codebook flags in upper bits).
    pub group_shift: u32,
    /// Routed expert matrix geometry (`num_experts`, `hidden`, `inter`).
    pub geometry: MoeLayerGeometry,
}

/// Computes per-expert byte strides `[w1_c, w1_s, w3_c, w3_s, w2_c, w2_s]` for packed `T16` slabs,
/// returning `None` if `w1_k != w3_k` or dimensions are not multiples of 256.
#[must_use]
pub const fn t16_expert_strides(
    w1_k: u32,
    w3_k: u32,
    w2_k: u32,
    group_shift: u32,
    hidden: usize,
    inter: usize,
) -> Option<[usize; 6]> {
    let shift = group_shift & 0x1fff_ffff;
    if w1_k != w3_k || !hidden.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return None;
    }
    Some([
        inter * (hidden / 256) * t16_chunk_bytes(w1_k),
        inter * (hidden >> shift) * 2,
        inter * (hidden / 256) * t16_chunk_bytes(w3_k),
        inter * (hidden >> shift) * 2,
        hidden * (inter / 256) * t16_chunk_bytes(w2_k),
        hidden * (inter >> shift) * 2,
    ])
}

/// Converts a slice of `u16` values into packed little-endian bytes.
#[must_use]
pub fn u16_slice_to_le_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Shared Zero-Copy Mmap Shard Pool
// ---------------------------------------------------------------------------

/// Shared file/`mmap` registry so each `.safetensors` shard backing host `T16` experts is opened
/// and mapped exactly once across all layers, paired with optional Zipfian hot-expert pre-warm
/// ordering.
#[derive(Default)]
pub struct T16MmapPool {
    shards: HashMap<PathBuf, (Arc<File>, Arc<Mmap>)>,
    pinned_paths: BTreeSet<PathBuf>,
    hot_experts_by_layer: HashMap<usize, Vec<usize>>,
}

impl T16MmapPool {
    /// Optionally loads per-layer Zipfian hot-expert order from `SIPHON_HYBRID_FREQ_JSON` or
    /// `<model_dir>/expert_hot_order.json`.
    pub fn load_hot_order_optional(&mut self, model_dir: &Path) {
        self.hot_experts_by_layer = load_hot_order_optional(model_dir);
    }

    /// Returns the loaded hot-expert pre-warm order for `layer_id`, if present.
    #[must_use]
    pub fn hot_order_for_layer(&self, layer_id: usize) -> Option<&[usize]> {
        self.hot_experts_by_layer.get(&layer_id).map(Vec::as_slice)
    }

    /// Opens and `mmap`s `path` once, returning cached handles on subsequent calls.
    pub fn open_or_get(&mut self, path: &Path) -> Result<(Arc<File>, Arc<Mmap>)> {
        if let Some((f, m)) = self.shards.get(path) {
            return Ok((Arc::clone(f), Arc::clone(m)));
        }
        let file = Arc::new(
            File::open(path).with_context(|| format!("opening T16 shard {}", path.display()))?,
        );
        // SAFETY: checkpoint `.safetensors` files are immutable for the engine's lifetime.
        let mmap = Arc::new(
            unsafe { Mmap::map(file.as_ref()) }
                .with_context(|| format!("mmapping T16 shard {}", path.display()))?,
        );
        let key = path.to_path_buf();
        self.pinned_paths.insert(key.clone());
        self.shards
            .insert(key, (Arc::clone(&file), Arc::clone(&mmap)));
        Ok((file, mmap))
    }

    /// Set of shard paths pinned open by this pool (excluded from `DONTNEED` page eviction).
    #[must_use]
    pub const fn pinned_paths(&self) -> &BTreeSet<PathBuf> {
        &self.pinned_paths
    }

    /// Spawns a non-blocking background thread issuing `MADV_WILLNEED` across mapped `T16` shards
    /// when available host RAM exceeds `total_routed_bytes + 4 GiB`.
    pub fn spawn_willneed_warmup(&self, total_routed_bytes: u64) {
        if self.shards.is_empty() || total_routed_bytes == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        {
            const HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
            let Some(avail_bytes) = read_linux_mem_available_bytes() else {
                return;
            };
            if avail_bytes <= total_routed_bytes.saturating_add(HEADROOM_BYTES) {
                return;
            }
            let mmaps: Vec<Arc<Mmap>> = self.shards.values().map(|(_, m)| Arc::clone(m)).collect();
            let _ = std::thread::Builder::new()
                .name("t16-mmap-warmup".to_owned())
                .spawn(move || {
                    for m in mmaps {
                        let _ = m.advise(memmap2::Advice::WillNeed);
                    }
                });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = total_routed_bytes;
    }
}

#[cfg(target_os = "linux")]
fn read_linux_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 3. Per-Layer Zero-Copy Host T16 Expert Weight Store
// ---------------------------------------------------------------------------

enum T16ByteSlice {
    Mmap {
        _file: Arc<File>,
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
    Owned(Vec<u8>),
}

impl T16ByteSlice {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap {
                mmap, offset, len, ..
            } => &mmap[*offset..*offset + *len],
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Mmap { len, .. } => *len,
            Self::Owned(v) => v.len(),
        }
    }
}

fn map_t16_tensor(
    reader: &dyn ExpertShardReader,
    mmap_pool: &mut T16MmapPool,
    name: &str,
    expected: usize,
    allow_ue4m4: bool,
) -> Result<T16ByteSlice> {
    let loc = reader.tensor_loc(name)?;
    if allow_ue4m4 && loc.dtype == "U8" {
        let expected_u8 = expected / 2;
        ensure!(
            loc.byte_len == expected_u8,
            "hybrid T16 UE4M4 scale `{name}` byte_len ({}) != expected ({expected_u8})",
            loc.byte_len
        );
        let (_file, mmap) = mmap_pool.open_or_get(&loc.shard_path)?;
        let offset = usize::try_from(loc.abs_offset)?;
        ensure!(
            offset + expected_u8 <= mmap.len(),
            "hybrid T16 UE4M4 scale `{name}` range {}..{} exceeds mmap len {}",
            offset,
            offset + expected_u8,
            mmap.len()
        );
        let mut f16_le = Vec::with_capacity(expected);
        for &b in &mmap[offset..offset + expected_u8] {
            f16_le.extend_from_slice(&siphon_kernels::t16_ue4m4_to_f16_bits(b).to_le_bytes());
        }
        return Ok(T16ByteSlice::Owned(f16_le));
    }
    ensure!(
        loc.byte_len == expected,
        "hybrid T16 tensor `{name}` byte_len ({}) != expected ({expected})",
        loc.byte_len
    );
    let (file, mmap) = mmap_pool.open_or_get(&loc.shard_path)?;
    let offset = usize::try_from(loc.abs_offset)?;
    ensure!(
        offset + expected <= mmap.len(),
        "hybrid T16 tensor `{name}` range {}..{} exceeds mmap len {}",
        offset,
        offset + expected,
        mmap.len()
    );
    Ok(T16ByteSlice::Mmap {
        _file: file,
        mmap,
        offset,
        len: expected,
    })
}

/// Zero-copy host store for all routed `T16` experts (`W1`, `W3`, `W2`) of one MoE layer.
pub struct T16WeightStore {
    pub num_experts: usize,
    pub w1_k: u32,
    pub w3_k: u32,
    pub w2_k: u32,
    pub group_shift: u32,
    pub w1_exp_code_bytes: usize,
    pub w1_exp_scale_bytes: usize,
    pub w3_exp_code_bytes: usize,
    pub w3_exp_scale_bytes: usize,
    pub w2_exp_code_bytes: usize,
    pub w2_exp_scale_bytes: usize,
    w1_codes: T16ByteSlice,
    w1_scales_le: T16ByteSlice,
    w3_codes: T16ByteSlice,
    w3_scales_le: T16ByteSlice,
    w2_codes: T16ByteSlice,
    w2_scales_le: T16ByteSlice,
}

impl T16WeightStore {
    /// Opens zero-copy `mmap` slices for all 6 packed `T16` tensors under `prefix`
    /// (`{prefix}.experts.w{1,3,2}.{weight,scale}`).
    pub fn from_reader(
        reader: &dyn ExpertShardReader,
        mmap_pool: &mut T16MmapPool,
        prefix: &str,
        spec: ExpertTensorSpec,
    ) -> Result<Option<Self>> {
        let g = spec.geometry;
        let Some([w1c, w1s, w3c, w3s, w2c, w2s]) = t16_expert_strides(
            spec.w1_k,
            spec.w3_k,
            spec.w2_k,
            spec.group_shift,
            g.hidden,
            g.inter,
        ) else {
            return Ok(None);
        };
        let n = g.num_experts;
        Ok(Some(Self {
            num_experts: n,
            w1_k: spec.w1_k,
            w3_k: spec.w3_k,
            w2_k: spec.w2_k,
            group_shift: spec.group_shift,
            w1_exp_code_bytes: w1c,
            w1_exp_scale_bytes: w1s,
            w3_exp_code_bytes: w3c,
            w3_exp_scale_bytes: w3s,
            w2_exp_code_bytes: w2c,
            w2_exp_scale_bytes: w2s,
            w1_codes: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w1.weight"),
                n * w1c,
                false,
            )?,
            w1_scales_le: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w1.scale"),
                n * w1s,
                true,
            )?,
            w3_codes: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w3.weight"),
                n * w3c,
                false,
            )?,
            w3_scales_le: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w3.scale"),
                n * w3s,
                true,
            )?,
            w2_codes: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w2.weight"),
                n * w2c,
                false,
            )?,
            w2_scales_le: map_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w2.scale"),
                n * w2s,
                true,
            )?,
        }))
    }

    /// Builds an owned host store from raw packed byte buffers (used by in-memory loaders and tests).
    pub fn from_raw_parts(
        spec: ExpertTensorSpec,
        w1_codes: Vec<u8>,
        w1_scales_le: Vec<u8>,
        w3_codes: Vec<u8>,
        w3_scales_le: Vec<u8>,
        w2_codes: Vec<u8>,
        w2_scales_le: Vec<u8>,
    ) -> Result<Self> {
        let g = spec.geometry;
        let [w1c, w1s, w3c, w3s, w2c, w2s] = t16_expert_strides(
            spec.w1_k,
            spec.w3_k,
            spec.w2_k,
            spec.group_shift,
            g.hidden,
            g.inter,
        )
        .ok_or_else(|| anyhow::anyhow!("invalid T16 geometry/strides for {spec:?}"))?;
        let n = g.num_experts;
        ensure!(w1_codes.len() == n * w1c && w1_scales_le.len() == n * w1s);
        ensure!(w3_codes.len() == n * w3c && w3_scales_le.len() == n * w3s);
        ensure!(w2_codes.len() == n * w2c && w2_scales_le.len() == n * w2s);
        Ok(Self {
            num_experts: n,
            w1_k: spec.w1_k,
            w3_k: spec.w3_k,
            w2_k: spec.w2_k,
            group_shift: spec.group_shift,
            w1_exp_code_bytes: w1c,
            w1_exp_scale_bytes: w1s,
            w3_exp_code_bytes: w3c,
            w3_exp_scale_bytes: w3s,
            w2_exp_code_bytes: w2c,
            w2_exp_scale_bytes: w2s,
            w1_codes: T16ByteSlice::Owned(w1_codes),
            w1_scales_le: T16ByteSlice::Owned(w1_scales_le),
            w3_codes: T16ByteSlice::Owned(w3_codes),
            w3_scales_le: T16ByteSlice::Owned(w3_scales_le),
            w2_codes: T16ByteSlice::Owned(w2_codes),
            w2_scales_le: T16ByteSlice::Owned(w2_scales_le),
        })
    }

    /// Returns the first `cap_slots` experts' contiguous slices `[w1c, w1s, w3c, w3s, w2c, w2s]`.
    #[inline]
    #[must_use]
    pub fn prefix_slices(&self, cap_slots: usize) -> [&[u8]; 6] {
        [
            &self.w1_codes.as_bytes()[..cap_slots * self.w1_exp_code_bytes],
            &self.w1_scales_le.as_bytes()[..cap_slots * self.w1_exp_scale_bytes],
            &self.w3_codes.as_bytes()[..cap_slots * self.w3_exp_code_bytes],
            &self.w3_scales_le.as_bytes()[..cap_slots * self.w3_exp_scale_bytes],
            &self.w2_codes.as_bytes()[..cap_slots * self.w2_exp_code_bytes],
            &self.w2_scales_le.as_bytes()[..cap_slots * self.w2_exp_scale_bytes],
        ]
    }

    /// Returns a zero-copy [`T16HostExpertView`] for expert `e`.
    #[inline]
    #[must_use]
    pub fn expert_view(&self, e: usize) -> T16HostExpertView<'_> {
        T16HostExpertView {
            w1_codes: &self.w1_codes.as_bytes()
                [e * self.w1_exp_code_bytes..(e + 1) * self.w1_exp_code_bytes],
            w1_scales_le: &self.w1_scales_le.as_bytes()
                [e * self.w1_exp_scale_bytes..(e + 1) * self.w1_exp_scale_bytes],
            w1_k: self.w1_k,
            w3_codes: &self.w3_codes.as_bytes()
                [e * self.w3_exp_code_bytes..(e + 1) * self.w3_exp_code_bytes],
            w3_scales_le: &self.w3_scales_le.as_bytes()
                [e * self.w3_exp_scale_bytes..(e + 1) * self.w3_exp_scale_bytes],
            w3_k: self.w3_k,
            w2_codes: &self.w2_codes.as_bytes()
                [e * self.w2_exp_code_bytes..(e + 1) * self.w2_exp_code_bytes],
            w2_scales_le: &self.w2_scales_le.as_bytes()
                [e * self.w2_exp_scale_bytes..(e + 1) * self.w2_exp_scale_bytes],
            w2_k: self.w2_k,
            group_shift: self.group_shift,
        }
    }

    /// Packed byte size of one routed expert (`W1 + W3 + W2`).
    #[inline]
    #[must_use]
    pub const fn bytes_per_expert(&self) -> usize {
        self.w1_exp_code_bytes
            + self.w1_exp_scale_bytes
            + self.w3_exp_code_bytes
            + self.w3_exp_scale_bytes
            + self.w2_exp_code_bytes
            + self.w2_exp_scale_bytes
    }

    /// Total payload bytes across all routed experts in this layer.
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        (self.w1_codes.len()
            + self.w1_scales_le.len()
            + self.w3_codes.len()
            + self.w3_scales_le.len()
            + self.w2_codes.len()
            + self.w2_scales_le.len()) as u64
    }
}

impl ExpertBackingStore for T16WeightStore {
    fn num_experts(&self) -> usize {
        self.num_experts
    }

    fn bytes_per_expert(&self) -> usize {
        self.bytes_per_expert()
    }

    fn total_bytes(&self) -> u64 {
        self.total_bytes()
    }
}
