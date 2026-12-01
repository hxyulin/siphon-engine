//! KV cache storage, VMM ring slabs, and per-format pointer helpers.

use std::{
    mem::ManuallyDrop,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _, PushKernelArg as _, sys};
use half::bf16;
use siphon::KvFormat;

use super::{FP4_G32_ROW, FP4_ROW, KV_ROW};
use crate::{
    gpu::KernelArgs,
    vmm::{Page, PagePool, Pooled},
};

/// The key and value buffers of a [`KvCache`], each of shape `[slots, 8, 128]`.
#[derive(Debug)]
pub enum KvData {
    /// BF16 storage, one value per channel and head.
    Bf16 {
        /// Key vectors in position order.
        keys: CudaSlice<bf16>,
        /// Value vectors in position order.
        values: CudaSlice<bf16>,
    },
    /// E4M3 bytes.
    Fp8 {
        /// Key vectors in position order.
        keys: CudaSlice<u8>,
        /// Value vectors in position order.
        values: CudaSlice<u8>,
    },
    /// NVFP4, [`FP4_ROW`] bytes per slot (see `KvFormat::Nvfp4`).
    Nvfp4 {
        /// Key rows with their scales packed into each row.
        keys: CudaSlice<u8>,
        /// Value rows with their scales packed into each row.
        values: CudaSlice<u8>,
    },
    /// Group-32 NVFP4, [`FP4_G32_ROW`] bytes per slot (see `KvFormat::Nvfp4G32`).
    Nvfp4G32 {
        /// Key rows with their group-32 scales packed into each row.
        keys: CudaSlice<u8>,
        /// Value rows with their group-32 scales packed into each row.
        values: CudaSlice<u8>,
    },
}

/// Validates that `format` is a concrete per-cache storage format and returns `(row_len, row_bytes)`.
fn concrete_row_layout(format: KvFormat, msg: &str) -> anyhow::Result<(usize, usize)> {
    match format {
        KvFormat::Bf16 => Ok((KV_ROW, KV_ROW * size_of::<bf16>())),
        KvFormat::Fp8 => Ok((KV_ROW, KV_ROW)),
        KvFormat::Nvfp4 => Ok((FP4_ROW, FP4_ROW)),
        KvFormat::Nvfp4G32 => Ok((FP4_G32_ROW, FP4_G32_ROW)),
        KvFormat::Mixed | KvFormat::Nvfp4All | KvFormat::Nvfp4G32All => anyhow::bail!("{msg}"),
    }
}

impl KvData {
    /// Format table index: `0 = bf16`, `1 = fp8`, `2 = nvfp4`, `3 = nvfp4_g32`.
    pub(crate) const fn format_idx(&self) -> usize {
        match *self {
            Self::Bf16 { .. } => 0,
            Self::Fp8 { .. } => 1,
            Self::Nvfp4 { .. } => 2,
            Self::Nvfp4G32 { .. } => 3,
        }
    }

    /// Wraps raw VMM device pointers for `slots` slots of concrete `format`.
    ///
    /// # Safety
    ///
    /// `keys` and `values` must start `slots` elements of `format` inside reservations that
    /// outlive the returned `KvData`, and the caller must leak the slices on drop.
    unsafe fn from_ptrs(
        stream: &Arc<CudaStream>,
        format: KvFormat,
        keys: u64,
        values: u64,
        slots: usize,
    ) -> anyhow::Result<Self> {
        let (row_len, _) = concrete_row_layout(
            format,
            "each cache takes a concrete format (BF16, FP8, NVFP4 or NVFP4-G32)",
        )?;
        let len = slots * row_len;
        // SAFETY: forwarded from caller preconditions.
        Ok(unsafe {
            match format {
                KvFormat::Bf16 => Self::Bf16 {
                    keys: stream.upgrade_device_ptr(keys, len),
                    values: stream.upgrade_device_ptr(values, len),
                },
                KvFormat::Fp8 => Self::Fp8 {
                    keys: stream.upgrade_device_ptr(keys, len),
                    values: stream.upgrade_device_ptr(values, len),
                },
                KvFormat::Nvfp4 => Self::Nvfp4 {
                    keys: stream.upgrade_device_ptr(keys, len),
                    values: stream.upgrade_device_ptr(values, len),
                },
                KvFormat::Nvfp4G32 => Self::Nvfp4G32 {
                    keys: stream.upgrade_device_ptr(keys, len),
                    values: stream.upgrade_device_ptr(values, len),
                },
                KvFormat::Mixed | KvFormat::Nvfp4All | KvFormat::Nvfp4G32All => {
                    unreachable!("validated above")
                }
            }
        })
    }

    /// Pushes `(keys, values)` read-only device pointers onto `args`.
    pub(super) fn push_args(&self, args: &mut KernelArgs, stream: &CudaStream) {
        match self {
            Self::Bf16 { keys, values } => {
                args.ptr(keys, stream).ptr(values, stream);
            }
            Self::Fp8 { keys, values }
            | Self::Nvfp4 { keys, values }
            | Self::Nvfp4G32 { keys, values } => {
                args.ptr(keys, stream).ptr(values, stream);
            }
        }
    }

    /// Pushes `(keys, values)` mutable device pointers onto `args`.
    pub(crate) fn push_args_mut(&mut self, args: &mut KernelArgs, stream: &CudaStream) {
        match self {
            Self::Bf16 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
            }
            Self::Fp8 { keys, values }
            | Self::Nvfp4 { keys, values }
            | Self::Nvfp4G32 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
            }
        }
    }

    /// Pushes `(keys, values)` onto a `cudarc` `LaunchArgs` builder (read-only).
    pub(super) fn push_launch<'a>(&'a self, launch: &mut cudarc::driver::LaunchArgs<'a>) {
        match self {
            Self::Bf16 { keys, values } => {
                launch.arg(keys).arg(values);
            }
            Self::Fp8 { keys, values }
            | Self::Nvfp4 { keys, values }
            | Self::Nvfp4G32 { keys, values } => {
                launch.arg(keys).arg(values);
            }
        }
    }

    /// Pushes `(keys, values)` onto a `cudarc` `LaunchArgs` builder (mutable).
    pub(super) fn push_launch_mut<'a>(&'a mut self, launch: &mut cudarc::driver::LaunchArgs<'a>) {
        match self {
            Self::Bf16 { keys, values } => {
                launch.arg(keys).arg(values);
            }
            Self::Fp8 { keys, values }
            | Self::Nvfp4 { keys, values }
            | Self::Nvfp4G32 { keys, values } => {
                launch.arg(keys).arg(values);
            }
        }
    }
}

/// One contiguous VMM reservation holding every sliding ring of a slot (or a prefix-cache
/// `LocalState`), so mapping, zeroing, copying and unmapping all sliding rings takes a single
/// `cuMemSetAccess` / `cuMemsetD8Async` / `cuMemcpyDtoDAsync_v2` / `cuMemUnmap` call instead
/// of one per sliding visit.
#[derive(Debug)]
pub struct RingSlab {
    pooled: Pooled,
    mapped: Arc<AtomicBool>,
    layout: siphon::memory::RingSlabLayout,
}

impl RingSlab {
    /// Reserves one contiguous VMM range for `ring_count` sliding rings of `slots` positions
    /// in `format` (`Bf16`, `Fp8`, or `Nvfp4`).
    pub fn reserve(
        pool: &PagePool,
        ring_count: usize,
        slots: usize,
        format: KvFormat,
    ) -> anyhow::Result<Self> {
        ensure!(ring_count > 0, "a ring slab needs at least one ring");
        ensure!(slots > 0, "a ring needs at least one slot");
        let (_, row_bytes) = concrete_row_layout(
            format,
            "sliding caches take a concrete format (BF16, FP8, NVFP4 or NVFP4-G32)",
        )?;
        let buffer_bytes = slots * row_bytes;
        let layout =
            siphon::memory::RingSlabLayout::new(ring_count, buffer_bytes, pool.page_bytes());
        let pooled = Pooled::reserve(pool, layout.total_bytes)?;
        Ok(Self {
            pooled,
            mapped: Arc::new(AtomicBool::new(false)),
            layout,
        })
    }

    /// Device pointers `(keys, values)` for sliding ring `index` inside this slab.
    #[must_use]
    pub fn ring_ptrs(&self, index: usize) -> (u64, u64) {
        let (k, v) = self.layout.ring_offsets(index);
        (self.pooled.ptr() + k as u64, self.pooled.ptr() + v as u64)
    }

    /// Shared flag reflecting whether the slab's pages are currently mapped.
    #[must_use]
    pub fn mapped_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.mapped)
    }

    /// Whether every ring in the slab is currently backed by pages.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        self.pooled.mapped_bytes() >= self.layout.total_bytes
    }

    /// Pages more that [`Self::map`] or [`Self::map_uninit`] would take from the pool.
    #[must_use]
    pub fn pages_needed(&self) -> usize {
        self.pooled.pages_to(self.layout.total_bytes)
    }

    /// Total pages the slab takes when mapped.
    #[must_use]
    pub fn pages_total(&self) -> usize {
        self.layout.pages
    }

    /// Pages currently held by this slab.
    #[must_use]
    pub fn held_pages(&self) -> usize {
        self.pooled.pages().len()
    }

    /// The backing page pool shared by the slab's rings.
    #[must_use]
    pub fn pool(&self) -> &PagePool {
        self.pooled.pool()
    }

    /// Live byte span of all packed rings (`ring_count * 2 * buffer_bytes`).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layout.ring_count * self.layout.ring_stride
    }

    /// Maps the whole slab in one `cuMemSetAccess` and zeroes it in one `cuMemsetD8Async`.
    pub fn map(&mut self, stream: &CudaStream) -> anyhow::Result<()> {
        self.pooled.map_to(self.layout.total_bytes, stream)?;
        self.mapped.store(true, Ordering::Release);
        Ok(())
    }

    /// Maps the whole slab in one `cuMemSetAccess` without zeroing (for callers that
    /// immediately overwrite every byte with `copy_to`).
    pub fn map_uninit(&mut self) -> anyhow::Result<()> {
        self.pooled.map_to_uninit(self.layout.total_bytes)?;
        self.mapped.store(true, Ordering::Release);
        Ok(())
    }

    /// Returns every page of the slab to the pool in one contiguous `cuMemUnmap`.
    pub fn unmap(&mut self) -> anyhow::Result<()> {
        self.pooled.unmap_from(0)?;
        self.mapped.store(false, Ordering::Release);
        Ok(())
    }

    /// Zeroes every mapped byte of the slab in one async memset.
    pub fn zero(&self, stream: &CudaStream) -> anyhow::Result<()> {
        self.pooled.zero_mapped(stream)
    }

    /// Copies all packed rings into `dst` in one async device-to-device transfer.
    pub fn copy_to(&self, dst: &mut Self, stream: &CudaStream) -> anyhow::Result<()> {
        ensure!(self.layout == dst.layout, "ring slab layouts differ");
        ensure!(
            self.is_mapped() && dst.is_mapped(),
            "ring slabs must be mapped before copying"
        );
        let bytes = self.bytes();
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: both slabs are mapped for at least `bytes` and live across the copy.
        unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                dst.pooled.ptr(),
                self.pooled.ptr(),
                bytes,
                stream.cu_stream(),
            )
        }
        .result()
        .context("copying sliding ring slab")?;
        Ok(())
    }

    /// Unmaps this slab and returns its physical pages so another slab can map them via
    /// [`Self::map_shared_pages`].
    pub fn take_pages(&mut self) -> anyhow::Result<Vec<Arc<Page>>> {
        let pages = self.pooled.pages().to_vec();
        self.unmap()?;
        Ok(pages)
    }

    /// Replaces any mapped pages in this slab with `pages` in one `cuMemSetAccess`.
    pub fn map_shared_pages(&mut self, pages: &[Arc<Page>]) -> anyhow::Result<()> {
        self.unmap()?;
        if !pages.is_empty() {
            self.pooled.map_shared(pages)?;
            self.mapped.store(self.is_mapped(), Ordering::Release);
        }
        Ok(())
    }
}

/// How a [`KvCache`]'s device memory is owned.
#[derive(Debug)]
enum KvBacking {
    /// Ordinary `CudaSlice` allocations owned by `data`.
    Owned,
    /// Per-cache VMM reservations owned directly by this `KvCache`.
    Pooled(Vec<Pooled>),
    /// Contiguous VMM slab owned externally by a [`RingSlab`] (dropped after the cache).
    Slab(Arc<AtomicBool>),
}

/// One layer's keys and values.
///
/// The keys and values are buffers of shape `[slots, 8, 128]`. A sliding cache is a ring:
/// position `p` lives in slot `p % slots`. A global cache stores position `p` in slot `p` and
/// holds positions below its capacity. The layout matches MLX's `RotatingKVCache` and
/// `KVCache` fed one token at a time.
///
/// The cache does not count its tokens: append and attention take the position, and a
/// cache at position `p` holds the tokens at positions below `p`.
#[derive(Debug)]
pub struct KvCache {
    /// The buffers. With `Pooled` or `Slab`, their addresses come from VMM reservations,
    /// which own the memory, and dropping the cache leaks them.
    pub(super) data: ManuallyDrop<KvData>,
    pub(super) slots: usize,
    pub(super) window: Option<usize>,
    backing: KvBacking,
}

impl Drop for KvCache {
    fn drop(&mut self) {
        // SAFETY: `data` is not used again.
        let data = unsafe { ManuallyDrop::take(&mut self.data) };
        if matches!(self.backing, KvBacking::Owned) {
            return;
        }
        // The VMM reservation owns the addresses; it unmaps and frees them after this.
        match data {
            KvData::Bf16 { keys, values } => {
                let _ = (keys.leak(), values.leak());
            }
            KvData::Fp8 { keys, values }
            | KvData::Nvfp4 { keys, values }
            | KvData::Nvfp4G32 { keys, values } => {
                let _ = (keys.leak(), values.leak());
            }
        }
    }
}

impl KvCache {
    /// A BF16 ring of `window` slots for a sliding-window layer, which sees the last `window`
    /// keys.
    pub fn sliding(stream: &Arc<CudaStream>, window: usize) -> anyhow::Result<Self> {
        Self::sliding_ring(stream, window, window)
    }

    /// [`KvCache::sliding`] with a ring of `slots`, at least `window`. The kernels find each
    /// key by its distance modulo `slots` and still see only the last `window` keys.
    pub fn sliding_ring(
        stream: &Arc<CudaStream>,
        window: usize,
        slots: usize,
    ) -> anyhow::Result<Self> {
        Self::sliding_ring_with_format(stream, window, slots, KvFormat::Bf16)
    }

    /// [`KvCache::sliding_ring`] storing `format` (`Bf16`, `Fp8` or `Nvfp4`) elements.
    pub fn sliding_ring_with_format(
        stream: &Arc<CudaStream>,
        window: usize,
        slots: usize,
        format: KvFormat,
    ) -> anyhow::Result<Self> {
        ensure!(
            slots >= window,
            "a ring of {slots} slots cannot hold a window of {window}"
        );
        Self::new(stream, slots, Some(window), format)
    }

    /// A BF16 cache of `capacity` slots for a global layer, which sees every earlier key.
    pub fn global(stream: &Arc<CudaStream>, capacity: usize) -> anyhow::Result<Self> {
        Self::global_with_format(stream, capacity, KvFormat::Bf16)
    }

    /// [`KvCache::global`] storing `format` elements.
    pub fn global_with_format(
        stream: &Arc<CudaStream>,
        capacity: usize,
        format: KvFormat,
    ) -> anyhow::Result<Self> {
        Self::new(stream, capacity, None, format)
    }

    /// [`KvCache::global_with_format`] at addresses reserved for `capacity` positions,
    /// backed by pages of `pool` only as [`KvCache::map`] asks.
    pub fn global_pooled(
        stream: &Arc<CudaStream>,
        capacity: usize,
        format: KvFormat,
        pool: &PagePool,
    ) -> anyhow::Result<Self> {
        Self::new_pooled(stream, capacity, None, format, pool)
    }

    /// A pooled cache of `capacity` slots. A ring whose key buffer is not a whole number
    /// of pages keeps its keys and values in one reservation, so that an FP8 ring of 1 MiB
    /// buffers or an NVFP4 ring of 576 KiB buffers takes one 2 MiB page, not two.
    fn new_pooled(
        stream: &Arc<CudaStream>,
        capacity: usize,
        window: Option<usize>,
        format: KvFormat,
        pool: &PagePool,
    ) -> anyhow::Result<Self> {
        ensure!(capacity > 0, "a KV cache needs at least one slot");
        u32::try_from(capacity).context("too many KV cache slots")?;
        let (_, row_bytes) = concrete_row_layout(
            format,
            "each cache takes a concrete format (BF16, FP8, NVFP4 or NVFP4-G32)",
        )?;
        let bytes = capacity * row_bytes;
        let packed = window.is_some() && !bytes.is_multiple_of(pool.page_bytes());
        let (pooled, keys, values) = if packed {
            let both = Pooled::reserve(pool, 2 * bytes)?;
            let (keys, values) = (both.ptr(), both.ptr() + bytes as u64);
            (vec![both], keys, values)
        } else {
            let keys = Pooled::reserve(pool, bytes)?;
            let values = Pooled::reserve(pool, bytes)?;
            let ptrs = (keys.ptr(), values.ptr());
            (vec![keys, values], ptrs.0, ptrs.1)
        };
        // SAFETY: each address starts `capacity` slots of a reservation that lives as long
        // as the cache; `Drop` leaks the slices, so cudarc never frees them. Kernels touch
        // only positions below `mapped`, which `map` backs first.
        let data = unsafe { KvData::from_ptrs(stream, format, keys, values, capacity)? };
        Ok(Self {
            data: ManuallyDrop::new(data),
            slots: capacity,
            window,
            backing: KvBacking::Pooled(pooled),
        })
    }

    /// A pooled sliding ring whose keys and values sit at slot `index` inside a shared
    /// [`RingSlab`]. The caller must ensure `slab` outlives this `KvCache`.
    pub fn sliding_in_slab(
        stream: &Arc<CudaStream>,
        window: usize,
        slots: usize,
        format: KvFormat,
        slab: &RingSlab,
        index: usize,
    ) -> anyhow::Result<Self> {
        ensure!(
            slots >= window,
            "a ring of {slots} slots cannot hold a window of {window}"
        );
        concrete_row_layout(
            format,
            "sliding caches take a concrete format (BF16, FP8, NVFP4 or NVFP4-G32)",
        )?;
        u32::try_from(slots).context("too many KV cache slots")?;
        let (keys, values) = slab.ring_ptrs(index);
        // SAFETY: `keys` and `values` point into `slab`'s reservation, which outlives this
        // cache; `Drop` leaks the slices so cudarc never frees them.
        let data = unsafe { KvData::from_ptrs(stream, format, keys, values, slots)? };
        Ok(Self {
            data: ManuallyDrop::new(data),
            slots,
            window: Some(window),
            backing: KvBacking::Slab(slab.mapped_flag()),
        })
    }

    /// [`KvCache::sliding_ring`] at addresses reserved for the ring, backed by pages of
    /// `pool` only while [`KvCache::map`] keeps it mapped: a slot without a sequence holds
    /// none. A ring maps whole or not at all. Storing `format` (`Bf16`, `Fp8` or `Nvfp4`)
    /// elements: an FP8 or NVFP4 ring's keys and values share pages, with one reservation
    /// holding the keys, then the values.
    pub fn sliding_pooled_with_format(
        stream: &Arc<CudaStream>,
        window: usize,
        slots: usize,
        format: KvFormat,
        pool: &PagePool,
    ) -> anyhow::Result<Self> {
        ensure!(
            slots >= window,
            "a ring of {slots} slots cannot hold a window of {window}"
        );
        concrete_row_layout(format, "sliding caches are BF16, FP8, NVFP4 or NVFP4-G32")?;
        Self::new_pooled(stream, slots, Some(window), format, pool)
    }

    /// Bytes of each reservation that back the positions below `positions`: of a packed
    /// ring's one reservation, both buffers whole, since its values follow its keys.
    fn pooled_bytes(&self, positions: usize) -> usize {
        let bytes = positions.min(self.slots) * self.row_bytes();
        match &self.backing {
            KvBacking::Pooled(p) if p.len() == 1 && bytes > 0 => 2 * self.slots * self.row_bytes(),
            _ => bytes,
        }
    }

    /// Whether the cache's memory comes from a page pool (directly or via a [`RingSlab`]).
    #[must_use]
    pub fn is_pooled(&self) -> bool {
        !matches!(self.backing, KvBacking::Owned)
    }

    /// Positions whose memory is backed: every slot unless pooled.
    #[must_use]
    pub fn mapped(&self) -> usize {
        match &self.backing {
            KvBacking::Pooled(p) => match p.as_slice() {
                [both] if both.mapped_bytes() >= self.pooled_bytes(self.slots) => self.slots,
                [_] => 0,
                [keys, ..] => (keys.mapped_bytes() / self.row_bytes()).min(self.slots),
                [] => self.slots,
            },
            KvBacking::Slab(mapped) => {
                if mapped.load(Ordering::Acquire) {
                    self.slots
                } else {
                    0
                }
            }
            KvBacking::Owned => self.slots,
        }
    }

    /// Pages more that [`KvCache::map`] of `positions` would take from the pool.
    #[must_use]
    pub fn pages_to(&self, positions: usize) -> usize {
        let bytes = self.pooled_bytes(positions);
        match &self.backing {
            KvBacking::Pooled(p) => p.iter().map(|b| b.pages_to(bytes)).sum(),
            KvBacking::Owned | KvBacking::Slab(_) => 0,
        }
    }

    /// Backs the positions below `positions` (at most the capacity) with pages, zeroed on
    /// `stream`. Does nothing for a cache that is not directly pooled.
    pub fn map(&mut self, positions: usize, stream: &CudaStream) -> anyhow::Result<()> {
        let bytes = self.pooled_bytes(positions);
        if let KvBacking::Pooled(pooled) = &mut self.backing {
            let more: usize = pooled.iter().map(|b| b.pages_to(bytes)).sum();
            let free = pooled[0].pool().free_pages();
            ensure!(
                more <= free,
                "the KV pool is out of pages: {more} more needed for {positions} positions, \
                 {free} free"
            );
            for b in pooled {
                b.map_to(bytes, stream)?;
            }
        }
        Ok(())
    }

    /// Returns the pages past the first `positions` to the pool. Queued work must not
    /// touch those positions any more. Does nothing for a cache that is not directly pooled.
    pub fn unmap_from(&mut self, positions: usize) -> anyhow::Result<()> {
        let bytes = self.pooled_bytes(positions);
        if let KvBacking::Pooled(pooled) = &mut self.backing {
            for b in pooled {
                b.unmap_from(bytes)?;
            }
        }
        Ok(())
    }

    /// The directly pooled reservations: the keys' and the values', or a packed ring's one.
    #[must_use]
    pub fn pooled(&self) -> Option<&[Pooled]> {
        match &self.backing {
            KvBacking::Pooled(p) => Some(p.as_slice()),
            KvBacking::Owned | KvBacking::Slab(_) => None,
        }
    }

    /// The directly pooled reservations, to map shared pages into.
    pub fn pooled_mut(&mut self) -> Option<&mut [Pooled]> {
        match &mut self.backing {
            KvBacking::Pooled(p) => Some(p.as_mut_slice()),
            KvBacking::Owned | KvBacking::Slab(_) => None,
        }
    }

    /// Pages of the pool that the cache takes while it holds the positions below
    /// `positions`, 0 unless directly pooled.
    #[must_use]
    pub fn pages_for(&self, positions: usize) -> usize {
        let bytes = self.pooled_bytes(positions);
        match &self.backing {
            KvBacking::Pooled(p) => p
                .iter()
                .map(|b| bytes.min(b.reserved_bytes()).div_ceil(b.page_bytes()))
                .sum(),
            KvBacking::Owned | KvBacking::Slab(_) => 0,
        }
    }

    fn new(
        stream: &Arc<CudaStream>,
        slots: usize,
        window: Option<usize>,
        format: KvFormat,
    ) -> anyhow::Result<Self> {
        ensure!(slots > 0, "a KV cache needs at least one slot");
        u32::try_from(slots).context("too many KV cache slots")?;
        if window.is_some() {
            concrete_row_layout(format, "sliding caches are BF16, FP8, NVFP4 or NVFP4-G32")?;
        }
        let (row_len, _) = concrete_row_layout(
            format,
            "each cache takes a concrete format (BF16, FP8, NVFP4 or NVFP4-G32)",
        )?;
        let len = slots * row_len;
        let data = match format {
            KvFormat::Bf16 => KvData::Bf16 {
                keys: stream.alloc_zeros(len)?,
                values: stream.alloc_zeros(len)?,
            },
            KvFormat::Fp8 => KvData::Fp8 {
                keys: stream.alloc_zeros(len)?,
                values: stream.alloc_zeros(len)?,
            },
            KvFormat::Nvfp4 => KvData::Nvfp4 {
                keys: stream.alloc_zeros(len)?,
                values: stream.alloc_zeros(len)?,
            },
            KvFormat::Nvfp4G32 => KvData::Nvfp4G32 {
                keys: stream.alloc_zeros(len)?,
                values: stream.alloc_zeros(len)?,
            },
            KvFormat::Mixed | KvFormat::Nvfp4All | KvFormat::Nvfp4G32All => {
                unreachable!("validated above")
            }
        };
        Ok(Self {
            data: ManuallyDrop::new(data),
            slots,
            window,
            backing: KvBacking::Owned,
        })
    }

    /// Whether the token at `position` fits: always for a sliding cache, below the capacity
    /// for a global one.
    #[must_use]
    pub fn holds(&self, position: usize) -> bool {
        self.window.is_some() || position < self.slots
    }

    /// Allocated cache slots. A sliding cache reuses the slots in a ring.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// For a sliding cache: the device address and length in bytes of its key and value
    /// buffers, and the bytes of one slot of each. Position `p < slots` lives in slot `p`,
    /// so the first `min(p, slots)` slots hold every key and value at position `p`.
    #[must_use]
    pub fn ring_buffers(&self, stream: &CudaStream) -> Option<([(u64, usize); 2], usize)> {
        self.window?;
        let (keys, values) = match &*self.data {
            KvData::Bf16 { keys, values } => {
                (keys.device_ptr(stream).0, values.device_ptr(stream).0)
            }
            KvData::Fp8 { keys, values }
            | KvData::Nvfp4 { keys, values }
            | KvData::Nvfp4G32 { keys, values } => {
                (keys.device_ptr(stream).0, values.device_ptr(stream).0)
            }
        };
        let row_bytes = self.row_bytes();
        let bytes = self.slots * row_bytes;
        Some(([(keys, bytes), (values, bytes)], row_bytes))
    }

    /// The sliding window, or `None` for a global layer.
    #[must_use]
    pub fn window(&self) -> Option<usize> {
        self.window
    }

    /// The concrete format stored by this cache.
    #[must_use]
    pub fn format(&self) -> KvFormat {
        match *self.data {
            KvData::Bf16 { .. } => KvFormat::Bf16,
            KvData::Fp8 { .. } => KvFormat::Fp8,
            KvData::Nvfp4 { .. } => KvFormat::Nvfp4,
            KvData::Nvfp4G32 { .. } => KvFormat::Nvfp4G32,
        }
    }

    /// Bytes of one slot in each of the key and value buffers.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        match *self.data {
            KvData::Bf16 { .. } => KV_ROW * size_of::<bf16>(),
            KvData::Fp8 { .. } => KV_ROW,
            KvData::Nvfp4 { .. } => FP4_ROW,
            KvData::Nvfp4G32 { .. } => FP4_G32_ROW,
        }
    }

    /// Elements of one slot in each of the key and value buffers: 1,024 values, or for
    /// NVFP4 [`FP4_ROW`] / [`FP4_G32_ROW`] bytes.
    #[must_use]
    pub fn row_len(&self) -> usize {
        match *self.data {
            KvData::Nvfp4 { .. } => FP4_ROW,
            KvData::Nvfp4G32 { .. } => FP4_G32_ROW,
            _ => KV_ROW,
        }
    }

    /// The key and value buffers in their stored format.
    #[must_use]
    pub fn data(&self) -> &KvData {
        &self.data
    }

    /// The key and value buffers, for copying a saved cache back.
    pub fn data_mut(&mut self) -> &mut KvData {
        &mut self.data
    }

    /// Zeroes every slot, of a pooled cache every mapped one: it keeps its pages, which
    /// the next sequence then needs not map again ([`KvCache::unmap_from`] returns them).
    pub fn clear(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        let len = self.mapped() * self.row_len();
        match &mut *self.data {
            KvData::Bf16 { keys, values } => {
                stream.memset_zeros(&mut keys.slice_mut(..len))?;
                stream.memset_zeros(&mut values.slice_mut(..len))?;
            }
            KvData::Fp8 { keys, values }
            | KvData::Nvfp4 { keys, values }
            | KvData::Nvfp4G32 { keys, values } => {
                stream.memset_zeros(&mut keys.slice_mut(..len))?;
                stream.memset_zeros(&mut values.slice_mut(..len))?;
            }
        }
        Ok(())
    }
}
