//! GPU-resident (`DtoD` async) + pinned host-RAM (`HostMapped` async DMA) LRU prefix cache for
//! Qwen 4 MoE (`GDN` recurrent/conv states, `PLE` conv history, `QSA` KV + compressed indexer
//! caches, `rope_delta`, and optional bundled `MTP` state).
//!
//! Snapshots pack all state buffers into a single contiguous byte slab (`PrefixSlab::Device` when
//! free VRAM allows for ~1.5 TB/s sub-millisecond capture/restore, or `PrefixSlab::PinnedHost`
//! when VRAM is tight for full-rate PCIe async DMA with zero pageable-memory bounce stalls).

use std::time::Duration;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use siphon::StateRecoverability;

use crate::{
    gpu::HostMapped,
    kv_pool::{PrefixSnapshot, PrefixSnapshotLru},
};

/// Byte span of one state buffer inside a [`PrefixSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlabRegion {
    pub(super) offset: usize,
    pub(super) bytes: usize,
}

/// Contiguous backing storage for one Qwen 4 prefix snapshot.
#[derive(Debug)]
pub(super) enum PrefixSlab {
    /// GPU VRAM slab (`cuMemcpyAsync` DtoD at full HBM/GDDR bandwidth, sub-ms capture & restore).
    Device(CudaSlice<u8>),
    /// Page-locked UVA host slab (`cuMemcpyAsync` DMA at full PCIe bandwidth, 0 VRAM).
    PinnedHost(HostMapped<u8>),
    /// Pure CPU sentinel for unit tests without a CUDA context.
    #[cfg(test)]
    TestHost,
}

impl PrefixSlab {
    pub(super) const fn is_device(&self) -> bool {
        matches!(self, Self::Device(_))
    }

    pub(super) fn device_ptr(&self, stream: &CudaStream) -> u64 {
        match self {
            Self::Device(s) => s.device_ptr(stream).0,
            Self::PinnedHost(h) => h.slice().device_ptr(stream).0,
            #[cfg(test)]
            Self::TestHost => 0,
        }
    }
}

/// Complete contiguous-slab snapshot of one Qwen 4 slot at prompt position `pos`.
#[derive(Debug)]
pub(super) struct Qwen4PrefixSnapshot {
    pub(super) key: Vec<u32>,
    pub(super) raw_tokens: Vec<u32>,
    pub(super) pos: usize,
    pub(super) rope_delta: i32,
    pub(super) ple_hist_host: [i64; 2],
    pub(super) mtp_pos: Option<usize>,
    pub(super) dflash2_regions: usize,
    pub(super) regions: Vec<SlabRegion>,
    pub(super) slab: PrefixSlab,
    pub(super) byte_size: usize,
}

impl PrefixSnapshot for Qwen4PrefixSnapshot {
    fn key(&self) -> &[u32] {
        &self.key
    }

    fn byte_size(&self) -> usize {
        self.byte_size
    }

    fn is_valid(&self) -> bool {
        !self.key.is_empty() && self.key.len() == self.pos
    }
}

impl Qwen4PrefixSnapshot {
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs a complete Qwen 4 slab snapshot with metadata and byte accounting"
    )]
    pub(super) fn new(
        key: Vec<u32>,
        raw_tokens: Vec<u32>,
        pos: usize,
        rope_delta: i32,
        ple_hist_host: [i64; 2],
        mtp_pos: Option<usize>,
        dflash2_regions: usize,
        regions: Vec<SlabRegion>,
        slab: PrefixSlab,
        slab_bytes: usize,
    ) -> Self {
        let bytes = slab_bytes + (key.len() + raw_tokens.len()) * std::mem::size_of::<u32>();
        Self {
            key,
            raw_tokens,
            pos,
            rope_delta,
            ple_hist_host,
            mtp_pos,
            dflash2_regions,
            regions,
            slab,
            byte_size: bytes,
        }
    }
}

/// Bounded LRU cache of Qwen 4 prompt prefix snapshots (GPU-resident fast path + pinned host),
/// backed by the shared [`PrefixSnapshotLru`].
#[derive(Debug)]
pub(super) struct Qwen4PrefixCache {
    lru: PrefixSnapshotLru<Qwen4PrefixSnapshot>,
}

impl Qwen4PrefixCache {
    /// Joint prefix recoverability for Qwen 4 MoE (`QSA KV = Truncatable` ∩
    /// `GDN recurrent / PLE+GDN conv = SnapshotOnly` => `SnapshotOnly`).
    pub(super) const RECOVERABILITY: StateRecoverability =
        StateRecoverability::Truncatable.intersect(StateRecoverability::SnapshotOnly);

    pub(super) fn new(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            lru: PrefixSnapshotLru::new(max_entries, max_bytes, ttl, Self::RECOVERABILITY),
        }
    }

    pub(super) fn clear(&mut self) {
        self.lru.clear();
    }

    /// Drops all GPU-backed (`PrefixSlab::Device`) entries to reclaim VRAM before allocating a
    /// new large snapshot. Returns the number of bytes reclaimed.
    pub(super) fn evict_device_entries(&mut self) -> usize {
        self.lru.retain(|e| !e.slab.is_device())
    }

    /// Returns the index of the longest unexpired cached prefix matching `key[..len]` with
    /// `0 < len <= max_prefix_len`, governed by [`Self::RECOVERABILITY`] and touching its LRU
    /// timestamp.
    pub(super) fn find_longest(&mut self, key: &[u32], max_prefix_len: usize) -> Option<usize> {
        self.lru.find_longest(key, max_prefix_len)
    }

    pub(super) fn get(&self, idx: usize) -> &Qwen4PrefixSnapshot {
        self.lru.get(idx)
    }

    /// Inserts a snapshot, replacing any duplicate key and evicting least-recently-used entries
    /// to respect both `max_entries` and `max_bytes`.
    pub(super) fn insert(&mut self, snap: Qwen4PrefixSnapshot) {
        self.lru.insert(snap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(key: &[u32], pad_bytes: usize) -> Qwen4PrefixSnapshot {
        Qwen4PrefixSnapshot::new(
            key.to_vec(),
            key.to_vec(),
            key.len(),
            0,
            [0, 0],
            None,
            0,
            vec![SlabRegion {
                offset: 0,
                bytes: pad_bytes,
            }],
            PrefixSlab::TestHost,
            pad_bytes,
        )
    }

    #[test]
    fn longest_match_and_lru_eviction() {
        let mut cache = Qwen4PrefixCache::new(2, 4096, Duration::from_secs(60));
        cache.insert(dummy_snap(&[1, 2, 3], 64));
        cache.insert(dummy_snap(&[1, 2, 3, 4, 5], 64));

        // Longest prefix strictly below prompt length 6 is 5.
        let hit = cache.find_longest(&[1, 2, 3, 4, 5, 6], 5).unwrap();
        assert_eq!(cache.get(hit).pos, 5);
        // When capped to 4, falls back to the 3-token prefix.
        let hit2 = cache.find_longest(&[1, 2, 3, 4, 5, 6], 4).unwrap();
        assert_eq!(cache.get(hit2).pos, 3);

        // Inserting a third entry evicts the least-recently-used entry (the 5-token one was
        // touched before the 3-token one).
        cache.insert(dummy_snap(&[9, 9, 9], 64));
        assert_eq!(cache.lru.len(), 2);
        assert!(cache.find_longest(&[9, 9, 9, 10], 3).is_some());
    }

    #[test]
    fn byte_budget_evicts_old_entries() {
        let mut cache = Qwen4PrefixCache::new(8, 256, Duration::from_secs(60));
        cache.insert(dummy_snap(&[1, 2], 128));
        cache.insert(dummy_snap(&[3, 4], 128));
        assert_eq!(cache.lru.len(), 1);
        assert!(cache.find_longest(&[3, 4, 5], 2).is_some());
        assert!(cache.find_longest(&[1, 2, 5], 2).is_none());
    }
}
