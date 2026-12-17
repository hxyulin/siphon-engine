//! GPU-resident (`DtoD` async) + pinned host-RAM (`HostMapped` async DMA) LRU prefix cache for
//! Qwen 4 MoE (`GDN` recurrent/conv states, `PLE` conv history, `QSA` KV + compressed indexer
//! caches, `rope_delta`, and optional bundled `MTP` state).
//!
//! Snapshots pack all state buffers into a single contiguous byte slab (`PrefixSlab::Device` when
//! free VRAM allows for ~1.5 TB/s sub-millisecond capture/restore, or `PrefixSlab::PinnedHost`
//! when VRAM is tight for full-rate PCIe async DMA with zero pageable-memory bounce stalls).

use std::time::{Duration, Instant};

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr as _};
use siphon::{
    StateRecoverability,
    prefix_hash::{PrefixHashes, longest_recoverable_prefix, prefix_hash},
};

use crate::gpu::HostMapped;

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
    pub(super) key_hash: u64,
    pub(super) raw_tokens: Vec<u32>,
    pub(super) pos: usize,
    pub(super) rope_delta: i32,
    pub(super) ple_hist_host: [i64; 2],
    pub(super) mtp_pos: Option<usize>,
    pub(super) dflash2_regions: usize,
    pub(super) regions: Vec<SlabRegion>,
    pub(super) slab: PrefixSlab,
    pub(super) byte_size: usize,
    pub(super) last_used: Instant,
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
        let key_hash = prefix_hash(&key);
        Self {
            key,
            key_hash,
            raw_tokens,
            pos,
            rope_delta,
            ple_hist_host,
            mtp_pos,
            dflash2_regions,
            regions,
            slab,
            byte_size: bytes,
            last_used: Instant::now(),
        }
    }
}

/// Bounded LRU cache of Qwen 4 prompt prefix snapshots (GPU-resident fast path + pinned host).
#[derive(Debug)]
pub(super) struct Qwen4PrefixCache {
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    used_bytes: usize,
    entries: Vec<Qwen4PrefixSnapshot>,
}

impl Qwen4PrefixCache {
    /// Joint prefix recoverability for Qwen 4 MoE (`QSA KV = Truncatable` ∩
    /// `GDN recurrent / PLE+GDN conv = SnapshotOnly` => `SnapshotOnly`).
    pub(super) const RECOVERABILITY: StateRecoverability =
        StateRecoverability::Truncatable.intersect(StateRecoverability::SnapshotOnly);

    pub(super) fn new(max_entries: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            max_entries,
            max_bytes,
            ttl,
            used_bytes: 0,
            entries: Vec::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Drops all GPU-backed (`PrefixSlab::Device`) entries to reclaim VRAM before allocating a
    /// new large snapshot. Returns the number of bytes reclaimed.
    pub(super) fn evict_device_entries(&mut self) -> usize {
        let mut freed = 0usize;
        self.entries.retain(|e| {
            if e.slab.is_device() {
                freed += e.byte_size;
                false
            } else {
                true
            }
        });
        self.used_bytes = self.used_bytes.saturating_sub(freed);
        freed
    }

    /// Returns `true` if `byte_size` fits inside the cache's total budget.
    pub(super) const fn can_fit(&self, byte_size: usize) -> bool {
        self.max_entries > 0 && byte_size > 0 && byte_size <= self.max_bytes
    }

    fn evict_expired(&mut self, now: Instant) {
        if self.ttl.is_zero() {
            return;
        }
        let ttl = self.ttl;
        let mut freed = 0usize;
        self.entries.retain(|e| {
            if now.saturating_duration_since(e.last_used) > ttl {
                freed += e.byte_size;
                false
            } else {
                true
            }
        });
        self.used_bytes = self.used_bytes.saturating_sub(freed);
    }

    /// Returns the index of the longest unexpired cached prefix matching `key[..len]` with
    /// `0 < len <= max_prefix_len`, governed by [`Self::RECOVERABILITY`] and touching its LRU
    /// timestamp.
    pub(super) fn find_longest(&mut self, key: &[u32], max_prefix_len: usize) -> Option<usize> {
        if self.max_entries == 0 || max_prefix_len == 0 || key.is_empty() {
            return None;
        }
        let now = Instant::now();
        self.evict_expired(now);
        // `longest_recoverable_prefix` enforces `recovered < prompt.len()`, so slice `key` to
        // `min(key.len(), max_prefix_len + 1)` when `max_prefix_len < key.len()`.
        let probe_len = key.len().min(max_prefix_len.saturating_add(1));
        let probe = &key[..probe_len];
        let chunk = 256;
        let hashes = PrefixHashes::new(probe, chunk, probe.len() / chunk);
        let plan = longest_recoverable_prefix(
            probe,
            &hashes,
            &self.entries,
            Self::RECOVERABILITY,
            1,
            |e| if e.key.len() == e.pos { &e.key } else { &[] },
            |e| e.key_hash,
        )?;
        let best_idx = plan.entry_index;
        self.entries[best_idx].last_used = now;
        Some(best_idx)
    }

    pub(super) fn get(&self, idx: usize) -> &Qwen4PrefixSnapshot {
        &self.entries[idx]
    }

    /// Inserts a snapshot, replacing any duplicate key and evicting least-recently-used entries
    /// to respect both `max_entries` and `max_bytes`.
    pub(super) fn insert(&mut self, snap: Qwen4PrefixSnapshot) {
        if !self.can_fit(snap.byte_size) {
            return;
        }
        let now = Instant::now();
        self.evict_expired(now);
        if let Some(pos) = self.entries.iter().position(|e| e.key == snap.key) {
            let old = self.entries.swap_remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        }
        while self.entries.len() >= self.max_entries
            || self.used_bytes + snap.byte_size > self.max_bytes
        {
            let Some((oldest_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(oldest_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.byte_size);
        }
        self.used_bytes += snap.byte_size;
        self.entries.push(snap);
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
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.find_longest(&[9, 9, 9, 10], 3).is_some());
    }

    #[test]
    fn byte_budget_evicts_old_entries() {
        let mut cache = Qwen4PrefixCache::new(8, 256, Duration::from_secs(60));
        cache.insert(dummy_snap(&[1, 2], 128));
        cache.insert(dummy_snap(&[3, 4], 128));
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.find_longest(&[3, 4, 5], 2).is_some());
        assert!(cache.find_longest(&[1, 2, 5], 2).is_none());
    }
}
