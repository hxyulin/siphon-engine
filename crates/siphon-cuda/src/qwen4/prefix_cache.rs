//! Host-RAM LRU prefix cache for Qwen 4 MoE (`GDN` recurrent/conv states, `PLE` conv history,
//! `QSA` KV + compressed indexer caches, `rope_delta`, and optional bundled `MTP` state).
//!
//! Snapshots live entirely in host RAM (0 bytes of GPU VRAM), keyed by the request's cache key
//! (token IDs with visual placeholder runs replaced by SHA-256 image/video hash IDs). Restoring
//! a snapshot skips both vision encoding and LLM prefill for the cached prefix.

use std::time::{Duration, Instant};

use half::bf16;
use siphon::{
    StateRecoverability,
    prefix_hash::{PrefixHashes, longest_recoverable_prefix, prefix_hash},
};

/// Snapshot of one Gated DeltaNet recurrent state matrix in host RAM.
#[derive(Debug)]
pub(super) enum GdnRecSnapshot {
    F32(Vec<f32>),
    U16(Vec<u16>),
    Fp8(Vec<u8>),
}

impl GdnRecSnapshot {
    fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * std::mem::size_of::<f32>(),
            Self::U16(v) => v.len() * std::mem::size_of::<u16>(),
            Self::Fp8(v) => v.len(),
        }
    }
}

/// Snapshot of one QSA layer's KV cache prefix `[0..pos]` in host RAM.
#[derive(Debug)]
pub(super) enum QsaKvSnapshot {
    Bf16 {
        k: Vec<bf16>,
        v: Vec<bf16>,
    },
    Quant {
        k_q: Vec<u8>,
        k_s: Vec<bf16>,
        v_q: Vec<u8>,
        v_s: Vec<bf16>,
    },
}

impl QsaKvSnapshot {
    fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { k, v } => (k.len() + v.len()) * std::mem::size_of::<bf16>(),
            Self::Quant { k_q, k_s, v_q, v_s } => {
                k_q.len() + v_q.len() + (k_s.len() + v_s.len()) * std::mem::size_of::<bf16>()
            }
        }
    }
}

/// Snapshot of one QSA layer's compressed indexer keys (`BF16` or packed 8-group `FP8`).
#[derive(Debug)]
pub(super) enum QsaKCompSnapshot {
    Bf16(Vec<bf16>),
    Fp8(Vec<u8>),
}

impl QsaKCompSnapshot {
    fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len() * std::mem::size_of::<bf16>(),
            Self::Fp8(v) => v.len(),
        }
    }
}

/// Snapshot of one QSA layer's KV cache + compressed indexer keys + tail buffer.
#[derive(Debug)]
pub(super) struct QsaStateSnapshot {
    pub(super) idx_tail: Vec<bf16>,
    pub(super) k_comp: QsaKCompSnapshot,
    pub(super) kv: QsaKvSnapshot,
}

impl QsaStateSnapshot {
    fn byte_len(&self) -> usize {
        self.idx_tail.len() * std::mem::size_of::<bf16>()
            + self.k_comp.byte_len()
            + self.kv.byte_len()
    }
}

/// Snapshot of bundled MTP state synchronized with a cached prompt prefix.
#[derive(Debug)]
pub(super) struct MtpPrefixSnapshot {
    pub(super) pos: usize,
    pub(super) state: QsaStateSnapshot,
    pub(super) last_target_hyper: Vec<bf16>,
}

impl MtpPrefixSnapshot {
    fn byte_len(&self) -> usize {
        self.state.byte_len() + self.last_target_hyper.len() * std::mem::size_of::<bf16>()
    }
}

/// Complete host-RAM snapshot of one Qwen 4 slot at prompt position `pos`.
#[derive(Debug)]
pub(super) struct Qwen4PrefixSnapshot {
    pub(super) key: Vec<u32>,
    pub(super) key_hash: u64,
    pub(super) raw_tokens: Vec<u32>,
    pub(super) pos: usize,
    pub(super) rope_delta: i32,
    pub(super) ple_hist_host: [i64; 2],
    pub(super) ple_conv: Vec<Option<Vec<bf16>>>,
    pub(super) gdn_conv: Vec<Vec<bf16>>,
    pub(super) gdn_rec: Vec<GdnRecSnapshot>,
    pub(super) qsa: Vec<QsaStateSnapshot>,
    pub(super) mtp: Option<MtpPrefixSnapshot>,
    pub(super) byte_size: usize,
    pub(super) last_used: Instant,
}

impl Qwen4PrefixSnapshot {
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs a complete Qwen 4 slot state snapshot and computes its exact host byte size"
    )]
    pub(super) fn new(
        key: Vec<u32>,
        raw_tokens: Vec<u32>,
        pos: usize,
        rope_delta: i32,
        ple_hist_host: [i64; 2],
        ple_conv: Vec<Option<Vec<bf16>>>,
        gdn_conv: Vec<Vec<bf16>>,
        gdn_rec: Vec<GdnRecSnapshot>,
        qsa: Vec<QsaStateSnapshot>,
        mtp: Option<MtpPrefixSnapshot>,
    ) -> Self {
        let mut bytes = (key.len() + raw_tokens.len()) * std::mem::size_of::<u32>();
        for c in ple_conv.iter().flatten() {
            bytes += c.len() * std::mem::size_of::<bf16>();
        }
        for c in &gdn_conv {
            bytes += c.len() * std::mem::size_of::<bf16>();
        }
        for r in &gdn_rec {
            bytes += r.byte_len();
        }
        for q in &qsa {
            bytes += q.byte_len();
        }
        if let Some(m) = &mtp {
            bytes += m.byte_len();
        }
        let key_hash = prefix_hash(&key);
        Self {
            key,
            key_hash,
            raw_tokens,
            pos,
            rope_delta,
            ple_hist_host,
            ple_conv,
            gdn_conv,
            gdn_rec,
            qsa,
            mtp,
            byte_size: bytes,
            last_used: Instant::now(),
        }
    }
}

/// Bounded host-RAM LRU cache of Qwen 4 prompt prefix snapshots.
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
        if self.max_entries == 0 || snap.byte_size == 0 || snap.byte_size > self.max_bytes {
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
            Vec::new(),
            Vec::new(),
            vec![GdnRecSnapshot::Fp8(vec![0u8; pad_bytes])],
            Vec::new(),
            None,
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
