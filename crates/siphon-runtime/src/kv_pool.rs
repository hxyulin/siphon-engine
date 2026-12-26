//! Backend-agnostic shared global KV span allocator and host-RAM SWA prefix snapshot state.
//!
//! Shared by both the NVIDIA CUDA and Apple Silicon Metal runtimes for hybrid SWA + global
//! KV models (e.g. Muse Glimmer 1.5), enabling O(1) prefix reuse across concurrent streams
//! with zero device-memory overhead for prefix snapshots.

use std::{
    cmp::Reverse,
    ops::{Index, IndexMut},
    sync::Weak,
    time::{Duration, Instant},
};

use anyhow::{Result, bail, ensure};
use siphon::{
    StateRecoverability,
    prefix_hash::{PrefixHashes, longest_recoverable_prefix, prefix_hash},
};

/// A cached prefix snapshot managed by [`PrefixSnapshotLru`].
pub trait PrefixSnapshot {
    /// Token key prefix covered by this snapshot.
    fn key(&self) -> &[u32];

    /// Total memory footprint (bytes) accounted against the cache's byte budget.
    fn byte_size(&self) -> usize;

    /// Whether this entry is eligible for prefix matching (defaults to non-empty key).
    fn is_valid(&self) -> bool {
        !self.key().is_empty()
    }
}

#[derive(Debug, Clone)]
struct LruEntry<S> {
    snapshot: S,
    key_hash: u64,
    byte_size: usize,
    last_used: Instant,
}

/// Generic bounded LRU + TTL + byte-budget cache of prefix snapshots accelerated by
/// [`siphon::prefix_hash`] and governed by [`StateRecoverability`].
///
/// Shared across Qwen 4 MoE (`Qwen4PrefixCache`), Mistral 5 (`Mistral5Engine`), and
/// Muse Glimmer 1.5 (`SlotKvState` SWA prefix snapshots).
#[derive(Debug)]
pub struct PrefixSnapshotLru<S> {
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    recoverability: StateRecoverability,
    used_bytes: usize,
    entries: Vec<LruEntry<S>>,
}

impl<S: PrefixSnapshot> PrefixSnapshotLru<S> {
    /// Creates an empty LRU prefix cache bounded by `max_entries`, `max_bytes`, and `ttl`
    /// (`Duration::ZERO` disables TTL expiration).
    #[must_use]
    pub const fn new(
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
        recoverability: StateRecoverability,
    ) -> Self {
        Self {
            max_entries,
            max_bytes,
            ttl,
            recoverability,
            used_bytes: 0,
            entries: Vec::new(),
        }
    }

    /// Number of snapshots currently stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no snapshots are stored.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total accounted bytes across all currently stored snapshots.
    #[inline]
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns `true` if a snapshot of `byte_size` fits inside the cache's configured budget.
    #[inline]
    #[must_use]
    pub const fn can_fit(&self, byte_size: usize) -> bool {
        self.max_entries > 0 && byte_size > 0 && byte_size <= self.max_bytes
    }

    /// Removes all cached snapshots.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Returns a reference to entry `idx`.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> &S {
        &self.entries[idx].snapshot
    }

    /// Removes and returns entry `idx`, updating accounted byte usage.
    pub fn remove(&mut self, idx: usize) -> S {
        let old = self.entries.swap_remove(idx);
        self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        old.snapshot
    }

    /// Updates entry `idx`'s last-used timestamp to now.
    #[inline]
    pub fn touch(&mut self, idx: usize) {
        if let Some(e) = self.entries.get_mut(idx) {
            e.last_used = Instant::now();
        }
    }

    /// Removes and returns the snapshots that satisfy `wanted`.
    pub fn take_where(&mut self, mut wanted: impl FnMut(&S) -> bool) -> Vec<S> {
        let (taken, kept): (Vec<_>, Vec<_>) =
            self.entries.drain(..).partition(|e| wanted(&e.snapshot));
        self.entries = kept;
        self.used_bytes = self.entries.iter().map(|e| e.byte_size).sum();
        taken.into_iter().map(|e| e.snapshot).collect()
    }

    /// Returns `true` if any stored snapshot has exact key `key`.
    #[must_use]
    pub fn contains_key(&self, key: &[u32]) -> bool {
        if key.is_empty() || self.entries.is_empty() {
            return false;
        }
        let h = prefix_hash(key);
        self.entries
            .iter()
            .any(|e| e.key_hash == h && e.snapshot.key() == key)
    }

    /// Drops entries failing `keep`, returning total freed bytes.
    pub fn retain(&mut self, mut keep: impl FnMut(&S) -> bool) -> usize {
        let mut freed = 0usize;
        self.entries.retain(|e| {
            if keep(&e.snapshot) {
                true
            } else {
                freed += e.byte_size;
                false
            }
        });
        self.used_bytes = self.used_bytes.saturating_sub(freed);
        freed
    }

    /// Removes and returns the entry with exact key `key`, if present.
    pub fn remove_matching(&mut self, key: &[u32]) -> Option<S> {
        if key.is_empty() || self.entries.is_empty() {
            return None;
        }
        let h = prefix_hash(key);
        let pos = self
            .entries
            .iter()
            .position(|e| e.key_hash == h && e.snapshot.key() == key)?;
        let old = self.entries.swap_remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        Some(old.snapshot)
    }

    /// Removes and returns the least-recently-used snapshot, if non-empty.
    pub fn pop_lru(&mut self) -> Option<S> {
        let (oldest_idx, _) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)?;
        let old = self.entries.swap_remove(oldest_idx);
        self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        Some(old.snapshot)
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

    /// Read-only longest recoverable prefix lookup satisfying `predicate`, returning
    /// `(entry_index, recovered_tokens)` without mutating LRU timestamps.
    #[must_use]
    pub fn find_longest_readonly(
        &self,
        key: &[u32],
        max_prefix_len: usize,
        mut predicate: impl FnMut(&S) -> bool,
    ) -> Option<(usize, usize)> {
        if self.max_entries == 0 || max_prefix_len == 0 || key.len() <= 1 || self.entries.is_empty()
        {
            return None;
        }
        let probe_len = key.len().min(max_prefix_len.saturating_add(1));
        let probe = &key[..probe_len];
        let chunk = 256;
        let hashes = PrefixHashes::new(probe, chunk, probe.len() / chunk);
        let plan = longest_recoverable_prefix(
            probe,
            &hashes,
            &self.entries,
            self.recoverability,
            1,
            |e| {
                if e.snapshot.is_valid() && predicate(&e.snapshot) {
                    e.snapshot.key()
                } else {
                    &[]
                }
            },
            |e| e.key_hash,
        )?;
        Some((plan.entry_index, plan.recovered_tokens))
    }

    /// Returns the index of the longest unexpired cached prefix matching `key[..len]` with
    /// `0 < len <= max_prefix_len` and satisfying `predicate`, touching its LRU timestamp.
    pub fn find_longest_filtered(
        &mut self,
        key: &[u32],
        max_prefix_len: usize,
        predicate: impl FnMut(&S) -> bool,
    ) -> Option<usize> {
        if self.max_entries == 0 || max_prefix_len == 0 || key.len() <= 1 {
            return None;
        }
        let now = Instant::now();
        self.evict_expired(now);
        let (best_idx, _) = self.find_longest_readonly(key, max_prefix_len, predicate)?;
        self.entries[best_idx].last_used = now;
        Some(best_idx)
    }

    /// Returns the index of the longest unexpired cached prefix matching `key[..len]` with
    /// `0 < len <= max_prefix_len`, touching its LRU timestamp.
    pub fn find_longest(&mut self, key: &[u32], max_prefix_len: usize) -> Option<usize> {
        self.find_longest_filtered(key, max_prefix_len, |_| true)
    }

    /// Inserts `snap`, replacing any duplicate key and evicting least-recently-used entries
    /// to respect both `max_entries` and `max_bytes`.
    pub fn insert(&mut self, snap: S) {
        let byte_size = snap.byte_size();
        if !self.can_fit(byte_size) {
            return;
        }
        let now = Instant::now();
        self.evict_expired(now);
        let key_hash = prefix_hash(snap.key());
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key_hash == key_hash && e.snapshot.key() == snap.key())
        {
            let old = self.entries.swap_remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        }
        while self.entries.len() >= self.max_entries || self.used_bytes + byte_size > self.max_bytes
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
        self.used_bytes += byte_size;
        self.entries.push(LruEntry {
            snapshot: snap,
            key_hash,
            byte_size,
            last_used: now,
        });
    }
}

/// Maximum number of host-RAM SWA (+ optional drafter) prefix snapshots retained per slot (LRU).
pub const MAX_SWA_SNAPSHOTS: usize = 6;

/// Preferred unused token headroom retained for active slots when admitting a new concurrent stream.
pub const SHARED_KV_ACTIVE_HEADROOM: usize = 2048;

/// Host-RAM snapshot of per-slot sliding-window target rings, optional Mamba-2 recurrent states,
/// and optional drafter SWA rings, enabling O(1) bit-exact multi-turn prefix reuse while global
/// linear KV layers stay in place.
#[derive(Debug, Clone)]
pub struct SwaPrefixSnapshot {
    /// Cache key prefix covered by this snapshot.
    pub tokens: Vec<u32>,
    /// Per-SWA-layer K ring bytes for this slot.
    pub swa_k: Vec<Vec<u8>>,
    /// Per-SWA-layer V ring bytes for this slot.
    pub swa_v: Vec<Vec<u8>>,
    /// Per-Mamba-2-layer conv1d F32 state bytes for this slot.
    pub mamba_conv: Vec<Vec<u8>>,
    /// Per-Mamba-2-layer SSM F32 state bytes for this slot.
    pub mamba_ssm: Vec<Vec<u8>>,
    /// Optional per-drafter-layer K ring bytes.
    pub dflash_k: Vec<Vec<u8>>,
    /// Optional per-drafter-layer V ring bytes.
    pub dflash_v: Vec<Vec<u8>>,
    /// Monotonic handle identifying a remote snapshot stored across pipeline stage workers
    /// (`0` when this snapshot is host-local only).
    pub remote_snap_id: u64,
}

impl PrefixSnapshot for SwaPrefixSnapshot {
    fn key(&self) -> &[u32] {
        &self.tokens
    }

    fn byte_size(&self) -> usize {
        let sum = |vs: &[Vec<u8>]| vs.iter().map(Vec::len).sum::<usize>();
        (self.tokens.len() * std::mem::size_of::<u32>())
            + sum(&self.swa_k)
            + sum(&self.swa_v)
            + sum(&self.mamba_conv)
            + sum(&self.mamba_ssm)
            + sum(&self.dflash_k)
            + sum(&self.dflash_v)
            + 1
    }
}

/// Host copy of consecutive global KV rows: every plane's rows, plane after plane.
#[derive(Debug)]
pub struct KvChunk {
    /// Token positions held.
    pub rows: usize,
    /// `rows * bytes per position` bytes.
    pub data: Vec<u8>,
}

/// Token positions per full [`KvChunk`].
pub const KV_CHUNK_ROWS: usize = 1024;

/// A conversation that a slot is about to lose. Its device state is intact until the next forward
/// pass, so it can still be copied.
#[derive(Debug)]
pub struct EvictedConversation {
    /// Slot whose rings and recurrent state belong to it.
    pub slot: usize,
    /// First global KV row.
    pub global_base: usize,
    /// Cache keys of the KV rows.
    pub tokens: Vec<u32>,
    /// Length of its last prompt; the tokens after it are the reply.
    pub prompt_len: usize,
    /// Its prefix snapshots.
    pub snaps: Vec<SwaPrefixSnapshot>,
    /// Host copies that its leading rows were restored from or saved to.
    pub host_chunks: Vec<Weak<KvChunk>>,
}

/// Per-slot KV position, dynamic global-KV slab reservation, and host-RAM prefix cache state.
#[derive(Debug)]
pub struct SlotKvState {
    /// Whether a request is currently running in this slot (`false` once released, though
    /// `live_tokens` and `swa_snaps` remain warm for prefix reuse until overwritten).
    pub active: bool,
    /// Current token count stored in this slot (`0..=global_limit()`).
    pub pos: usize,
    /// Start token offset inside the shared global KV pool (`0..capacity`).
    pub global_base: usize,
    /// Exclusive end token offset reserved for this slot inside `[0..capacity]`.
    pub global_end: usize,
    /// Cache keys currently stored in this slot's KV (`len == pos`).
    pub live_tokens: Vec<u32>,
    /// Host-RAM LRU of SWA (+ optional drafter) prefix snapshots.
    pub swa_snaps: PrefixSnapshotLru<SwaPrefixSnapshot>,
    /// Host copies equal to the leading global KV rows, one per [`KV_CHUNK_ROWS`] positions.
    pub host_chunks: Vec<Weak<KvChunk>>,
    /// Per-slot PRNG state used by `BatchModel` sampling.
    pub rng_state: u64,
    /// Length of the last prompt prefilled into this slot.
    prompt_len: usize,
    /// How much this idle conversation is worth keeping: its token count plus the pool's `age` when
    /// it was released. The lowest score is evicted first, so a large conversation outlives small
    /// side requests, but not forever.
    keep_score: u64,
}

impl SlotKvState {
    /// Creates an idle slot with initial global reservation `[global_base, global_end)`.
    #[must_use]
    pub fn new(global_base: usize, global_end: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            global_base,
            global_end,
            live_tokens: Vec::new(),
            swa_snaps: PrefixSnapshotLru::new(
                MAX_SWA_SNAPSHOTS,
                usize::MAX,
                Duration::ZERO,
                StateRecoverability::SnapshotOnly,
            ),
            host_chunks: Vec::new(),
            rng_state: 0,
            prompt_len: 0,
            keep_score: 0,
        }
    }

    /// Maximum tokens currently reserved for this slot in the shared global KV slab.
    #[inline]
    #[must_use]
    pub const fn global_limit(&self) -> usize {
        self.global_end.saturating_sub(self.global_base)
    }

    /// End of the KV this slot needs now: what it holds, or the whole prompt during a prefill.
    fn needed_end(&self) -> usize {
        self.global_base + self.pos.max(self.prompt_len)
    }

    /// Clears live token tracking and host-RAM snapshots for this slot.
    pub fn invalidate(&mut self) {
        self.pos = 0;
        self.prompt_len = 0;
        self.live_tokens.clear();
        self.swa_snaps.clear();
        self.host_chunks.clear();
    }

    /// Rewinds to the first `len` tokens. The caller rewinds the device state.
    pub fn truncate(&mut self, len: usize) {
        self.pos = len;
        self.live_tokens.truncate(len);
        self.host_chunks.truncate(len / KV_CHUNK_ROWS);
    }

    /// Length of the last prompt, as far as it was prefilled.
    #[must_use]
    pub fn held_prompt_len(&self) -> usize {
        self.prompt_len.min(self.live_tokens.len())
    }

    /// Acquires a reusable [`SwaPrefixSnapshot`] buffer from this slot's LRU (matching the
    /// current `live_tokens`, evicting the oldest entry if full, or allocating fresh host buffers).
    pub fn acquire_snapshot_buffer(
        &mut self,
        swa_layers: usize,
        swa_slot_bytes: usize,
        mamba_layer_bytes: &[(usize, usize)],
        dflash_layer_bytes: &[usize],
    ) -> SwaPrefixSnapshot {
        if let Some(snap) = self.swa_snaps.remove_matching(&self.live_tokens) {
            return snap;
        }
        if self.swa_snaps.len() >= MAX_SWA_SNAPSHOTS
            && let Some(snap) = self.swa_snaps.pop_lru()
        {
            return snap;
        }
        let mut swa_k = Vec::with_capacity(swa_layers);
        let mut swa_v = Vec::with_capacity(swa_layers);
        for _ in 0..swa_layers {
            swa_k.push(vec![0u8; swa_slot_bytes]);
            swa_v.push(vec![0u8; swa_slot_bytes]);
        }
        let mut mamba_conv = Vec::with_capacity(mamba_layer_bytes.len());
        let mut mamba_ssm = Vec::with_capacity(mamba_layer_bytes.len());
        for &(conv_bytes, ssm_bytes) in mamba_layer_bytes {
            mamba_conv.push(vec![0u8; conv_bytes]);
            mamba_ssm.push(vec![0u8; ssm_bytes]);
        }
        let mut dflash_k = Vec::with_capacity(dflash_layer_bytes.len());
        let mut dflash_v = Vec::with_capacity(dflash_layer_bytes.len());
        for &bytes in dflash_layer_bytes {
            dflash_k.push(vec![0u8; bytes]);
            dflash_v.push(vec![0u8; bytes]);
        }
        SwaPrefixSnapshot {
            tokens: Vec::new(),
            swa_k,
            swa_v,
            mamba_conv,
            mamba_ssm,
            dflash_k,
            dflash_v,
            remote_snap_id: 0,
        }
    }
}

/// Decision returned by [`SharedKvSpanPool::plan_prefix_reuse`] for an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixReusePlan {
    /// No cached prefix can be reused; caller should reset the slot.
    Reset,
    /// Reuse `len` tokens directly from the live in-place KV state (truncating `pos` to `len`).
    Live(usize),
    /// Restore `swa_snaps[idx]` (covering `len` tokens) while keeping global KV intact in place.
    RestoreSnapshot { idx: usize, len: usize },
}

impl PrefixReusePlan {
    /// Number of prompt tokens that need no prefill.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Reset => 0,
            Self::Live(len) | Self::RestoreSnapshot { len, .. } => len,
        }
    }

    /// Whether the whole prompt needs a prefill.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// Dynamic contiguous global-KV interval allocator managing `max_batch` slots over `[0, capacity)`.
#[derive(Debug)]
pub struct SharedKvSpanPool {
    /// Per-slot KV position, dynamic global span, and host-RAM SWA snapshot LRU.
    pub slots: Vec<SlotKvState>,
    /// Total token capacity of the shared global KV slab.
    capacity: usize,
    /// Highest `keep_score` evicted so far (the ageing term of GreedyDual caching).
    age: u64,
    /// Whether to list evicted conversations in `evicted`.
    pub keep_evicted: bool,
    /// Conversations evicted since the caller last took them.
    pub evicted: Vec<EvictedConversation>,
}

impl SharedKvSpanPool {
    /// Initializes `max_batch` idle slots: slot 0 starts with the full `[0, capacity)` span
    /// (for zero-overhead solo requests) while slots `1..max_batch` start empty `[0, 0)` and
    /// dynamically claim free spans on admission.
    #[must_use]
    pub fn new(max_batch: usize, capacity: usize) -> Self {
        let max_batch = max_batch.max(1);
        let mut slots = Vec::with_capacity(max_batch);
        slots.push(SlotKvState::new(0, capacity));
        for _ in 1..max_batch {
            slots.push(SlotKvState::new(0, 0));
        }
        Self {
            slots,
            capacity,
            age: 0,
            keep_evicted: false,
            evicted: Vec::new(),
        }
    }

    /// Total aggregate token capacity of the shared global KV pool.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Maximum number of concurrent slots managed by this pool.
    #[inline]
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.slots.len()
    }

    /// Returns a reference to slot `index`, if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&SlotKvState> {
        self.slots.get(index)
    }

    /// Returns a mutable reference to slot `index`, if in bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut SlotKvState> {
        self.slots.get_mut(index)
    }

    /// Returns a slice of all slots.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[SlotKvState] {
        &self.slots
    }

    /// Returns a mutable slice of all slots.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [SlotKvState] {
        &mut self.slots
    }

    /// Returns sorted, non-overlapping `[start, end)` intervals currently held by active slots
    /// other than `exclude_slot`. When `headroom` is `Some(h)`, excess unused reservation beyond
    /// `h` tokens is excluded.
    #[must_use]
    pub fn other_active_intervals(
        &self,
        exclude_slot: usize,
        headroom: Option<usize>,
    ) -> Vec<(usize, usize)> {
        let mut ivs: Vec<(usize, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != exclude_slot && s.active && s.global_end > s.global_base)
            .map(|(_, s)| {
                let end = match headroom {
                    Some(h) => (s.needed_end() + h).min(s.global_end),
                    None => s.global_end,
                };
                (s.global_base, end)
            })
            .collect();
        ivs.sort_unstable_by_key(|&(lo, _)| lo);
        ivs
    }

    /// Computes free contiguous intervals `[lo, hi)` in `[0, self.capacity)` outside `occupied`.
    #[must_use]
    pub fn free_intervals(&self, occupied: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::with_capacity(occupied.len() + 1);
        let mut cursor = 0usize;
        for &(lo, hi) in occupied {
            if lo > cursor {
                free.push((cursor, lo));
            }
            cursor = cursor.max(hi);
        }
        if cursor < self.capacity {
            free.push((cursor, self.capacity));
        }
        free
    }

    /// Trims excess unused global KV reservations on active slots other than `exclude_slot`
    /// down to what they need now plus `headroom`.
    pub fn trim_other_active_reservations(&mut self, exclude_slot: usize, headroom: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i != exclude_slot && s.active && s.global_end > s.global_base {
                s.global_end = (s.needed_end() + headroom).min(s.global_end);
            }
        }
    }

    /// Returns `true` if `[lo, hi)` is within `[0, self.capacity]` and disjoint from `occupied`.
    #[must_use]
    pub fn span_is_free(&self, lo: usize, hi: usize, occupied: &[(usize, usize)]) -> bool {
        hi <= self.capacity && occupied.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    /// Invalidates any idle slot whose warm global KV range overlaps `[lo, hi)`.
    pub fn invalidate_overlapped_idle_slots(&mut self, keep_slot: usize, lo: usize, hi: usize) {
        let overlapped: Vec<usize> = self.overlapped_idle_slots(keep_slot, lo, hi).collect();
        for slot in overlapped {
            self.evict(slot);
        }
    }

    /// Idle slots other than `keep_slot` whose warm global KV range overlaps `[lo, hi)`.
    fn overlapped_idle_slots(
        &self,
        keep_slot: usize,
        lo: usize,
        hi: usize,
    ) -> impl Iterator<Item = usize> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(move |&(i, s)| {
                let s_hi = s.global_base + s.live_tokens.len();
                i != keep_slot
                    && !s.active
                    && s_hi > s.global_base
                    && hi > s.global_base
                    && lo < s_hi
            })
            .map(|(i, _)| i)
    }

    /// Ensures `slot` has room in the shared global KV pool to append `extra` tokens beyond its
    /// current `pos`, dynamically extending `global_end` into adjacent free space when available.
    ///
    /// # Errors
    ///
    /// Returns an error if no adjacent free space can be reclaimed to grow `slot` by `extra`.
    pub fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
        let needed_end = self.slots[slot].global_base + self.slots[slot].pos + extra;
        if needed_end <= self.slots[slot].global_end {
            return Ok(());
        }
        let occupied = self.other_active_intervals(slot, None);
        let cur_end = self.slots[slot].global_end;
        if self.span_is_free(cur_end, needed_end, &occupied) {
            self.slots[slot].global_end = needed_end;
            self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
            return Ok(());
        }
        for headroom in [SHARED_KV_ACTIVE_HEADROOM, 256, 32, 0] {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if self.span_is_free(cur_end, needed_end, &occupied) {
                self.slots[slot].global_end = needed_end;
                self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
                return Ok(());
            }
        }
        bail!(
            "slot {slot} exhausted shared global KV span [{}, {}) while growing by {extra} tokens (pos={})",
            self.slots[slot].global_base,
            self.slots[slot].global_end,
            self.slots[slot].pos
        )
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` tokens in the shared global
    /// KV pool without evicting any active slot.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        if slot >= self.slots.len() || need_tokens > self.capacity {
            return false;
        }
        let occupied = self.other_active_intervals(slot, Some(32));
        let free = self.free_intervals(&occupied);
        free.iter().any(|&(lo, hi)| hi - lo >= need_tokens)
    }

    /// Reserves a contiguous global KV span for `slot` covering at least `need_tokens`. Returns
    /// `true` if the slot stays in place, so the `reuse` tokens it shares with the prompt can be
    /// reused. Otherwise the slot starts empty in a new span, chosen so that idle conversations
    /// stay warm if there is room for them.
    ///
    /// # Errors
    ///
    /// Returns an error if `need_tokens` exceeds total capacity or no contiguous span is free.
    pub fn reserve_slot_global_span(
        &mut self,
        slot: usize,
        need_tokens: usize,
        reuse: usize,
    ) -> Result<bool> {
        ensure!(
            need_tokens <= self.capacity,
            "prompt ({need_tokens} tokens) exceeds aggregate KV capacity ({})",
            self.capacity
        );
        let fair_headroom =
            (self.capacity / (self.slots.len() * 2).max(2)).clamp(32, SHARED_KV_ACTIVE_HEADROOM);
        for headroom in [fair_headroom, fair_headroom.min(256), 32] {
            self.trim_other_active_reservations(slot, headroom);
            let active = self.other_active_intervals(slot, None);
            let gap = self.find_gap(slot, need_tokens, fair_headroom, &active);

            let base = self.slots[slot].global_base;
            let end = base + need_tokens;
            if reuse > 0 && self.span_is_free(base, end, &active) {
                // Staying in place may overwrite idle neighbours. Move away from them only if they
                // hold more than the prefix is worth and no conversation has to go either way.
                let lost: usize = self
                    .overlapped_idle_slots(slot, base, end)
                    .map(|i| self.slots[i].live_tokens.len())
                    .sum();
                if lost <= reuse || !matches!(gap, Some((_, 0))) {
                    self.claim_span(slot, base, need_tokens);
                    return Ok(true);
                }
            }
            if let Some(((lo, hi), _)) = gap {
                // Leave the conversation before the gap room for its next turns. Beside running
                // requests keep that room small, so another long prompt still fits.
                let slack = (hi - lo - need_tokens) / 2;
                let room = if lo == 0 {
                    0
                } else if active.is_empty() {
                    slack
                } else {
                    slack.min(self.capacity / (self.slots.len() * 2))
                };
                self.evict(slot);
                self.claim_span(slot, lo + room, need_tokens);
                return Ok(false);
            }
        }
        bail!(
            "no contiguous free global KV span of {need_tokens} tokens available for slot {slot} (capacity={})",
            self.capacity
        );
    }

    /// Gives `[base, base + need_tokens)` to `slot`, evicts the idle conversations there, and
    /// extends the reservation up to the next span another slot holds.
    fn claim_span(&mut self, slot: usize, base: usize, need_tokens: usize) {
        let end = base + need_tokens;
        self.invalidate_overlapped_idle_slots(slot, base, end);
        let limit = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != slot && (s.active || !s.live_tokens.is_empty()))
            .map(|(_, s)| s.global_base)
            .filter(|&lo| lo >= end)
            .min()
            .unwrap_or(self.capacity);
        let st = &mut self.slots[slot];
        st.global_base = base;
        st.global_end = limit;
        st.prompt_len = need_tokens;
        st.active = true;
    }

    /// Finds the largest gap for `need_tokens` beside the `active` spans, and how many idle
    /// conversations had to be ignored to get it, cheapest first. Prefers a gap with `spare` extra
    /// tokens for the reply.
    fn find_gap(
        &self,
        slot: usize,
        need_tokens: usize,
        spare: usize,
        active: &[(usize, usize)],
    ) -> Option<((usize, usize), usize)> {
        let mut idle: Vec<&SlotKvState> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != slot && !s.active && !s.live_tokens.is_empty())
            .map(|(_, s)| s)
            .collect();
        idle.sort_by_key(|s| s.keep_score);
        for want in [need_tokens + spare, need_tokens] {
            for evicted in 0..=idle.len() {
                let mut occupied = active.to_vec();
                occupied.extend(
                    idle[evicted..]
                        .iter()
                        .map(|s| (s.global_base, s.global_base + s.live_tokens.len())),
                );
                occupied.sort_unstable();
                let gap = self
                    .free_intervals(&occupied)
                    .into_iter()
                    .filter(|&(lo, hi)| hi - lo >= want)
                    .max_by_key(|&(lo, hi)| (hi - lo, Reverse(lo)));
                if let Some(gap) = gap {
                    return Some((gap, evicted));
                }
            }
        }
        None
    }

    /// Marks `slot` idle. Its conversation stays warm until another request needs the space.
    pub fn release(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
            s.keep_score = self.age + s.live_tokens.len() as u64;
        }
    }

    /// Drops what `slot` holds and ages the conversations that stay.
    fn evict(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        if !s.live_tokens.is_empty() {
            self.age = self.age.max(s.keep_score);
            if self.keep_evicted {
                self.evicted.push(EvictedConversation {
                    slot,
                    global_base: s.global_base,
                    prompt_len: s.held_prompt_len(),
                    tokens: std::mem::take(&mut s.live_tokens),
                    snaps: s.swa_snaps.take_where(|_| true),
                    host_chunks: std::mem::take(&mut s.host_chunks),
                });
            }
        }
        s.invalidate();
        s.global_base = 0;
        s.global_end = 0;
    }

    /// Lists the conversation in `slot` as evicted although the slot keeps its first `keep` tokens,
    /// for a prompt that shares only those with it.
    pub fn evict_past(&mut self, slot: usize, keep: usize, prompt_len: usize) {
        let s = &mut self.slots[slot];
        self.evicted.push(EvictedConversation {
            slot,
            global_base: s.global_base,
            tokens: s.live_tokens.clone(),
            prompt_len,
            snaps: s.swa_snaps.take_where(|snap| snap.tokens.len() > keep),
            host_chunks: s.host_chunks.clone(),
        });
    }

    /// Number of live cached tokens `slot` can reuse in place for `cache_key` without displacing
    /// another active slot's global KV span.
    #[must_use]
    pub fn feasible_prefix_reuse(
        &self,
        slot: usize,
        cache_key: &[u32],
        swa_window: usize,
    ) -> usize {
        let base = self.slots[slot].global_base;
        let active = self.other_active_intervals(slot, Some(32));
        if self.span_is_free(base, base + cache_key.len(), &active) {
            self.plan_prefix_reuse(slot, cache_key, swa_window).len()
        } else {
            0
        }
    }

    /// Picks the slot of `free` (not empty) for a prompt with key `cache_key`: the one that holds
    /// its conversation, else an empty one, else the one whose conversation is cheapest to lose.
    #[must_use]
    pub fn pick_slot(&self, free: &[usize], cache_key: &[u32], swa_window: usize) -> usize {
        let warm = free
            .iter()
            .map(|&slot| {
                (
                    self.feasible_prefix_reuse(slot, cache_key, swa_window),
                    slot,
                )
            })
            .max_by_key(|&(reuse, slot)| (reuse, Reverse(slot)));
        // Conversations often share only a system prompt. Overwriting one is worth it if the shared
        // part is at least half of its last prompt. The reply after that prompt does not count: the
        // next turn may leave its reasoning out.
        if let Some((reuse, slot)) = warm
            && reuse > 0
            && reuse * 2 >= self.slots[slot].prompt_len
        {
            return slot;
        }
        free.iter()
            .copied()
            .min_by_key(|&slot| {
                let s = &self.slots[slot];
                (!s.live_tokens.is_empty(), s.keep_score, slot)
            })
            .unwrap_or(0)
    }

    /// Computes the longest exact prefix reuse plan for `slot` given `cache_key` and
    /// sliding-window size `swa_window`.
    #[must_use]
    pub fn plan_prefix_reuse(
        &self,
        slot: usize,
        cache_key: &[u32],
        swa_window: usize,
    ) -> PrefixReusePlan {
        let st = &self.slots[slot];
        let live_len = st.live_tokens.len();
        let lcp_live = st
            .live_tokens
            .iter()
            .zip(cache_key.iter())
            .take_while(|(a, b)| a == b)
            .count();

        // Exact reuse from live KV state:
        // - Always exact when `lcp_live == live_len` (strict extension of live state).
        // - Also exact for any `lcp_live < cache_key.len()` if `live_len <= swa_window`
        //   (no SWA ring slot in `0..lcp_live` has been overwritten by wrap-around).
        let live_usable = if lcp_live > 0
            && lcp_live < cache_key.len()
            && (lcp_live == live_len || live_len <= swa_window)
        {
            lcp_live
        } else {
            0
        };

        let best_snap = st.swa_snaps.find_longest_readonly(
            cache_key,
            cache_key.len().saturating_sub(1),
            |snap| {
                let n = snap.tokens.len();
                live_len >= n && st.live_tokens[..n] == snap.tokens[..]
            },
        );
        let snap_usable = best_snap.map_or(0, |(_, n)| n);

        if live_usable >= snap_usable && live_usable > 0 {
            PrefixReusePlan::Live(live_usable)
        } else if let Some((idx, len)) = best_snap {
            PrefixReusePlan::RestoreSnapshot { idx, len }
        } else {
            PrefixReusePlan::Reset
        }
    }
}

impl Index<usize> for SharedKvSpanPool {
    type Output = SlotKvState;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.slots[index]
    }
}

impl IndexMut<usize> for SharedKvSpanPool {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.slots[index]
    }
}

/// Builds sorted snapshot cut points strictly within `(cached_tokens, total_tokens)`:
/// keeps up to the last 2 turn-boundary `save_points` plus `total_tokens - 1`.
#[must_use]
pub fn plan_snapshot_cuts(
    save_points: &[usize],
    cached_tokens: usize,
    total_tokens: usize,
) -> Vec<usize> {
    if total_tokens <= 1 {
        return Vec::new();
    }
    let last_cut = total_tokens - 1;
    let mut cuts: Vec<usize> = save_points
        .iter()
        .copied()
        .filter(|&p| p > cached_tokens && p < last_cut)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    if cuts.len() > 2 {
        let keep_from = cuts.len() - 2;
        cuts.drain(..keep_from);
    }
    if last_cut > cached_tokens {
        cuts.push(last_cut);
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_reservation_and_growth_reclaim_headroom() {
        let mut pool = SharedKvSpanPool::new(2, 4096);
        assert!(pool.can_admit_slot(0, 3000));
        let preserved = pool.reserve_slot_global_span(0, 1000, 0).unwrap();
        assert!(!preserved);
        pool.slots[0].pos = 1000;
        pool.slots[0].live_tokens = (0..1000).collect();

        // Slot 1 can be admitted into the remaining ~3000 tokens after trimming slot 0's headroom.
        assert!(pool.can_admit_slot(1, 2000));
        pool.reserve_slot_global_span(1, 2000, 0).unwrap();
        pool.slots[1].pos = 2000;
        assert_ne!(pool.slots[0].global_base, pool.slots[1].global_base);

        // Slot 0 grows dynamically into free space between slot 0 and slot 1.
        pool.ensure_slot_growth(0, 200).unwrap();
        assert!(pool.slots[0].global_end >= pool.slots[0].global_base + 1200);
    }

    #[test]
    fn an_unfinished_prompt_keeps_its_whole_span() {
        let mut pool = SharedKvSpanPool::new(4, 4096);
        pool.reserve_slot_global_span(0, 3000, 0).unwrap();
        pool.slots[0].pos = 256;
        assert!(!pool.can_admit_slot(1, 2000));
        assert!(pool.reserve_slot_global_span(1, 2000, 0).is_err());
        pool.reserve_slot_global_span(1, 500, 0).unwrap();
        let (first, second) = (&pool.slots[0], &pool.slots[1]);
        assert!(first.global_limit() >= 3000);
        assert!(second.global_base >= first.global_base + 3000);
    }

    /// The pool beside the token each KV cell really holds, so a reuse of overwritten cells shows.
    struct PoolSim {
        pool: SharedKvSpanPool,
        cells: Vec<u32>,
    }

    impl PoolSim {
        fn new(max_batch: usize, capacity: usize) -> Self {
            Self {
                pool: SharedKvSpanPool::new(max_batch, capacity),
                cells: vec![0; capacity],
            }
        }

        fn write(&mut self, slot: usize, tok: u32) {
            let st = &mut self.pool.slots[slot];
            self.cells[st.global_base + st.pos] = tok;
            st.pos += 1;
            st.live_tokens.push(tok);
        }

        /// Prefills `prompt` as the engine does and returns the reused tokens.
        fn prefill(&mut self, slot: usize, prompt: &[u32]) -> usize {
            let plan = self.pool.plan_prefix_reuse(slot, prompt, usize::MAX);
            let preserved = self
                .pool
                .reserve_slot_global_span(slot, prompt.len(), plan.len())
                .unwrap();
            let reused = if preserved { plan.len() } else { 0 };
            let st = &mut self.pool.slots[slot];
            st.pos = reused;
            st.live_tokens.truncate(reused);
            let base = st.global_base;
            assert_eq!(
                self.cells[base..base + reused],
                prompt[..reused],
                "slot {slot} reuses overwritten cells"
            );
            for &tok in &prompt[reused..] {
                self.write(slot, tok);
            }
            reused
        }

        fn decode(&mut self, slot: usize, tok: u32) -> bool {
            let ok = self.pool.ensure_slot_growth(slot, 1).is_ok();
            if ok {
                self.write(slot, tok);
            }
            ok
        }
    }

    #[test]
    fn a_reply_that_grows_over_an_idle_conversation_invalidates_it() {
        let mut sim = PoolSim::new(2, 4096);
        let a: Vec<u32> = (0..500).collect();
        let mut b: Vec<u32> = (10_000..10_500).collect();
        sim.prefill(0, &a);
        sim.prefill(1, &b);
        sim.pool.release(0);
        sim.pool.release(1);
        // The next turn of A replies until it reaches past B's span.
        sim.prefill(0, &(0..501).collect::<Vec<u32>>());
        for tok in 0..2500 {
            assert!(sim.decode(0, 50_000 + tok));
        }
        sim.pool.release(0);
        b.push(7);
        assert_eq!(sim.prefill(1, &b), 0);
    }

    /// Tokens `0..len` of conversation `id`.
    fn chat(id: u32, len: u32) -> Vec<u32> {
        (0..len).map(|i| id * 100_000 + i).collect()
    }

    impl PoolSim {
        /// Runs a whole request on an idle pool and returns `(slot, reused tokens)`.
        fn request(&mut self, prompt: &[u32], reply: u32) -> (usize, usize) {
            let free: Vec<usize> = (0..self.pool.max_batch()).collect();
            let slot = self.pool.pick_slot(&free, prompt, usize::MAX);
            let reused = self.prefill(slot, prompt);
            for i in 0..reply {
                assert!(self.decode(slot, 90_000_000 + i));
            }
            self.pool.release(slot);
            (slot, reused)
        }
    }

    #[test]
    fn conversations_taking_turns_keep_their_prefix_through_side_requests() {
        let mut sim = PoolSim::new(4, 32_768);
        assert_eq!(sim.request(&chat(1, 3500), 500), (0, 0));
        assert_eq!(sim.request(&chat(2, 3500), 500), (1, 0));
        for turn in 1..6 {
            for side in 0..4 {
                sim.request(&chat(100 * turn + side, 200), 16);
            }
            // The replies are left out of the next prompt, like reasoning.
            let (prev, next) = (3500 + (turn - 1) * 600, 3500 + turn * 600);
            for (id, slot) in [(1, 0), (2, 1)] {
                assert_eq!(
                    sim.request(&chat(id, next), 500),
                    (slot, prev as usize),
                    "conversation {id}, turn {turn}"
                );
            }
        }
    }

    #[test]
    fn a_new_conversation_takes_over_a_slot_only_for_a_large_shared_prefix() {
        let with_system = |system: u32, id: u32, len: u32| {
            let mut prompt = chat(9, system);
            prompt.extend(chat(id, len - system));
            prompt
        };
        let mut sim = PoolSim::new(4, 65_536);
        assert_eq!(sim.request(&with_system(135, 1, 3500), 100), (0, 0));
        assert_eq!(sim.request(&with_system(135, 2, 3500), 100), (1, 0));

        let mut sim = PoolSim::new(4, 65_536);
        assert_eq!(sim.request(&with_system(10_000, 1, 12_000), 100), (0, 0));
        assert_eq!(
            sim.request(&with_system(10_000, 2, 12_000), 100),
            (0, 10_000)
        );
    }

    #[test]
    fn an_abandoned_large_conversation_ages_out() {
        let mut sim = PoolSim::new(2, 16_384);
        sim.request(&chat(1, 4000), 0);
        // Each new small conversation evicts the previous one until their scores pass 4000.
        let taken = (2..20).find(|&id| sim.request(&chat(id, 1000), 0).0 == 0);
        assert_eq!(taken, Some(6));
    }

    #[test]
    fn a_full_pool_still_admits_a_prompt_of_its_whole_size() {
        let mut sim = PoolSim::new(4, 4096);
        for id in 1..5 {
            sim.request(&chat(id, 700), 50);
        }
        assert_eq!(sim.request(&chat(7, 4096), 0).1, 0);
        assert!((1..4).all(|slot| sim.pool.slots[slot].live_tokens.is_empty()));
    }

    /// Random overlapping conversations. `PoolSim::prefill` checks every reuse, and each reply must
    /// find its own tokens untouched when it ends.
    #[test]
    fn random_overlaps_never_reuse_or_overwrite_foreign_cells() {
        let mut state = 1u64;
        let mut rand = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        };
        let (mut warm, mut exhausted) = (0, 0);
        for (streams, capacity) in [(1, 512), (2, 1024), (4, 2048), (8, 8192)] {
            let mut sim = PoolSim::new(streams, capacity);
            let mut chats: Vec<Vec<u32>> = (0..6).map(|id| chat(id, 40)).collect();
            let mut next_tok = 50_000_000;
            for _ in 0..20_000 {
                let active: Vec<usize> =
                    (0..streams).filter(|&s| sim.pool.slots[s].active).collect();
                let free: Vec<usize> = (0..streams)
                    .filter(|&s| !sim.pool.slots[s].active)
                    .collect();
                if !free.is_empty() && rand(20) == 0 {
                    let id = rand(chats.len());
                    if chats[id].len() > capacity / 2 {
                        let keep = rand(60) + 1;
                        chats[id].truncate(keep);
                    }
                    for _ in 0..=rand(80) {
                        next_tok += 1;
                        chats[id].push(next_tok);
                    }
                    let slot = sim.pool.pick_slot(&free, &chats[id], usize::MAX);
                    if sim.pool.can_admit_slot(slot, chats[id].len()) {
                        warm += usize::from(sim.prefill(slot, &chats[id]) > 0);
                    }
                } else if !active.is_empty() {
                    let slot = active[rand(active.len())];
                    next_tok += 1;
                    let grew = sim.decode(slot, next_tok);
                    exhausted += usize::from(!grew);
                    if !grew || rand(60) == 0 {
                        let st = &sim.pool.slots[slot];
                        assert_eq!(
                            sim.cells[st.global_base..st.global_base + st.pos],
                            st.live_tokens[..]
                        );
                        sim.pool.release(slot);
                    }
                }
            }
        }
        assert!(
            warm > 200,
            "only {warm} warm prefills, {exhausted} exhausted"
        );
    }

    #[test]
    fn prefix_reuse_prefers_snapshot_after_swa_wraparound() {
        let mut pool = SharedKvSpanPool::new(1, 8192);
        pool.slots[0].live_tokens = (0..3000).collect();
        pool.slots[0].pos = 3000;
        pool.slots[0].swa_snaps.insert(SwaPrefixSnapshot {
            tokens: (0..2500).collect(),
            swa_k: Vec::new(),
            swa_v: Vec::new(),
            mamba_conv: Vec::new(),
            mamba_ssm: Vec::new(),
            dflash_k: Vec::new(),
            dflash_v: Vec::new(),
            remote_snap_id: 0,
        });

        // Prompt diverges at 2600 (> swa_window=2048) -> cannot rewind live SWA ring, must use snapshot.
        let mut prompt: Vec<u32> = (0..2600).collect();
        prompt.push(999_999);
        assert_eq!(
            pool.plan_prefix_reuse(0, &prompt, 2048),
            PrefixReusePlan::RestoreSnapshot { idx: 0, len: 2500 }
        );

        // Prompt strictly extends 3000 -> live reuse wins.
        let mut ext: Vec<u32> = (0..3000).collect();
        ext.push(42);
        assert_eq!(
            pool.plan_prefix_reuse(0, &ext, 2048),
            PrefixReusePlan::Live(3000)
        );
    }

    #[test]
    fn snapshot_cuts_keep_last_two_turn_boundaries_plus_tail() {
        assert_eq!(
            plan_snapshot_cuts(&[100, 200, 300, 400, 500], 150, 600),
            vec![400, 500, 599]
        );
        assert_eq!(plan_snapshot_cuts(&[], 599, 600), Vec::<usize>::new());
    }

    #[derive(Debug, Clone)]
    struct DummySnap {
        key: Vec<u32>,
        bytes: usize,
        tag: bool,
    }

    impl PrefixSnapshot for DummySnap {
        fn key(&self) -> &[u32] {
            &self.key
        }

        fn byte_size(&self) -> usize {
            self.bytes
        }
    }

    #[test]
    fn prefix_snapshot_lru_longest_match_budget_and_retain() {
        let mut lru = PrefixSnapshotLru::new(
            3,
            256,
            Duration::from_secs(60),
            StateRecoverability::SnapshotOnly,
        );
        lru.insert(DummySnap {
            key: vec![1, 2, 3],
            bytes: 64,
            tag: true,
        });
        lru.insert(DummySnap {
            key: vec![1, 2, 3, 4, 5],
            bytes: 64,
            tag: false,
        });
        assert!(lru.contains_key(&[1, 2, 3]));
        assert!(!lru.contains_key(&[9, 9]));

        let hit = lru.find_longest(&[1, 2, 3, 4, 5, 6], 5).unwrap();
        assert_eq!(lru.get(hit).key(), &[1, 2, 3, 4, 5]);
        // Capped max_prefix_len falls back to shorter prefix.
        let hit2 = lru.find_longest(&[1, 2, 3, 4, 5, 6], 4).unwrap();
        assert_eq!(lru.get(hit2).key(), &[1, 2, 3]);
        // Filtered lookup skips tag == false entry.
        let hit3 = lru
            .find_longest_filtered(&[1, 2, 3, 4, 5, 6], 5, |s| s.tag)
            .unwrap();
        assert_eq!(lru.get(hit3).key(), &[1, 2, 3]);

        // retain drops tag == true entries and returns freed bytes.
        assert_eq!(lru.retain(|s| !s.tag), 64);
        assert_eq!(lru.len(), 1);
        assert_eq!(lru.used_bytes(), 64);

        // Byte budget evicts old entries when inserting large snapshot.
        lru.insert(DummySnap {
            key: vec![7, 8],
            bytes: 200,
            tag: false,
        });
        assert_eq!(lru.len(), 1);
        assert_eq!(lru.used_bytes(), 200);
        assert!(lru.find_longest(&[7, 8, 9], 2).is_some());
        assert!(lru.find_longest(&[1, 2, 3, 4, 5, 6], 5).is_none());

        // pop_lru and remove_matching recycle cleanly.
        let popped = lru.pop_lru().unwrap();
        assert_eq!(popped.key(), &[7, 8]);
        assert!(lru.is_empty());
        assert_eq!(lru.used_bytes(), 0);
    }
}
