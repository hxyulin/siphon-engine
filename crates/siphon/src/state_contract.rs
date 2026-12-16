//! Heterogeneous inference state contracts, joint prefix recoverability, and copy-on-write
//! paged state handles.
//!
//! Models combine distinct persistent state families — full-prefix KV caches, bounded
//! sliding-window KV / causal-convolution rings, and fixed-size recurrent carries (GDN, SSM).
//! Rather than hard-coding recovery rules per architecture, each state declares its
//! [`RetentionBound`] and [`StateRecoverability`], and the model's joint prefix recoverability
//! is their intersection (`R(S) = ⋂_i R_i(S_i)`):
//!
//! - Pure full-KV models yield [`StateRecoverability::Truncatable`], allowing backward
//!   truncation from any longer cached prefix (`t_cached > t_req`) down to `min(lcp, t_req - 1)`.
//! - Hybrid models containing any recurrent carry or bounded ring intersect down to
//!   [`StateRecoverability::SnapshotOnly`], preventing silent desynchronization between
//!   truncatable KV pages and non-rewindable carries.
//! - [`CowPageBank`] and [`CowStateHandle`] decouple logical request ownership from physical
//!   pages/carries via `Arc` refcounting so forks and snapshots copy zero bytes until mutation.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use anyhow::{Result, ensure};

/// Minimum number of historical token positions a consumer requires from a state producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetentionBound {
    /// Consumer reads only the current step's value (`min(1, t)`).
    NewestOnly,
    /// Consumer reads a bounded trailing suffix of `width` positions (`min(width, t)`).
    Window(usize),
    /// Consumer reads the entire committed prefix `[0..t)`.
    FullPrefix,
}

impl RetentionBound {
    /// Merges two consumers reading the same producer state by taking the widest suffix union.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::FullPrefix, _) | (_, Self::FullPrefix) => Self::FullPrefix,
            (Self::Window(a), Self::Window(b)) => {
                if a >= b {
                    Self::Window(a)
                } else {
                    Self::Window(b)
                }
            }
            (Self::Window(w), Self::NewestOnly) | (Self::NewestOnly, Self::Window(w)) => {
                Self::Window(w)
            }
            (Self::NewestOnly, Self::NewestOnly) => Self::NewestOnly,
        }
    }

    /// Number of historical rows that must be retained for a committed prefix of `prefix_len`.
    #[must_use]
    pub const fn retained_tokens(self, prefix_len: usize) -> usize {
        match self {
            Self::NewestOnly => {
                if prefix_len == 0 {
                    0
                } else {
                    1
                }
            }
            Self::Window(w) => {
                if w < prefix_len {
                    w
                } else {
                    prefix_len
                }
            }
            Self::FullPrefix => prefix_len,
        }
    }
}

/// Set of prefix lengths directly recoverable from a cached state without recomputing from `0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRecoverability {
    /// Complete prefix-stable history (e.g. full causal KV): any shorter prefix `0..=committed`
    /// can be recovered directly by cursor rewind / page truncation.
    Truncatable,
    /// Closed-block stable history (e.g. chunked bidirectional blocks of width `block`): only
    /// positive multiples of `block` (`<= committed`) can be recovered without intra-block replay.
    ClosedBlock(usize),
    /// Non-rewindable carry, summary, or bounded ring (e.g. GDN recurrent state, Mamba SSM,
    /// short conv, sliding window): only exact saved snapshot positions can be restored.
    SnapshotOnly,
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_saturating(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd(a, b)).saturating_mul(b)
}

impl StateRecoverability {
    /// Intersects two state recoverability contracts (`R_a ∩ R_b`).
    ///
    /// Adding any [`Self::SnapshotOnly`] carry/ring restricts the entire model to exact saved
    /// snapshots; intersecting two [`Self::ClosedBlock`] contracts restricts recovery to their
    /// least common multiple (or [`Self::SnapshotOnly`] if either block size is zero or overflows).
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::SnapshotOnly, _) | (_, Self::SnapshotOnly) => Self::SnapshotOnly,
            (Self::Truncatable, x) | (x, Self::Truncatable) => x,
            (Self::ClosedBlock(a), Self::ClosedBlock(b)) => {
                let l = lcm_saturating(a, b);
                if l == 0 || l == usize::MAX {
                    Self::SnapshotOnly
                } else {
                    Self::ClosedBlock(l)
                }
            }
        }
    }

    /// Intersects an iterator of per-state contracts. An empty state set is trivially
    /// [`Self::Truncatable`].
    #[must_use]
    pub fn intersect_all(iter: impl IntoIterator<Item = Self>) -> Self {
        iter.into_iter().fold(Self::Truncatable, Self::intersect)
    }

    /// Returns `true` when backward truncation from a longer cached prefix is legally sound.
    #[must_use]
    pub const fn allows_backward_truncation(self) -> bool {
        matches!(self, Self::Truncatable | Self::ClosedBlock(_))
    }

    /// Computes the longest legally recoverable prefix length `< prompt_len` from an entry of
    /// length `committed_len` whose longest common prefix with `prompt` is `shared_lcp`.
    ///
    /// Leaving at least one token (`recovered < prompt_len`) ensures the model still executes
    /// the final token to emit next-token logits.
    #[must_use]
    pub const fn recoverable_len(
        self,
        committed_len: usize,
        shared_lcp: usize,
        prompt_len: usize,
    ) -> Option<usize> {
        if committed_len == 0 || prompt_len <= 1 || shared_lcp == 0 {
            return None;
        }
        let max_target = prompt_len - 1;
        let capped = if shared_lcp < max_target {
            shared_lcp
        } else {
            max_target
        };
        match self {
            Self::SnapshotOnly => {
                // Only the exact saved snapshot length is recoverable (no backward truncation).
                if committed_len <= max_target && shared_lcp >= committed_len {
                    Some(committed_len)
                } else {
                    None
                }
            }
            Self::Truncatable => {
                if capped > 0 && capped <= committed_len {
                    Some(capped)
                } else {
                    None
                }
            }
            Self::ClosedBlock(block) => {
                if block == 0 {
                    return None;
                }
                let usable = if capped < committed_len {
                    capped
                } else {
                    committed_len
                };
                // Exact saved snapshot matches if committed_len <= max_target and shared_lcp >= committed_len;
                // otherwise snap down to the highest legal closed-block boundary.
                let aligned = (usable / block) * block;
                if committed_len <= max_target
                    && shared_lcp >= committed_len
                    && committed_len >= aligned
                {
                    Some(committed_len)
                } else if aligned > 0 {
                    Some(aligned)
                } else {
                    None
                }
            }
        }
    }
}

/// Selected cache recovery plan returned by state-aware prefix lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixRecoveryPlan {
    /// Index of the matched cache entry.
    pub entry_index: usize,
    /// Number of prefix tokens recovered from the cached entry (`0 < recovered_tokens < prompt.len()`).
    pub recovered_tokens: usize,
    /// Original cached length if backward truncation was applied (`None` for exact snapshot restore).
    pub truncated_from: Option<usize>,
    /// Remaining suffix tokens to prefill (`prompt.len() - recovered_tokens`, always `>= 1`).
    pub replay_tokens: usize,
}

impl PrefixRecoveryPlan {
    /// Returns `true` if this recovery plan truncates a longer cached entry rather than restoring
    /// an exact snapshot.
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.truncated_from.is_some()
    }
}

/// Reference-counted copy-on-write paged history bank (`page_size` tokens per immutable `Arc<P>`).
///
/// Forking or snapshotting increments `Arc` refcounts with zero payload copying. Mutating a
/// shared trailing page via [`Self::page_mut`] clones only that single page; truncating drops
/// trailing page references in `O(dropped_pages)`.
#[derive(Clone, Debug)]
pub struct CowPageBank<P> {
    page_size: usize,
    len_tokens: usize,
    pages: Vec<Arc<P>>,
    cow_copies: usize,
}

impl<P: Clone> CowPageBank<P> {
    /// Creates an empty paged history bank with `page_size` tokens per page.
    ///
    /// # Panics
    ///
    /// Panics if `page_size == 0`.
    #[must_use]
    pub fn new(page_size: usize) -> Self {
        assert!(page_size > 0, "CowPageBank page_size must be positive");
        Self {
            page_size,
            len_tokens: 0,
            pages: Vec::new(),
            cow_copies: 0,
        }
    }

    /// Number of tokens per physical page.
    #[must_use]
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    /// Committed token length currently held in this bank.
    #[must_use]
    pub const fn len_tokens(&self) -> usize {
        self.len_tokens
    }

    /// Returns `true` when zero tokens are committed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len_tokens == 0
    }

    /// Number of physical pages currently referenced.
    #[must_use]
    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    /// Cumulative number of page deep-copies performed by copy-on-write mutations on this handle.
    #[must_use]
    pub const fn cow_copies(&self) -> usize {
        self.cow_copies
    }

    /// Appends a new page and advances `len_tokens` by `added_tokens` (`<= page_size`).
    ///
    /// # Errors
    ///
    /// Returns an error if `added_tokens > page_size`.
    pub fn push_page(&mut self, page: P, added_tokens: usize) -> Result<()> {
        ensure!(
            added_tokens <= self.page_size,
            "added_tokens ({added_tokens}) exceeds page_size ({})",
            self.page_size
        );
        self.pages.push(Arc::new(page));
        self.len_tokens += added_tokens;
        Ok(())
    }

    /// Borrows physical page `index` immutably.
    #[must_use]
    pub fn page(&self, index: usize) -> Option<&P> {
        self.pages.get(index).map(Arc::as_ref)
    }

    /// Returns `true` if physical page `index` is shared with at least one other handle/snapshot.
    #[must_use]
    pub fn is_page_shared(&self, index: usize) -> bool {
        self.pages
            .get(index)
            .is_some_and(|p| Arc::strong_count(p) > 1)
    }

    /// Borrows physical page `index` mutably, cloning ONLY that page if it is shared.
    pub fn page_mut(&mut self, index: usize) -> Option<&mut P> {
        let arc = self.pages.get_mut(index)?;
        if Arc::strong_count(arc) > 1 {
            self.cow_copies += 1;
        }
        Some(Arc::make_mut(arc))
    }

    /// Creates a zero-copy refcounted fork sharing all committed pages.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            page_size: self.page_size,
            len_tokens: self.len_tokens,
            pages: self.pages.clone(),
            cow_copies: 0,
        }
    }

    /// Rewinds logical length to `new_len_tokens`, dropping references to now-unused trailing pages.
    ///
    /// # Errors
    ///
    /// Returns an error if `new_len_tokens > self.len_tokens`.
    pub fn truncate(&mut self, new_len_tokens: usize) -> Result<()> {
        ensure!(
            new_len_tokens <= self.len_tokens,
            "cannot truncate CowPageBank from {} to longer length {new_len_tokens}",
            self.len_tokens
        );
        let needed_pages = new_len_tokens.div_ceil(self.page_size);
        self.pages.truncate(needed_pages);
        self.len_tokens = new_len_tokens;
        Ok(())
    }
}

/// Heterogeneous copy-on-write state handle combining paged history banks (KV) with fixed-size
/// non-rewindable carries (GDN / SSM / conv rings) under an explicit [`StateRecoverability`].
#[derive(Clone, Debug)]
pub struct CowStateHandle<P, C> {
    banks: Vec<CowPageBank<P>>,
    carries: Vec<Arc<C>>,
    committed_tokens: usize,
    recoverability: StateRecoverability,
    cow_carry_copies: usize,
}

impl<P: Clone, C: Clone> CowStateHandle<P, C> {
    /// Creates a new handle from paged history banks and optional fixed-size carries.
    ///
    /// Joint recoverability is derived automatically: any non-empty `carries` forces
    /// [`StateRecoverability::SnapshotOnly`] even when all `banks` are truncatable.
    #[must_use]
    pub fn new(banks: Vec<CowPageBank<P>>, carries: Vec<C>, committed_tokens: usize) -> Self {
        let recoverability = if carries.is_empty() {
            StateRecoverability::Truncatable
        } else {
            StateRecoverability::SnapshotOnly
        };
        Self {
            banks,
            carries: carries.into_iter().map(Arc::new).collect(),
            committed_tokens,
            recoverability,
            cow_carry_copies: 0,
        }
    }

    /// Joint recoverability of this heterogeneous state handle.
    #[must_use]
    pub const fn recoverability(&self) -> StateRecoverability {
        self.recoverability
    }

    /// Committed prefix length synchronized across all banks and carries.
    #[must_use]
    pub const fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    /// Zero-copy refcounted fork sharing all immutable KV pages and carries.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            banks: self.banks.iter().map(CowPageBank::fork).collect(),
            carries: self.carries.clone(),
            committed_tokens: self.committed_tokens,
            recoverability: self.recoverability,
            cow_carry_copies: 0,
        }
    }

    /// Borrows paged bank `index`.
    #[must_use]
    pub fn bank(&self, index: usize) -> Option<&CowPageBank<P>> {
        self.banks.get(index)
    }

    /// Borrows paged bank `index` mutably.
    pub fn bank_mut(&mut self, index: usize) -> Option<&mut CowPageBank<P>> {
        self.banks.get_mut(index)
    }

    /// Borrows carry `index` immutably.
    #[must_use]
    pub fn carry(&self, index: usize) -> Option<&C> {
        self.carries.get(index).map(Arc::as_ref)
    }

    /// Borrows carry `index` mutably, cloning ONLY that carry if shared with another fork/snapshot.
    pub fn carry_mut(&mut self, index: usize) -> Option<&mut C> {
        let arc = self.carries.get_mut(index)?;
        if Arc::strong_count(arc) > 1 {
            self.cow_carry_copies += 1;
        }
        Some(Arc::make_mut(arc))
    }

    /// Total COW page copies across all banks plus COW carry copies performed on this handle.
    #[must_use]
    pub fn total_cow_copies(&self) -> (usize, usize) {
        let page_copies: usize = self.banks.iter().map(CowPageBank::cow_copies).sum();
        (page_copies, self.cow_carry_copies)
    }

    /// Truncates this state handle to `new_len` tokens.
    ///
    /// # Errors
    ///
    /// Refuses truncation when `self.recoverability` is [`StateRecoverability::SnapshotOnly`]
    /// (preventing KV-only truncation that would desynchronize recurrent carries) or when
    /// `new_len` violates a [`StateRecoverability::ClosedBlock`] boundary.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        ensure!(
            new_len <= self.committed_tokens,
            "cannot truncate state from {} to longer length {new_len}",
            self.committed_tokens
        );
        if new_len == self.committed_tokens {
            return Ok(());
        }
        match self.recoverability {
            StateRecoverability::SnapshotOnly => {
                anyhow::bail!(
                    "illegal backward truncation from {} to {new_len}: state contains non-rewindable carries (SnapshotOnly)",
                    self.committed_tokens
                );
            }
            StateRecoverability::ClosedBlock(block) => {
                ensure!(
                    block > 0 && new_len.is_multiple_of(block),
                    "truncation length {new_len} is not aligned to closed-block size {block}"
                );
            }
            StateRecoverability::Truncatable => {}
        }
        for bank in &mut self.banks {
            bank.truncate(new_len)?;
        }
        self.committed_tokens = new_len;
        Ok(())
    }
}

/// Physical page co-storing KV cache payload alongside optional pre-mix raw projections
/// (e.g. short-conv, Smear, or sparse-indexer inputs), so COW forks, prefix sharing, and
/// eviction always treat KV and raw projections atomically (InferGen §7.2, Fig. 5(a)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoStoredPage<K, R> {
    kv: K,
    raw: Option<R>,
}

impl<K, R> CoStoredPage<K, R> {
    /// Creates a page storing only KV data.
    #[must_use]
    pub const fn kv_only(kv: K) -> Self {
        Self { kv, raw: None }
    }

    /// Creates a page atomically co-storing KV data with raw pre-mix projections.
    #[must_use]
    pub const fn with_raw(kv: K, raw: R) -> Self {
        Self { kv, raw: Some(raw) }
    }

    /// Returns `true` when this page carries co-stored raw projections.
    #[must_use]
    pub const fn has_raw(&self) -> bool {
        self.raw.is_some()
    }

    /// Borrows the KV payload.
    #[must_use]
    pub const fn kv(&self) -> &K {
        &self.kv
    }

    /// Borrows the KV payload mutably.
    pub const fn kv_mut(&mut self) -> &mut K {
        &mut self.kv
    }

    /// Borrows the co-stored raw projections, if present.
    #[must_use]
    pub const fn raw(&self) -> Option<&R> {
        self.raw.as_ref()
    }

    /// Borrows the co-stored raw projections mutably, if present.
    pub const fn raw_mut(&mut self) -> Option<&mut R> {
        self.raw.as_mut()
    }
}

/// Pre-scatter read-after-write (RAW) hazard forwarder for ragged continuous batches
/// (InferGen §7.2, Fig. 5(b)).
///
/// When a history consumer reads a physical paged slot before the current batch's freshly
/// computed projections have been scattered into paged memory, [`Self::resolve`] forwards the
/// in-flight batch row directly instead of reading stale committed page data.
#[derive(Debug)]
pub struct BatchSlotForwarder<'a, R> {
    slot_to_row: HashMap<usize, usize>,
    current_batch_rows: &'a [R],
}

impl<'a, R> BatchSlotForwarder<'a, R> {
    /// Builds a forwarder from `(physical_slot, batch_row)` pairs and the active batch's freshly
    /// computed row projections.
    ///
    /// # Errors
    ///
    /// Returns an error if any `batch_row >= current_batch_rows.len()`.
    pub fn new(
        slot_to_row: impl IntoIterator<Item = (usize, usize)>,
        current_batch_rows: &'a [R],
    ) -> Result<Self> {
        let mut map = HashMap::new();
        for (slot, row) in slot_to_row {
            ensure!(
                row < current_batch_rows.len(),
                "batch row {row} out of bounds for batch len {}",
                current_batch_rows.len()
            );
            map.insert(slot, row);
        }
        Ok(Self {
            slot_to_row: map,
            current_batch_rows,
        })
    }

    /// Returns `Some(batch_row)` if `physical_slot` is written by the current in-flight batch.
    #[must_use]
    pub fn in_flight_row(&self, physical_slot: usize) -> Option<usize> {
        self.slot_to_row.get(&physical_slot).copied()
    }

    /// Resolves a consumer read of `physical_slot`: returns `(forwarded_row, true)` if the slot
    /// belongs to the current batch (resolving the pre-scatter RAW hazard), or invokes
    /// `committed_page_read` and returns `(committed_row, false)` otherwise.
    pub fn resolve(
        &self,
        physical_slot: usize,
        committed_page_read: impl FnOnce() -> &'a R,
    ) -> (&'a R, bool) {
        if let Some(&row) = self.slot_to_row.get(&physical_slot) {
            (&self.current_batch_rows[row], true)
        } else {
            (committed_page_read(), false)
        }
    }
}

/// Identifier of one physical state resource participating in a heterogeneous prefix entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateResourceId {
    /// One physical KV (or co-stored KV+raw) page.
    KvPage(u64),
    /// One fixed-size recurrent carry checkpoint (e.g. GDN or Mamba SSM state).
    CarryCheckpoint(u64),
    /// One bounded causal-convolution or sliding-window ring snapshot.
    ConvRing(u64),
    /// One speculative-draft state snapshot (e.g. DFlash 2 rings or MTP state).
    DraftState(u64),
}

/// Atomic multi-state residency registry enforcing InferGen §6.3's prefix validity invariant:
/// a prefix entry can be registered **only** when every constituent KV page and carry/conv/draft
/// checkpoint is currently resident, and evicting **any** single constituent resource atomically
/// invalidates every prefix entry that depends on it (eliminating partial-state cache zombies).
#[derive(Debug, Default)]
pub struct AtomicPrefixRegistry<V> {
    resident: HashSet<StateResourceId>,
    entries: HashMap<u64, (V, Vec<StateResourceId>)>,
    dependents: HashMap<StateResourceId, HashSet<u64>>,
}

impl<V> AtomicPrefixRegistry<V> {
    /// Creates an empty atomic prefix residency registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            resident: HashSet::new(),
            entries: HashMap::new(),
            dependents: HashMap::new(),
        }
    }

    /// Marks `resource` as resident in its memory tier.
    pub fn mark_resident(&mut self, resource: StateResourceId) {
        self.resident.insert(resource);
    }

    /// Returns `true` if `resource` is currently resident.
    #[must_use]
    pub fn is_resident(&self, resource: StateResourceId) -> bool {
        self.resident.contains(&resource)
    }

    /// Number of currently live, complete prefix entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no complete prefix entries are currently registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Registers `prefix_key -> value` backed by `dependencies`.
    ///
    /// Returns `false` (leaving the registry unchanged) if `dependencies` is empty or any
    /// constituent resource is not currently resident.
    pub fn register(
        &mut self,
        prefix_key: u64,
        value: V,
        dependencies: impl IntoIterator<Item = StateResourceId>,
    ) -> bool {
        let deps: Vec<StateResourceId> = dependencies.into_iter().collect();
        if deps.is_empty() || !deps.iter().all(|d| self.resident.contains(d)) {
            return false;
        }
        // Clean up any previous entry under the same key first.
        self.remove(prefix_key);
        for &dep in &deps {
            self.dependents.entry(dep).or_default().insert(prefix_key);
        }
        self.entries.insert(prefix_key, (value, deps));
        true
    }

    /// Looks up a live complete prefix entry.
    #[must_use]
    pub fn get(&self, prefix_key: u64) -> Option<&V> {
        self.entries.get(&prefix_key).map(|(v, _)| v)
    }

    /// Explicitly removes a single prefix entry and cleans up its reverse dependency edges.
    pub fn remove(&mut self, prefix_key: u64) -> Option<V> {
        let (val, deps) = self.entries.remove(&prefix_key)?;
        for dep in deps {
            if let Some(set) = self.dependents.get_mut(&dep) {
                set.remove(&prefix_key);
                if set.is_empty() {
                    self.dependents.remove(&dep);
                }
            }
        }
        Some(val)
    }

    /// Evicts `resource` and atomically invalidates every registered prefix depending on it,
    /// returning the invalidated prefix keys in deterministic ascending order.
    pub fn evict_resource(&mut self, resource: StateResourceId) -> Vec<u64> {
        self.resident.remove(&resource);
        let Some(affected) = self.dependents.remove(&resource) else {
            return Vec::new();
        };
        let mut invalidated: Vec<u64> = affected.into_iter().collect();
        invalidated.sort_unstable();
        for &key in &invalidated {
            let _ = self.remove(key);
        }
        invalidated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retention_union_takes_widest_suffix() {
        assert_eq!(
            RetentionBound::NewestOnly.union(RetentionBound::Window(16)),
            RetentionBound::Window(16)
        );
        assert_eq!(
            RetentionBound::Window(16).union(RetentionBound::Window(64)),
            RetentionBound::Window(64)
        );
        assert_eq!(
            RetentionBound::Window(64).union(RetentionBound::FullPrefix),
            RetentionBound::FullPrefix
        );
        assert_eq!(RetentionBound::Window(32).retained_tokens(100), 32);
        assert_eq!(RetentionBound::Window(32).retained_tokens(12), 12);
        assert_eq!(RetentionBound::FullPrefix.retained_tokens(100), 100);
        assert_eq!(RetentionBound::NewestOnly.retained_tokens(100), 1);
        assert_eq!(RetentionBound::NewestOnly.retained_tokens(0), 0);
    }

    #[test]
    fn recoverability_intersection_and_bounds() {
        // Pure KV is truncatable.
        let pure_kv = StateRecoverability::intersect_all([
            StateRecoverability::Truncatable,
            StateRecoverability::Truncatable,
        ]);
        assert_eq!(pure_kv, StateRecoverability::Truncatable);
        assert_eq!(pure_kv.recoverable_len(100, 60, 80), Some(60));
        assert_eq!(pure_kv.recoverable_len(100, 80, 80), Some(79));

        // Adding a single recurrent carry restricts whole-model recovery to exact snapshots.
        let hybrid = StateRecoverability::intersect_all([
            StateRecoverability::Truncatable,
            StateRecoverability::SnapshotOnly,
        ]);
        assert_eq!(hybrid, StateRecoverability::SnapshotOnly);
        // Longer entry cannot be backward-truncated.
        assert_eq!(hybrid.recoverable_len(100, 60, 80), None);
        // Exact shorter snapshot still recovers cleanly.
        assert_eq!(hybrid.recoverable_len(64, 64, 80), Some(64));

        // Closed-block intersection takes LCM.
        let blocks =
            StateRecoverability::ClosedBlock(4).intersect(StateRecoverability::ClosedBlock(6));
        assert_eq!(blocks, StateRecoverability::ClosedBlock(12));
        assert_eq!(blocks.recoverable_len(48, 30, 40), Some(24));
    }

    #[test]
    fn cow_handle_forks_zero_copy_and_guards_hybrid_truncation() {
        let mut bank = CowPageBank::<Vec<u8>>::new(16);
        for p in 0..4u8 {
            bank.push_page(vec![p; 64], 16).unwrap();
        }
        let pure = CowStateHandle::<Vec<u8>, Vec<f32>>::new(vec![bank.clone()], Vec::new(), 64);
        assert_eq!(pure.recoverability(), StateRecoverability::Truncatable);

        // Fork shares all 4 pages with 0 copies.
        let mut child = pure.fork();
        assert_eq!(child.total_cow_copies(), (0, 0));
        assert!(child.bank(0).unwrap().is_page_shared(0));
        assert!(child.bank(0).unwrap().is_page_shared(3));

        // Truncating child to 32 tokens drops pages 2..4 without copying pages 0..1.
        child.truncate(32).unwrap();
        assert_eq!(child.committed_tokens(), 32);
        assert_eq!(child.bank(0).unwrap().num_pages(), 2);
        assert_eq!(pure.bank(0).unwrap().num_pages(), 4);
        assert_eq!(child.total_cow_copies(), (0, 0));

        // Mutating page 1 clones ONLY page 1; page 0 stays shared!
        child.bank_mut(0).unwrap().page_mut(1).unwrap()[0] = 99;
        assert_eq!(child.total_cow_copies(), (1, 0));
        assert!(child.bank(0).unwrap().is_page_shared(0));
        assert!(!child.bank(0).unwrap().is_page_shared(1));
        assert_eq!(pure.bank(0).unwrap().page(1).unwrap()[0], 1);

        // Hybrid handle with a recurrent carry rejects illegal backward truncation.
        let mut hybrid = CowStateHandle::new(vec![bank], vec![vec![1.0f32; 8]], 64);
        assert_eq!(hybrid.recoverability(), StateRecoverability::SnapshotOnly);
        assert!(hybrid.truncate(32).is_err());

        // Forking hybrid handle shares carry until mutated via COW.
        let mut h_child = hybrid.fork();
        assert_eq!(h_child.total_cow_copies(), (0, 0));
        h_child.carry_mut(0).unwrap()[0] = 42.0;
        assert_eq!(h_child.total_cow_copies(), (0, 1));
        assert_eq!(hybrid.carry(0).unwrap()[0], 1.0);
    }

    #[test]
    fn costored_pages_raw_forwarding_and_atomic_prefix_residency() {
        // 1. CoStoredPage keeps KV + raw projections atomic across zero-copy COW forks.
        let mut bank = CowPageBank::<CoStoredPage<Vec<u8>, Vec<f32>>>::new(16);
        bank.push_page(CoStoredPage::with_raw(vec![1; 32], vec![0.5; 4]), 16)
            .unwrap();
        let mut forked = bank.fork();
        assert!(forked.is_page_shared(0));
        assert!(forked.page(0).unwrap().has_raw());
        forked.page_mut(0).unwrap().raw_mut().unwrap()[0] = 9.0;
        assert_eq!(forked.cow_copies(), 1);
        assert!((bank.page(0).unwrap().raw().unwrap()[0] - 0.5).abs() < 1e-6);

        // 2. Pre-scatter RAW forwarding (InferGen Fig. 5(b)): slot 37 maps to in-flight batch row 0.
        let committed_old = vec![0.0f32, 0.0];
        let committed_other = vec![7.0f32, 8.0];
        let active_batch = vec![vec![1.5f32, 2.5], vec![3.5f32, 4.5]];
        let fwd = BatchSlotForwarder::new([(37, 0), (41, 1)], &active_batch).unwrap();
        let (val_37, was_fwd_37) = fwd.resolve(37, || &committed_old);
        assert!(was_fwd_37);
        assert_eq!(val_37, &active_batch[0]);
        let (val_12, was_fwd_12) = fwd.resolve(12, || &committed_other);
        assert!(!was_fwd_12);
        assert_eq!(val_12, &committed_other);

        // 3. Atomic multi-state prefix residency (InferGen §6.3).
        let mut reg = AtomicPrefixRegistry::<&str>::new();
        let kv0 = StateResourceId::KvPage(10);
        let kv1 = StateResourceId::KvPage(11);
        let gdn = StateResourceId::CarryCheckpoint(100);
        let conv = StateResourceId::ConvRing(200);
        reg.mark_resident(kv0);
        reg.mark_resident(gdn);
        // Registration MUST fail when kv1 is not yet resident (no partial-state zombies).
        assert!(!reg.register(1, "p1", [kv0, kv1, gdn]));
        assert!(reg.is_empty());

        reg.mark_resident(kv1);
        reg.mark_resident(conv);
        assert!(reg.register(1, "p1", [kv0, kv1, gdn]));
        assert!(reg.register(2, "p2", [kv0, conv]));
        assert_eq!(reg.len(), 2);

        // Evicting shared kv0 atomically invalidates BOTH prefixes 1 and 2!
        let dropped = reg.evict_resource(kv0);
        assert_eq!(dropped, vec![1, 2]);
        assert!(reg.is_empty());
        assert!(reg.get(1).is_none());
        assert!(reg.get(2).is_none());
    }
}
