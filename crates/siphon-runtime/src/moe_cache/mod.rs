//! Architecture-agnostic MoE expert cache infrastructure shared across NVIDIA CUDA
//! (hybrid GPU VRAM + host DDR5 `T16` offload) and Apple Silicon Metal (wired unified-memory
//! SLRU slab + direct `F_NOCACHE` NVMe `pread`).
//!
//! Components:
//! - [`MoeCacheStats`]: unified residency, hit-rate, prefetch, promotion, eviction, and I/O telemetry.
//! - [`ExpertSlruTracker`]: pure-host SLRU + aged-TinyLFU (`freq >>= 1` every 512 ticks) metadata
//!   engine with Zipfian hot-expert pre-warming and in-step slot pinning.
//! - [`ExpertBackingStore`], [`MoeLayerGeometry`], [`LayerExpertQuantSpec`], and
//!   [`plan_layer_expert_slots`]: generic budget planning across arbitrary MoE layers.
//! - [`t16_store`]: zero-copy `mmap` / owned-RAM packed `T16` weight store.
//! - [`cuda`] / [`metal`]: backend-specific async DMA / NVMe prefetch pools.

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod t16_store;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Decay interval bitmask (in ticks) for aged-TinyLFU frequency counters (`freq >>= 1` every 512 ticks).
pub const FREQ_DECAY_TICK_MASK: u64 = 511;

/// Sentinel slot ID meaning "not currently resident in device cache".
const ABSENT_SLOT: i32 = -1;
/// Sentinel expert ID meaning "empty / unassigned physical slot".
const EMPTY_EXPERT: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// 1. Unified MoE Cache Telemetry
// ---------------------------------------------------------------------------

/// Unified residency, hit-rate, prefetch, and I/O telemetry across CUDA Hybrid MoE and Metal
/// Wired Expert SLRU caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeCacheStats {
    /// Number of MoE layers operating with a budgeted expert cache (`cap_slots < num_experts`).
    pub num_layers: usize,
    /// Minimum physical cache slot capacity across cached layers.
    pub slots_per_layer_min: usize,
    /// Maximum physical cache slot capacity across cached layers.
    pub slots_per_layer_max: usize,
    /// Sum of physical cache slots across all cached layers.
    pub total_slots: usize,
    /// Sum of logical routed experts across all cached layers.
    pub total_experts: usize,
    /// Maximum logical routed experts in any single cached layer.
    pub total_experts_per_layer: usize,
    /// Total device / wired GPU bytes dedicated to cached expert slabs.
    pub device_cache_bytes: u64,
    /// Total backing-store bytes (host mmap / disk) for all routed experts.
    pub backing_store_bytes: u64,
    /// Total routed expert lookups (`hits + misses`).
    pub total_expert_calls: u64,
    /// Expert lookups served from resident device cache without a cold miss.
    pub hits: u64,
    /// Expert lookups that missed device cache (served on host CPU or fetched from NVMe).
    pub misses: u64,
    /// Speculative lookahead prefetch operations launched.
    pub prefetch_launched: u64,
    /// Lookahead prefetches subsequently hit by router demand.
    pub prefetch_hits: u64,
    /// Demand-triggered recurring-miss promotions into device cache.
    pub promotions: u64,
    /// Evictions performed to admit new experts into full cache slabs.
    pub evictions: u64,
    /// Backing-store payload bytes transferred (e.g. NVMe `pread` or PCIe HtoD).
    pub bytes_read: u64,
    /// Cumulative synchronous host I/O wait time in nanoseconds.
    pub io_wait_ns: u64,
}

impl MoeCacheStats {
    /// Fraction of routed expert invocations served from device cache (`0.0..=1.0`).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.total_expert_calls.max(self.hits + self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    /// Fraction of launched lookahead prefetches that resulted in a cache hit (`0.0..=1.0`).
    #[must_use]
    pub fn prefetch_hit_rate(&self) -> f64 {
        if self.prefetch_launched == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / self.prefetch_launched as f64
        }
    }

    /// Merges per-layer stats `other` into this aggregate.
    pub fn merge(&mut self, other: &Self) {
        if other.num_layers == 0 {
            return;
        }
        if self.num_layers == 0 {
            self.slots_per_layer_min = other.slots_per_layer_min;
        } else {
            self.slots_per_layer_min = self.slots_per_layer_min.min(other.slots_per_layer_min);
        }
        self.num_layers += other.num_layers;
        self.slots_per_layer_max = self.slots_per_layer_max.max(other.slots_per_layer_max);
        self.total_slots += other.total_slots;
        self.total_experts += other.total_experts;
        self.total_experts_per_layer = self
            .total_experts_per_layer
            .max(other.total_experts_per_layer);
        self.device_cache_bytes += other.device_cache_bytes;
        self.backing_store_bytes += other.backing_store_bytes;
        self.total_expert_calls += other.total_expert_calls;
        self.hits += other.hits;
        self.misses += other.misses;
        self.prefetch_launched += other.prefetch_launched;
        self.prefetch_hits += other.prefetch_hits;
        self.promotions += other.promotions;
        self.evictions += other.evictions;
        self.bytes_read += other.bytes_read;
        self.io_wait_ns += other.io_wait_ns;
    }

    /// Formats a concise single-line summary of cache residency and hit rates.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        let slots_str = if self.slots_per_layer_min == self.slots_per_layer_max {
            format!(
                "{}/{}",
                self.slots_per_layer_min, self.total_experts_per_layer
            )
        } else {
            format!(
                "{}..{}/{}",
                self.slots_per_layer_min, self.slots_per_layer_max, self.total_experts_per_layer
            )
        };
        let total_calls = self.total_expert_calls.max(self.hits + self.misses);
        if total_calls == 0 {
            format!(
                "[moe-cache] layers={} slots/layer={slots_str} | cache={:.2} GiB | backing={:.2} GiB",
                self.num_layers,
                self.device_cache_bytes as f64 / GIB,
                self.backing_store_bytes as f64 / GIB,
            )
        } else {
            let miss_pct = 100.0 * (self.misses as f64 / total_calls as f64);
            format!(
                "[moe-cache] layers={} slots/layer={slots_str} | cache={:.2} GiB | backing={:.2} GiB | calls={total_calls} hit={:.1}% miss={miss_pct:.1}% pf_hit={:.1}% ({}/{}) prom={} evict={}",
                self.num_layers,
                self.device_cache_bytes as f64 / GIB,
                self.backing_store_bytes as f64 / GIB,
                100.0 * self.hit_rate(),
                100.0 * self.prefetch_hit_rate(),
                self.prefetch_hits,
                self.prefetch_launched,
                self.promotions,
                self.evictions,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Geometry, Backing Store Trait & Budget Slot Planner
// ---------------------------------------------------------------------------

/// Dimensional geometry of a single MoE layer's routed experts (`W1`, `W3`, `W2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLayerGeometry {
    /// Total number of routed experts in the layer.
    pub num_experts: usize,
    /// Model hidden dimension (`d`).
    pub hidden: usize,
    /// Per-expert intermediate dimension (`inter`).
    pub inter: usize,
}

/// Quantized byte-footprint descriptor for one MoE layer fed into [`plan_layer_expert_slots`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerExpertQuantSpec {
    /// Zero-indexed decoder layer ID.
    pub layer_id: usize,
    /// Routed expert matrix geometry.
    pub geometry: MoeLayerGeometry,
    /// Active experts routed per token (`top_k`).
    pub top_k: usize,
    /// Total packed bytes for a single routed expert (`W1 + W3 + W2`, codes + scales).
    pub bytes_per_expert: usize,
}

/// Generic host/disk backing store supplying quantized expert weights for one MoE layer.
pub trait ExpertBackingStore: Send + Sync {
    /// Number of routed experts stored for this layer.
    fn num_experts(&self) -> usize;
    /// Packed byte size of one routed expert (`W1 + W3 + W2`).
    fn bytes_per_expert(&self) -> usize;
    /// Total payload bytes across all routed experts in this layer.
    fn total_bytes(&self) -> u64;
}

/// Computes per-layer cached expert slot caps (`layer_id -> cap_slots`) by dividing `budget_bytes`
/// evenly across `layers`.
///
/// Only layers with `num_experts > 1`, `bytes_per_expert > 0`, and `cap_slots < num_experts` are
/// inserted into the returned map (layers whose full expert set fits remain unbudgeted / fully
/// resident).
#[must_use]
pub fn plan_layer_expert_slots(
    budget_bytes: u64,
    layers: &[LayerExpertQuantSpec],
) -> BTreeMap<usize, usize> {
    let eligible: Vec<&LayerExpertQuantSpec> = layers
        .iter()
        .filter(|l| l.geometry.num_experts > 1 && l.bytes_per_expert > 0)
        .collect();
    let mut plan = BTreeMap::new();
    if eligible.is_empty() {
        return plan;
    }
    let per_layer_budget = budget_bytes / (eligible.len() as u64).max(1);
    for l in eligible {
        let n_exp = l.geometry.num_experts;
        let bpe = l.bytes_per_expert as u64;
        let raw_slots = (per_layer_budget / bpe.max(1)) as usize;
        if raw_slots < n_exp {
            let slots = raw_slots.clamp(1, n_exp - 1);
            plan.insert(l.layer_id, slots);
        }
    }
    plan
}

/// Computes proportional per-layer physical slot counts (aligned with `layers`) for wired GPU
/// caches (e.g. Apple Silicon Metal SLRU) where every active step's `top_k` experts must be
/// simultaneously resident in the slab.
#[must_use]
pub fn plan_layer_expert_slots_proportional(
    budget_bytes: Option<u64>,
    slots_override: Option<usize>,
    layers: &[LayerExpertQuantSpec],
) -> Vec<usize> {
    if let Some(fixed) = slots_override {
        return layers
            .iter()
            .map(|l| fixed.clamp(l.top_k.max(1), l.geometry.num_experts.max(1)))
            .collect();
    }
    let Some(budget) = budget_bytes else {
        return layers.iter().map(|l| l.geometry.num_experts).collect();
    };
    let total_full: u128 = layers
        .iter()
        .map(|l| (l.bytes_per_expert as u128) * (l.geometry.num_experts as u128))
        .sum();
    if total_full == 0 || u128::from(budget) >= total_full {
        return layers.iter().map(|l| l.geometry.num_experts).collect();
    }
    let ratio = (budget as f64) / (total_full as f64);
    layers
        .iter()
        .map(|l| {
            let ne = l.geometry.num_experts;
            let min_safe = (l.top_k * 2).max(1);
            #[expect(
                clippy::cast_sign_loss,
                reason = "budget and total_full are non-negative so ratio >= 0.0"
            )]
            let target = ((ne as f64) * ratio).floor() as usize;
            target.clamp(min_safe.min(ne), ne)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 3. Pure-Host SLRU + Aged-TinyLFU Tracker
// ---------------------------------------------------------------------------

/// Pure-host SLRU + aged-TinyLFU expert residency metadata tracker.
///
/// Deduplicates residency maps, recency ticks, periodic `freq >>= 1` aging every 512 ticks,
/// Zipfian victim protection, in-step pinning, 2-hit miss promotion counters, and `hot_order`
/// pre-warming across CUDA Hybrid MoE and Metal Wired Expert SLRU caches.
#[derive(Debug, Clone)]
pub struct ExpertSlruTracker {
    num_experts: usize,
    cap_slots: usize,
    expert_to_slot: Vec<i32>,
    slot_to_expert: Vec<u32>,
    last_used: Vec<u64>,
    pinned_tick: Vec<Option<u64>>,
    tick: u64,
    miss_hits: Vec<u16>,
    /// Aged access frequency per expert (`>> 1` every 512 ticks) for TinyLFU victim protection.
    freq: Vec<u16>,
    slot_loading: Vec<bool>,
    slot_prefetched_unused: Vec<bool>,
    last_active: Vec<u32>,
}

impl ExpertSlruTracker {
    /// Creates a tracker with all `cap_slots` initially empty (lazy-fill mode, e.g. Metal SLRU).
    #[must_use]
    pub fn new_empty(num_experts: usize, cap_slots: usize) -> Self {
        Self {
            num_experts,
            cap_slots,
            expert_to_slot: vec![ABSENT_SLOT; num_experts],
            slot_to_expert: vec![EMPTY_EXPERT; cap_slots],
            last_used: vec![0; cap_slots],
            pinned_tick: vec![None; cap_slots],
            tick: 0,
            miss_hits: vec![0; num_experts],
            freq: vec![0; num_experts],
            slot_loading: vec![false; cap_slots],
            slot_prefetched_unused: vec![false; cap_slots],
            last_active: Vec::new(),
        }
    }

    /// Creates a pre-warmed tracker populating slots `0..cap_slots` from `hot_order` (filling any
    /// remaining slots in ascending expert-ID order), returning `(tracker, selected_experts)`.
    #[must_use]
    pub fn new_prewarmed(
        num_experts: usize,
        cap_slots: usize,
        hot_order: Option<&[usize]>,
    ) -> (Self, Vec<usize>) {
        let mut selected = Vec::with_capacity(cap_slots);
        if let Some(order) = hot_order {
            let mut seen = vec![false; num_experts];
            for &eid in order {
                if selected.len() >= cap_slots {
                    break;
                }
                if eid < num_experts && !seen[eid] {
                    seen[eid] = true;
                    selected.push(eid);
                }
            }
            for (eid, &used) in seen.iter().enumerate() {
                if selected.len() >= cap_slots {
                    break;
                }
                if !used {
                    selected.push(eid);
                }
            }
        } else {
            selected.extend(0..cap_slots.min(num_experts));
        }

        let mut tracker = Self::new_empty(num_experts, cap_slots);
        for (slot, &eid) in selected.iter().enumerate() {
            tracker.expert_to_slot[eid] = i32::try_from(slot).expect("slot fits i32");
            tracker.slot_to_expert[slot] = u32::try_from(eid).expect("expert_id fits u32");
        }
        (tracker, selected)
    }

    /// Total logical routed experts tracked.
    #[inline]
    #[must_use]
    pub const fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Physical cache slot capacity.
    #[inline]
    #[must_use]
    pub const fn cap_slots(&self) -> usize {
        self.cap_slots
    }

    /// Current logical tick counter.
    #[inline]
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Advances the logical tick counter by 1 and halves all TinyLFU frequency counters (`>> 1`)
    /// every 512 ticks when `age_freq` is `true`.
    pub fn advance_tick(&mut self, age_freq: bool) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        if age_freq && (self.tick & FREQ_DECAY_TICK_MASK) == 0 {
            for f in &mut self.freq {
                *f >>= 1;
            }
        }
        self.tick
    }

    /// Returns the physical slot holding `expert_id`, or `None` if absent.
    #[inline]
    #[must_use]
    pub fn slot_of(&self, expert_id: usize) -> Option<usize> {
        self.expert_to_slot
            .get(expert_id)
            .copied()
            .and_then(|s| usize::try_from(s).ok())
    }

    /// Returns the expert ID currently mapped to `slot`, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn resident_expert(&self, slot: usize) -> Option<usize> {
        self.slot_to_expert
            .get(slot)
            .copied()
            .filter(|&e| e != EMPTY_EXPERT)
            .map(|e| e as usize)
    }

    /// Returns whether `slot` is currently undergoing an asynchronous load.
    #[inline]
    #[must_use]
    pub fn is_slot_loading(&self, slot: usize) -> bool {
        self.slot_loading.get(slot).copied().unwrap_or(false)
    }

    /// Sets the `in-flight loading` flag on `slot`.
    #[inline]
    pub fn set_slot_loading(&mut self, slot: usize, loading: bool) {
        self.slot_loading[slot] = loading;
    }

    /// Returns the aged frequency counter for `expert_id`.
    #[inline]
    #[must_use]
    pub fn freq_of(&self, expert_id: usize) -> u16 {
        self.freq.get(expert_id).copied().unwrap_or(0)
    }

    /// Saturating-increments the aged TinyLFU frequency counter for `expert_id`.
    #[inline]
    pub fn record_freq(&mut self, expert_id: usize) {
        if let Some(f) = self.freq.get_mut(expert_id) {
            *f = f.saturating_add(1);
        }
    }

    /// Returns whether `slot` is pinned at or after `at_tick`.
    #[inline]
    #[must_use]
    pub fn is_slot_pinned(&self, slot: usize, at_tick: u64) -> bool {
        self.pinned_tick
            .get(slot)
            .copied()
            .flatten()
            .is_some_and(|pt| pt >= at_tick)
    }

    /// Returns the number of slots currently pinned at or after `at_tick`.
    #[inline]
    #[must_use]
    pub fn pinned_slot_count(&self, at_tick: u64) -> usize {
        self.pinned_tick
            .iter()
            .filter(|pt| pt.is_some_and(|t| t >= at_tick))
            .count()
    }

    /// Updates recency (`last_used[slot] = tick`) and clears consecutive miss hits without
    /// consuming the `slot_prefetched_unused` attribution flag (used when an async DMA hit is
    /// still in flight).
    #[inline]
    pub fn touch_recency(&mut self, slot: usize, expert_id: usize) {
        self.last_used[slot] = self.tick;
        self.miss_hits[expert_id] = 0;
    }

    /// Records a cache hit on `(slot, expert_id)`.
    ///
    /// - When `admit` is `true`, updates `last_used[slot] = tick`, clears `miss_hits[expert_id]`,
    ///   and increments `freq[expert_id]` when `track_freq` is `true`.
    /// - When `pin_current` is `true`, pins `slot` at `tick` so it cannot be evicted during the
    ///   current step's miss resolution.
    /// - Returns `true` if this hit consumed an unused lookahead prefetch.
    pub fn touch_hit(
        &mut self,
        slot: usize,
        expert_id: usize,
        admit: bool,
        track_freq: bool,
        pin_current: bool,
    ) -> bool {
        if admit {
            self.last_used[slot] = self.tick;
            self.miss_hits[expert_id] = 0;
            if track_freq {
                self.freq[expert_id] = self.freq[expert_id].saturating_add(1);
            }
        }
        if pin_current {
            self.pinned_tick[slot] = Some(self.tick);
        }
        if self.slot_prefetched_unused[slot] {
            self.slot_prefetched_unused[slot] = false;
            true
        } else {
            false
        }
    }

    /// Increments and returns the consecutive miss-hit counter for `expert_id` (used for
    /// 2-hit recurring-miss promotion).
    #[inline]
    pub fn record_miss_hit(&mut self, expert_id: usize) -> u16 {
        let mh = self.miss_hits[expert_id].saturating_add(1);
        self.miss_hits[expert_id] = mh;
        mh
    }

    /// Selects a victim slot for eviction using SLRU + aged-TinyLFU Zipf protection:
    /// 1. Prefers any completely empty non-loading slot immediately.
    /// 2. Otherwise chooses the minimum `(slot_prefetched_unused, freq_tier, last_used, slot)`
    ///    among non-loading slots not in `protected_experts`, with `last_used < max_evict_tick`
    ///    (if set) and `pinned_tick < skip_pinned_at` (if set).
    #[must_use]
    pub fn select_victim(
        &self,
        protected_experts: &[usize],
        max_evict_tick: Option<u64>,
        freq_protected: bool,
        skip_pinned_at: Option<u64>,
    ) -> Option<usize> {
        for s in 0..self.cap_slots {
            if !self.slot_loading[s] && self.slot_to_expert[s] == EMPTY_EXPERT {
                return Some(s);
            }
        }

        let mut best: Option<(bool, u16, u64, usize)> = None;
        for s in 0..self.cap_slots {
            if self.slot_loading[s] {
                continue;
            }
            if let Some(pin_epoch) = skip_pinned_at
                && self.pinned_tick[s].is_some_and(|pt| pt >= pin_epoch)
            {
                continue;
            }
            if let Some(cutoff) = max_evict_tick
                && self.last_used[s] >= cutoff
            {
                continue;
            }
            let resident = self.slot_to_expert[s] as usize;
            if protected_experts.contains(&resident) {
                continue;
            }
            let freq_tier = if freq_protected {
                (self.freq[resident] >> 1).min(8)
            } else {
                0
            };
            let key = (
                self.slot_prefetched_unused[s],
                freq_tier,
                self.last_used[s],
                s,
            );
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, slot)| slot)
    }

    /// Evicts any resident expert currently in `slot`, marks `slot` as loading, and returns
    /// `Some(evicted_expert_id)` if an expert was displaced.
    pub fn reserve_victim(&mut self, slot: usize) -> Option<usize> {
        let old = self.slot_to_expert[slot];
        let evicted = if old == EMPTY_EXPERT {
            None
        } else {
            let old_idx = old as usize;
            if self.expert_to_slot[old_idx] == i32::try_from(slot).unwrap_or(-1) {
                self.expert_to_slot[old_idx] = ABSENT_SLOT;
            }
            self.slot_to_expert[slot] = EMPTY_EXPERT;
            Some(old_idx)
        };
        self.slot_loading[slot] = true;
        self.slot_prefetched_unused[slot] = false;
        self.pinned_tick[slot] = None;
        evicted
    }

    /// Maps `expert_id` into `slot` (either synchronously when `loading = false` or while an
    /// async read is in flight when `loading = true`), preserving the 1-to-1 residency bijection.
    pub fn install_expert(
        &mut self,
        slot: usize,
        expert_id: usize,
        from_prefetch: bool,
        loading: bool,
        pin_current: bool,
    ) {
        let slot_i32 = i32::try_from(slot).expect("slot fits i32");
        let exp_u32 = u32::try_from(expert_id).expect("expert_id fits u32");

        // Maintain bijection if `slot` still held a different resident expert.
        let prev_exp = self.slot_to_expert[slot];
        if prev_exp != EMPTY_EXPERT && prev_exp != exp_u32 {
            let prev_idx = prev_exp as usize;
            if self.expert_to_slot[prev_idx] == slot_i32 {
                self.expert_to_slot[prev_idx] = ABSENT_SLOT;
            }
        }
        // Maintain bijection if `expert_id` was previously mapped to another physical slot.
        if let Ok(prev_slot) = usize::try_from(self.expert_to_slot[expert_id])
            && prev_slot != slot
        {
            if self.slot_to_expert[prev_slot] == exp_u32 {
                self.slot_to_expert[prev_slot] = EMPTY_EXPERT;
            }
            self.slot_loading[prev_slot] = false;
            self.slot_prefetched_unused[prev_slot] = false;
            self.pinned_tick[prev_slot] = None;
        }

        self.expert_to_slot[expert_id] = slot_i32;
        self.slot_to_expert[slot] = exp_u32;
        self.last_used[slot] = self.tick;
        self.pinned_tick[slot] = pin_current.then_some(self.tick);
        self.slot_loading[slot] = loading;
        self.slot_prefetched_unused[slot] = from_prefetch;
        self.miss_hits[expert_id] = 0;
        if !from_prefetch {
            self.freq[expert_id] = self.freq[expert_id].saturating_add(1);
        }
    }

    /// Rolls back a speculative prefetch reservation if `slot` is still loading `expected_expert`.
    pub fn rollback_loading_slot(&mut self, slot: usize, expected_expert: usize) {
        if self.slot_loading[slot] && self.slot_to_expert[slot] == expected_expert as u32 {
            self.slot_loading[slot] = false;
            self.slot_prefetched_unused[slot] = false;
            self.pinned_tick[slot] = None;
            self.slot_to_expert[slot] = EMPTY_EXPERT;
            if self.expert_to_slot[expected_expert] == i32::try_from(slot).unwrap_or(-1) {
                self.expert_to_slot[expected_expert] = ABSENT_SLOT;
            }
        }
    }

    /// Records the most recently active experts (truncated to `limit`) for layer-ahead prefetch.
    pub fn set_last_active(&mut self, experts: &[u32], limit: usize) {
        self.last_active.clear();
        self.last_active.extend(experts.iter().copied().take(limit));
    }

    /// Most recently active experts recorded by [`Self::set_last_active`].
    #[inline]
    #[must_use]
    pub fn last_active(&self) -> &[u32] {
        &self.last_active
    }
}

/// Optionally loads per-layer Zipfian hot-expert pre-warming order from `SIPHON_HYBRID_FREQ_JSON`
/// or `<model_dir>/expert_hot_order.json`.
#[must_use]
pub fn load_hot_order_optional(model_dir: &Path) -> HashMap<usize, Vec<usize>> {
    let mut out = HashMap::new();
    let candidate = std::env::var_os("SIPHON_HYBRID_FREQ_JSON")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = model_dir.join("expert_hot_order.json");
            p.is_file().then_some(p)
        });
    let Some(path) = candidate else {
        return out;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return out;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return out;
    };
    if let Some(arr) = val.get("layers").and_then(serde_json::Value::as_array) {
        for item in arr {
            let Some(lid) = item
                .get("layer_id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if let Some(counts) = item.get("counts").and_then(serde_json::Value::as_array) {
                let mut pairs: Vec<(usize, u64)> = counts
                    .iter()
                    .enumerate()
                    .map(|(idx, c)| (idx, c.as_u64().unwrap_or(0)))
                    .collect();
                pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                out.insert(lid, pairs.into_iter().map(|(i, _)| i).collect());
            } else if let Some(order) = item.get("order").and_then(serde_json::Value::as_array) {
                let ids: Vec<usize> = order
                    .iter()
                    .filter_map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                    .collect();
                if !ids.is_empty() {
                    out.insert(lid, ids);
                }
            }
        }
    } else if let Some(map) = val.get("layers").and_then(serde_json::Value::as_object) {
        for (k, v) in map {
            let Ok(lid) = k.parse::<usize>() else {
                continue;
            };
            if let Some(order) = v.as_array() {
                let ids: Vec<usize> = order
                    .iter()
                    .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                    .collect();
                if !ids.is_empty() {
                    out.insert(lid, ids);
                }
            }
        }
    }
    if !out.is_empty() {
        eprintln!(
            "[moe-cache] loaded Zipfian hot-expert pre-warm order for {} layers from {}",
            out.len(),
            path.display()
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::EngramLayout;
    use crate::moe_cache::t16_store::{ExpertTensorSpec, T16WeightStore, t16_expert_strides};

    #[test]
    fn expert_slru_tracker_prewarm_zipf_protection_and_aging() {
        let hot_order = [5usize, 2, 7, 1, 0];
        let (mut tr, selected) = ExpertSlruTracker::new_prewarmed(8, 3, Some(&hot_order));
        assert_eq!(selected, vec![5, 2, 7]);
        assert_eq!(tr.slot_of(5), Some(0));
        assert_eq!(tr.slot_of(2), Some(1));
        assert_eq!(tr.slot_of(7), Some(2));
        assert_eq!(tr.slot_of(0), None);

        // Build high Zipf frequency on expert 5 (slot 0) while expert 2 (slot 1) is cold.
        for _ in 0..10 {
            tr.advance_tick(true);
            assert!(!tr.touch_hit(0, 5, true, true, false));
        }
        // Touch expert 7 (slot 2) once so its last_used is newer than expert 5, but freq is lower.
        tr.advance_tick(true);
        tr.touch_hit(2, 7, true, true, false);

        // Under frequency-protected eviction, slot 1 (expert 2, freq=0) must be evicted first.
        let v0 = tr.select_victim(&[], None, true, None).unwrap();
        assert_eq!(v0, 1);
        assert_eq!(tr.reserve_victim(v0), Some(2));
        assert!(tr.is_slot_loading(v0));
        tr.install_expert(v0, 3, true, false, false);
        assert_eq!(tr.slot_of(2), None);
        assert_eq!(tr.slot_of(3), Some(1));

        // Next hit on prefetched slot 1 reports `prefetch_hit = true` once, then `false`.
        tr.advance_tick(true);
        assert!(tr.touch_hit(1, 3, true, true, true));
        assert!(!tr.touch_hit(1, 3, true, true, true));

        // Slot 1 is pinned at current tick, so skip_pinned_at = Some(cur_tick) must skip it,
        // and Zipf protection keeps high-frequency slot 0 (expert 5) over slot 2 (expert 7).
        let cur = tr.tick();
        let v1 = tr.select_victim(&[], None, true, Some(cur)).unwrap();
        assert_eq!(v1, 2);

        // Advance to tick 512 and verify `freq >>= 1` aging fires cleanly.
        let freq_before = tr.freq_of(5);
        assert!(freq_before >= 10);
        while (tr.tick() & FREQ_DECAY_TICK_MASK) != 0 {
            tr.advance_tick(true);
        }
        assert_eq!(tr.freq_of(5), freq_before >> 1);
    }

    #[test]
    fn plan_layer_expert_slots_equal_and_proportional() {
        let layers = vec![
            LayerExpertQuantSpec {
                layer_id: 0,
                geometry: MoeLayerGeometry {
                    num_experts: 64,
                    hidden: 512,
                    inter: 512,
                },
                top_k: 4,
                bytes_per_expert: 1024,
            },
            LayerExpertQuantSpec {
                layer_id: 1,
                geometry: MoeLayerGeometry {
                    num_experts: 64,
                    hidden: 512,
                    inter: 512,
                },
                top_k: 4,
                bytes_per_expert: 2048,
            },
        ];

        // 48 KiB total -> 24 KiB per layer -> layer 0 gets 24 slots, layer 1 gets 12 slots.
        let equal = plan_layer_expert_slots(48 * 1024, &layers);
        assert_eq!(equal.get(&0), Some(&24));
        assert_eq!(equal.get(&1), Some(&12));

        // Generous budget fits everything -> map is empty (full resident).
        let full = plan_layer_expert_slots(1024 * 1024, &layers);
        assert!(full.is_empty());

        // Proportional planner scales slots proportionally and respects `top_k * 2` floor.
        let prop = plan_layer_expert_slots_proportional(Some(96 * 1024), None, &layers);
        assert_eq!(prop.len(), 2);
        assert!(prop[0] >= 8 && prop[0] < 64);
        assert_eq!(prop[0], prop[1]);

        let fixed = plan_layer_expert_slots_proportional(None, Some(10), &layers);
        assert_eq!(fixed, vec![10, 10]);
    }

    #[test]
    fn t16_weight_store_in_memory_and_engram_layout_from_spec() {
        let geom = MoeLayerGeometry {
            num_experts: 4,
            hidden: 256,
            inter: 256,
        };
        let spec = ExpertTensorSpec {
            w1_k: 4,
            w3_k: 4,
            w2_k: 3,
            group_shift: 8,
            geometry: geom,
        };
        let [w1c, w1s, w3c, w3s, w2c, w2s] =
            t16_expert_strides(4, 4, 3, 8, geom.hidden, geom.inter).expect("valid strides");
        let store = T16WeightStore::from_raw_parts(
            spec,
            vec![0x11; 4 * w1c],
            vec![0x22; 4 * w1s],
            vec![0x33; 4 * w3c],
            vec![0x44; 4 * w3s],
            vec![0x55; 4 * w2c],
            vec![0x66; 4 * w2s],
        )
        .expect("build T16WeightStore");

        assert_eq!(store.num_experts(), 4);
        assert_eq!(store.bytes_per_expert(), w1c + w1s + w3c + w3s + w2c + w2s);
        assert_eq!(store.total_bytes(), (4 * store.bytes_per_expert()) as u64);

        let v2 = store.expert_view(2);
        assert_eq!(v2.w1_codes.len(), w1c);
        assert_eq!(v2.w2_codes.len(), w2c);
        assert_eq!(v2.w1_codes[0], 0x11);
        assert_eq!(v2.w2_scales_le[0], 0x66);

        let pref = store.prefix_slices(2);
        assert_eq!(pref[0].len(), 2 * w1c);
        assert_eq!(pref[5].len(), 2 * w2s);

        let engram_spec = siphon::EngramSpec {
            layer_ids: vec![1, 14],
            max_ngram_size: 4,
            vocab_size: 101,
            n_heads: 4,
            head_dim: 64,
            num_embeddings: Vec::new(),
            kernel_size: 4,
        };
        let layout = EngramLayout::from_spec(&engram_spec).expect("build EngramLayout from spec");
        assert_eq!(layout.layer_ids, vec![1, 14]);
        assert_eq!(layout.n_hash_cols(), 12);
        assert_eq!(layout.head_dim, 64);
    }
}
