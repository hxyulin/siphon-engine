//! Multi-slot shared global KV pool, SWA-2048+32 ring state, and host-RAM LRU prefix snapshots.

use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::CudaSlice;
use siphon::vision::PreparedImage;

use super::{MAX_SWA_SNAPSHOTS, MuseGlimmerCudaModel, SHARED_KV_ACTIVE_HEADROOM};

pub(super) enum LayerKvCache {
    SwaBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalNvfp4 {
        k_u8: CudaSlice<u8>,
        k_sc: CudaSlice<u8>,
        v_u8: CudaSlice<u8>,
        v_sc: CudaSlice<u8>,
    },
}

impl LayerKvCache {
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::SwaBf16 { k, v } | Self::GlobalBf16 { k, v } => k.len() + v.len(),
            Self::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => k_u8.len() + k_sc.len() + v_u8.len() + v_sc.len(),
        }
    }
}

/// Host-RAM snapshot of the 39 SWA-2048 (+32 slack) target rings and optional 5 DFlash-2 SWA rings
/// (`0 B` VRAM, `~119 MiB` host RAM per entry), enabling O(1) bit-exact multi-turn prefix reuse
/// up to 1M tokens while the 13 global linear KV layers stay untouched in place.
pub(super) struct SwaPrefixSnapshot {
    pub(super) tokens: Vec<u32>,
    pub(super) swa_k: Vec<Vec<u8>>,
    pub(super) swa_v: Vec<Vec<u8>>,
    pub(super) dflash_k: Vec<Vec<u8>>,
    pub(super) dflash_v: Vec<Vec<u8>>,
}

/// Per-slot KV position, dynamic global-KV slab reservation, and host-RAM prefix cache state.
pub(super) struct SlotKvState {
    /// Whether a request is currently running in this slot (`false` once released, though
    /// `live_tokens` and `swa_snaps` remain warm for prefix reuse until overwritten).
    pub(super) active: bool,
    /// Current token count stored in this slot (`0..=global_limit()`).
    pub(super) pos: usize,
    /// Start token offset inside the shared global KV pool (`0..total_kv_cap`).
    pub(super) global_base: usize,
    /// Exclusive end token offset reserved for this slot inside `[0..total_kv_cap]`.
    pub(super) global_end: usize,
    /// Cache keys currently stored in this slot's KV (`len == pos`).
    pub(super) live_tokens: Vec<u32>,
    /// Host-RAM LRU of SWA (+ DFlash for slot 0) prefix snapshots (`0 B` VRAM).
    pub(super) swa_snaps: Vec<SwaPrefixSnapshot>,
    /// Per-slot PRNG state used by `BatchModel` sampling.
    pub(super) rng_state: u64,
}

impl SlotKvState {
    pub(super) fn new(global_base: usize, global_end: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            global_base,
            global_end,
            live_tokens: Vec::new(),
            swa_snaps: Vec::with_capacity(MAX_SWA_SNAPSHOTS),
            rng_state: 0,
        }
    }

    #[inline]
    pub(super) const fn global_limit(&self) -> usize {
        self.global_end.saturating_sub(self.global_base)
    }

    pub(super) fn invalidate(&mut self) {
        self.pos = 0;
        self.live_tokens.clear();
        self.swa_snaps.clear();
    }
}

#[derive(Clone, Copy)]
pub(super) enum ForwardKvMode<'a> {
    SingleSlot { slot: usize, pos0: usize },
    BatchedSlots { slots: &'a [usize] },
}

impl MuseGlimmerCudaModel {
    /// Current sequence position of slot 0.
    #[must_use]
    pub fn position(&self) -> usize {
        self.slots[0].pos
    }

    /// Resets KV positions for a fresh sequence on slot 0.
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    pub(super) fn reset_slot(&mut self, slot: usize) {
        self.slots[slot].pos = 0;
        self.slots[slot].live_tokens.clear();
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
    }

    /// Returns sorted, non-overlapping `[start, end)` intervals currently held by active slots
    /// other than `exclude_slot`. When `headroom` is `Some(h)`, excess unused reservation beyond
    /// `pos + h` is released.
    pub(super) fn other_active_intervals(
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
                    Some(h) => (s.global_base + s.pos + h).min(s.global_end),
                    None => s.global_end,
                };
                (s.global_base, end)
            })
            .collect();
        ivs.sort_unstable_by_key(|&(lo, _)| lo);
        ivs
    }

    /// Computes free contiguous intervals `[lo, hi)` in `[0, self.capacity)` outside `occupied`.
    pub(super) fn free_intervals(&self, occupied: &[(usize, usize)]) -> Vec<(usize, usize)> {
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
    /// down to `pos + headroom`.
    pub(super) fn trim_other_active_reservations(&mut self, exclude_slot: usize, headroom: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i != exclude_slot && s.active && s.global_end > s.global_base {
                s.global_end = (s.global_base + s.pos + headroom).min(s.global_end);
            }
        }
    }

    /// Returns `true` if `[lo, hi)` is within `[0, self.capacity]` and disjoint from all
    /// intervals in `occupied`.
    pub(super) fn span_is_free(&self, lo: usize, hi: usize, occupied: &[(usize, usize)]) -> bool {
        hi <= self.capacity && occupied.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    /// Invalidates any idle slot whose warm global KV range overlaps `[lo, hi)`.
    pub(super) fn invalidate_overlapped_idle_slots(
        &mut self,
        keep_slot: usize,
        lo: usize,
        hi: usize,
    ) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i == keep_slot || s.active {
                continue;
            }
            let s_hi = s.global_base + s.live_tokens.len();
            if s_hi > s.global_base && !(hi <= s.global_base || lo >= s_hi) {
                s.invalidate();
                s.global_base = 0;
                s.global_end = 0;
            }
        }
    }

    /// Ensures `slot` has room in the shared global KV pool to append `extra` tokens beyond
    /// its current `pos`, dynamically extending `global_end` into adjacent free space when
    /// available.
    pub(super) fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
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
        if slot >= self.max_batch || need_tokens > self.capacity {
            return false;
        }
        let occupied = self.other_active_intervals(slot, Some(32));
        let free = self.free_intervals(&occupied);
        free.iter().any(|&(lo, hi)| hi - lo >= need_tokens)
    }

    /// Reserves a contiguous global KV span for `slot` covering at least `need_tokens`,
    /// preserving `slot`'s existing `global_base` in place whenever possible for O(1) prefix
    /// cache reuse. Returns `true` if the existing `global_base` was preserved.
    pub(super) fn reserve_slot_global_span(
        &mut self,
        slot: usize,
        need_tokens: usize,
        has_warm_prefix: bool,
    ) -> Result<bool> {
        ensure!(
            need_tokens <= self.capacity,
            "prompt ({need_tokens} tokens) exceeds aggregate KV capacity ({})",
            self.capacity
        );
        // Adaptively trim other active slots' unused headroom (capped by a fair share of the
        // aggregate KV pool so no single slot starves concurrent streams on small capacities).
        let fair_headroom =
            (self.capacity / (self.max_batch * 2).max(2)).clamp(32, SHARED_KV_ACTIVE_HEADROOM);
        let headrooms = [fair_headroom, fair_headroom.min(256), 32];
        let mut chosen_occupied = Vec::new();
        let mut preserved_ok = false;
        let mut best_gap: Option<(usize, usize)> = None;
        for headroom in headrooms {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if has_warm_prefix {
                let base = self.slots[slot].global_base;
                if self.span_is_free(base, base + need_tokens, &occupied) {
                    chosen_occupied = occupied;
                    preserved_ok = true;
                    break;
                }
            }
            let free = self.free_intervals(&occupied);
            if let Some(&(lo, hi)) = free
                .iter()
                .filter(|&&(lo, hi)| hi - lo >= need_tokens)
                .max_by_key(|&&(lo, hi)| hi - lo)
            {
                best_gap = Some((lo, hi));
                break;
            }
        }

        if preserved_ok {
            let base = self.slots[slot].global_base;
            let req_end = base + need_tokens;
            let max_end = chosen_occupied
                .iter()
                .find(|&&(lo, _)| lo >= base)
                .map_or(self.capacity, |&(lo, _)| lo);
            self.slots[slot].global_end = max_end;
            self.slots[slot].active = true;
            self.invalidate_overlapped_idle_slots(slot, base, req_end);
            return Ok(true);
        }

        let Some((gap_lo, gap_hi)) = best_gap else {
            bail!(
                "no contiguous free global KV span of {need_tokens} tokens available for slot {slot} (capacity={})",
                self.capacity
            );
        };

        // Prior active slots already retain `fair_headroom` above their `pos`, so placing the
        // new slot cleanly at `gap_lo` distributes space evenly across all `max_batch` streams.
        let base = gap_lo;
        self.slots[slot].invalidate();
        self.slots[slot].global_base = base;
        self.slots[slot].global_end = gap_hi;
        self.slots[slot].active = true;
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
        self.invalidate_overlapped_idle_slots(slot, base, base + need_tokens);
        Ok(false)
    }

    /// Captures the 39 SWA-2048 (+32 slack) target rings of `slot` and (for slot 0) optional
    /// 5 DFlash-2 SWA rings into `slot`'s host-RAM LRU snapshot cache (`0 B` VRAM).
    pub(super) fn capture_swa_snapshot_for_slot(&mut self, slot: usize) -> Result<()> {
        let stream = self.gpu.stream();
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        let df_layers = if slot == 0 {
            self.dflash.as_ref().map_or(0, |d| d.kv_k.len())
        } else {
            0
        };
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;

        // Reuse matching token-prefix slot, or evict LRU (index 0) once full, or allocate fresh.
        let mut snap = if let Some(idx) = self.slots[slot]
            .swa_snaps
            .iter()
            .position(|s| s.tokens == self.slots[slot].live_tokens)
        {
            self.slots[slot].swa_snaps.remove(idx)
        } else if self.slots[slot].swa_snaps.len() >= MAX_SWA_SNAPSHOTS {
            self.slots[slot].swa_snaps.remove(0)
        } else {
            let mut swa_k = Vec::with_capacity(swa_layers);
            let mut swa_v = Vec::with_capacity(swa_layers);
            for _ in 0..swa_layers {
                swa_k.push(vec![0u8; self.swa_slot_bytes]);
                swa_v.push(vec![0u8; self.swa_slot_bytes]);
            }
            let mut dflash_k = Vec::with_capacity(df_layers);
            let mut dflash_v = Vec::with_capacity(df_layers);
            if slot == 0
                && let Some(df) = self.dflash.as_ref()
            {
                for (k, v) in df.kv_k.iter().zip(df.kv_v.iter()) {
                    dflash_k.push(vec![0u8; k.len()]);
                    dflash_v.push(vec![0u8; v.len()]);
                }
            }
            SwaPrefixSnapshot {
                tokens: Vec::new(),
                swa_k,
                swa_v,
                dflash_k,
                dflash_v,
            }
        };

        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.slots[slot].live_tokens);
        let mut s_idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtoh(&k.slice(swa_off..swa_end), &mut snap.swa_k[s_idx])?;
                stream.memcpy_dtoh(&v.slice(swa_off..swa_end), &mut snap.swa_v[s_idx])?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_ref()
        {
            for (i, (k, v)) in df.kv_k.iter().zip(df.kv_v.iter()).enumerate() {
                stream.memcpy_dtoh(k, &mut snap.dflash_k[i])?;
                stream.memcpy_dtoh(v, &mut snap.dflash_v[i])?;
            }
        }
        self.slots[slot].swa_snaps.push(snap);
        Ok(())
    }

    /// Restores `slot`'s SWA target rings (and DFlash-2 rings for slot 0) from `swa_snaps[idx]`
    /// (promoting it to MRU) to rewind `slot.pos` to `snap.tokens.len()` while keeping the 13
    /// global linear KV layers intact.
    pub(super) fn restore_swa_snapshot_for_slot(
        &mut self,
        slot: usize,
        idx: usize,
    ) -> Result<usize> {
        let snap = self.slots[slot].swa_snaps.remove(idx);
        let snap_len = snap.tokens.len();
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let stream = self.gpu.stream();
        let mut s_idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_htod(&snap.swa_k[s_idx], &mut k.slice_mut(swa_off..swa_end))?;
                stream.memcpy_htod(&snap.swa_v[s_idx], &mut v.slice_mut(swa_off..swa_end))?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            for (i, (k, v)) in df.kv_k.iter_mut().zip(df.kv_v.iter_mut()).enumerate() {
                stream.memcpy_htod(&snap.dflash_k[i], k)?;
                stream.memcpy_htod(&snap.dflash_v[i], v)?;
            }
            df.ctx_len = snap_len;
        }
        self.slots[slot].pos = snap_len;
        self.slots[slot].live_tokens.truncate(snap_len);
        self.slots[slot].swa_snaps.push(snap);
        Ok(snap_len)
    }

    /// Prefills `tokens` with exact in-place prefix caching on slot 0 (reusing live KV state
    /// or the SWA+DFlash prefix snapshot whenever `tokens` strictly extends a cached prefix)
    /// and returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_cached_with_images(tokens, tokens, &[])
    }

    /// Prefills `tokens` with optional multimodal images (`(prompt_offset, &PreparedImage)`) and
    /// exact prefix caching on slot 0 keyed by `cache_key`. Returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached_with_images(
        &mut self,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
    ) -> Result<(Vec<f32>, usize)> {
        let (logits, cached, _, _) =
            self.prefill_slot_cached_internal(0, tokens, cache_key, images, &[])?;
        Ok((logits, cached))
    }

    /// Prefills `tokens` into `slot` with exact multi-savepoint host-RAM prefix caching and
    /// selective vision encoding. Returns `(last_logits, cached_tokens, vision_seconds, vision_cached)`.
    #[expect(
        clippy::too_many_lines,
        reason = "shared-KV reservation, prefix cache lookup, selective vision encoding, and multi-savepoint prefill"
    )]
    pub(super) fn prefill_slot_cached_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
        save_points: &[usize],
    ) -> Result<(Vec<f32>, usize, f64, usize)> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            cache_key.len() == tokens.len(),
            "cache_key length {} != tokens length {}",
            cache_key.len(),
            tokens.len()
        );
        ensure!(
            tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );

        let has_warm_prefix = !self.slots[slot].live_tokens.is_empty()
            && self.slots[slot]
                .live_tokens
                .first()
                .zip(cache_key.first())
                .is_some_and(|(a, b)| a == b);
        let preserved = self.reserve_slot_global_span(slot, tokens.len(), has_warm_prefix)?;

        let cached_tokens = if preserved {
            let swa_win = self.cfg.sliding_window;
            let live_len = self.slots[slot].live_tokens.len();
            let lcp_live = self.slots[slot]
                .live_tokens
                .iter()
                .zip(cache_key.iter())
                .take_while(|(a, b)| a == b)
                .count();

            // Exact reuse from live KV state:
            // - Always exact when `lcp_live == live_tokens.len()` (strict extension of live state).
            // - Also exact for any `lcp_live < tokens.len()` if `live_tokens.len() <= swa_win`
            //   (no SWA ring slot in `0..lcp_live` has been overwritten by wrap-around).
            let live_usable = if lcp_live > 0
                && lcp_live < tokens.len()
                && (lcp_live == live_len || live_len <= swa_win)
            {
                lcp_live
            } else {
                0
            };

            // Exact reuse from the host-RAM SWA+DFlash LRU snapshot cache:
            let best_snap = self.slots[slot]
                .swa_snaps
                .iter()
                .enumerate()
                .filter_map(|(idx, snap)| {
                    let n = snap.tokens.len();
                    if n > 0
                        && n < tokens.len()
                        && live_len >= n
                        && self.slots[slot].live_tokens[..n] == snap.tokens[..]
                        && cache_key[..n] == snap.tokens[..]
                    {
                        Some((idx, n))
                    } else {
                        None
                    }
                })
                .max_by_key(|&(_, n)| n);
            let snap_usable = best_snap.map_or(0, |(_, n)| n);

            if live_usable >= snap_usable && live_usable > 0 {
                self.slots[slot].pos = live_usable;
                self.slots[slot].live_tokens.truncate(live_usable);
                if slot == 0
                    && let Some(df) = self.dflash.as_mut()
                {
                    df.ctx_len = live_usable;
                }
                live_usable
            } else if let Some((snap_idx, _)) = best_snap {
                self.restore_swa_snapshot_for_slot(slot, snap_idx)?
            } else {
                self.reset_slot(slot);
                0
            }
        } else {
            0
        };

        // Encode only images that overlap the uncached suffix `[cached_tokens..tokens.len())`.
        let mut encoded_images: Vec<(usize, CudaSlice<u8>, usize)> = Vec::new();
        let mut vision_seconds = 0.0_f64;
        let mut vision_cached = 0usize;
        if !images.is_empty() {
            let need_any = images
                .iter()
                .any(|(off, img)| off.saturating_add(img.tokens()) > cached_tokens);
            for &(off, img) in images {
                if off.saturating_add(img.tokens()) <= cached_tokens {
                    vision_cached += 1;
                }
            }
            if need_any {
                let t_vis = Instant::now();
                let vis = self.vision.as_mut().context(
                    "prompt contains images, but Muse Glimmer vision encoder is not loaded (start with --vision)",
                )?;
                for &(off, img) in images {
                    let n_vis = img.tokens();
                    if off.saturating_add(n_vis) > cached_tokens {
                        let emb = vis.encode_prepared_image_bf16(img)?;
                        encoded_images.push((off, emb, n_vis));
                    }
                }
                vision_seconds = t_vis.elapsed().as_secs_f64();
            }
        }
        let had_encoded_images = !encoded_images.is_empty();

        // Build sorted snapshot boundaries strictly within `(cached_tokens, tokens.len())`:
        // keep up to the last 2 turn-boundary `save_points` (so side-channel calls never evict
        // the prior turn boundary) plus `tokens.len() - 1` (for exact retry/continuation reuse).
        let mut snap_cuts: Vec<usize> = save_points
            .iter()
            .copied()
            .filter(|&p| p > cached_tokens && p < tokens.len() - 1)
            .collect();
        snap_cuts.sort_unstable();
        snap_cuts.dedup();
        if snap_cuts.len() > 2 {
            let keep_from = snap_cuts.len() - 2;
            snap_cuts.drain(..keep_from);
        }
        if tokens.len() - 1 > cached_tokens {
            snap_cuts.push(tokens.len() - 1);
        }

        let prefill_res = {
            let vis_spans: Vec<(usize, &CudaSlice<u8>, usize)> = encoded_images
                .iter()
                .map(|(off, buf, n)| (*off, buf, *n))
                .collect();
            let mut cursor = cached_tokens;
            for cut in snap_cuts {
                if cut > cursor {
                    self.prefill_chunks_for_slot(
                        slot,
                        &tokens[cursor..cut],
                        &cache_key[cursor..cut],
                        &vis_spans,
                        false,
                    )?;
                    self.capture_swa_snapshot_for_slot(slot)?;
                    cursor = cut;
                }
            }
            if cursor == tokens.len() - 1
                && self.slots[slot].pos > 0
                && !self.slots[slot]
                    .swa_snaps
                    .iter()
                    .any(|s| s.tokens == self.slots[slot].live_tokens)
            {
                self.capture_swa_snapshot_for_slot(slot)?;
            }
            self.prefill_chunks_for_slot(
                slot,
                &tokens[cursor..],
                &cache_key[cursor..],
                &vis_spans,
                true,
            )
        };
        drop(encoded_images);
        if had_encoded_images {
            let _ = self.gpu.trim_mem_pool();
        }
        let last_logits = prefill_res?;
        Ok((last_logits, cached_tokens, vision_seconds, vision_cached))
    }

    pub(super) fn prefill_chunks_for_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_keys: &[u32],
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
        return_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let key_chunk = &cache_keys[offset..end];
            let is_last = return_last_logits && end == tokens.len();
            let pos0 = self.slots[slot].pos;
            self.forward_target_chunk_with_vision(
                chunk,
                ForwardKvMode::SingleSlot { slot, pos0 },
                is_last,
                false,
                false,
                vision_spans,
            )?;
            if slot == 0 && self.dflash.is_some() {
                self.commit_dflash_context(pos0, chunk.len())?;
            }
            self.slots[slot].pos += chunk.len();
            self.slots[slot].live_tokens.extend_from_slice(key_chunk);
            if is_last {
                let v = self.cfg.vocab_size;
                let mut host = vec![0.0_f32; v];
                self.gpu
                    .stream()
                    .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
                last_logits = host;
            }
            offset = end;
        }
        Ok(last_logits)
    }
}
