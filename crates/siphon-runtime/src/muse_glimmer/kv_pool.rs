//! Multi-slot shared global KV pool glue, SWA-2048+32 ring snapshots, and cached prefill for CUDA.

use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaSlice;
use siphon::vision::PreparedImage;

use crate::kv_pool::{PrefixReusePlan, plan_snapshot_cuts};

pub(super) use super::LayerKvCache;
use super::MuseGlimmerCudaModel;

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

    /// Ensures `slot` has room in the shared global KV pool to append `extra` tokens beyond
    /// its current `pos`, dynamically extending `global_end` into adjacent free space when
    /// available.
    pub(super) fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
        self.slots.ensure_slot_growth(slot, extra)
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` tokens in the shared global
    /// KV pool without evicting any active slot.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        self.slots.can_admit_slot(slot, need_tokens)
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
        let preserved = self
            .slots
            .reserve_slot_global_span(slot, need_tokens, has_warm_prefix)?;
        if !preserved
            && slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
        Ok(preserved)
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
        let df_bytes: Vec<usize> = if slot == 0 {
            self.dflash
                .as_ref()
                .map_or_else(Vec::new, |d| d.kv_k.iter().map(CudaSlice::len).collect())
        } else {
            Vec::new()
        };
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;

        let mut snap =
            self.slots[slot].acquire_snapshot_buffer(swa_layers, self.swa_slot_bytes, &df_bytes);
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
            match self
                .slots
                .plan_prefix_reuse(slot, cache_key, self.cfg.sliding_window)
            {
                PrefixReusePlan::Live(live_usable) => {
                    self.slots[slot].pos = live_usable;
                    self.slots[slot].live_tokens.truncate(live_usable);
                    if slot == 0
                        && let Some(df) = self.dflash.as_mut()
                    {
                        df.ctx_len = live_usable;
                    }
                    live_usable
                }
                PrefixReusePlan::RestoreSnapshot { idx, .. } => {
                    self.restore_swa_snapshot_for_slot(slot, idx)?
                }
                PrefixReusePlan::Reset => {
                    self.reset_slot(slot);
                    0
                }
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

        let snap_cuts = plan_snapshot_cuts(save_points, cached_tokens, tokens.len());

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
