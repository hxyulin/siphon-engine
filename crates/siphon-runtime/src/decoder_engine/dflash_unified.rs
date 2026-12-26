//! Unified, driver-agnostic `DFlash-2` speculative drafter runtime parameterized over
//! [`DeviceDriver`].
//!
//! Replaces the duplicated CUDA (`dflash_cuda.rs`), Metal (`dflash_metal.rs`), and ROCm
//! (`dflash_rocm.rs`) drafter implementations while preserving every backend-specific fast path:
//! - CUDA & ROCm: `0 B` VRAM host selector codebooks, pitched 2D tap capture (`cuMemcpy2DAsync_v2`
//!   on CUDA), GPU coupled rejection sampling (`laminar_sample_topkp_dflash_f32`), and optional
//!   CUDA W4A4 draft-block projections.
//! - Metal: separate `tap_bufs[0..5]` + deferred `pending_ctx` fused into `draft_block`'s single
//!   command buffer via `laminar_dflash_pack_taps`, plus on-device `laminar_dflash_selector_score`.

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use super::{
    common::{DeviceEmbedTable, le_bytes_to_f32_vec, le_bytes_to_u32_vec},
    dflash_common::{
        Dflash2CommonBufs, Dflash2Geom, Dflash2HostCodebooks, Dflash2Slot, Dflash2VerifyHostInputs,
        allocate_dflash2_slots, copy_dflash_slot_snapshot_to_host, dflash_slots_byte_len,
        dflash_snapshot_layer_bytes, restore_dflash_slot_snapshot_from_host,
    },
    driver::{BufSlice, DeviceDriver, DriverAlloc, KernelArgs, KernelId, LinearCtx},
};
use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, build_dflash2_mask_block,
        dflash2_spec_from_config, dflash2_tap_index, resolve_dflash2_lm_head_params,
        verify_dflash2_from_accept_flags, verify_dflash2_stochastic, walk_dflash2_selector_lattice,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer, Dflash2BaseWeights, DflashConvWeights, DflashLinear, LinearWeight,
    },
    weight_loader::{DeviceAllocator, ShardIndex},
};

/// Selector codebook storage mode: on-device GPU lattice scoring (Metal) vs zero-VRAM host RAM
/// codebooks (CUDA & ROCm).
enum DflashSelectorMode<B> {
    Host(Dflash2HostCodebooks),
    Gpu {
        pred_cb: B,
        succ_cb: B,
        sel_scores: B,
    },
}

/// Optional device-side rejection sampling scratch (`laminar_sample_topkp_dflash_f32`).
struct DflashVerifyScratch<B> {
    draft_toks: B,
    q_rows: B,
    rng_u: B,
    out_accept: B,
    out_corr: B,
    out_bonus: B,
}

impl<B: DeviceBuffer> DflashVerifyScratch<B> {
    fn alloc<A: DeviceAllocator<Buf = B>>(alloc: &A, max_block: usize) -> Result<Self> {
        let n_slots = max_block.saturating_sub(1).max(1);
        Ok(Self {
            draft_toks: alloc.alloc_zeros(n_slots * 4)?,
            q_rows: alloc.alloc_zeros(n_slots * 16 * 4)?,
            rng_u: alloc.alloc_zeros(max_block * 2 * 4)?,
            out_accept: alloc.alloc_zeros(n_slots * 4)?,
            out_corr: alloc.alloc_zeros(n_slots * 4)?,
            out_bonus: alloc.alloc_zeros(4)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.draft_toks.byte_len()
            + self.q_rows.byte_len()
            + self.rng_u.byte_len()
            + self.out_accept.byte_len()
            + self.out_corr.byte_len()
            + self.out_bonus.byte_len()
    }
}

/// Target model buffers borrowed during [`Dflash2UnifiedState::draft_block`].
pub(super) struct DflashDraftTarget<'a, B> {
    pub spec: &'a DecoderArchSpec,
    pub embed: &'a DeviceEmbedTable<B>,
    pub lm_head: &'a LinearWeight<B>,
    pub target_logits_f32: &'a B,
    pub normed_scratch: &'a B,
    pub ctx_hidden: &'a B,
    pub ctx_k_tmp: &'a B,
    pub ctx_v_tmp: &'a B,
}

/// Unified `DFlash-2` drafter state parameterized over device buffer `B`.
pub(super) struct Dflash2UnifiedState<B> {
    pub(super) cfg: MuseGlimmerDflashConfig,
    weights: Dflash2BaseWeights<B>,
    selector: DflashSelectorMode<B>,
    slots: Vec<Dflash2Slot<B>>,
    bufs: Dflash2CommonBufs<B>,
    /// Separate per-tap buffers used when `caps.dflash_deferred_pack` is `true` (Metal).
    tap_bufs: Vec<B>,
    /// Dedicated draft logits buffer when `caps.dflash_gpu_selector` is `true` (Metal), else `None`
    /// (reuses target `logits_f32` to save VRAM on CUDA/ROCm).
    draft_logits: Option<B>,
    blk_toks: Option<B>,
    top_ids: B,
    top_vals: B,
    verify_scratch: Option<DflashVerifyScratch<B>>,
    /// Deferred target context commit `(slot, pos0, n_toks)` folded into the next `draft_block`
    /// command buffer on Metal (`caps.dflash_deferred_pack`).
    pending_ctx: Option<(usize, usize, usize)>,
    total_bytes: usize,
}

impl<B: DeviceBuffer> Dflash2UnifiedState<B> {
    /// Loads a `DFlash-2` checkpoint onto `driver`.
    pub(super) fn load<D: DeviceDriver<Buf = B>>(
        driver: &mut D,
        dir: &Path,
        target_spec: &DecoderArchSpec,
        max_chunk: usize,
        max_batch: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            !target_spec.has_mamba2()
                && !target_spec
                    .layers
                    .iter()
                    .any(|l| matches!(l.mixer, siphon::MixerSpec::Gdp { .. })),
            "DFlash-2 speculative decoding is unsupported on recurrent (Mamba-2/GDP) targets because rejected draft tokens cannot be rolled back"
        );
        let t0 = Instant::now();
        let caps = driver.caps();
        let cfg = MuseGlimmerDflashConfig::load_for_spec(dir, target_spec)?;
        let index = ShardIndex::open(dir)?;
        let geom = Dflash2Geom::from_config(&cfg);
        let (weights, gpu_cbs) = driver.load_dflash_weights(&index, &cfg)?;
        let dev_alloc = DriverAlloc(driver);

        let (selector, cb_vram, cb_host) = if let Some((pred_cb, succ_cb)) = gpu_cbs {
            let cb_bytes = pred_cb.byte_len() + succ_cb.byte_len();
            let sel_scores = dev_alloc.alloc_zeros(geom.n_slots * 16 * 16 * 4)?;
            (
                DflashSelectorMode::Gpu {
                    pred_cb,
                    succ_cb,
                    sel_scores,
                },
                cb_bytes,
                0usize,
            )
        } else {
            let cb = Dflash2HostCodebooks::load(&index, &cfg)?;
            let hb = cb.host_bytes();
            (DflashSelectorMode::Host(cb), 0usize, hb)
        };
        let total_bytes = weights.total_bytes + cb_vram;
        let slots = allocate_dflash2_slots(&dev_alloc, &cfg, geom, max_batch)?;
        let bufs = Dflash2CommonBufs::alloc(
            &dev_alloc,
            &cfg,
            geom,
            max_chunk,
            caps.dflash_deferred_pack,
            caps.min_scratch_bytes,
        )?;
        let tap_bufs = if caps.dflash_deferred_pack {
            (0..5)
                .map(|_| dev_alloc.alloc_zeros(max_chunk * geom.h * 2))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let draft_logits = if caps.dflash_gpu_selector {
            Some(dev_alloc.alloc_zeros(geom.n_slots * target_spec.vocab * 4)?)
        } else {
            None
        };
        let blk_toks = if caps.allow_gpu_nvfp4_embed {
            Some(dev_alloc.alloc_zeros(geom.b * 4)?)
        } else {
            None
        };
        let top_ids = dev_alloc.alloc_zeros(geom.n_slots * 16 * 4)?;
        let top_vals = dev_alloc.alloc_zeros(geom.n_slots * 16 * 4)?;
        let verify_scratch = if driver.has_kernel(KernelId::SampleTopkpDflashF32) {
            Some(DflashVerifyScratch::alloc(
                &dev_alloc,
                cfg.block_size.max(16),
            )?)
        } else {
            None
        };
        driver.sync()?;

        eprintln!(
            "[{}] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB device; {:.1} MiB host codebooks) in {:.2}s",
            caps.backend_name,
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cb_host as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            weights,
            selector,
            slots,
            bufs,
            tap_bufs,
            draft_logits,
            blk_toks,
            top_ids,
            top_vals,
            verify_scratch,
            pending_ctx: None,
            total_bytes,
        })
    }

    #[inline]
    pub(super) const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub(super) const fn spec(&self) -> Dflash2Spec {
        dflash2_spec_from_config(&self.cfg)
    }

    #[inline]
    pub(super) fn kv_vram_bytes(&self) -> usize {
        dflash_slots_byte_len(&self.slots)
    }

    #[inline]
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "used by CUDA VRAM budget telemetry")
    )]
    pub(super) fn scratch_vram_bytes(&self) -> usize {
        self.bufs.byte_len()
            + self.top_ids.byte_len()
            + self.top_vals.byte_len()
            + self
                .tap_bufs
                .iter()
                .map(DeviceBuffer::byte_len)
                .sum::<usize>()
            + self.draft_logits.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.blk_toks.as_ref().map_or(0, DeviceBuffer::byte_len)
            + match &self.selector {
                DflashSelectorMode::Gpu { sel_scores, .. } => sel_scores.byte_len(),
                DflashSelectorMode::Host(_) => 0,
            }
    }

    #[inline]
    pub(super) fn verify_scratch_vram_bytes(&self) -> usize {
        self.verify_scratch
            .as_ref()
            .map_or(0, DflashVerifyScratch::byte_len)
    }

    pub(super) fn set_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        self.slots[slot].ctx.set_len(ctx_len);
        self.pending_ctx = self.pending_ctx.and_then(|(s, pos0, n_toks)| {
            if s != slot {
                return Some((s, pos0, n_toks));
            }
            let kept = n_toks.min(ctx_len.saturating_sub(pos0));
            (kept > 0).then_some((s, pos0, kept))
        });
    }

    pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
        dflash_snapshot_layer_bytes(&self.slots)
    }

    pub(super) fn copy_snapshot_to_host<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        copy_dflash_slot_snapshot_to_host(&self.slots[slot], snap, |buf, dst| {
            driver.copy_dtoh(buf, 0, dst)
        })
    }

    pub(super) fn restore_snapshot_from_host<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        self.set_ctx_len(slot, 0);
        restore_dflash_slot_snapshot_from_host(&mut self.slots[slot], snap, |src, buf| {
            driver.copy_htod(src, buf, 0)
        })
    }

    pub(super) fn read_cand_ids<D: DeviceDriver<Buf = B>>(&self, driver: &D) -> Result<Vec<u32>> {
        let len = self.cfg.num_draft_tokens() * self.cfg.selector_top_k;
        let mut bytes = vec![0u8; len * 4];
        driver.copy_dtoh_sync(&self.top_ids, 0, &mut bytes)?;
        Ok(le_bytes_to_u32_vec(&bytes))
    }

    /// Captures one target layer's residual activation into `tap_bufs` (deferred-pack mode) or
    /// directly into strided `packed_taps` via 2D copy.
    pub(super) fn capture_tap<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        layer_idx: usize,
        residual: &B,
        hidden: usize,
        n_toks: usize,
    ) -> Result<()> {
        let Some(tap_idx) = dflash2_tap_index(&self.cfg, layer_idx) else {
            return Ok(());
        };
        let row_bytes = hidden * 2;
        if driver.caps().dflash_deferred_pack {
            driver.copy_dtod(
                residual,
                0,
                &mut self.tap_bufs[tap_idx],
                0,
                n_toks * row_bytes,
            )
        } else {
            driver.copy_dtod_2d(
                residual,
                0,
                row_bytes,
                &mut self.bufs.packed_taps,
                tap_idx * row_bytes,
                5 * row_bytes,
                row_bytes,
                n_toks,
            )
        }
    }

    /// Stashes the captured target taps of a batched decode step into each slot's backlog buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "stashes batched tap rows and flushes full backlogs using shared target scratch"
    )]
    pub(super) fn stash_taps<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
        slots: &[usize],
        positions: &[usize],
    ) -> Result<()> {
        let row_bytes = self.cfg.hidden_size * 2;
        let deferred = driver.caps().dflash_deferred_pack;
        for (row, (&slot, &pos)) in slots.iter().zip(positions).enumerate() {
            if self.slots[slot].ctx.must_flush_before(pos) {
                self.flush_slot_backlog(
                    driver,
                    normed_scratch,
                    ctx_hidden,
                    key_scratch,
                    val_scratch,
                    slot,
                )?;
            }
            let dst_base = self.slots[slot].ctx.push(pos) * 5 * row_bytes;
            if deferred {
                for tap_idx in 0..5 {
                    driver.copy_dtod(
                        &self.tap_bufs[tap_idx],
                        row * row_bytes,
                        &mut self.slots[slot].backlog,
                        dst_base + tap_idx * row_bytes,
                        row_bytes,
                    )?;
                }
            } else {
                driver.copy_dtod(
                    &self.bufs.packed_taps,
                    row * 5 * row_bytes,
                    &mut self.slots[slot].backlog,
                    dst_base,
                    5 * row_bytes,
                )?;
            }
        }
        Ok(())
    }

    /// Flushes any deferred `pending_ctx` (used before overwriting `tap_bufs` in a new forward chunk).
    pub(super) fn flush_pending_if_any<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
    ) -> Result<()> {
        if let Some((slot, pos0, n_toks)) = self.pending_ctx.take() {
            self.encode_pack_and_commit(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
                slot,
                pos0,
                n_toks,
            )?;
            driver.sync()?;
        }
        Ok(())
    }

    /// Flushes `slot`'s deferred pending commit (if any) and batched tap backlog into KV rings.
    pub(super) fn flush_slot_backlog<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
        slot: usize,
    ) -> Result<()> {
        if self.pending_ctx.is_some_and(|(s, ..)| s == slot) {
            self.flush_pending_if_any(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
            )?;
        }
        if let Some((pos0, n_toks)) = self.slots[slot].ctx.take_backlog() {
            self.commit_packed_source(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
                true,
                slot,
                pos0,
                n_toks,
            )?;
        }
        Ok(())
    }

    /// Commits `n_toks` verified target hidden taps starting at `pos0` into `slot`'s context KV.
    #[expect(
        clippy::too_many_arguments,
        reason = "commits verified target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    pub(super) fn commit_context<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        if driver.caps().dflash_deferred_pack {
            self.flush_pending_if_any(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
            )?;
            self.flush_slot_backlog(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
                slot,
            )?;
            self.pending_ctx = Some((slot, pos0, n_toks));
            self.slots[slot].ctx.committed(pos0 + n_toks);
            Ok(())
        } else {
            self.flush_slot_backlog(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
                slot,
            )?;
            self.commit_packed_source(
                driver,
                normed_scratch,
                ctx_hidden,
                key_scratch,
                val_scratch,
                false,
                slot,
                pos0,
                n_toks,
            )?;
            self.slots[slot].ctx.committed(pos0 + n_toks);
            Ok(())
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "packs 5 deferred tap buffers via laminar_dflash_pack_taps then commits context KV"
    )]
    fn encode_pack_and_commit<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let mut a = KernelArgs::new();
        a.buf(&self.tap_bufs[0])
            .buf(&self.tap_bufs[1])
            .buf(&self.tap_bufs[2])
            .buf(&self.tap_bufs[3])
            .buf(&self.tap_bufs[4])
            .buf(&self.bufs.packed_taps)
            .u32(n_toks as u32)
            .u32(h as u32);
        driver.launch_kernel(
            KernelId::DflashPackTaps,
            [(h as u32).div_ceil(256), n_toks as u32, 1],
            [256, 1, 1],
            0,
            &a,
        )?;
        self.commit_packed_source(
            driver,
            normed_scratch,
            ctx_hidden,
            key_scratch,
            val_scratch,
            false,
            slot,
            pos0,
            n_toks,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "projects packed taps through DFlash-2 FC + hidden_norm + 5-layer KV append"
    )]
    fn commit_packed_source<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        normed_scratch: &B,
        ctx_hidden: &B,
        key_scratch: &B,
        val_scratch: &B,
        from_backlog: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let taps_buf = if from_backlog {
            &self.slots[slot].backlog
        } else {
            &self.bufs.packed_taps
        };
        let lctx = LinearCtx {
            in_graph: false,
            is_dflash: true,
        };
        dispatch_dflash_linear(
            driver,
            BufSlice::full(taps_buf),
            &self.weights.fc,
            BufSlice::full(normed_scratch),
            n_toks,
            lctx,
        )?;
        let mut rn = KernelArgs::new();
        rn.buf(normed_scratch)
            .buf(&self.weights.hidden_norm)
            .buf(ctx_hidden)
            .f32(self.cfg.rms_norm_eps)
            .u32(h as u32)
            .u32(n_toks as u32)
            .u32(0);
        driver.launch_kernel(
            KernelId::RmsNormBf16,
            [n_toks as u32, 1, 1],
            [256, 1, 1],
            0,
            &rn,
        )?;
        for (l, lw) in self.weights.layers.iter().enumerate() {
            dispatch_dflash_linear(
                driver,
                BufSlice::full(ctx_hidden),
                &lw.k_proj,
                BufSlice::full(key_scratch),
                n_toks,
                lctx,
            )?;
            dispatch_dflash_linear(
                driver,
                BufSlice::full(ctx_hidden),
                &lw.v_proj,
                BufSlice::full(val_scratch),
                n_toks,
                lctx,
            )?;
            self.launch_qk_norm_rope_kv(
                driver,
                slot,
                l,
                key_scratch,
                val_scratch,
                pos0 as u32,
                n_toks as u32,
                0,
                1,
            )?;
        }
        Ok(())
    }

    fn launch_conv<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        conv: &DflashConvWeights<B>,
        src: &B,
        dst: &B,
        side: u32,
    ) -> Result<()> {
        let (b, h) = (self.cfg.block_size, self.cfg.hidden_size);
        if side == 0 {
            driver.gemm_bf16_small_n(
                BufSlice::full(src),
                BufSlice::full(&conv.kernel_projection),
                BufSlice::full(&self.bufs.blk_conv_delta),
                b,
                conv.proj_out_dim,
                h,
            )?;
        }
        let mut a = KernelArgs::new();
        a.buf(src)
            .buf(&conv.base_kernel)
            .buf(&self.bufs.blk_conv_delta)
            .buf(dst)
            .u32(b as u32)
            .u32(h as u32)
            .u32(self.cfg.conv_group_size as u32)
            .u32(side);
        driver.launch_kernel(
            KernelId::DflashConvApply,
            [(h as u32).div_ceil(256), b as u32, 1],
            [256, 1, 1],
            0,
            &a,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "DFlash-2 QK-norm/RoPE/KV-append canonical kernel ABI"
    )]
    fn launch_qk_norm_rope_kv<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        slot: usize,
        layer: usize,
        k_buf: &B,
        v_buf: &B,
        pos0: u32,
        n_toks: u32,
        do_q: u32,
        write_kv: u32,
    ) -> Result<()> {
        let lw = &self.weights.layers[layer];
        let state = &self.slots[slot];
        let heads = if do_q != 0 {
            self.cfg.num_attention_heads + self.cfg.num_key_value_heads
        } else {
            self.cfg.num_key_value_heads
        };
        let mut a = KernelArgs::new();
        a.buf(&self.bufs.blk_q)
            .buf(k_buf)
            .buf(v_buf)
            .buf(&lw.q_norm)
            .buf(&lw.k_norm)
            .buf(&state.kv_k[layer])
            .buf(&state.kv_v[layer])
            .u32(pos0)
            .u32(n_toks)
            .u32(self.cfg.num_attention_heads as u32)
            .u32(self.cfg.num_key_value_heads as u32)
            .u32(self.cfg.head_dim as u32)
            .f32(self.cfg.rms_norm_eps)
            .f32(self.cfg.rope_theta)
            .u32(self.cfg.sliding_window as u32)
            .u32(do_q)
            .u32(write_kv);
        driver.launch_kernel(
            KernelId::DflashQkNormRopeKv,
            [heads as u32, n_toks, 1],
            [64, 1, 1],
            0,
            &a,
        )
    }

    /// Runs one complete 5-layer `DFlash-2` draft block + LM head + candidate selector walk.
    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "executes complete 5-layer DFlash-2 draft + LM head + selector walk on any DeviceDriver"
    )]
    pub(super) fn draft_block<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        target: &DflashDraftTarget<'_, B>,
        embed_staging: &mut [u8],
        slot: usize,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let caps = driver.caps();
        let b = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let h = self.cfg.hidden_size;
        let vocab = target.spec.vocab;
        let lctx = LinearCtx {
            in_graph: false,
            is_dflash: true,
        };

        let toks = build_dflash2_mask_block(&self.cfg, anchor_tok);
        let (norm_embed, out_mul, softcap) = resolve_dflash2_lm_head_params(&self.cfg, target.spec);

        // 1. Prepare draft block token embeddings into `blk_h` (or upload token IDs before
        //    folding pending context into the same command buffer on Metal).
        let blk_embed_bytes = b * h * 2;
        match target.embed {
            DeviceEmbedTable::Host(host_embed) => {
                let emb_norm = norm_embed.then(|| NormSpec::weightless(target.spec.final_norm.eps));
                host_embed.gather_rows_to_bf16_bytes(
                    &toks,
                    emb_norm,
                    None,
                    &mut embed_staging[..blk_embed_bytes],
                )?;
                driver.copy_htod(&embed_staging[..blk_embed_bytes], &mut self.bufs.blk_h, 0)?;
            }
            DeviceEmbedTable::GpuNvfp4(_) => {
                let d_toks = self
                    .blk_toks
                    .as_mut()
                    .context("blk_toks required for GPU NVFP4 DFlash embed")?;
                let mut tok_bytes = [0u8; 64 * 4];
                for (i, &t) in toks.iter().enumerate() {
                    tok_bytes[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
                }
                driver.copy_htod(&tok_bytes[..b * 4], d_toks, 0)?;
            }
        }

        // 2. Fold any deferred context commit and slot backlog directly before drafting.
        if let Some((s, pos0, n_toks)) = self.pending_ctx.take() {
            self.encode_pack_and_commit(
                driver,
                target.normed_scratch,
                target.ctx_hidden,
                target.ctx_k_tmp,
                target.ctx_v_tmp,
                s,
                pos0,
                n_toks,
            )?;
        }
        if let Some((pos0, n_toks)) = self.slots[slot].ctx.take_backlog() {
            self.commit_packed_source(
                driver,
                target.normed_scratch,
                target.ctx_hidden,
                target.ctx_k_tmp,
                target.ctx_v_tmp,
                true,
                slot,
                pos0,
                n_toks,
            )?;
        }

        if let DeviceEmbedTable::GpuNvfp4(emb) = target.embed {
            let d_toks = self.blk_toks.as_ref().expect("blk_toks present");
            let mut ea = KernelArgs::new();
            ea.buf(d_toks)
                .buf(&emb.w_u8)
                .buf(&emb.sc_u8)
                .buf(&self.bufs.blk_h)
                .f32(emb.gs2)
                .f32(target.spec.final_norm.eps)
                .u32(h as u32)
                .u32(b as u32)
                .u32(u32::from(norm_embed));
            driver.launch_kernel(
                KernelId::EmbedNvfp4Bf16,
                [b as u32, 1, 1],
                [256, 1, 1],
                0,
                &ea,
            )?;
        }

        let ctx_len = self.slots[slot].ctx.len() as u32;
        let dflash_scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * self.cfg.intermediate_size) as u32;
        let attn_grid_x = if caps.dflash_attn_grid_nq {
            self.cfg.num_attention_heads as u32
        } else {
            self.cfg.num_key_value_heads as u32
        };

        // 3. Drafter transformer layers.
        for l in 0..self.weights.layers.len() {
            let lw = &self.weights.layers[l];
            let mut rn = KernelArgs::new();
            rn.buf(&self.bufs.blk_h)
                .buf(&lw.input_norm)
                .buf(&self.bufs.blk_norm)
                .f32(self.cfg.rms_norm_eps)
                .u32(h as u32)
                .u32(b as u32)
                .u32(0);
            driver.launch_kernel(KernelId::RmsNormBf16, [b as u32, 1, 1], [256, 1, 1], 0, &rn)?;

            self.launch_conv(
                driver,
                &lw.attn_conv,
                &self.bufs.blk_norm,
                &self.bufs.blk_conv_in,
                0,
            )?;

            if let (DflashLinear::Nvfp4(qp), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                driver.linear_nvfp4_qkv(
                    BufSlice::full(&self.bufs.blk_conv_in),
                    qp,
                    kp,
                    vp,
                    BufSlice::full(&self.bufs.blk_q),
                    BufSlice::full(&self.bufs.blk_k),
                    BufSlice::full(&self.bufs.blk_v),
                    b,
                    lctx,
                )?;
            } else {
                dispatch_dflash_linear(
                    driver,
                    BufSlice::full(&self.bufs.blk_conv_in),
                    &lw.q_proj,
                    BufSlice::full(&self.bufs.blk_q),
                    b,
                    lctx,
                )?;
                dispatch_dflash_linear(
                    driver,
                    BufSlice::full(&self.bufs.blk_conv_in),
                    &lw.k_proj,
                    BufSlice::full(&self.bufs.blk_k),
                    b,
                    lctx,
                )?;
                dispatch_dflash_linear(
                    driver,
                    BufSlice::full(&self.bufs.blk_conv_in),
                    &lw.v_proj,
                    BufSlice::full(&self.bufs.blk_v),
                    b,
                    lctx,
                )?;
            }

            self.launch_qk_norm_rope_kv(
                driver,
                slot,
                l,
                &self.bufs.blk_k,
                &self.bufs.blk_v,
                ctx_len,
                b as u32,
                1,
                0,
            )?;

            let state = &self.slots[slot];
            let mut at = KernelArgs::new();
            at.buf(&self.bufs.blk_q)
                .buf(&self.bufs.blk_k)
                .buf(&self.bufs.blk_v)
                .buf(&state.kv_k[l])
                .buf(&state.kv_v[l])
                .buf(&self.bufs.blk_attn_out)
                .u32(ctx_len)
                .u32(b as u32)
                .u32(self.cfg.num_attention_heads as u32)
                .u32(self.cfg.num_key_value_heads as u32)
                .u32(self.cfg.head_dim as u32)
                .f32(dflash_scale)
                .u32(self.cfg.sliding_window as u32)
                .u32(self.cfg.sliding_window as u32);
            driver.launch_kernel(
                KernelId::DflashAttnBf16,
                [attn_grid_x, b as u32, 1],
                [caps.dflash_attn_block, 1, 1],
                0,
                &at,
            )?;

            dispatch_dflash_linear(
                driver,
                BufSlice::full(&self.bufs.blk_attn_out),
                &lw.o_proj,
                BufSlice::full(&self.bufs.blk_o_out),
                b,
                lctx,
            )?;
            self.launch_conv(
                driver,
                &lw.attn_conv,
                &self.bufs.blk_o_out,
                &self.bufs.blk_conv_out,
                1,
            )?;
            let mut add = KernelArgs::new();
            add.buf(&self.bufs.blk_h)
                .buf(&self.bufs.blk_conv_out)
                .u32(n_blk_h);
            driver.launch_kernel(
                KernelId::AddInplaceBf16,
                [n_blk_h.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &add,
            )?;

            let mut rn2 = KernelArgs::new();
            rn2.buf(&self.bufs.blk_h)
                .buf(&lw.post_attn_norm)
                .buf(&self.bufs.blk_norm)
                .f32(self.cfg.rms_norm_eps)
                .u32(h as u32)
                .u32(b as u32)
                .u32(0);
            driver.launch_kernel(
                KernelId::RmsNormBf16,
                [b as u32, 1, 1],
                [256, 1, 1],
                0,
                &rn2,
            )?;

            self.launch_conv(
                driver,
                &lw.mlp_conv,
                &self.bufs.blk_norm,
                &self.bufs.blk_conv_in,
                0,
            )?;

            let fused_mlp = if let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                (&lw.mlp_gate, &lw.mlp_up)
            {
                driver.linear_nvfp4_gate_up_swiglu(
                    BufSlice::full(&self.bufs.blk_conv_in),
                    gp,
                    up,
                    BufSlice::full(&self.bufs.blk_swiglu),
                    b,
                    lctx,
                )?
            } else {
                false
            };
            if !fused_mlp {
                dispatch_dflash_linear(
                    driver,
                    BufSlice::full(&self.bufs.blk_conv_in),
                    &lw.mlp_gate,
                    BufSlice::full(&self.bufs.blk_gate),
                    b,
                    lctx,
                )?;
                dispatch_dflash_linear(
                    driver,
                    BufSlice::full(&self.bufs.blk_conv_in),
                    &lw.mlp_up,
                    BufSlice::full(&self.bufs.blk_up),
                    b,
                    lctx,
                )?;
                let mut sw = KernelArgs::new();
                sw.buf(&self.bufs.blk_gate)
                    .buf(&self.bufs.blk_up)
                    .buf(&self.bufs.blk_swiglu)
                    .u32(n_blk_inter);
                driver.launch_kernel(
                    KernelId::SwigluBf16,
                    [n_blk_inter.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &sw,
                )?;
            }

            dispatch_dflash_linear(
                driver,
                BufSlice::full(&self.bufs.blk_swiglu),
                &lw.mlp_down,
                BufSlice::full(&self.bufs.blk_down),
                b,
                lctx,
            )?;
            self.launch_conv(
                driver,
                &lw.mlp_conv,
                &self.bufs.blk_down,
                &self.bufs.blk_conv_out,
                1,
            )?;
            let mut add2 = KernelArgs::new();
            add2.buf(&self.bufs.blk_h)
                .buf(&self.bufs.blk_conv_out)
                .u32(n_blk_h);
            driver.launch_kernel(
                KernelId::AddInplaceBf16,
                [n_blk_h.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &add2,
            )?;
        }

        // 4. Final norm on rows `1..b` (`n_slots` draft positions) + target NVFP4 LM head.
        let mut fn_a = KernelArgs::new();
        fn_a.buf_at(&self.bufs.blk_h, h * 2)
            .buf(&self.weights.final_norm)
            .buf(&self.bufs.blk_norm)
            .f32(self.cfg.rms_norm_eps)
            .u32(h as u32)
            .u32(n_slots as u32)
            .u32(0);
        driver.launch_kernel(
            KernelId::RmsNormBf16,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            0,
            &fn_a,
        )?;

        let LinearWeight::Nvfp4(lm_head) = target.lm_head else {
            bail!(
                "DFlash-2 drafter requires an NVFP4 target lm_head, got {:?}",
                target.lm_head.format()
            );
        };
        let logits_buf = self
            .draft_logits
            .as_ref()
            .unwrap_or(target.target_logits_f32);
        driver.lm_head_nvfp4_f32(
            BufSlice::full(&self.bufs.blk_norm),
            lm_head,
            BufSlice::full(logits_buf),
            n_slots,
            vocab,
            h,
            out_mul,
            softcap,
            lctx,
        )?;

        // 5. Top-K vocabulary reduction + selector hidden projection + lattice walk.
        let mut tk = KernelArgs::new();
        tk.buf(logits_buf)
            .buf(&self.top_ids)
            .buf(&self.top_vals)
            .u32(n_slots as u32)
            .u32(vocab as u32)
            .u32(self.cfg.selector_top_k as u32);
        driver.launch_kernel(
            KernelId::DflashTopkVocab,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            0,
            &tk,
        )?;

        driver.gemm_bf16_small_n(
            BufSlice::full(&self.bufs.blk_norm),
            BufSlice::full(&self.weights.sel_hidden_proj),
            BufSlice::full(&self.bufs.h_proj),
            n_slots,
            self.cfg.selector_rank,
            h,
        )?;

        let top_k = self.cfg.selector_top_k;
        match &self.selector {
            DflashSelectorMode::Gpu {
                pred_cb,
                succ_cb,
                sel_scores,
            } => {
                let mut sc = KernelArgs::new();
                sc.buf(&self.top_ids)
                    .buf(&self.top_vals)
                    .buf(&self.bufs.h_proj)
                    .buf(pred_cb)
                    .buf(succ_cb)
                    .buf(sel_scores)
                    .u32(anchor_tok)
                    .u32(n_slots as u32)
                    .u32(top_k as u32)
                    .u32(self.cfg.selector_rank as u32);
                driver.launch_kernel(
                    KernelId::DflashSelectorScore,
                    [top_k as u32, n_slots as u32, 1],
                    [256, 1, 1],
                    0,
                    &sc,
                )?;
                let mut ids_bytes = vec![0u8; n_slots * top_k * 4];
                let mut score_bytes = vec![0u8; n_slots * 16 * 16 * 4];
                driver.copy_dtoh(&self.top_ids, 0, &mut ids_bytes)?;
                driver.copy_dtoh(sel_scores, 0, &mut score_bytes)?;
                let ids = le_bytes_to_u32_vec(&ids_bytes);
                let scores = le_bytes_to_f32_vec(&score_bytes);
                Ok(walk_dflash2_selector_lattice(
                    anchor_tok,
                    &ids,
                    &scores,
                    n_slots,
                    top_k,
                    temperature,
                    rng,
                ))
            }
            DflashSelectorMode::Host(codebooks) => {
                let rank = self.cfg.selector_rank;
                let mut ids_bytes = vec![0u8; n_slots * top_k * 4];
                let mut vals_bytes = vec![0u8; n_slots * top_k * 4];
                let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
                driver.copy_dtoh(&self.top_ids, 0, &mut ids_bytes)?;
                driver.copy_dtoh(&self.top_vals, 0, &mut vals_bytes)?;
                driver.copy_dtoh(&self.bufs.h_proj, 0, &mut h_proj_bytes)?;
                let ids = le_bytes_to_u32_vec(&ids_bytes);
                let vals = le_bytes_to_f32_vec(&vals_bytes);
                Ok(codebooks.walk_from_h_proj_bytes(
                    &self.cfg,
                    anchor_tok,
                    &ids,
                    &vals,
                    &h_proj_bytes,
                    temperature,
                    rng,
                ))
            }
        }
    }

    /// Runs coupled stochastic rejection sampling on GPU (when `SampleTopkpDflashF32` is compiled)
    /// or on host (Metal unified memory).
    pub(super) fn verify_stochastic<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        target_logits_f32: &B,
        vocab: usize,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let blk_size = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let top_k = self.cfg.selector_top_k;

        if let Some(ref mut scratch) = self.verify_scratch {
            let host_in = Dflash2VerifyHostInputs::prepare(&self.cfg, draft, rng);
            let draft_bytes: Vec<u8> = draft
                .draft_tokens
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let q_bytes: Vec<u8> = host_in
                .flat_q
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let rng_bytes: Vec<u8> = host_in.rng_u.iter().flat_map(|v| v.to_le_bytes()).collect();
            driver.copy_htod(&draft_bytes, &mut scratch.draft_toks, 0)?;
            driver.copy_htod(&q_bytes, &mut scratch.q_rows, 0)?;
            driver.copy_htod(&rng_bytes, &mut scratch.rng_u, 0)?;

            let mut sa = KernelArgs::new();
            sa.buf(target_logits_f32)
                .buf(&self.top_ids)
                .buf(&scratch.draft_toks)
                .buf(&scratch.q_rows)
                .buf(&scratch.rng_u)
                .buf(&scratch.out_accept)
                .buf(&scratch.out_corr)
                .buf(&scratch.out_bonus)
                .u32(blk_size as u32)
                .u32(n_slots as u32)
                .u32(vocab as u32)
                .u32(top_k as u32)
                .f32(sampling.temperature)
                .u32(sampling.top_k)
                .f32(sampling.top_p)
                .f32(sampling.min_p);
            driver.launch_kernel(
                KernelId::SampleTopkpDflashF32,
                [blk_size as u32, 1, 1],
                [256, 1, 1],
                0,
                &sa,
            )?;

            let mut acc_bytes = vec![0u8; n_slots * 4];
            let mut corr_bytes = vec![0u8; n_slots * 4];
            let mut bonus_bytes = [0u8; 4];
            driver.copy_dtoh(&scratch.out_accept, 0, &mut acc_bytes)?;
            driver.copy_dtoh(&scratch.out_corr, 0, &mut corr_bytes)?;
            driver.copy_dtoh(&scratch.out_bonus, 0, &mut bonus_bytes)?;
            let acc_flags = le_bytes_to_u32_vec(&acc_bytes);
            let corr_toks = le_bytes_to_u32_vec(&corr_bytes);
            let bonus_tok = u32::from_le_bytes(bonus_bytes);
            return Ok(verify_dflash2_from_accept_flags(
                &draft.draft_tokens,
                &acc_flags,
                &corr_toks,
                bonus_tok,
            ));
        }

        // Host verification fallback (Metal unified memory).
        let mut logits_bytes = vec![0u8; blk_size * vocab * 4];
        let mut cand_bytes = vec![0u8; n_slots * top_k * 4];
        driver.copy_dtoh(target_logits_f32, 0, &mut logits_bytes)?;
        driver.copy_dtoh(&self.top_ids, 0, &mut cand_bytes)?;
        let logits = le_bytes_to_f32_vec(&logits_bytes);
        let cand_ids = le_bytes_to_u32_vec(&cand_bytes);
        Ok(verify_dflash2_stochastic(
            &logits,
            &cand_ids,
            &draft.draft_tokens,
            &draft.proposal_q_rows,
            vocab,
            top_k,
            sampling,
            rng,
        ))
    }
}

fn dispatch_dflash_linear<D: DeviceDriver>(
    driver: &mut D,
    input: BufSlice<'_, D::Buf>,
    weight: &DflashLinear<D::Buf>,
    output: BufSlice<'_, D::Buf>,
    rows: usize,
    ctx: LinearCtx,
) -> Result<()> {
    match weight {
        DflashLinear::Nvfp4(lin) => {
            let _ = driver.linear_nvfp4(input, lin, output, rows, false, ctx)?;
            Ok(())
        }
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => driver.gemm_bf16(input, BufSlice::full(buf), output, rows, *out_dim, *in_dim),
    }
}
