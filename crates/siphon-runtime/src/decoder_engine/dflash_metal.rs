//! Apple Silicon Metal `DFlash-2` speculative drafter runtime for [`super::metal::MetalDecoderBackend`].

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, build_dflash2_mask_block,
        dflash2_spec_from_config, dflash2_tap_index, resolve_dflash2_lm_head_params,
        verify_dflash2_stochastic, walk_dflash2_selector_lattice,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{Dflash2BaseWeights, DflashConvWeights, DflashLinear, LinearWeight},
    metal::{
        canonical::{
            DflashAttnParams, DflashConvParams, DflashQkNormRopeKvParams, ElemParams, EmbedParams,
            GemmQkvgParams, Nvfp4LinearPipelines, PackTapsParams, SelectorScoreParams,
            TopkVocabParams, dispatch_add_inplace, dispatch_bf16_gemm,
            dispatch_nvfp4_gate_up_swiglu, dispatch_nvfp4_linear, dispatch_nvfp4_lm_head,
            dispatch_rmsnorm, metal_dispatch, write_u32s,
        },
        device::{
            MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
            MetalShardAllocator,
        },
    },
    weight_loader::{ShardIndex, load_bf16_tensor, load_dflash2_base_weights},
};

use super::{
    dflash_slots::{DFLASH_BACKLOG_ROWS, DflashSlotCtx},
    metal::MetalEmbedTable,
};

/// Canonical `laminar_*` Metal compute pipelines required by an attached `DFlash-2` drafter.
pub(super) struct DflashMetalPipelines {
    pub(super) gemm_bf16: MetalPipeline,
    pub(super) gemm_bf16_small_n: MetalPipeline,
    pub(super) swiglu_bf16: MetalPipeline,
    pub(super) add_inplace_bf16: MetalPipeline,
    pub(super) dflash_qk_norm_rope_kv: MetalPipeline,
    pub(super) dflash_conv_apply: MetalPipeline,
    pub(super) dflash_attn_bf16: MetalPipeline,
    pub(super) dflash_topk_vocab: MetalPipeline,
    pub(super) dflash_selector_score: MetalPipeline,
    pub(super) dflash_pack_taps: MetalPipeline,
}

impl DflashMetalPipelines {
    pub(super) fn compile(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        let specs: [(&str, u32, u32); 10] = [
            // (x, w, y, params)
            ("laminar_gemm_bf16", 128, (1 << 0) | (1 << 1) | (1 << 3)),
            (
                "laminar_gemm_bf16_small_n",
                256,
                (1 << 0) | (1 << 1) | (1 << 3),
            ),
            // (gate, up, out, params)
            ("laminar_swiglu_bf16", 256, (1 << 0) | (1 << 1) | (1 << 3)),
            // (dst, addend, params)
            ("laminar_add_inplace_bf16", 256, (1 << 1) | (1 << 2)),
            // (q, k, v, q_norm, k_norm, kv_k, kv_v, params) — inherits MSL [[max_total_threads_per_threadgroup]]
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                0,
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7),
            ),
            // (src, base_kernel, delta, dst, params)
            (
                "laminar_dflash_conv_apply",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
            ),
            // (q, kv_k, kv_v, out, params)
            (
                "laminar_dflash_attn_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
            ),
            // (logits, top_ids, top_vals, params)
            ("laminar_dflash_topk_vocab", 0, (1 << 0) | (1 << 3)),
            // (top_ids, top_vals, h_proj, pred_cb, succ_cb, sel_scores, params)
            ("laminar_dflash_selector_score", 0, 0x1F | (1 << 6)),
            // (t0..t4, packed, params)
            ("laminar_dflash_pack_taps", 0, 0x1F | (1 << 6)),
        ];
        let mut iter = if lib.archive_loaded() {
            specs
                .iter()
                .map(|&(name, max_tg, imm_mask)| {
                    dev.create_pipeline_with_opts(lib, name, true, max_tg, imm_mask, &[])
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let n_workers = std::thread::available_parallelism()
                .map_or(4, std::num::NonZeroUsize::get)
                .clamp(1, 8)
                .min(specs.len());
            let chunk = specs.len().div_ceil(n_workers);
            std::thread::scope(|s| {
                let handles: Vec<_> = specs
                    .chunks(chunk)
                    .map(|part| {
                        s.spawn(move || -> Result<Vec<MetalPipeline>> {
                            part.iter()
                                .map(|&(name, max_tg, imm_mask)| {
                                    dev.create_pipeline_with_opts(
                                        lib,
                                        name,
                                        true,
                                        max_tg,
                                        imm_mask,
                                        &[],
                                    )
                                })
                                .collect()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(specs.len());
                for h in handles {
                    out.extend(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("Metal DFlash PSO worker panicked"))??,
                    );
                }
                Ok::<Vec<MetalPipeline>, anyhow::Error>(out)
            })?
        }
        .into_iter();
        let mut next = || iter.next().expect("compiled DFlash pipeline");
        Ok(Self {
            gemm_bf16: next(),
            gemm_bf16_small_n: next(),
            swiglu_bf16: next(),
            add_inplace_bf16: next(),
            dflash_qk_norm_rope_kv: next(),
            dflash_conv_apply: next(),
            dflash_attn_bf16: next(),
            dflash_topk_vocab: next(),
            dflash_selector_score: next(),
            dflash_pack_taps: next(),
        })
    }
}

/// Borrowed target Metal device, pipelines, and shared weights passed into `DFlash-2` ops.
pub(super) struct DflashMetalCtx<'a> {
    pub(super) dev: &'a MetalDevice,
    pub(super) nvfp4: Option<&'a Nvfp4LinearPipelines>,
    pub(super) embed_nvfp4: Option<&'a MetalPipeline>,
    pub(super) rmsnorm_bf16: &'a MetalPipeline,
    pub(super) df_pipes: &'a DflashMetalPipelines,
    pub(super) is_metal4: bool,
    pub(super) target_embed: &'a MetalEmbedTable,
    pub(super) target_lm_head: &'a LinearWeight<MetalBuffer>,
    pub(super) target_spec: &'a DecoderArchSpec,
}

/// One request slot's `DFlash-2` context: per-layer KV rings and the tap backlog of batched steps.
struct DflashMetalSlot {
    kv_k: Vec<MetalBuffer>,
    kv_v: Vec<MetalBuffer>,
    /// `[DFLASH_BACKLOG_ROWS, 5, hidden]` BF16 taps, in the same layout as `packed_taps`.
    backlog: MetalBuffer,
    ctx: DflashSlotCtx,
}

/// Device-resident weights, per-slot context KV rings, tap capture buffers, and draft scratch
/// for an attached `DFlash-2` speculative drafter on Apple Silicon Metal.
pub(super) struct Dflash2MetalState {
    cfg: MuseGlimmerDflashConfig,
    weights: Dflash2BaseWeights<MetalBuffer>,
    sel_pred_cb: MetalBuffer,
    sel_succ_cb: MetalBuffer,
    slots: Vec<DflashMetalSlot>,
    tap_bufs: Vec<MetalBuffer>,
    packed_taps: MetalBuffer,
    ctx_hidden: MetalBuffer,
    ctx_k_tmp: MetalBuffer,
    ctx_v_tmp: MetalBuffer,
    blk_toks: MetalBuffer,
    blk_h: MetalBuffer,
    blk_norm: MetalBuffer,
    blk_conv_delta: MetalBuffer,
    blk_conv_in: MetalBuffer,
    blk_conv_out: MetalBuffer,
    blk_q: MetalBuffer,
    blk_k: MetalBuffer,
    blk_v: MetalBuffer,
    blk_attn_out: MetalBuffer,
    blk_o_out: MetalBuffer,
    blk_gate: MetalBuffer,
    blk_up: MetalBuffer,
    blk_swiglu: MetalBuffer,
    blk_down: MetalBuffer,
    draft_logits: MetalBuffer,
    top_ids: MetalBuffer,
    top_vals: MetalBuffer,
    h_proj: MetalBuffer,
    sel_scores: MetalBuffer,
    /// Deferred `(slot, pos0, n_toks)` context tap commit fused into the next `draft_block`
    /// command buffer.
    pending_ctx: Option<(usize, usize, usize)>,
    total_bytes: usize,
}

impl Dflash2MetalState {
    pub(super) fn load(
        dev: &MetalDevice,
        dir: &Path,
        target_spec: &DecoderArchSpec,
        max_chunk: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerDflashConfig::load_for_spec(dir, target_spec)?;
        let index = ShardIndex::open(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let conv_coeffs = 2 * cfg.conv_kernel_size * (h / cfg.conv_group_size);

        let shard_alloc = MetalShardAllocator::new(dev, &index);
        let weights = load_dflash2_base_weights(&index, &shard_alloc, &cfg)?;
        let sel_pred_cb = load_bf16_tensor(
            &index,
            &shard_alloc,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = load_bf16_tensor(
            &index,
            &shard_alloc,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let total_bytes = weights.total_bytes + sel_pred_cb.len() + sel_succ_cb.len();

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let alloc_rings = || {
            (0..cfg.num_hidden_layers)
                .map(|_| dev.alloc_buffer(ring_bytes))
                .collect::<Result<Vec<_>>>()
        };
        let slots = (0..max_batch)
            .map(|_| {
                Ok(DflashMetalSlot {
                    kv_k: alloc_rings()?,
                    kv_v: alloc_rings()?,
                    backlog: dev.alloc_buffer(DFLASH_BACKLOG_ROWS * 5 * h * 2)?,
                    ctx: DflashSlotCtx::default(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tap_bufs = (0..5)
            .map(|_| dev.alloc_buffer(max_chunk * h * 2))
            .collect::<Result<Vec<_>>>()?;
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();

        eprintln!(
            "[generic-metal] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB [{:.2} GiB zero-copy mmap]) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            shard_alloc.nocopy_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            weights,
            sel_pred_cb,
            sel_succ_cb,
            slots,
            tap_bufs,
            packed_taps: dev.alloc_buffer(max_chunk * 5 * h * 2)?,
            ctx_hidden: dev.alloc_buffer(max_chunk * h * 2)?,
            ctx_k_tmp: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            ctx_v_tmp: dev.alloc_buffer(max_chunk * kv_w * 2)?,
            blk_toks: dev.alloc_buffer(b * 4)?,
            blk_h: dev.alloc_buffer(b * h * 2)?,
            blk_norm: dev.alloc_buffer(b * h * 2)?,
            blk_conv_delta: dev.alloc_buffer(b * conv_coeffs * 2)?,
            blk_conv_in: dev.alloc_buffer(b * h * 2)?,
            blk_conv_out: dev.alloc_buffer(b * h * 2)?,
            blk_q: dev.alloc_buffer(b * q_w * 2)?,
            blk_k: dev.alloc_buffer(b * kv_w * 2)?,
            blk_v: dev.alloc_buffer(b * kv_w * 2)?,
            blk_attn_out: dev.alloc_buffer(b * q_w * 2)?,
            blk_o_out: dev.alloc_buffer(b * h * 2)?,
            blk_gate: dev.alloc_buffer(b * inter * 2)?,
            blk_up: dev.alloc_buffer(b * inter * 2)?,
            blk_swiglu: dev.alloc_buffer(b * inter * 2)?,
            blk_down: dev.alloc_buffer(b * h * 2)?,
            draft_logits: dev.alloc_buffer(n_slots * target_spec.vocab * 4)?,
            top_ids: dev.alloc_buffer(n_slots * 16 * 4)?,
            top_vals: dev.alloc_buffer(n_slots * 16 * 4)?,
            h_proj: dev.alloc_buffer(n_slots * 256 * 2)?,
            sel_scores: dev.alloc_buffer(n_slots * 16 * 16 * 4)?,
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

    /// Records a reset, a rewind, or a restored snapshot of `slot`.
    pub(super) fn set_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        self.slots[slot].ctx.set_len(ctx_len);
        // A rewind only invalidates the deferred taps past `ctx_len`.
        self.pending_ctx = self.pending_ctx.and_then(|(s, pos0, n_toks)| {
            if s != slot {
                return Some((s, pos0, n_toks));
            }
            let kept = n_toks.min(ctx_len.saturating_sub(pos0));
            (kept > 0).then_some((s, pos0, kept))
        });
    }

    /// Appends the taps of a finished batched step (row `i` belongs to `slots[i]` at
    /// `positions[i]`) to each slot's backlog.
    pub(super) fn stash_taps(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        slots: &[usize],
        positions: &[usize],
    ) -> Result<()> {
        let row_bytes = self.cfg.hidden_size * 2;
        for (row, (&slot, &pos)) in slots.iter().zip(positions).enumerate() {
            if self.slots[slot].ctx.must_flush_before(pos) {
                self.flush_slot(ctx, normed_scratch, slot)?;
            }
            let state = &mut self.slots[slot];
            let dst0 = state.ctx.push(pos) * 5 * row_bytes;
            let dst = &mut state.backlog.as_bytes_mut()[dst0..dst0 + 5 * row_bytes];
            for (tap, out) in self.tap_bufs.iter().zip(dst.chunks_exact_mut(row_bytes)) {
                out.copy_from_slice(&tap.as_bytes()[row * row_bytes..(row + 1) * row_bytes]);
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn capture_tap(
        &self,
        cmd: &mut MetalCmdEncoder,
        layer_idx: usize,
        residual: &MetalBuffer,
        copy_bytes: u64,
    ) {
        if let Some(tap_idx) = dflash2_tap_index(&self.cfg, layer_idx) {
            cmd.copy_buffer(residual, 0, &self.tap_bufs[tap_idx], 0, copy_bytes);
        }
    }

    pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
        self.slots[0].kv_k.iter().map(MetalBuffer::len).collect()
    }

    pub(super) fn copy_snapshot_to_host(&self, slot: usize, snap: &mut SwaPrefixSnapshot) {
        let state = &self.slots[slot];
        for (i, (k, v)) in state.kv_k.iter().zip(state.kv_v.iter()).enumerate() {
            snap.dflash_k[i].copy_from_slice(k.as_bytes());
            snap.dflash_v[i].copy_from_slice(v.as_bytes());
        }
    }

    pub(super) fn restore_snapshot_from_host(&mut self, slot: usize, snap: &SwaPrefixSnapshot) {
        // The snapshot holds every tap up to its length, so nothing deferred may land on top of it.
        self.set_ctx_len(slot, 0);
        let state = &mut self.slots[slot];
        for (i, (k, v)) in state.kv_k.iter_mut().zip(state.kv_v.iter_mut()).enumerate() {
            k.as_bytes_mut().copy_from_slice(&snap.dflash_k[i]);
            v.as_bytes_mut().copy_from_slice(&snap.dflash_v[i]);
        }
        state.ctx.set_len(snap.tokens.len());
    }

    pub(super) fn read_cand_ids(&self) -> Vec<u32> {
        let len = self.cfg.num_draft_tokens() * self.cfg.selector_top_k;
        self.top_ids.as_u32()[..len].to_vec()
    }

    pub(super) fn verify_stochastic(
        &self,
        target_logits_f32: &[f32],
        draft: &Dflash2DraftStep,
        vocab: usize,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Dflash2VerifyOutcome {
        verify_dflash2_stochastic(
            target_logits_f32,
            self.top_ids.as_u32(),
            &draft.draft_tokens,
            &draft.proposal_q_rows,
            vocab,
            self.cfg.selector_top_k,
            sampling,
            rng,
        )
    }

    fn dispatch_conv(
        &self,
        cmd: &mut MetalCmdEncoder,
        df_pipes: &DflashMetalPipelines,
        conv: &DflashConvWeights<MetalBuffer>,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        side: u32,
    ) {
        let b = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        if side == 0 {
            dispatch_bf16_gemm(
                cmd,
                &df_pipes.gemm_bf16,
                Some(&df_pipes.gemm_bf16_small_n),
                src,
                &conv.kernel_projection,
                &self.blk_conv_delta,
                b,
                conv.proj_out_dim,
                h,
            );
        }
        metal_dispatch(
            cmd,
            &df_pipes.dflash_conv_apply,
            [(h as u32).div_ceil(256), b as u32, 1],
            [256, 1, 1],
            &[
                (src, 0),
                (&conv.base_kernel, 0),
                (&self.blk_conv_delta, 0),
                (dst, 0),
            ],
            &DflashConvParams {
                block_len: b as u32,
                hidden: h as u32,
                group_size: self.cfg.conv_group_size as u32,
                side,
            },
        );
    }

    /// Encodes the commit of the taps in `tap_bufs` (positions `pos0 .. pos0 + n_toks`).
    fn encode_commit_context(
        &self,
        cmd: &mut MetalCmdEncoder,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        metal_dispatch(
            cmd,
            &ctx.df_pipes.dflash_pack_taps,
            [(h as u32).div_ceil(256), n_toks as u32, 1],
            [256, 1, 1],
            &[
                (&self.tap_bufs[0], 0),
                (&self.tap_bufs[1], 0),
                (&self.tap_bufs[2], 0),
                (&self.tap_bufs[3], 0),
                (&self.tap_bufs[4], 0),
                (&self.packed_taps, 0),
            ],
            &PackTapsParams {
                n_toks: n_toks as u32,
                hidden: h as u32,
            },
        );
        self.encode_commit_packed(
            cmd,
            ctx,
            normed_scratch,
            &self.packed_taps,
            slot,
            pos0,
            n_toks,
        )
    }

    /// Encodes the commit of `packed` taps (`[n_toks, 5, hidden]`) into `slot`'s KV rings.
    #[expect(
        clippy::too_many_arguments,
        reason = "one commit pass over a tap source, a target slot, and a position range"
    )]
    fn encode_commit_packed(
        &self,
        cmd: &mut MetalCmdEncoder,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        packed: &MetalBuffer,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let state = &self.slots[slot];

        dispatch_dflash_linear(cmd, ctx, packed, &self.weights.fc, normed_scratch, n_toks)?;
        dispatch_rmsnorm(
            cmd,
            ctx.rmsnorm_bf16,
            normed_scratch,
            0,
            &self.weights.hidden_norm,
            &self.ctx_hidden,
            self.cfg.rms_norm_eps,
            h,
            n_toks,
            0,
        );

        for (l, lw) in self.weights.layers.iter().enumerate() {
            dispatch_dflash_linear(
                cmd,
                ctx,
                &self.ctx_hidden,
                &lw.k_proj,
                &self.ctx_k_tmp,
                n_toks,
            )?;
            dispatch_dflash_linear(
                cmd,
                ctx,
                &self.ctx_hidden,
                &lw.v_proj,
                &self.ctx_v_tmp,
                n_toks,
            )?;
            metal_dispatch(
                cmd,
                &ctx.df_pipes.dflash_qk_norm_rope_kv,
                [self.cfg.num_key_value_heads as u32, n_toks as u32, 1],
                [64, 1, 1],
                &[
                    (&self.blk_q, 0),
                    (&self.ctx_k_tmp, 0),
                    (&self.ctx_v_tmp, 0),
                    (&lw.q_norm, 0),
                    (&lw.k_norm, 0),
                    (&state.kv_k[l], 0),
                    (&state.kv_v[l], 0),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: pos0 as u32,
                    n_toks: n_toks as u32,
                    n_q: self.cfg.num_attention_heads as u32,
                    n_kv: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    eps: self.cfg.rms_norm_eps,
                    rope_theta: self.cfg.rope_theta,
                    kv_cap: self.cfg.sliding_window as u32,
                    do_q: 0,
                    write_kv: 1,
                },
            );
        }
        Ok(())
    }

    /// Flushes any deferred context tap commit immediately into DFlash-2's SWA-2048 KV rings.
    pub(super) fn flush_pending_context(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
    ) -> Result<()> {
        if let Some((slot, pos0, n_toks)) = self.pending_ctx.take() {
            let mut cmd = ctx.dev.begin_cmd()?;
            self.encode_commit_context(&mut cmd, ctx, normed_scratch, slot, pos0, n_toks)?;
            cmd.commit_and_wait()?;
        }
        Ok(())
    }

    /// Writes everything `slot` still has deferred into its KV rings: first the taps of the last
    /// solo step, then the backlog of the batched steps after it.
    pub(super) fn flush_slot(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        slot: usize,
    ) -> Result<()> {
        if self.pending_ctx.is_some_and(|(s, ..)| s == slot) {
            self.flush_pending_context(ctx, normed_scratch)?;
        }
        if let Some((pos0, n_toks)) = self.slots[slot].ctx.take_backlog() {
            let mut cmd = ctx.dev.begin_cmd()?;
            let packed = &self.slots[slot].backlog;
            self.encode_commit_packed(&mut cmd, ctx, normed_scratch, packed, slot, pos0, n_toks)?;
            cmd.commit_and_wait()?;
        }
        Ok(())
    }

    /// Queues `n_toks` verified target hidden taps (`pos0 .. pos0 + n_toks`) to be committed into
    /// DFlash-2's SWA-2048 context KV rings, fusing into the next [`Self::draft_block`] command
    /// buffer to avoid an extra CPU-GPU pipeline flush per speculative round.
    pub(super) fn commit_context(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        self.flush_pending_context(ctx, normed_scratch)?;
        self.flush_slot(ctx, normed_scratch, slot)?;
        self.pending_ctx = Some((slot, pos0, n_toks));
        self.slots[slot].ctx.committed(pos0 + n_toks);
        Ok(())
    }

    /// Runs the 5-layer `DFlash-2` parallel block draft pass + target LM head + candidate
    /// selector lattice walk anchored at `anchor_tok` (fusing any pending context tap commit
    /// into the same Metal command buffer).
    #[expect(
        clippy::too_many_lines,
        reason = "encodes complete 5-layer DFlash-2 draft + lm_head + selector lattice in one Metal command buffer"
    )]
    pub(super) fn draft_block(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        slot: usize,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let b = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let vocab = ctx.target_spec.vocab;

        let toks = build_dflash2_mask_block(&self.cfg, anchor_tok);
        let (norm_embed, out_mul, softcap) =
            resolve_dflash2_lm_head_params(&self.cfg, ctx.target_spec);

        match ctx.target_embed {
            MetalEmbedTable::GpuNvfp4(_) => write_u32s(&mut self.blk_toks, &toks),
            MetalEmbedTable::Host(host_embed) => {
                let norm = norm_embed.then(|| NormSpec::weightless(ctx.target_spec.final_norm.eps));
                host_embed.gather_rows_to_bf16_bytes(
                    &toks,
                    norm,
                    None,
                    &mut self.blk_h.as_bytes_mut()[..b * h * 2],
                )?;
            }
        }

        let mut cmd = ctx.dev.begin_cmd()?;

        // At most one of the two is set for `slot`: a commit takes the backlog, and a batched step
        // flushes the deferred commit.
        if let Some((s, pos0, n_toks)) = self.pending_ctx.take() {
            self.encode_commit_context(&mut cmd, ctx, normed_scratch, s, pos0, n_toks)?;
        }
        if let Some((pos0, n_toks)) = self.slots[slot].ctx.take_backlog() {
            let packed = &self.slots[slot].backlog;
            self.encode_commit_packed(&mut cmd, ctx, normed_scratch, packed, slot, pos0, n_toks)?;
        }
        let state = &self.slots[slot];
        let ctx_len = state.ctx.len() as u32;

        if let MetalEmbedTable::GpuNvfp4(emb) = ctx.target_embed {
            let pipe = ctx
                .embed_nvfp4
                .context("laminar_embed_nvfp4_bf16 required for GPU NVFP4 embed")?;
            metal_dispatch(
                &mut cmd,
                pipe,
                [b as u32, 1, 1],
                [256, 1, 1],
                &[
                    (&self.blk_toks, 0),
                    (&emb.w_u8, 0),
                    (&emb.sc_u8, 0),
                    (&self.blk_h, 0),
                ],
                &EmbedParams {
                    gs2: emb.gs2,
                    eps: ctx.target_spec.final_norm.eps,
                    hidden: h as u32,
                    n_toks: b as u32,
                    apply_norm: u32::from(norm_embed),
                },
            );
        }

        let dflash_scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            dispatch_rmsnorm(
                &mut cmd,
                ctx.rmsnorm_bf16,
                &self.blk_h,
                0,
                &lw.input_norm,
                &self.blk_norm,
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            );
            self.dispatch_conv(
                &mut cmd,
                ctx.df_pipes,
                &lw.attn_conv,
                &self.blk_norm,
                &self.blk_conv_in,
                0,
            );

            if let (
                Some(nvfp4),
                DflashLinear::Nvfp4(qp),
                DflashLinear::Nvfp4(kp),
                DflashLinear::Nvfp4(vp),
            ) = (ctx.nvfp4, &lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                let n_q = qp.out_dim as u32;
                let n_kv = kp.out_dim as u32;
                let (grid_x, tg_x) = if ctx.is_metal4 {
                    (n_q.div_ceil(16) + n_kv.div_ceil(16) * 2, 256)
                } else {
                    ((n_q + n_kv * 2).div_ceil(32), 128)
                };
                metal_dispatch(
                    &mut cmd,
                    &nvfp4.gemm_nvfp4_qkvg,
                    [grid_x, (b as u32).div_ceil(16), 1],
                    [tg_x, 1, 1],
                    &[
                        (&self.blk_conv_in, 0),
                        (&qp.w_u8, 0),
                        (&qp.sc_u8, 0),
                        (&kp.w_u8, 0),
                        (&kp.sc_u8, 0),
                        (&vp.w_u8, 0),
                        (&vp.sc_u8, 0),
                        (&qp.w_u8, 0),
                        (&qp.sc_u8, 0),
                        (&self.blk_q, 0),
                        (&self.blk_k, 0),
                        (&self.blk_v, 0),
                        (&self.blk_q, 0),
                    ],
                    &GemmQkvgParams {
                        gs2_q: qp.gs2,
                        gs2_k: kp.gs2,
                        gs2_v: vp.gs2,
                        gs2_g: qp.gs2,
                        m: b as u32,
                        n_q,
                        n_kv,
                        k: h as u32,
                    },
                );
            } else {
                dispatch_dflash_linear(
                    &mut cmd,
                    ctx,
                    &self.blk_conv_in,
                    &lw.q_proj,
                    &self.blk_q,
                    b,
                )?;
                dispatch_dflash_linear(
                    &mut cmd,
                    ctx,
                    &self.blk_conv_in,
                    &lw.k_proj,
                    &self.blk_k,
                    b,
                )?;
                dispatch_dflash_linear(
                    &mut cmd,
                    ctx,
                    &self.blk_conv_in,
                    &lw.v_proj,
                    &self.blk_v,
                    b,
                )?;
            }

            metal_dispatch(
                &mut cmd,
                &ctx.df_pipes.dflash_qk_norm_rope_kv,
                [
                    (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                    b as u32,
                    1,
                ],
                [64, 1, 1],
                &[
                    (&self.blk_q, 0),
                    (&self.blk_k, 0),
                    (&self.blk_v, 0),
                    (&lw.q_norm, 0),
                    (&lw.k_norm, 0),
                    (&state.kv_k[l], 0),
                    (&state.kv_v[l], 0),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: ctx_len,
                    n_toks: b as u32,
                    n_q: self.cfg.num_attention_heads as u32,
                    n_kv: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    eps: self.cfg.rms_norm_eps,
                    rope_theta: self.cfg.rope_theta,
                    kv_cap: self.cfg.sliding_window as u32,
                    do_q: 1,
                    write_kv: 0,
                },
            );

            metal_dispatch(
                &mut cmd,
                &ctx.df_pipes.dflash_attn_bf16,
                [self.cfg.num_attention_heads as u32, b as u32, 1],
                [32, 1, 1],
                &[
                    (&self.blk_q, 0),
                    (&self.blk_k, 0),
                    (&self.blk_v, 0),
                    (&state.kv_k[l], 0),
                    (&state.kv_v[l], 0),
                    (&self.blk_attn_out, 0),
                ],
                &DflashAttnParams {
                    ctx_len,
                    blk_len: b as u32,
                    n_q: self.cfg.num_attention_heads as u32,
                    n_kv: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    scale: dflash_scale,
                    window: self.cfg.sliding_window as u32,
                    kv_cap: self.cfg.sliding_window as u32,
                },
            );

            dispatch_dflash_linear(
                &mut cmd,
                ctx,
                &self.blk_attn_out,
                &lw.o_proj,
                &self.blk_o_out,
                b,
            )?;
            self.dispatch_conv(
                &mut cmd,
                ctx.df_pipes,
                &lw.attn_conv,
                &self.blk_o_out,
                &self.blk_conv_out,
                1,
            );
            dispatch_add_inplace(
                &mut cmd,
                &ctx.df_pipes.add_inplace_bf16,
                &self.blk_h,
                &self.blk_conv_out,
                n_blk_h,
            );

            dispatch_rmsnorm(
                &mut cmd,
                ctx.rmsnorm_bf16,
                &self.blk_h,
                0,
                &lw.post_attn_norm,
                &self.blk_norm,
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            );
            self.dispatch_conv(
                &mut cmd,
                ctx.df_pipes,
                &lw.mlp_conv,
                &self.blk_norm,
                &self.blk_conv_in,
                0,
            );
            if let (Some(nvfp4), DflashLinear::Nvfp4(wg), DflashLinear::Nvfp4(wu)) =
                (ctx.nvfp4, &lw.mlp_gate, &lw.mlp_up)
            {
                dispatch_nvfp4_gate_up_swiglu(
                    &mut cmd,
                    nvfp4,
                    ctx.is_metal4,
                    &self.blk_conv_in,
                    wg,
                    wu,
                    &self.blk_swiglu,
                    b,
                );
            } else {
                dispatch_dflash_linear(
                    &mut cmd,
                    ctx,
                    &self.blk_conv_in,
                    &lw.mlp_gate,
                    &self.blk_gate,
                    b,
                )?;
                dispatch_dflash_linear(
                    &mut cmd,
                    ctx,
                    &self.blk_conv_in,
                    &lw.mlp_up,
                    &self.blk_up,
                    b,
                )?;
                metal_dispatch(
                    &mut cmd,
                    &ctx.df_pipes.swiglu_bf16,
                    [n_blk_inter.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    &[
                        (&self.blk_gate, 0),
                        (&self.blk_up, 0),
                        (&self.blk_swiglu, 0),
                    ],
                    &ElemParams {
                        n_elems: n_blk_inter,
                    },
                );
            }
            dispatch_dflash_linear(
                &mut cmd,
                ctx,
                &self.blk_swiglu,
                &lw.mlp_down,
                &self.blk_down,
                b,
            )?;
            self.dispatch_conv(
                &mut cmd,
                ctx.df_pipes,
                &lw.mlp_conv,
                &self.blk_down,
                &self.blk_conv_out,
                1,
            );
            dispatch_add_inplace(
                &mut cmd,
                &ctx.df_pipes.add_inplace_bf16,
                &self.blk_h,
                &self.blk_conv_out,
                n_blk_h,
            );
        }

        // Final norm on rows 1..b (mask slots) -> target lm_head -> top-16 -> selector lattice
        dispatch_rmsnorm(
            &mut cmd,
            ctx.rmsnorm_bf16,
            &self.blk_h,
            (h * 2) as u64,
            &self.weights.final_norm,
            &self.blk_norm,
            self.cfg.rms_norm_eps,
            h,
            n_slots,
            0,
        );
        match ctx.target_lm_head {
            LinearWeight::Nvfp4(lm) => {
                let nvfp4 = ctx
                    .nvfp4
                    .context("NVFP4 target lm_head requires NVFP4 canonical pipelines")?;
                dispatch_nvfp4_lm_head(
                    &mut cmd,
                    nvfp4,
                    ctx.is_metal4,
                    &self.blk_norm,
                    lm,
                    &self.draft_logits,
                    n_slots,
                    vocab,
                    h,
                    out_mul,
                    softcap,
                );
            }
            other => bail!(
                "DFlash-2 Metal drafter currently requires an NVFP4 target lm_head, got {:?}",
                other.format()
            ),
        }
        metal_dispatch(
            &mut cmd,
            &ctx.df_pipes.dflash_topk_vocab,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            &[
                (&self.draft_logits, 0),
                (&self.top_ids, 0),
                (&self.top_vals, 0),
            ],
            &TopkVocabParams {
                n_rows: n_slots as u32,
                vocab: vocab as u32,
                k_top: self.cfg.selector_top_k as u32,
            },
        );
        dispatch_bf16_gemm(
            &mut cmd,
            &ctx.df_pipes.gemm_bf16,
            Some(&ctx.df_pipes.gemm_bf16_small_n),
            &self.blk_norm,
            &self.weights.sel_hidden_proj,
            &self.h_proj,
            n_slots,
            self.cfg.selector_rank,
            h,
        );
        metal_dispatch(
            &mut cmd,
            &ctx.df_pipes.dflash_selector_score,
            [self.cfg.selector_top_k as u32, n_slots as u32, 1],
            [256, 1, 1],
            &[
                (&self.top_ids, 0),
                (&self.top_vals, 0),
                (&self.h_proj, 0),
                (&self.sel_pred_cb, 0),
                (&self.sel_succ_cb, 0),
                (&self.sel_scores, 0),
            ],
            &SelectorScoreParams {
                anchor_tok,
                n_slots: n_slots as u32,
                top_k: self.cfg.selector_top_k as u32,
                rank: self.cfg.selector_rank as u32,
            },
        );

        cmd.commit_and_wait()?;
        Ok(walk_dflash2_selector_lattice(
            anchor_tok,
            self.top_ids.as_u32(),
            self.sel_scores.as_f32(),
            n_slots,
            self.cfg.selector_top_k,
            temperature,
            rng,
        ))
    }
}

fn dispatch_dflash_linear(
    cmd: &mut MetalCmdEncoder,
    ctx: &DflashMetalCtx<'_>,
    input: &MetalBuffer,
    weight: &DflashLinear<MetalBuffer>,
    output: &MetalBuffer,
    rows: usize,
) -> Result<()> {
    match weight {
        DflashLinear::Nvfp4(linear) => {
            let pipes = ctx
                .nvfp4
                .context("NVFP4 DFlash linear requires NVFP4 canonical pipelines")?;
            dispatch_nvfp4_linear(cmd, pipes, ctx.is_metal4, input, linear, output, rows);
            Ok(())
        }
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => {
            dispatch_bf16_gemm(
                cmd,
                &ctx.df_pipes.gemm_bf16,
                Some(&ctx.df_pipes.gemm_bf16_small_n),
                input,
                buf,
                output,
                rows,
                *out_dim,
                *in_dim,
            );
            Ok(())
        }
    }
}
