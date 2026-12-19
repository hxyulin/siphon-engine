//! Apple Silicon Metal `DFlash-2` speculative drafter runtime for [`super::metal::MetalDecoderBackend`].

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result, bail};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, verify_dflash2_stochastic,
        walk_dflash2_selector_lattice,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{DflashConvWeights, DflashLayerWeights, DflashLinear, LinearWeight},
    metal::{
        canonical::{
            DflashAttnParams, DflashConvParams, DflashQkNormRopeKvParams, ElemParams, EmbedParams,
            GemmQkvgParams, Nvfp4LinearPipelines, PackTapsParams, SelectorScoreParams,
            TopkVocabParams, dispatch_add_inplace, dispatch_bf16_gemm,
            dispatch_nvfp4_gate_up_swiglu, dispatch_nvfp4_linear, dispatch_nvfp4_lm_head,
            dispatch_rmsnorm, metal_dispatch, write_u32s,
        },
        device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline},
    },
    weight_loader::{ShardIndex, load_bf16_tensor, load_dflash_linear, load_dflash2_layers},
};

use super::metal::MetalEmbedTable;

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
        Ok(Self {
            gemm_bf16: dev.create_pipeline(lib, "laminar_gemm_bf16")?,
            gemm_bf16_small_n: dev.create_pipeline(lib, "laminar_gemm_bf16_small_n")?,
            swiglu_bf16: dev.create_pipeline(lib, "laminar_swiglu_bf16")?,
            add_inplace_bf16: dev.create_pipeline(lib, "laminar_add_inplace_bf16")?,
            dflash_qk_norm_rope_kv: dev
                .create_pipeline(lib, "laminar_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: dev.create_pipeline(lib, "laminar_dflash_conv_apply")?,
            dflash_attn_bf16: dev.create_pipeline(lib, "laminar_dflash_attn_bf16")?,
            dflash_topk_vocab: dev.create_pipeline(lib, "laminar_dflash_topk_vocab")?,
            dflash_selector_score: dev.create_pipeline(lib, "laminar_dflash_selector_score")?,
            dflash_pack_taps: dev.create_pipeline(lib, "laminar_dflash_pack_taps")?,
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

/// Device-resident weights, SWA-2048 context KV rings, tap capture buffers, and draft scratch
/// for an attached `DFlash-2` speculative drafter on Apple Silicon Metal.
pub(super) struct Dflash2MetalState {
    cfg: MuseGlimmerDflashConfig,
    fc: DflashLinear<MetalBuffer>,
    hidden_norm: MetalBuffer,
    final_norm: MetalBuffer,
    layers: Vec<DflashLayerWeights<MetalBuffer>>,
    sel_hidden_proj: MetalBuffer,
    sel_pred_cb: MetalBuffer,
    sel_succ_cb: MetalBuffer,
    kv_k: Vec<MetalBuffer>,
    kv_v: Vec<MetalBuffer>,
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
    ctx_len: usize,
    total_bytes: usize,
}

impl Dflash2MetalState {
    pub(super) fn load(
        dev: &MetalDevice,
        dir: &Path,
        target_spec: &DecoderArchSpec,
        max_chunk: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseGlimmerDflashConfig::load_for_spec(dir, target_spec)?;
        let index = ShardIndex::open(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let conv_coeffs = 2 * cfg.conv_kernel_size * (h / cfg.conv_group_size);

        let fc = load_dflash_linear(&index, dev, "fc", h, 5 * h, cfg.is_nvfp4)?;
        let hidden_norm = load_bf16_tensor(&index, dev, "hidden_norm.weight", &[h])?;
        let final_norm = load_bf16_tensor(&index, dev, "norm.weight", &[h])?;
        let (layers, layers_bytes) = load_dflash2_layers(&index, dev, &cfg)?;
        let sel_hidden_proj = load_bf16_tensor(
            &index,
            dev,
            "candidate_selector.hidden_projection.weight",
            &[cfg.selector_rank, h],
        )?;
        let sel_pred_cb = load_bf16_tensor(
            &index,
            dev,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = load_bf16_tensor(
            &index,
            dev,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let total_bytes = fc.byte_len()
            + hidden_norm.len()
            + final_norm.len()
            + layers_bytes
            + sel_hidden_proj.len()
            + sel_pred_cb.len()
            + sel_succ_cb.len();

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let kv_k = (0..cfg.num_hidden_layers)
            .map(|_| dev.alloc_buffer(ring_bytes))
            .collect::<Result<Vec<_>>>()?;
        let kv_v = (0..cfg.num_hidden_layers)
            .map(|_| dev.alloc_buffer(ring_bytes))
            .collect::<Result<Vec<_>>>()?;
        let tap_bufs = (0..5)
            .map(|_| dev.alloc_buffer(max_chunk * h * 2))
            .collect::<Result<Vec<_>>>()?;
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();

        eprintln!(
            "[generic-metal] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            final_norm,
            layers,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            kv_k,
            kv_v,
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
            ctx_len: 0,
            total_bytes,
        })
    }

    #[inline]
    pub(super) const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub(super) const fn spec(&self) -> Dflash2Spec {
        Dflash2Spec {
            block_size: self.cfg.block_size,
            num_draft_tokens: self.cfg.num_draft_tokens(),
            selector_top_k: self.cfg.selector_top_k,
        }
    }

    #[inline]
    pub(super) const fn set_ctx_len(&mut self, ctx_len: usize) {
        self.ctx_len = ctx_len;
    }

    #[inline]
    pub(super) fn capture_tap(
        &self,
        cmd: &mut MetalCmdEncoder,
        layer_idx: usize,
        residual: &MetalBuffer,
        copy_bytes: u64,
    ) {
        if let Some(tap_idx) = self
            .cfg
            .target_layer_ids
            .iter()
            .position(|&id| id == layer_idx)
        {
            cmd.copy_buffer(residual, 0, &self.tap_bufs[tap_idx], 0, copy_bytes);
        }
    }

    pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
        self.kv_k.iter().map(MetalBuffer::len).collect()
    }

    pub(super) fn copy_snapshot_to_host(&self, snap: &mut SwaPrefixSnapshot) {
        for (i, (k, v)) in self.kv_k.iter().zip(self.kv_v.iter()).enumerate() {
            snap.dflash_k[i].copy_from_slice(k.as_bytes());
            snap.dflash_v[i].copy_from_slice(v.as_bytes());
        }
    }

    pub(super) fn restore_snapshot_from_host(&mut self, snap: &SwaPrefixSnapshot) {
        for (i, (k, v)) in self.kv_k.iter_mut().zip(self.kv_v.iter_mut()).enumerate() {
            k.as_bytes_mut().copy_from_slice(&snap.dflash_k[i]);
            v.as_bytes_mut().copy_from_slice(&snap.dflash_v[i]);
        }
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

    /// Commits `n_toks` verified target hidden taps (`pos0 .. pos0 + n_toks`) into DFlash-2's
    /// SWA-2048 context KV rings in a single Metal command buffer.
    pub(super) fn commit_context(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        normed_scratch: &MetalBuffer,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let mut cmd = ctx.dev.begin_cmd()?;

        metal_dispatch(
            &mut cmd,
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

        dispatch_dflash_linear(
            &mut cmd,
            ctx,
            &self.packed_taps,
            &self.fc,
            normed_scratch,
            n_toks,
        )?;
        dispatch_rmsnorm(
            &mut cmd,
            ctx.rmsnorm_bf16,
            normed_scratch,
            0,
            &self.hidden_norm,
            &self.ctx_hidden,
            self.cfg.rms_norm_eps,
            h,
            n_toks,
            0,
        );

        for (l, lw) in self.layers.iter().enumerate() {
            dispatch_dflash_linear(
                &mut cmd,
                ctx,
                &self.ctx_hidden,
                &lw.k_proj,
                &self.ctx_k_tmp,
                n_toks,
            )?;
            dispatch_dflash_linear(
                &mut cmd,
                ctx,
                &self.ctx_hidden,
                &lw.v_proj,
                &self.ctx_v_tmp,
                n_toks,
            )?;
            metal_dispatch(
                &mut cmd,
                &ctx.df_pipes.dflash_qk_norm_rope_kv,
                [self.cfg.num_key_value_heads as u32, n_toks as u32, 1],
                [64, 1, 1],
                &[
                    (&self.blk_q, 0),
                    (&self.ctx_k_tmp, 0),
                    (&self.ctx_v_tmp, 0),
                    (&lw.q_norm, 0),
                    (&lw.k_norm, 0),
                    (&self.kv_k[l], 0),
                    (&self.kv_v[l], 0),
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

        cmd.commit_and_wait()?;
        self.ctx_len = pos0 + n_toks;
        Ok(())
    }

    /// Runs the 5-layer `DFlash-2` parallel block draft pass + target LM head + candidate
    /// selector lattice walk anchored at `anchor_tok`.
    #[expect(
        clippy::too_many_lines,
        reason = "encodes complete 5-layer DFlash-2 draft + lm_head + selector lattice in one Metal command buffer"
    )]
    pub(super) fn draft_block(
        &mut self,
        ctx: &DflashMetalCtx<'_>,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let b = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let vocab = ctx.target_spec.vocab;

        let mut toks = vec![self.cfg.mask_token_id; b];
        toks[0] = anchor_tok;
        let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
        let apply_target_softcap =
            std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");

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

        for (l, lw) in self.layers.iter().enumerate() {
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
                    (&self.kv_k[l], 0),
                    (&self.kv_v[l], 0),
                ],
                &DflashQkNormRopeKvParams {
                    pos0: self.ctx_len as u32,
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
                    (&self.kv_k[l], 0),
                    (&self.kv_v[l], 0),
                    (&self.blk_attn_out, 0),
                ],
                &DflashAttnParams {
                    ctx_len: self.ctx_len as u32,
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
            &self.final_norm,
            &self.blk_norm,
            self.cfg.rms_norm_eps,
            h,
            n_slots,
            0,
        );
        let (out_mul, softcap) = if apply_target_softcap {
            (
                ctx.target_spec.lm_head.output_multiplier,
                ctx.target_spec.lm_head.logit_softcap.unwrap_or(0.0),
            )
        } else {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        };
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
            &self.sel_hidden_proj,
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
