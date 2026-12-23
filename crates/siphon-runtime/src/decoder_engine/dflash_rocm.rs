//! Native AMD ROCm / HIP `DFlash-2` speculative drafter runtime for
//! [`super::rocm::RocmDecoderBackend`].
//!
//! Keeps the 5-layer `DFlash-2` drafter weights (`W4A16_NVFP4` or `BF16`) and SWA-2048 context
//! KV rings in VRAM, keeps the candidate selector codebooks (`~197 MiB`) in host RAM (`0 B` VRAM),
//! captures target hidden taps directly into `packed_taps` via `hipMemcpy2DAsync`, executes all
//! drafter compute through Laminar's canonical `gfx1201` HIP kernels (including `64×64×32` WMMA
//! NVFP4 LM-head), and runs GPU-side coupled rejection sampling (`laminar_sample_topkp_dflash_f32`).

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail};
use laminar_runtime::rocm::{HipDevicePtr, HipFunction, HipModule, RocmRuntime};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, build_dflash2_mask_block,
        dflash2_spec_from_config, dflash2_tap_index, resolve_dflash2_lm_head_params,
        verify_dflash2_from_accept_flags, walk_dflash2_selector_host,
    },
    host_sampling::splitmix64_f32,
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{DeviceBuffer as _, Dflash2BaseWeights, DflashLinear, LinearWeight},
    nvfp4_host::parse_bf16_u16,
    weight_loader::{HostEmbedTable, ShardIndex, load_dflash2_base_weights},
};

use super::{
    dflash_slots::{DFLASH_BACKLOG_ROWS, DflashSlotCtx},
    rocm::{
        GenericRocmKernels, HipArgs, RocmAllocator, RocmBuffer, launch_add_inplace_fn,
        launch_bf16_gemm_fn, launch_bf16_gemm_small_n_fn, launch_nvfp4_gate_up_swiglu_fn,
        launch_nvfp4_linear_fn, launch_nvfp4_qkv_fn, launch_rmsnorm_fn,
        load_rocm_kernel_with_jit_override,
    },
};

/// Canonical `laminar_*` ROCm/HIP functions required by an attached `DFlash-2` drafter.
pub(super) struct DflashRocmKernels {
    pub(super) gemm_bf16: HipFunction,
    pub(super) gemm_bf16_small_n: HipFunction,
    pub(super) swiglu_bf16: HipFunction,
    pub(super) add_inplace_bf16: HipFunction,
    pub(super) dflash_qk_norm_rope_kv: HipFunction,
    pub(super) dflash_conv_apply: HipFunction,
    pub(super) dflash_attn_bf16: HipFunction,
    pub(super) dflash_topk_vocab: HipFunction,
    pub(super) sample_topkp_dflash: HipFunction,
}

// SAFETY: `HipFunction` handles belong to the loaded module owned by `RocmRuntime`.
unsafe impl Send for DflashRocmKernels {}
unsafe impl Sync for DflashRocmKernels {}

impl DflashRocmKernels {
    pub(super) fn load(
        rt: &mut RocmRuntime,
        module: HipModule,
        jit_dir: Option<&Path>,
    ) -> Result<Self> {
        let mut f = |name: &str| {
            load_rocm_kernel_with_jit_override(rt, module, jit_dir, name)
                .with_context(|| format!("loading canonical ROCm DFlash-2 kernel `{name}`"))
        };
        Ok(Self {
            gemm_bf16: f("laminar_gemm_bf16")?,
            gemm_bf16_small_n: f("laminar_gemm_bf16_small_n")?,
            swiglu_bf16: f("laminar_swiglu_bf16")?,
            add_inplace_bf16: f("laminar_add_inplace_bf16")?,
            dflash_qk_norm_rope_kv: f("laminar_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: f("laminar_dflash_conv_apply")?,
            dflash_attn_bf16: f("laminar_dflash_attn_bf16")?,
            dflash_topk_vocab: f("laminar_dflash_topk_vocab")?,
            sample_topkp_dflash: f("laminar_sample_topkp_dflash_f32")?,
        })
    }
}

/// Persistent GPU scratch buffers for `laminar_sample_topkp_dflash_f32` rejection sampling.
pub(super) struct DflashRocmVerifyScratch {
    draft_toks: RocmBuffer,
    q_rows: RocmBuffer,
    rng_u: RocmBuffer,
    out_accept: RocmBuffer,
    out_corr: RocmBuffer,
    out_bonus: RocmBuffer,
}

impl DflashRocmVerifyScratch {
    pub(super) fn alloc(
        rt: &Arc<RocmRuntime>,
        max_blk: usize,
        max_slots: usize,
        max_cand: usize,
    ) -> Result<Self> {
        Ok(Self {
            draft_toks: RocmBuffer::alloc_zeros(rt, (max_slots * 4).max(16))?,
            q_rows: RocmBuffer::alloc_zeros(rt, (max_slots * max_cand * 4).max(16))?,
            rng_u: RocmBuffer::alloc_zeros(rt, (max_blk * 2 * 4).max(16))?,
            out_accept: RocmBuffer::alloc_zeros(rt, (max_slots * 4).max(16))?,
            out_corr: RocmBuffer::alloc_zeros(rt, (max_slots * 4).max(16))?,
            out_bonus: RocmBuffer::alloc_zeros(rt, 16)?,
        })
    }
}

/// Borrowed ROCm runtime, target kernels, weights, and scratch pointers for `DFlash-2` execution.
pub(super) struct DflashRocmCtx<'a> {
    pub(super) rt: &'a RocmRuntime,
    pub(super) kernels: &'a GenericRocmKernels,
    pub(super) df_kernels: &'a DflashRocmKernels,
    pub(super) target_spec: &'a DecoderArchSpec,
    pub(super) target_embed: &'a HostEmbedTable,
    pub(super) target_lm_head: &'a LinearWeight<RocmBuffer>,
    pub(super) logits_f32_ptr: HipDevicePtr,
}

/// One request slot's `DFlash-2` context: per-layer KV rings and batched-step tap backlog.
struct DflashRocmSlot {
    kv_k: Vec<RocmBuffer>,
    kv_v: Vec<RocmBuffer>,
    backlog: RocmBuffer,
    ctx: DflashSlotCtx,
}

/// Device-resident weights, per-slot context KV rings, tap buffer, and draft scratch for an
/// attached `DFlash-2` speculative drafter on AMD ROCm / HIP.
pub(super) struct Dflash2RocmState {
    pub(super) cfg: MuseGlimmerDflashConfig,
    weights: Dflash2BaseWeights<RocmBuffer>,
    sel_pred_cb: Vec<u16>,
    sel_succ_cb: Vec<u16>,
    slots: Vec<DflashRocmSlot>,
    packed_taps: RocmBuffer,
    blk_h: RocmBuffer,
    blk_norm: RocmBuffer,
    blk_conv_delta: RocmBuffer,
    blk_conv_in: RocmBuffer,
    blk_conv_out: RocmBuffer,
    blk_q: RocmBuffer,
    blk_k: RocmBuffer,
    blk_v: RocmBuffer,
    blk_attn_out: RocmBuffer,
    blk_o_out: RocmBuffer,
    blk_gate: RocmBuffer,
    blk_up: RocmBuffer,
    blk_swiglu: RocmBuffer,
    blk_down: RocmBuffer,
    top_ids: RocmBuffer,
    top_vals: RocmBuffer,
    h_proj: RocmBuffer,
    verify_scratch: DflashRocmVerifyScratch,
    total_bytes: usize,
}

impl Dflash2RocmState {
    pub(super) fn load(
        rt: &Arc<RocmRuntime>,
        alloc: &RocmAllocator,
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
        let num_groups = h / cfg.conv_group_size;
        let conv_coeffs = 2 * cfg.conv_kernel_size * num_groups;

        let weights = load_dflash2_base_weights(&index, alloc, &cfg)?;
        let sel_pred_cb = parse_bf16_u16(
            index.checkpoint(),
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = parse_bf16_u16(
            index.checkpoint(),
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let total_bytes = weights.total_bytes;
        let host_cb_bytes = (sel_pred_cb.len() + sel_succ_cb.len()) * 2;

        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let alloc_rings = || {
            (0..cfg.num_hidden_layers)
                .map(|_| RocmBuffer::alloc_zeros(rt, ring_bytes))
                .collect::<Result<Vec<_>>>()
        };
        let slots = (0..max_batch)
            .map(|_| {
                Ok(DflashRocmSlot {
                    kv_k: alloc_rings()?,
                    kv_v: alloc_rings()?,
                    backlog: RocmBuffer::alloc_zeros(rt, DFLASH_BACKLOG_ROWS * 5 * h * 2)?,
                    ctx: DflashSlotCtx::default(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();
        let mlp_sep_bytes = if cfg.is_nvfp4 { 16 } else { b * inter * 2 };
        let verify_scratch =
            DflashRocmVerifyScratch::alloc(rt, b, n_slots, cfg.selector_top_k.max(16))?;
        rt.sync()?;

        eprintln!(
            "[generic-rocm] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB VRAM; {:.1} MiB host selector codebooks) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            host_cb_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            weights,
            sel_pred_cb,
            sel_succ_cb,
            slots,
            packed_taps: RocmBuffer::alloc_zeros(rt, (max_chunk * 5 * h * 2).max(16))?,
            blk_h: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            blk_norm: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            blk_conv_delta: RocmBuffer::alloc_zeros(rt, (b * conv_coeffs * 2).max(16))?,
            blk_conv_in: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            blk_conv_out: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            blk_q: RocmBuffer::alloc_zeros(rt, (b * q_w * 2).max(16))?,
            blk_k: RocmBuffer::alloc_zeros(rt, (b * kv_w * 2).max(16))?,
            blk_v: RocmBuffer::alloc_zeros(rt, (b * kv_w * 2).max(16))?,
            blk_attn_out: RocmBuffer::alloc_zeros(rt, (b * q_w * 2).max(16))?,
            blk_o_out: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            blk_gate: RocmBuffer::alloc_zeros(rt, mlp_sep_bytes)?,
            blk_up: RocmBuffer::alloc_zeros(rt, mlp_sep_bytes)?,
            blk_swiglu: RocmBuffer::alloc_zeros(rt, (b * inter * 2).max(16))?,
            blk_down: RocmBuffer::alloc_zeros(rt, (b * h * 2).max(16))?,
            top_ids: RocmBuffer::alloc_zeros(rt, (n_slots * 16 * 4).max(16))?,
            top_vals: RocmBuffer::alloc_zeros(rt, (n_slots * 16 * 4).max(16))?,
            h_proj: RocmBuffer::alloc_zeros(rt, (n_slots * 256 * 2).max(16))?,
            verify_scratch,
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
    pub(super) fn set_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        self.slots[slot].ctx.set_len(ctx_len);
    }

    #[inline]
    pub(super) fn must_flush_before(&self, slot: usize, pos: usize) -> bool {
        self.slots[slot].ctx.must_flush_before(pos)
    }

    pub(super) fn stash_tap_row(
        &mut self,
        rt: &RocmRuntime,
        row: usize,
        slot: usize,
        pos: usize,
    ) -> Result<()> {
        let row_bytes = 5 * self.cfg.hidden_size * 2;
        let state = &mut self.slots[slot];
        let dst_off = state.ctx.push(pos) * row_bytes;
        rt.copy_dtod_async(
            state.backlog.ptr_at(dst_off),
            self.packed_taps.ptr_at(row * row_bytes),
            row_bytes,
        )
    }

    #[inline]
    pub(super) fn take_backlog(&mut self, slot: usize) -> Option<(usize, usize)> {
        self.slots[slot].ctx.take_backlog()
    }

    pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
        self.slots[0]
            .kv_k
            .iter()
            .map(RocmBuffer::byte_len)
            .collect()
    }

    pub(super) fn copy_snapshot_to_host(
        &self,
        rt: &RocmRuntime,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        rt.sync()?;
        let state = &self.slots[slot];
        for (l, (k, v)) in state.kv_k.iter().zip(state.kv_v.iter()).enumerate() {
            rt.copy_dtoh(&mut snap.dflash_k[l][..k.byte_len()], k.ptr())?;
            rt.copy_dtoh(&mut snap.dflash_v[l][..v.byte_len()], v.ptr())?;
        }
        Ok(())
    }

    pub(super) fn restore_snapshot_from_host(
        &mut self,
        rt: &RocmRuntime,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        rt.sync()?;
        let state = &mut self.slots[slot];
        for (l, (k, v)) in state.kv_k.iter_mut().zip(state.kv_v.iter_mut()).enumerate() {
            rt.copy_htod(k.ptr(), &snap.dflash_k[l][..k.byte_len()])?;
            rt.copy_htod(v.ptr(), &snap.dflash_v[l][..v.byte_len()])?;
        }
        Ok(())
    }

    pub(super) fn read_cand_ids(&self, rt: &RocmRuntime) -> Result<Vec<u32>> {
        let count = self.cfg.num_draft_tokens() * self.cfg.selector_top_k;
        rt.sync()?;
        let mut raw = vec![0u8; count * 4];
        rt.copy_dtoh(&mut raw, self.top_ids.ptr())?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// Captures layer `layer_idx`'s residual hidden states into `packed_taps` via `hipMemcpy2DAsync`
    /// (compatible with both eager execution and HIP Graph capture).
    pub(super) fn capture_tap_2d(
        &self,
        rt: &RocmRuntime,
        layer_idx: usize,
        residual_ptr: HipDevicePtr,
        hidden: usize,
        n_toks: usize,
    ) -> Result<()> {
        if let Some(tap_idx) = dflash2_tap_index(&self.cfg, layer_idx) {
            let row_bytes = hidden * 2;
            rt.copy_dtod_2d_async(
                self.packed_taps.ptr_at(tap_idx * row_bytes),
                5 * row_bytes,
                residual_ptr,
                row_bytes,
                row_bytes,
                n_toks,
            )?;
        }
        Ok(())
    }

    /// Commits `n_toks` verified target hidden taps (`pos0 .. pos0 + n_toks`) through `fc`,
    /// `hidden_norm`, and all 5 of `slot`'s context KV rings, reusing target scratch buffers.
    #[expect(
        clippy::too_many_arguments,
        reason = "commits packed target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    pub(super) fn commit_context(
        &mut self,
        rt: &RocmRuntime,
        kernels: &GenericRocmKernels,
        df_kernels: &DflashRocmKernels,
        ctx_hidden_ptr: HipDevicePtr,
        normed_ptr: HipDevicePtr,
        key_tmp_ptr: HipDevicePtr,
        val_tmp_ptr: HipDevicePtr,
        from_backlog: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let state = &self.slots[slot];
        let taps_ptr = if from_backlog {
            state.backlog.ptr()
        } else {
            self.packed_taps.ptr()
        };

        launch_dflash_linear(
            rt,
            kernels,
            df_kernels,
            taps_ptr,
            &self.weights.fc,
            normed_ptr,
            n_toks,
        )?;
        launch_rmsnorm_fn(
            rt,
            kernels.rmsnorm_bf16,
            normed_ptr,
            self.weights.hidden_norm.ptr(),
            ctx_hidden_ptr,
            self.cfg.rms_norm_eps,
            h,
            n_toks,
            0,
        )?;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            launch_dflash_linear(
                rt,
                kernels,
                df_kernels,
                ctx_hidden_ptr,
                &lw.k_proj,
                key_tmp_ptr,
                n_toks,
            )?;
            launch_dflash_linear(
                rt,
                kernels,
                df_kernels,
                ctx_hidden_ptr,
                &lw.v_proj,
                val_tmp_ptr,
                n_toks,
            )?;
            let mut a = HipArgs::default();
            a.ptr(self.blk_q.ptr())
                .ptr(key_tmp_ptr)
                .ptr(val_tmp_ptr)
                .ptr(lw.q_norm.ptr())
                .ptr(lw.k_norm.ptr())
                .ptr(state.kv_k[l].ptr())
                .ptr(state.kv_v[l].ptr())
                .u32(pos0 as u32)
                .u32(n_toks as u32)
                .u32(self.cfg.num_attention_heads as u32)
                .u32(self.cfg.num_key_value_heads as u32)
                .u32(self.cfg.head_dim as u32)
                .f32(self.cfg.rms_norm_eps)
                .f32(self.cfg.rope_theta)
                .u32(self.cfg.sliding_window as u32)
                .u32(0)
                .u32(1);
            // SAFETY: Matches `laminar_dflash_qk_norm_rope_kv_append` (BlockIr block=64).
            unsafe {
                a.launch(
                    rt,
                    df_kernels.dflash_qk_norm_rope_kv,
                    [self.cfg.num_key_value_heads as u32, n_toks as u32, 1],
                    [64, 1, 1],
                )?;
            }
        }

        if !from_backlog {
            self.slots[slot].ctx.committed(pos0 + n_toks);
        }
        Ok(())
    }

    /// Runs the 5-layer `DFlash-2` draft pass on AMD ROCm and walks the host-resident selector
    /// lattice to emit `n_slots` draft tokens and their realized proposal distributions.
    #[expect(
        clippy::too_many_lines,
        reason = "launches complete 5-layer DFlash-2 draft + WMMA lm_head + selector lattice on ROCm"
    )]
    pub(super) fn draft_block(
        &mut self,
        ctx: &DflashRocmCtx<'_>,
        embed_staging: &mut [u8],
        slot: usize,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let rt = ctx.rt;
        let b = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let vocab = ctx.target_spec.vocab;

        let toks = build_dflash2_mask_block(&self.cfg, anchor_tok);
        let (norm_embed, out_mul, softcap) =
            resolve_dflash2_lm_head_params(&self.cfg, ctx.target_spec);

        let blk_embed_bytes = b * h * 2;
        let emb_norm = norm_embed.then(|| NormSpec::weightless(ctx.target_spec.final_norm.eps));
        ctx.target_embed.gather_rows_to_bf16_bytes(
            &toks,
            emb_norm,
            None,
            &mut embed_staging[..blk_embed_bytes],
        )?;
        rt.copy_htod_async(self.blk_h.ptr(), &embed_staging[..blk_embed_bytes])?;

        let state = &self.slots[slot];
        let ctx_len = state.ctx.len() as u32;
        let dflash_scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let n_blk_h = b * h;
        let n_blk_inter = (b * inter) as u32;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            launch_rmsnorm_fn(
                rt,
                ctx.kernels.rmsnorm_bf16,
                self.blk_h.ptr(),
                lw.input_norm.ptr(),
                self.blk_norm.ptr(),
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            )?;
            launch_bf16_gemm_small_n_fn(
                rt,
                ctx.df_kernels.gemm_bf16_small_n,
                self.blk_norm.ptr(),
                lw.attn_conv.kernel_projection.ptr(),
                self.blk_conv_delta.ptr(),
                b,
                lw.attn_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                rt,
                ctx.df_kernels.dflash_conv_apply,
                self.blk_norm.ptr(),
                lw.attn_conv.base_kernel.ptr(),
                self.blk_conv_delta.ptr(),
                self.blk_conv_in.ptr(),
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                0,
            )?;
            if let (
                Some(nvfp4),
                DflashLinear::Nvfp4(qp),
                DflashLinear::Nvfp4(kp),
                DflashLinear::Nvfp4(vp),
            ) = (
                ctx.kernels.nvfp4.as_ref(),
                &lw.q_proj,
                &lw.k_proj,
                &lw.v_proj,
            ) {
                launch_nvfp4_qkv_fn(
                    rt,
                    nvfp4,
                    self.blk_conv_in.ptr(),
                    qp,
                    kp,
                    vp,
                    self.blk_q.ptr(),
                    self.blk_k.ptr(),
                    self.blk_v.ptr(),
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.ptr(),
                    &lw.q_proj,
                    self.blk_q.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.ptr(),
                    &lw.k_proj,
                    self.blk_k.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.ptr(),
                    &lw.v_proj,
                    self.blk_v.ptr(),
                    b,
                )?;
            }

            let mut qk = HipArgs::default();
            qk.ptr(self.blk_q.ptr())
                .ptr(self.blk_k.ptr())
                .ptr(self.blk_v.ptr())
                .ptr(lw.q_norm.ptr())
                .ptr(lw.k_norm.ptr())
                .ptr(state.kv_k[l].ptr())
                .ptr(state.kv_v[l].ptr())
                .u32(ctx_len)
                .u32(b as u32)
                .u32(self.cfg.num_attention_heads as u32)
                .u32(self.cfg.num_key_value_heads as u32)
                .u32(self.cfg.head_dim as u32)
                .f32(self.cfg.rms_norm_eps)
                .f32(self.cfg.rope_theta)
                .u32(self.cfg.sliding_window as u32)
                .u32(1)
                .u32(0);
            // SAFETY: Matches `laminar_dflash_qk_norm_rope_kv_append` (BlockIr block=64).
            unsafe {
                qk.launch(
                    rt,
                    ctx.df_kernels.dflash_qk_norm_rope_kv,
                    [
                        (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                        b as u32,
                        1,
                    ],
                    [64, 1, 1],
                )?;
            }

            let mut at = HipArgs::default();
            at.ptr(self.blk_q.ptr())
                .ptr(self.blk_k.ptr())
                .ptr(self.blk_v.ptr())
                .ptr(state.kv_k[l].ptr())
                .ptr(state.kv_v[l].ptr())
                .ptr(self.blk_attn_out.ptr())
                .u32(ctx_len)
                .u32(b as u32)
                .u32(self.cfg.num_attention_heads as u32)
                .u32(self.cfg.num_key_value_heads as u32)
                .u32(self.cfg.head_dim as u32)
                .f32(dflash_scale)
                .u32(self.cfg.sliding_window as u32)
                .u32(self.cfg.sliding_window as u32);
            // SAFETY: Matches `laminar_dflash_attn_bf16` (grid=[n_kv, blk_len, 1], block=128).
            unsafe {
                at.launch(
                    rt,
                    ctx.df_kernels.dflash_attn_bf16,
                    [self.cfg.num_key_value_heads as u32, b as u32, 1],
                    [128, 1, 1],
                )?;
            }

            launch_dflash_linear(
                rt,
                ctx.kernels,
                ctx.df_kernels,
                self.blk_attn_out.ptr(),
                &lw.o_proj,
                self.blk_o_out.ptr(),
                b,
            )?;
            launch_dflash_conv(
                rt,
                ctx.df_kernels.dflash_conv_apply,
                self.blk_o_out.ptr(),
                lw.attn_conv.base_kernel.ptr(),
                self.blk_conv_delta.ptr(),
                self.blk_conv_out.ptr(),
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace_fn(
                rt,
                ctx.df_kernels.add_inplace_bf16,
                self.blk_h.ptr(),
                self.blk_conv_out.ptr(),
                n_blk_h,
            )?;

            // MLP sublayer
            launch_rmsnorm_fn(
                rt,
                ctx.kernels.rmsnorm_bf16,
                self.blk_h.ptr(),
                lw.post_attn_norm.ptr(),
                self.blk_norm.ptr(),
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            )?;
            launch_bf16_gemm_small_n_fn(
                rt,
                ctx.df_kernels.gemm_bf16_small_n,
                self.blk_norm.ptr(),
                lw.mlp_conv.kernel_projection.ptr(),
                self.blk_conv_delta.ptr(),
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                rt,
                ctx.df_kernels.dflash_conv_apply,
                self.blk_norm.ptr(),
                lw.mlp_conv.base_kernel.ptr(),
                self.blk_conv_delta.ptr(),
                self.blk_conv_in.ptr(),
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                0,
            )?;
            if let (Some(nvfp4), DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                (ctx.kernels.nvfp4.as_ref(), &lw.mlp_gate, &lw.mlp_up)
            {
                launch_nvfp4_gate_up_swiglu_fn(
                    rt,
                    nvfp4,
                    self.blk_conv_in.ptr(),
                    gp,
                    up,
                    self.blk_swiglu.ptr(),
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.ptr(),
                    &lw.mlp_gate,
                    self.blk_gate.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.ptr(),
                    &lw.mlp_up,
                    self.blk_up.ptr(),
                    b,
                )?;
                let mut sw = HipArgs::default();
                sw.ptr(self.blk_gate.ptr())
                    .ptr(self.blk_up.ptr())
                    .ptr(self.blk_swiglu.ptr())
                    .u32(n_blk_inter);
                // SAFETY: Matches `laminar_swiglu_bf16`.
                unsafe {
                    sw.launch(
                        rt,
                        ctx.df_kernels.swiglu_bf16,
                        [n_blk_inter.div_ceil(256), 1, 1],
                        [256, 1, 1],
                    )?;
                }
            }
            launch_dflash_linear(
                rt,
                ctx.kernels,
                ctx.df_kernels,
                self.blk_swiglu.ptr(),
                &lw.mlp_down,
                self.blk_down.ptr(),
                b,
            )?;
            launch_dflash_conv(
                rt,
                ctx.df_kernels.dflash_conv_apply,
                self.blk_down.ptr(),
                lw.mlp_conv.base_kernel.ptr(),
                self.blk_conv_delta.ptr(),
                self.blk_conv_out.ptr(),
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace_fn(
                rt,
                ctx.df_kernels.add_inplace_bf16,
                self.blk_h.ptr(),
                self.blk_conv_out.ptr(),
                n_blk_h,
            )?;
        }

        // 3. Final norm on rows 1..b -> NVFP4 WMMA lm_head -> top-16 -> selector projection
        launch_rmsnorm_fn(
            rt,
            ctx.kernels.rmsnorm_bf16,
            self.blk_h.ptr_at(h * 2),
            self.weights.final_norm.ptr(),
            self.blk_norm.ptr(),
            self.cfg.rms_norm_eps,
            h,
            n_slots,
            0,
        )?;
        let LinearWeight::Nvfp4(lm_head) = ctx.target_lm_head else {
            bail!(
                "ROCm DFlash-2 draft pass requires an NVFP4 target lm_head, got {:?}",
                ctx.target_lm_head.format()
            );
        };
        let nvfp4 = ctx
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 lm_head requires NVFP4 canonical kernels")?;
        let (gx, gy) = if n_slots == 1 {
            ((vocab as u32).div_ceil(4), 1u32)
        } else {
            ((vocab as u32).div_ceil(64), (n_slots as u32).div_ceil(16))
        };
        let mut lm = HipArgs::default();
        lm.ptr(self.blk_norm.ptr())
            .ptr(lm_head.w_u8.ptr())
            .ptr(lm_head.sc_u8.ptr())
            .ptr(ctx.logits_f32_ptr)
            .f32(lm_head.gs2)
            .f32(out_mul)
            .f32(softcap)
            .u32(n_slots as u32)
            .u32(vocab as u32)
            .u32(h as u32);
        // SAFETY: Matches `laminar_lm_head_nvfp4_f32` (64x64 WMMA for m > 1).
        unsafe {
            lm.launch(rt, nvfp4.lm_head_nvfp4, [gx, gy, 1], [128, 1, 1])?;
        }

        let mut tk = HipArgs::default();
        tk.ptr(ctx.logits_f32_ptr)
            .ptr(self.top_ids.ptr())
            .ptr(self.top_vals.ptr())
            .u32(n_slots as u32)
            .u32(vocab as u32)
            .u32(self.cfg.selector_top_k as u32);
        // SAFETY: Matches `laminar_dflash_topk_vocab`.
        unsafe {
            tk.launch(
                rt,
                ctx.df_kernels.dflash_topk_vocab,
                [n_slots as u32, 1, 1],
                [256, 1, 1],
            )?;
        }
        launch_bf16_gemm_small_n_fn(
            rt,
            ctx.df_kernels.gemm_bf16_small_n,
            self.blk_norm.ptr(),
            self.weights.sel_hidden_proj.ptr(),
            self.h_proj.ptr(),
            n_slots,
            self.cfg.selector_rank,
            h,
        )?;

        // 4. Read back compact candidate selector tensors and walk lattice on host.
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;
        rt.sync()?;
        let mut ids_raw = vec![0u8; n_slots * top_k * 4];
        let mut vals_raw = vec![0u8; n_slots * top_k * 4];
        let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
        rt.copy_dtoh(&mut ids_raw, self.top_ids.ptr())?;
        rt.copy_dtoh(&mut vals_raw, self.top_vals.ptr())?;
        rt.copy_dtoh(&mut h_proj_bytes, self.h_proj.ptr())?;

        let ids: Vec<u32> = ids_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let vals: Vec<f32> = vals_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let h_proj_u16: Vec<u16> = h_proj_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        Ok(walk_dflash2_selector_host(
            anchor_tok,
            &ids,
            &vals,
            &h_proj_u16,
            &self.sel_pred_cb,
            &self.sel_succ_cb,
            n_slots,
            top_k,
            rank,
            temperature,
            rng,
        ))
    }

    /// Runs GPU-side exact top-k/top-p/min-p coupled rejection sampling (124 B DtoH vs 12.93 MB).
    #[expect(clippy::too_many_arguments, reason = "GPU rejection sampling ABI")]
    pub(super) fn verify_stochastic(
        &mut self,
        rt: &RocmRuntime,
        df_kernels: &DflashRocmKernels,
        logits_f32_ptr: HipDevicePtr,
        vocab: usize,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let blk_size = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let top_k = self.cfg.selector_top_k;

        let mut flat_q_bytes = Vec::with_capacity(n_slots * top_k * 4);
        for row in &draft.proposal_q_rows {
            for &q in &row[..top_k] {
                flat_q_bytes.extend_from_slice(&q.to_le_bytes());
            }
        }
        let mut rng_bytes = Vec::with_capacity(blk_size * 2 * 4);
        for _ in 0..(blk_size * 2) {
            rng_bytes.extend_from_slice(&splitmix64_f32(rng).to_le_bytes());
        }
        let mut draft_bytes = Vec::with_capacity(n_slots * 4);
        for &t in &draft.draft_tokens {
            draft_bytes.extend_from_slice(&t.to_le_bytes());
        }

        rt.copy_htod(self.verify_scratch.draft_toks.ptr(), &draft_bytes)?;
        rt.copy_htod(self.verify_scratch.q_rows.ptr(), &flat_q_bytes)?;
        rt.copy_htod(self.verify_scratch.rng_u.ptr(), &rng_bytes)?;

        let mut sa = HipArgs::default();
        sa.ptr(logits_f32_ptr)
            .ptr(self.top_ids.ptr())
            .ptr(self.verify_scratch.draft_toks.ptr())
            .ptr(self.verify_scratch.q_rows.ptr())
            .ptr(self.verify_scratch.rng_u.ptr())
            .ptr(self.verify_scratch.out_accept.ptr())
            .ptr(self.verify_scratch.out_corr.ptr())
            .ptr(self.verify_scratch.out_bonus.ptr())
            .u32(blk_size as u32)
            .u32(n_slots as u32)
            .u32(vocab as u32)
            .u32(top_k as u32)
            .f32(sampling.temperature)
            .u32(sampling.top_k)
            .f32(sampling.top_p)
            .f32(sampling.min_p);
        // SAFETY: Matches `laminar_sample_topkp_dflash_f32`.
        unsafe {
            sa.launch(
                rt,
                df_kernels.sample_topkp_dflash,
                [blk_size as u32, 1, 1],
                [256, 1, 1],
            )?;
        }

        rt.sync()?;
        let mut acc_raw = vec![0u8; n_slots * 4];
        let mut corr_raw = vec![0u8; n_slots * 4];
        let mut bonus_raw = [0u8; 4];
        rt.copy_dtoh(&mut acc_raw, self.verify_scratch.out_accept.ptr())?;
        rt.copy_dtoh(&mut corr_raw, self.verify_scratch.out_corr.ptr())?;
        rt.copy_dtoh(&mut bonus_raw, self.verify_scratch.out_bonus.ptr())?;

        let acc_flags: Vec<u32> = acc_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let corr_toks: Vec<u32> = corr_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let bonus_tok = u32::from_le_bytes(bonus_raw);

        Ok(verify_dflash2_from_accept_flags(
            &draft.draft_tokens,
            &acc_flags,
            &corr_toks,
            bonus_tok,
        ))
    }
}

fn launch_dflash_linear(
    rt: &RocmRuntime,
    kernels: &GenericRocmKernels,
    df_kernels: &DflashRocmKernels,
    input: HipDevicePtr,
    weight: &DflashLinear<RocmBuffer>,
    output: HipDevicePtr,
    rows: usize,
) -> Result<()> {
    match weight {
        DflashLinear::Nvfp4(lin) => {
            let nvfp4 = kernels
                .nvfp4
                .as_ref()
                .context("NVFP4 DFlash-2 linear weight requires NVFP4 canonical kernels")?;
            launch_nvfp4_linear_fn(rt, nvfp4, input, lin, output, rows)
        }
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => launch_bf16_gemm_fn(
            rt,
            df_kernels.gemm_bf16,
            input,
            buf.ptr(),
            output,
            rows,
            *out_dim,
            *in_dim,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "DFlash-2 conv apply kernel ABI")]
fn launch_dflash_conv(
    rt: &RocmRuntime,
    func: HipFunction,
    x: HipDevicePtr,
    base_k: HipDevicePtr,
    delta: HipDevicePtr,
    y: HipDevicePtr,
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
) -> Result<()> {
    let mut a = HipArgs::default();
    a.ptr(x)
        .ptr(base_k)
        .ptr(delta)
        .ptr(y)
        .u32(block_len)
        .u32(hidden)
        .u32(group_size)
        .u32(side);
    // SAFETY: Matches `laminar_dflash_conv_apply`.
    unsafe { a.launch(rt, func, [hidden.div_ceil(256), block_len, 1], [256, 1, 1]) }
}
