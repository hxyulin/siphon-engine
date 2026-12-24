//! Native AMD ROCm / HIP `DFlash-2` speculative drafter runtime for
//! [`super::rocm::RocmDecoderBackend`].

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail};
use laminar_runtime::rocm::{HipDevicePtr, HipFunction, HipModule, RocmRuntime};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, build_dflash2_mask_block,
        dflash2_spec_from_config, dflash2_tap_index, resolve_dflash2_lm_head_params,
        verify_dflash2_from_accept_flags,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer as _, Dflash2BaseWeights, DflashConvWeights, DflashLinear, LinearWeight,
    },
    weight_loader::{HostEmbedTable, ShardIndex, load_dflash2_base_weights},
};

use super::{
    common::{le_bytes_to_f32_vec, le_bytes_to_u32_vec},
    dflash_common::{
        Dflash2CommonBufs, Dflash2Geom, Dflash2HostCodebooks, Dflash2Slot, Dflash2VerifyHostInputs,
        allocate_dflash2_slots, copy_dflash_slot_snapshot_to_host, dflash_snapshot_layer_bytes,
        impl_dflash_state_common, restore_dflash_slot_snapshot_from_host,
    },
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

/// Device-resident weights, per-slot context KV rings, tap buffer, and draft scratch for an
/// attached `DFlash-2` speculative drafter on AMD ROCm / HIP.
pub(super) struct Dflash2RocmState {
    pub(super) cfg: MuseGlimmerDflashConfig,
    weights: Dflash2BaseWeights<RocmBuffer>,
    codebooks: Dflash2HostCodebooks,
    slots: Vec<Dflash2Slot<RocmBuffer>>,
    bufs: Dflash2CommonBufs<RocmBuffer>,
    top_ids: RocmBuffer,
    top_vals: RocmBuffer,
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
        let geom = Dflash2Geom::from_config(&cfg);
        let weights = load_dflash2_base_weights(&index, alloc, &cfg)?;
        let codebooks = Dflash2HostCodebooks::load(&index, &cfg)?;
        let total_bytes = weights.total_bytes;
        let slots = allocate_dflash2_slots(alloc, &cfg, geom, max_batch)?;
        let bufs = Dflash2CommonBufs::alloc(alloc, &cfg, geom, max_chunk, false, 16)?;
        let top_ids = RocmBuffer::alloc_zeros(rt, (geom.n_slots * 16 * 4).max(16))?;
        let top_vals = RocmBuffer::alloc_zeros(rt, (geom.n_slots * 16 * 4).max(16))?;
        let verify_scratch =
            DflashRocmVerifyScratch::alloc(rt, geom.b, geom.n_slots, cfg.selector_top_k.max(16))?;
        rt.sync()?;

        eprintln!(
            "[generic-rocm] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB VRAM; {:.1} MiB host selector codebooks) in {:.2}s",
            cfg.num_hidden_layers,
            if cfg.is_nvfp4 { "W4A16_NVFP4" } else { "BF16" },
            cfg.block_size,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            codebooks.host_bytes() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            weights,
            codebooks,
            slots,
            bufs,
            top_ids,
            top_vals,
            verify_scratch,
            total_bytes,
        })
    }

    impl_dflash_state_common!();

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
            self.bufs.packed_taps.ptr_at(row * row_bytes),
            row_bytes,
        )
    }

    pub(super) fn copy_snapshot_to_host(
        &self,
        rt: &RocmRuntime,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        rt.sync()?;
        copy_dflash_slot_snapshot_to_host(&self.slots[slot], snap, |buf, dst| {
            rt.copy_dtoh(&mut dst[..buf.byte_len()], buf.ptr())
        })
    }

    pub(super) fn restore_snapshot_from_host(
        &mut self,
        rt: &RocmRuntime,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        rt.sync()?;
        restore_dflash_slot_snapshot_from_host(&mut self.slots[slot], snap, |src, buf| {
            rt.copy_htod(buf.ptr(), &src[..buf.byte_len()])
        })
    }

    pub(super) fn read_cand_ids(&self, rt: &RocmRuntime) -> Result<Vec<u32>> {
        let count = self.cfg.num_draft_tokens() * self.cfg.selector_top_k;
        rt.sync()?;
        let mut raw = vec![0u8; count * 4];
        rt.copy_dtoh(&mut raw, self.top_ids.ptr())?;
        Ok(le_bytes_to_u32_vec(&raw))
    }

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
                self.bufs.packed_taps.ptr_at(tap_idx * row_bytes),
                5 * row_bytes,
                residual_ptr,
                row_bytes,
                row_bytes,
                n_toks,
            )?;
        }
        Ok(())
    }

    fn launch_conv(
        &self,
        rt: &RocmRuntime,
        df_kernels: &DflashRocmKernels,
        conv: &DflashConvWeights<RocmBuffer>,
        src: HipDevicePtr,
        dst: HipDevicePtr,
        side: u32,
    ) -> Result<()> {
        let (b, h) = (self.cfg.block_size, self.cfg.hidden_size);
        if side == 0 {
            launch_bf16_gemm_small_n_fn(
                rt,
                df_kernels.gemm_bf16_small_n,
                src,
                conv.kernel_projection.ptr(),
                self.bufs.blk_conv_delta.ptr(),
                b,
                conv.proj_out_dim,
                h,
            )?;
        }
        let mut a = HipArgs::default();
        a.ptr(src)
            .ptr(conv.base_kernel.ptr())
            .ptr(self.bufs.blk_conv_delta.ptr())
            .ptr(dst)
            .u32(b as u32)
            .u32(h as u32)
            .u32(self.cfg.conv_group_size as u32)
            .u32(side);
        // SAFETY: Matches `laminar_dflash_conv_apply`.
        unsafe {
            a.launch(
                rt,
                df_kernels.dflash_conv_apply,
                [(h as u32).div_ceil(256), b as u32, 1],
                [256, 1, 1],
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "DFlash QK-norm/RoPE/KV kernel ABI"
    )]
    fn launch_qk_norm_rope_kv(
        &self,
        rt: &RocmRuntime,
        func: HipFunction,
        slot: usize,
        layer: usize,
        k_ptr: HipDevicePtr,
        v_ptr: HipDevicePtr,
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
        let mut a = HipArgs::default();
        a.ptr(self.bufs.blk_q.ptr())
            .ptr(k_ptr)
            .ptr(v_ptr)
            .ptr(lw.q_norm.ptr())
            .ptr(lw.k_norm.ptr())
            .ptr(state.kv_k[layer].ptr())
            .ptr(state.kv_v[layer].ptr())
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
        // SAFETY: Matches `laminar_dflash_qk_norm_rope_kv_append` (BlockIr block=64).
        unsafe { a.launch(rt, func, [heads as u32, n_toks, 1], [64, 1, 1]) }
    }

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
        let taps_ptr = if from_backlog {
            self.slots[slot].backlog.ptr()
        } else {
            self.bufs.packed_taps.ptr()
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
            self.launch_qk_norm_rope_kv(
                rt,
                df_kernels.dflash_qk_norm_rope_kv,
                slot,
                l,
                key_tmp_ptr,
                val_tmp_ptr,
                pos0 as u32,
                n_toks as u32,
                0,
                1,
            )?;
        }
        if !from_backlog {
            self.slots[slot].ctx.committed(pos0 + n_toks);
        }
        Ok(())
    }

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
        rt.copy_htod_async(self.bufs.blk_h.ptr(), &embed_staging[..blk_embed_bytes])?;

        let state = &self.slots[slot];
        let ctx_len = state.ctx.len() as u32;
        let dflash_scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let n_blk_h = b * h;
        let n_blk_inter = (b * self.cfg.intermediate_size) as u32;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            launch_rmsnorm_fn(
                rt,
                ctx.kernels.rmsnorm_bf16,
                self.bufs.blk_h.ptr(),
                lw.input_norm.ptr(),
                self.bufs.blk_norm.ptr(),
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            )?;
            self.launch_conv(
                rt,
                ctx.df_kernels,
                &lw.attn_conv,
                self.bufs.blk_norm.ptr(),
                self.bufs.blk_conv_in.ptr(),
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
                    self.bufs.blk_conv_in.ptr(),
                    qp,
                    kp,
                    vp,
                    self.bufs.blk_q.ptr(),
                    self.bufs.blk_k.ptr(),
                    self.bufs.blk_v.ptr(),
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.bufs.blk_conv_in.ptr(),
                    &lw.q_proj,
                    self.bufs.blk_q.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.bufs.blk_conv_in.ptr(),
                    &lw.k_proj,
                    self.bufs.blk_k.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.bufs.blk_conv_in.ptr(),
                    &lw.v_proj,
                    self.bufs.blk_v.ptr(),
                    b,
                )?;
            }

            self.launch_qk_norm_rope_kv(
                rt,
                ctx.df_kernels.dflash_qk_norm_rope_kv,
                slot,
                l,
                self.bufs.blk_k.ptr(),
                self.bufs.blk_v.ptr(),
                ctx_len,
                b as u32,
                1,
                0,
            )?;
            let mut at = HipArgs::default();
            at.ptr(self.bufs.blk_q.ptr())
                .ptr(self.bufs.blk_k.ptr())
                .ptr(self.bufs.blk_v.ptr())
                .ptr(state.kv_k[l].ptr())
                .ptr(state.kv_v[l].ptr())
                .ptr(self.bufs.blk_attn_out.ptr())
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
                self.bufs.blk_attn_out.ptr(),
                &lw.o_proj,
                self.bufs.blk_o_out.ptr(),
                b,
            )?;
            self.launch_conv(
                rt,
                ctx.df_kernels,
                &lw.attn_conv,
                self.bufs.blk_o_out.ptr(),
                self.bufs.blk_conv_out.ptr(),
                1,
            )?;
            launch_add_inplace_fn(
                rt,
                ctx.df_kernels.add_inplace_bf16,
                self.bufs.blk_h.ptr(),
                self.bufs.blk_conv_out.ptr(),
                n_blk_h,
            )?;

            launch_rmsnorm_fn(
                rt,
                ctx.kernels.rmsnorm_bf16,
                self.bufs.blk_h.ptr(),
                lw.post_attn_norm.ptr(),
                self.bufs.blk_norm.ptr(),
                self.cfg.rms_norm_eps,
                h,
                b,
                0,
            )?;
            self.launch_conv(
                rt,
                ctx.df_kernels,
                &lw.mlp_conv,
                self.bufs.blk_norm.ptr(),
                self.bufs.blk_conv_in.ptr(),
                0,
            )?;
            if let (Some(nvfp4), DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                (ctx.kernels.nvfp4.as_ref(), &lw.mlp_gate, &lw.mlp_up)
            {
                launch_nvfp4_gate_up_swiglu_fn(
                    rt,
                    nvfp4,
                    self.bufs.blk_conv_in.ptr(),
                    gp,
                    up,
                    self.bufs.blk_swiglu.ptr(),
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.bufs.blk_conv_in.ptr(),
                    &lw.mlp_gate,
                    self.bufs.blk_gate.ptr(),
                    b,
                )?;
                launch_dflash_linear(
                    rt,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.bufs.blk_conv_in.ptr(),
                    &lw.mlp_up,
                    self.bufs.blk_up.ptr(),
                    b,
                )?;
                let mut sw = HipArgs::default();
                sw.ptr(self.bufs.blk_gate.ptr())
                    .ptr(self.bufs.blk_up.ptr())
                    .ptr(self.bufs.blk_swiglu.ptr())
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
                self.bufs.blk_swiglu.ptr(),
                &lw.mlp_down,
                self.bufs.blk_down.ptr(),
                b,
            )?;
            self.launch_conv(
                rt,
                ctx.df_kernels,
                &lw.mlp_conv,
                self.bufs.blk_down.ptr(),
                self.bufs.blk_conv_out.ptr(),
                1,
            )?;
            launch_add_inplace_fn(
                rt,
                ctx.df_kernels.add_inplace_bf16,
                self.bufs.blk_h.ptr(),
                self.bufs.blk_conv_out.ptr(),
                n_blk_h,
            )?;
        }

        launch_rmsnorm_fn(
            rt,
            ctx.kernels.rmsnorm_bf16,
            self.bufs.blk_h.ptr_at(h * 2),
            self.weights.final_norm.ptr(),
            self.bufs.blk_norm.ptr(),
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
        lm.ptr(self.bufs.blk_norm.ptr())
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
            self.bufs.blk_norm.ptr(),
            self.weights.sel_hidden_proj.ptr(),
            self.bufs.h_proj.ptr(),
            n_slots,
            self.cfg.selector_rank,
            h,
        )?;

        let (top_k, rank) = (self.cfg.selector_top_k, self.cfg.selector_rank);
        rt.sync()?;
        let mut ids_raw = vec![0u8; n_slots * top_k * 4];
        let mut vals_raw = vec![0u8; n_slots * top_k * 4];
        let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
        rt.copy_dtoh(&mut ids_raw, self.top_ids.ptr())?;
        rt.copy_dtoh(&mut vals_raw, self.top_vals.ptr())?;
        rt.copy_dtoh(&mut h_proj_bytes, self.bufs.h_proj.ptr())?;
        Ok(self.codebooks.walk_from_h_proj_bytes(
            &self.cfg,
            anchor_tok,
            &le_bytes_to_u32_vec(&ids_raw),
            &le_bytes_to_f32_vec(&vals_raw),
            &h_proj_bytes,
            temperature,
            rng,
        ))
    }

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
        let host_in = Dflash2VerifyHostInputs::prepare(&self.cfg, draft, rng);

        let f32s_to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let draft_bytes: Vec<u8> = draft
            .draft_tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();

        rt.copy_htod(self.verify_scratch.draft_toks.ptr(), &draft_bytes)?;
        rt.copy_htod(
            self.verify_scratch.q_rows.ptr(),
            &f32s_to_bytes(&host_in.flat_q),
        )?;
        rt.copy_htod(
            self.verify_scratch.rng_u.ptr(),
            &f32s_to_bytes(&host_in.rng_u),
        )?;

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

        Ok(verify_dflash2_from_accept_flags(
            &draft.draft_tokens,
            &le_bytes_to_u32_vec(&acc_raw),
            &le_bytes_to_u32_vec(&corr_raw),
            u32::from_le_bytes(bonus_raw),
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
