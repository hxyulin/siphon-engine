//! NVIDIA CUDA `DFlash-2` speculative drafter runtime for [`super::cuda::CudaDecoderBackend`].
//!
//! Keeps the 5-layer `DFlash-2` drafter weights (`W4A16_NVFP4` or `BF16`) and SWA-2048 context
//! KV rings in VRAM, keeps the candidate selector codebooks (`~197 MiB`) in host RAM (`0 B` VRAM),
//! captures target hidden taps directly into `packed_taps` via `cuMemcpy2DAsync_v2`, and executes
//! lossless stochastic verification on GPU (`laminar_sample_topkp_dflash_f32`, 124 B DtoH).

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, sys};
use siphon::{DecoderArchSpec, MuseGlimmerDflashConfig, NormSpec, SamplingParams};

use crate::{
    dflash2_generic::{
        Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome, build_dflash2_mask_block,
        dflash2_spec_from_config, dflash2_tap_index, resolve_dflash2_lm_head_params,
        verify_dflash2_from_accept_flags, walk_dflash2_selector_host,
    },
    gpu::KernelArgs,
    host_sampling::splitmix64_f32,
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{Dflash2BaseWeights, DflashLinear, LinearWeight},
    nvfp4_host::parse_bf16_u16,
    weight_loader::{ShardIndex, load_dflash2_base_weights},
};

use super::{
    cuda::{
        CudaEmbedTable, GenericCudaKernels, launch_add_inplace, launch_bf16_gemm,
        launch_bf16_gemm_small_n, launch_embed_nvfp4, launch_nvfp4_gate_up_swiglu,
        launch_nvfp4_linear, launch_nvfp4_qkv, launch_nvfp4_w4a4_gate_up_swiglu,
        launch_nvfp4_w4a4_linear, launch_quant_act_nvfp4, launch_rmsnorm, lcfg,
    },
    dflash_slots::{DFLASH_BACKLOG_ROWS, DflashSlotCtx},
};

/// Canonical `laminar_*` CUDA functions required by an attached `DFlash-2` drafter.
pub(super) struct DflashCudaKernels {
    pub(super) gemm_bf16: CudaFunction,
    pub(super) gemm_bf16_small_n: CudaFunction,
    pub(super) swiglu_bf16: CudaFunction,
    pub(super) add_inplace_bf16: CudaFunction,
    pub(super) dflash_qk_norm_rope_kv: CudaFunction,
    pub(super) dflash_conv_apply: CudaFunction,
    pub(super) dflash_attn_bf16: CudaFunction,
    pub(super) dflash_topk_vocab: CudaFunction,
    pub(super) sample_topkp_dflash: CudaFunction,
}

impl DflashCudaKernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self> {
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA DFlash-2 kernel `{name}`"))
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
pub(super) struct DflashVerifyScratch {
    pub(super) draft_toks: CudaSlice<u32>,
    pub(super) q_rows: CudaSlice<f32>,
    pub(super) rng_u: CudaSlice<f32>,
    pub(super) out_accept: CudaSlice<u32>,
    pub(super) out_corr: CudaSlice<u32>,
    pub(super) out_bonus: CudaSlice<u32>,
}

impl DflashVerifyScratch {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        max_blk: usize,
        max_slots: usize,
        max_cand: usize,
    ) -> Result<Self> {
        Ok(Self {
            draft_toks: stream.alloc_zeros::<u32>(max_slots)?,
            q_rows: stream.alloc_zeros::<f32>(max_slots * max_cand)?,
            rng_u: stream.alloc_zeros::<f32>(max_blk * 2)?,
            out_accept: stream.alloc_zeros::<u32>(max_slots)?,
            out_corr: stream.alloc_zeros::<u32>(max_slots)?,
            out_bonus: stream.alloc_zeros::<u32>(1)?,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        (self.draft_toks.len()
            + self.q_rows.len()
            + self.rng_u.len()
            + self.out_accept.len()
            + self.out_corr.len()
            + self.out_bonus.len())
            * 4
    }
}

/// Borrowed CUDA stream, target kernels, weights, and scratch pointers for `DFlash-2` execution.
pub(super) struct DflashCudaCtx<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) kernels: &'a GenericCudaKernels,
    pub(super) df_kernels: &'a DflashCudaKernels,
    pub(super) target_spec: &'a DecoderArchSpec,
    pub(super) target_embed: &'a CudaEmbedTable,
    pub(super) target_lm_head: &'a LinearWeight<CudaSlice<u8>>,
    pub(super) logits_f32: &'a CudaSlice<f32>,
    pub(super) use_w4a4: bool,
    pub(super) lm_head_w4a4: bool,
    pub(super) act_q_u8: &'a CudaSlice<u8>,
    pub(super) act_q_sc: &'a CudaSlice<u8>,
    pub(super) act_q_outer: &'a CudaSlice<f32>,
}

/// One request slot's `DFlash-2` context: per-layer KV rings and the tap backlog of batched steps.
struct DflashCudaSlot {
    kv_k: Vec<CudaSlice<u8>>,
    kv_v: Vec<CudaSlice<u8>>,
    /// `[DFLASH_BACKLOG_ROWS, 5, hidden]` BF16 taps, in the same layout as `packed_taps`.
    backlog: CudaSlice<u8>,
    ctx: DflashSlotCtx,
}

/// Device-resident weights, per-slot context KV rings, tap buffer, and draft scratch for an
/// attached `DFlash-2` speculative drafter on NVIDIA CUDA.
pub(super) struct Dflash2CudaState {
    pub(super) cfg: MuseGlimmerDflashConfig,
    weights: Dflash2BaseWeights<CudaSlice<u8>>,
    /// Host-resident candidate selector predecessor codebook (`[vocab, 256]` BF16, `0 B` VRAM).
    sel_pred_cb: Vec<u16>,
    /// Host-resident candidate selector successor codebook (`[vocab, 256]` BF16, `0 B` VRAM).
    sel_succ_cb: Vec<u16>,
    slots: Vec<DflashCudaSlot>,
    packed_taps: CudaSlice<u8>,
    blk_h: CudaSlice<u8>,
    blk_norm: CudaSlice<u8>,
    blk_conv_delta: CudaSlice<u8>,
    blk_conv_in: CudaSlice<u8>,
    blk_conv_out: CudaSlice<u8>,
    blk_q: CudaSlice<u8>,
    blk_k: CudaSlice<u8>,
    blk_v: CudaSlice<u8>,
    blk_attn_out: CudaSlice<u8>,
    blk_o_out: CudaSlice<u8>,
    blk_gate: CudaSlice<u8>,
    blk_up: CudaSlice<u8>,
    blk_swiglu: CudaSlice<u8>,
    blk_down: CudaSlice<u8>,
    top_ids: CudaSlice<u32>,
    top_vals: CudaSlice<f32>,
    h_proj: CudaSlice<u8>,
    total_bytes: usize,
}

impl Dflash2CudaState {
    pub(super) fn load(
        stream: &Arc<CudaStream>,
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

        let weights = load_dflash2_base_weights(&index, stream, &cfg)?;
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
                .map(|_| Ok(stream.alloc_zeros::<u8>(ring_bytes)?))
                .collect::<Result<Vec<_>>>()
        };
        let slots = (0..max_batch)
            .map(|_| {
                Ok(DflashCudaSlot {
                    kv_k: alloc_rings()?,
                    kv_v: alloc_rings()?,
                    backlog: stream.alloc_zeros::<u8>(DFLASH_BACKLOG_ROWS * 5 * h * 2)?,
                    ctx: DflashSlotCtx::default(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let b = cfg.block_size;
        let n_slots = cfg.num_draft_tokens();
        let mlp_gate_up_len = if cfg.is_nvfp4 { 1 } else { b * inter * 2 };
        stream.synchronize()?;

        eprintln!(
            "[generic-cuda] loaded DFlash-2 drafter ({} layers, {}, block={}, {:.2} GiB VRAM; {:.1} MiB host selector codebooks) in {:.2}s",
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
            packed_taps: stream.alloc_zeros::<u8>(max_chunk * 5 * h * 2)?,
            blk_h: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_norm: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_delta: stream.alloc_zeros::<u8>(b * conv_coeffs * 2)?,
            blk_conv_in: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_conv_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_q: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_k: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_v: stream.alloc_zeros::<u8>(b * kv_w * 2)?,
            blk_attn_out: stream.alloc_zeros::<u8>(b * q_w * 2)?,
            blk_o_out: stream.alloc_zeros::<u8>(b * h * 2)?,
            blk_gate: stream.alloc_zeros::<u8>(mlp_gate_up_len)?,
            blk_up: stream.alloc_zeros::<u8>(mlp_gate_up_len)?,
            blk_swiglu: stream.alloc_zeros::<u8>(b * inter * 2)?,
            blk_down: stream.alloc_zeros::<u8>(b * h * 2)?,
            top_ids: stream.alloc_zeros::<u32>(n_slots * 16)?,
            top_vals: stream.alloc_zeros::<f32>(n_slots * 16)?,
            h_proj: stream.alloc_zeros::<u8>(n_slots * 256 * 2)?,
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
    #[inline]
    pub(super) fn set_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        self.slots[slot].ctx.set_len(ctx_len);
    }

    /// Whether `slot`'s backlog must be committed before the row for `pos` can be stashed.
    #[inline]
    pub(super) fn must_flush_before(&self, slot: usize, pos: usize) -> bool {
        self.slots[slot].ctx.must_flush_before(pos)
    }

    /// Appends row `row` of the last forward pass's packed taps (token `pos`) to `slot`'s backlog.
    pub(super) fn stash_tap_row(
        &mut self,
        stream: &Arc<CudaStream>,
        row: usize,
        slot: usize,
        pos: usize,
    ) -> Result<()> {
        let row_bytes = 5 * self.cfg.hidden_size * 2;
        let state = &mut self.slots[slot];
        let dst = state.ctx.push(pos) * row_bytes;
        stream.memcpy_dtod(
            &self
                .packed_taps
                .slice(row * row_bytes..(row + 1) * row_bytes),
            &mut state.backlog.slice_mut(dst..dst + row_bytes),
        )?;
        Ok(())
    }

    /// Empties `slot`'s backlog bookkeeping and returns the `(first position, rows)` to commit.
    #[inline]
    pub(super) fn take_backlog(&mut self, slot: usize) -> Option<(usize, usize)> {
        self.slots[slot].ctx.take_backlog()
    }

    /// Per-slot context bytes: KV rings and tap backlogs.
    pub(super) fn kv_vram_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| {
                s.kv_k.iter().map(CudaSlice::len).sum::<usize>()
                    + s.kv_v.iter().map(CudaSlice::len).sum::<usize>()
                    + s.backlog.len()
            })
            .sum()
    }

    pub(super) fn scratch_vram_bytes(&self) -> usize {
        self.packed_taps.len()
            + self.blk_h.len()
            + self.blk_norm.len()
            + self.blk_conv_delta.len()
            + self.blk_conv_in.len()
            + self.blk_conv_out.len()
            + self.blk_q.len()
            + self.blk_k.len()
            + self.blk_v.len()
            + self.blk_attn_out.len()
            + self.blk_o_out.len()
            + self.blk_gate.len()
            + self.blk_up.len()
            + self.blk_swiglu.len()
            + self.blk_down.len()
            + self.top_ids.len() * 4
            + self.top_vals.len() * 4
            + self.h_proj.len()
    }

    pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
        self.slots[0].kv_k.iter().map(CudaSlice::len).collect()
    }

    pub(super) fn copy_snapshot_to_host(
        &self,
        stream: &Arc<CudaStream>,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        let state = &self.slots[slot];
        for (i, (k, v)) in state.kv_k.iter().zip(state.kv_v.iter()).enumerate() {
            stream.memcpy_dtoh(k, &mut snap.dflash_k[i])?;
            stream.memcpy_dtoh(v, &mut snap.dflash_v[i])?;
        }
        Ok(())
    }

    pub(super) fn restore_snapshot_from_host(
        &mut self,
        stream: &Arc<CudaStream>,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let state = &mut self.slots[slot];
        for (i, (k, v)) in state.kv_k.iter_mut().zip(state.kv_v.iter_mut()).enumerate() {
            stream.memcpy_htod(&snap.dflash_k[i], k)?;
            stream.memcpy_htod(&snap.dflash_v[i], v)?;
        }
        // The rings now hold every tap up to the snapshot's length.
        state.ctx = DflashSlotCtx::default();
        state.ctx.set_len(snap.tokens.len());
        Ok(())
    }

    pub(super) fn read_cand_ids(&self, stream: &Arc<CudaStream>) -> Result<Vec<u32>> {
        let len = self.cfg.num_draft_tokens() * self.cfg.selector_top_k;
        let mut out = vec![0u32; len];
        stream.memcpy_dtoh(&self.top_ids.slice(0..len), &mut out)?;
        Ok(out)
    }

    /// Captures layer `layer_idx`'s residual hidden states directly into `packed_taps` using
    /// `cuMemcpy2DAsync_v2` (compatible with both eager execution and CUDA graph capture).
    pub(super) fn capture_tap_2d(
        &self,
        stream: &Arc<CudaStream>,
        layer_idx: usize,
        residual_ptr: u64,
        hidden: usize,
        n_toks: usize,
    ) -> Result<()> {
        if let Some(tap_idx) = dflash2_tap_index(&self.cfg, layer_idx) {
            let row_bytes = hidden * 2;
            let copy = sys::CUDA_MEMCPY2D_v2 {
                srcXInBytes: 0,
                srcY: 0,
                srcMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                srcHost: std::ptr::null(),
                srcDevice: residual_ptr,
                srcArray: std::ptr::null_mut(),
                srcPitch: row_bytes,
                dstXInBytes: tap_idx * row_bytes,
                dstY: 0,
                dstMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                dstHost: std::ptr::null_mut(),
                dstDevice: self.packed_taps.device_ptr(stream).0,
                dstArray: std::ptr::null_mut(),
                dstPitch: 5 * row_bytes,
                WidthInBytes: row_bytes,
                Height: n_toks,
            };
            // SAFETY: `residual` holds `[n_toks, hidden]` BF16 and `packed_taps` holds `[max_chunk, 5, hidden]` BF16.
            unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) }
                .result()
                .context("cuMemcpy2DAsync_v2 packing DFlash-2 tap")?;
        }
        Ok(())
    }

    /// Commits `n_toks` verified target hidden taps (`pos0 .. pos0 + n_toks`) through `fc`,
    /// `hidden_norm`, and all 5 of `slot`'s context KV rings, reusing dead target scratch buffers.
    /// The taps come from `slot`'s backlog if `from_backlog`, else from the last forward pass.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "commits packed target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    pub(super) fn commit_context(
        &mut self,
        stream: &Arc<CudaStream>,
        kernels: &GenericCudaKernels,
        df_kernels: &DflashCudaKernels,
        ctx_hidden_ptr: u64,
        normed_ptr: u64,
        key_tmp_ptr: u64,
        val_tmp_ptr: u64,
        use_w4a4: bool,
        act_q_u8: &CudaSlice<u8>,
        act_q_sc: &CudaSlice<u8>,
        act_q_outer: &CudaSlice<f32>,
        from_backlog: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let state = &self.slots[slot];
        let taps = if from_backlog {
            &state.backlog
        } else {
            &self.packed_taps
        };
        let taps_ptr = taps.device_ptr(stream).0;
        let w4a4_ctx = use_w4a4 && n_toks > 1 && self.cfg.is_nvfp4 && kernels.w4a4.is_some();
        let aq_u8 = act_q_u8.device_ptr(stream).0;
        let aq_sc = act_q_sc.device_ptr(stream).0;
        let aq_out = act_q_outer.device_ptr(stream).0;

        if w4a4_ctx
            && let (Some(w4a4), DflashLinear::Nvfp4(fc_l)) =
                (kernels.w4a4.as_ref(), &self.weights.fc)
        {
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                taps_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                5 * h,
            )?;
            launch_nvfp4_w4a4_linear(stream, w4a4, aq_u8, aq_sc, aq_out, fc_l, normed_ptr, n_toks)?;
        } else {
            launch_dflash_linear(
                stream,
                kernels,
                df_kernels,
                taps_ptr,
                &self.weights.fc,
                normed_ptr,
                n_toks,
            )?;
        }
        launch_rmsnorm(
            stream,
            &kernels.rmsnorm_bf16,
            normed_ptr,
            self.weights.hidden_norm.device_ptr(stream).0,
            ctx_hidden_ptr,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            0,
        )?;

        if w4a4_ctx && let Some(w4a4) = kernels.w4a4.as_ref() {
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                ctx_hidden_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                h,
            )?;
        }

        for (l, lw) in self.weights.layers.iter().enumerate() {
            if w4a4_ctx
                && let (Some(w4a4), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                    (kernels.w4a4.as_ref(), &lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    val_tmp_ptr,
                    n_toks,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    kernels,
                    df_kernels,
                    ctx_hidden_ptr,
                    &lw.k_proj,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_dflash_linear(
                    stream,
                    kernels,
                    df_kernels,
                    ctx_hidden_ptr,
                    &lw.v_proj,
                    val_tmp_ptr,
                    n_toks,
                )?;
            }
            let mut a = KernelArgs::default();
            a.arg(self.blk_q.device_ptr(stream).0)
                .arg(key_tmp_ptr)
                .arg(val_tmp_ptr)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(state.kv_k[l].device_ptr(stream).0)
                .arg(state.kv_v[l].device_ptr(stream).0)
                .arg(pos0 as u32)
                .arg(n_toks as u32)
                .arg(self.cfg.num_attention_heads as u32)
                .arg(self.cfg.num_key_value_heads as u32)
                .arg(self.cfg.head_dim as u32)
                .arg(self.cfg.rms_norm_eps)
                .arg(self.cfg.rope_theta)
                .arg(self.cfg.sliding_window as u32)
                .arg(0u32)
                .arg(1u32);
            // SAFETY: matches `laminar_dflash_qk_norm_rope_kv_append`.
            unsafe {
                a.launch(
                    stream,
                    &df_kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                        (64, 1, 1),
                    ),
                )?;
            }
        }

        if !from_backlog {
            self.slots[slot].ctx.committed(pos0 + n_toks);
        }
        Ok(())
    }

    /// Runs the 5-layer `DFlash-2` draft pass on GPU and walks the host-resident candidate
    /// selector lattice to emit `n_slots` draft tokens and their realized proposal distributions.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "launches complete 5-layer DFlash-2 draft + lm_head + selector lattice on CUDA stream"
    )]
    pub(super) fn draft_block(
        &mut self,
        ctx: &DflashCudaCtx<'_>,
        embed_staging: &mut [u8],
        tok_buf: Option<&mut CudaSlice<u32>>,
        slot: usize,
        anchor_tok: u32,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let stream = ctx.stream;
        let b = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let vocab = ctx.target_spec.vocab;

        let toks = build_dflash2_mask_block(&self.cfg, anchor_tok);
        let (norm_embed, out_mul, softcap) =
            resolve_dflash2_lm_head_params(&self.cfg, ctx.target_spec);

        // 1. Target embed_tokens (RAW un-normed by default) -> BF16 in `self.blk_h`.
        let blk_embed_bytes = b * h * 2;
        match ctx.target_embed {
            CudaEmbedTable::Host(host_embed) => {
                let emb_norm =
                    norm_embed.then(|| NormSpec::weightless(ctx.target_spec.final_norm.eps));
                host_embed.gather_rows_to_bf16_bytes(
                    &toks,
                    emb_norm,
                    None,
                    &mut embed_staging[..blk_embed_bytes],
                )?;
                stream.memcpy_htod(&embed_staging[..blk_embed_bytes], &mut self.blk_h)?;
            }
            CudaEmbedTable::GpuNvfp4(emb) => {
                let func = ctx
                    .kernels
                    .embed_nvfp4
                    .as_ref()
                    .context("laminar_embed_nvfp4_bf16 required for GPU NVFP4 embed")?;
                let d_toks = tok_buf.context("tok_buf required for GPU NVFP4 embed")?;
                stream.memcpy_htod(&toks, &mut d_toks.slice_mut(0..b))?;
                launch_embed_nvfp4(
                    stream,
                    func,
                    d_toks.device_ptr(stream).0,
                    emb,
                    self.blk_h.device_ptr(stream).0,
                    ctx.target_spec.final_norm.eps,
                    h,
                    b,
                    norm_embed,
                )?;
            }
        }

        let state = &self.slots[slot];
        let ctx_len = state.ctx.len() as u32;
        let dflash_scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;
        let w4a4_df = ctx.use_w4a4 && self.cfg.is_nvfp4 && ctx.kernels.w4a4.is_some();
        let aq_u8 = ctx.act_q_u8.device_ptr(stream).0;
        let aq_sc = ctx.act_q_sc.device_ptr(stream).0;
        let aq_out = ctx.act_q_outer.device_ptr(stream).0;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            launch_rmsnorm(
                stream,
                &ctx.kernels.rmsnorm_bf16,
                self.blk_h.device_ptr(stream).0,
                lw.input_norm.device_ptr(stream).0,
                self.blk_norm.device_ptr(stream).0,
                self.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &ctx.df_kernels.gemm_bf16_small_n,
                self.blk_norm.device_ptr(stream).0,
                lw.attn_conv.kernel_projection.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.attn_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &ctx.df_kernels.dflash_conv_apply,
                self.blk_norm.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                self.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (
                    Some(w4a4),
                    DflashLinear::Nvfp4(qp),
                    DflashLinear::Nvfp4(kp),
                    DflashLinear::Nvfp4(vp),
                ) = (
                    ctx.kernels.w4a4.as_ref(),
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                )
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    qp,
                    self.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    self.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    self.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else if let (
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
                launch_nvfp4_qkv(
                    stream,
                    nvfp4,
                    self.blk_conv_in.device_ptr(stream).0,
                    qp,
                    kp,
                    vp,
                    self.blk_q.device_ptr(stream).0,
                    self.blk_k.device_ptr(stream).0,
                    self.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.device_ptr(stream).0,
                    &lw.q_proj,
                    self.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.device_ptr(stream).0,
                    &lw.k_proj,
                    self.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_conv_in.device_ptr(stream).0,
                    &lw.v_proj,
                    self.blk_v.device_ptr(stream).0,
                    b,
                )?;
            }
            let mut qk = KernelArgs::default();
            qk.arg(self.blk_q.device_ptr(stream).0)
                .arg(self.blk_k.device_ptr(stream).0)
                .arg(self.blk_v.device_ptr(stream).0)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(state.kv_k[l].device_ptr(stream).0)
                .arg(state.kv_v[l].device_ptr(stream).0)
                .arg(ctx_len)
                .arg(b as u32)
                .arg(self.cfg.num_attention_heads as u32)
                .arg(self.cfg.num_key_value_heads as u32)
                .arg(self.cfg.head_dim as u32)
                .arg(self.cfg.rms_norm_eps)
                .arg(self.cfg.rope_theta)
                .arg(self.cfg.sliding_window as u32)
                .arg(1u32)
                .arg(0u32);
            // SAFETY: matches `laminar_dflash_qk_norm_rope_kv_append`.
            unsafe {
                qk.launch(
                    stream,
                    &ctx.df_kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (
                            (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32,
                            b as u32,
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
            let mut at = KernelArgs::default();
            at.arg(self.blk_q.device_ptr(stream).0)
                .arg(self.blk_k.device_ptr(stream).0)
                .arg(self.blk_v.device_ptr(stream).0)
                .arg(state.kv_k[l].device_ptr(stream).0)
                .arg(state.kv_v[l].device_ptr(stream).0)
                .arg(self.blk_attn_out.device_ptr(stream).0)
                .arg(ctx_len)
                .arg(b as u32)
                .arg(self.cfg.num_attention_heads as u32)
                .arg(self.cfg.num_key_value_heads as u32)
                .arg(self.cfg.head_dim as u32)
                .arg(dflash_scale)
                .arg(self.cfg.sliding_window as u32)
                .arg(self.cfg.sliding_window as u32);
            // SAFETY: matches `laminar_dflash_attn_bf16` (4-warp GQA Tensor Core).
            unsafe {
                at.launch(
                    stream,
                    &ctx.df_kernels.dflash_attn_bf16,
                    lcfg(
                        (self.cfg.num_key_value_heads as u32, b as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
            if w4a4_df
                && let (Some(w4a4), DflashLinear::Nvfp4(op)) =
                    (ctx.kernels.w4a4.as_ref(), &lw.o_proj)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.blk_attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    op.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    op,
                    self.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    self.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &ctx.df_kernels.dflash_conv_apply,
                self.blk_o_out.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                self.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &ctx.df_kernels.add_inplace_bf16,
                self.blk_h.device_ptr(stream).0,
                self.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;

            // MLP sublayer
            launch_rmsnorm(
                stream,
                &ctx.kernels.rmsnorm_bf16,
                self.blk_h.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                self.blk_norm.device_ptr(stream).0,
                self.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &ctx.df_kernels.gemm_bf16_small_n,
                self.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.kernel_projection.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &ctx.df_kernels.dflash_conv_apply,
                self.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                self.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (
                    Some(w4a4),
                    DflashLinear::Nvfp4(gp),
                    DflashLinear::Nvfp4(up),
                    DflashLinear::Nvfp4(dp),
                ) = (
                    ctx.kernels.w4a4.as_ref(),
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    &lw.mlp_down,
                )
            {
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    gp,
                    up,
                    self.blk_swiglu.device_ptr(stream).0,
                    b,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &w4a4.quant_act_nvfp4,
                    self.blk_swiglu.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    w4a4,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    dp,
                    self.blk_down.device_ptr(stream).0,
                    b,
                )?;
            } else {
                if let (Some(nvfp4), DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                    (ctx.kernels.nvfp4.as_ref(), &lw.mlp_gate, &lw.mlp_up)
                {
                    launch_nvfp4_gate_up_swiglu(
                        stream,
                        nvfp4,
                        self.blk_conv_in.device_ptr(stream).0,
                        gp,
                        up,
                        self.blk_swiglu.device_ptr(stream).0,
                        b,
                    )?;
                } else {
                    launch_dflash_linear(
                        stream,
                        ctx.kernels,
                        ctx.df_kernels,
                        self.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_gate,
                        self.blk_gate.device_ptr(stream).0,
                        b,
                    )?;
                    launch_dflash_linear(
                        stream,
                        ctx.kernels,
                        ctx.df_kernels,
                        self.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_up,
                        self.blk_up.device_ptr(stream).0,
                        b,
                    )?;
                    let mut sw = KernelArgs::default();
                    sw.arg(self.blk_gate.device_ptr(stream).0)
                        .arg(self.blk_up.device_ptr(stream).0)
                        .arg(self.blk_swiglu.device_ptr(stream).0)
                        .arg(n_blk_inter);
                    // SAFETY: matches `laminar_swiglu_bf16`.
                    unsafe {
                        sw.launch(
                            stream,
                            &ctx.df_kernels.swiglu_bf16,
                            lcfg((n_blk_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                        )?;
                    }
                }
                launch_dflash_linear(
                    stream,
                    ctx.kernels,
                    ctx.df_kernels,
                    self.blk_swiglu.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.blk_down.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &ctx.df_kernels.dflash_conv_apply,
                self.blk_down.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                self.blk_conv_delta.device_ptr(stream).0,
                self.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                self.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &ctx.df_kernels.add_inplace_bf16,
                self.blk_h.device_ptr(stream).0,
                self.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;
        }

        // 3. Final norm on rows 1..b -> target lm_head -> top-16 -> selector projection
        let mask_row_byte_off = (h * 2) as u64;
        launch_rmsnorm(
            stream,
            &ctx.kernels.rmsnorm_bf16,
            self.blk_h.device_ptr(stream).0 + mask_row_byte_off,
            self.weights.final_norm.device_ptr(stream).0,
            self.blk_norm.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_slots as u32,
            0,
        )?;
        let LinearWeight::Nvfp4(lm_head) = ctx.target_lm_head else {
            bail!(
                "CUDA DFlash-2 draft pass requires an NVFP4 target lm_head, got {:?}",
                ctx.target_lm_head.format()
            );
        };
        if ctx.lm_head_w4a4
            && let Some(w4a4) = ctx.kernels.w4a4.as_ref()
        {
            launch_quant_act_nvfp4(
                stream,
                &w4a4.quant_act_nvfp4,
                self.blk_norm.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_slots,
                h,
            )?;
            let mut lm = KernelArgs::default();
            lm.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(lm_head.w_u8.device_ptr(stream).0)
                .arg(lm_head.sc_u8.device_ptr(stream).0)
                .arg(ctx.logits_f32.device_ptr(stream).0)
                .arg(lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `laminar_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                lm.launch(
                    stream,
                    &w4a4.lm_head_nvfp4_w4a4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(32),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
            let nvfp4 = ctx
                .kernels
                .nvfp4
                .as_ref()
                .context("NVFP4 lm_head requires NVFP4 canonical kernels")?;
            let mut lm = KernelArgs::default();
            lm.arg(self.blk_norm.device_ptr(stream).0)
                .arg(lm_head.w_u8.device_ptr(stream).0)
                .arg(lm_head.sc_u8.device_ptr(stream).0)
                .arg(ctx.logits_f32.device_ptr(stream).0)
                .arg(lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `laminar_lm_head_nvfp4_f32` (64t for M>1 k256 Split-K).
            unsafe {
                lm.launch(
                    stream,
                    &nvfp4.lm_head_nvfp4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(16),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
        }
        let mut tk = KernelArgs::default();
        tk.arg(ctx.logits_f32.device_ptr(stream).0)
            .arg(self.top_ids.device_ptr(stream).0)
            .arg(self.top_vals.device_ptr(stream).0)
            .arg(n_slots as u32)
            .arg(vocab as u32)
            .arg(self.cfg.selector_top_k as u32);
        // SAFETY: matches `laminar_dflash_topk_vocab`.
        unsafe {
            tk.launch(
                stream,
                &ctx.df_kernels.dflash_topk_vocab,
                lcfg((n_slots as u32, 1, 1), (256, 1, 1)),
            )?;
        }
        launch_bf16_gemm_small_n(
            stream,
            &ctx.df_kernels.gemm_bf16_small_n,
            self.blk_norm.device_ptr(stream).0,
            self.weights.sel_hidden_proj.device_ptr(stream).0,
            self.h_proj.device_ptr(stream).0,
            n_slots,
            self.cfg.selector_rank,
            h,
        )?;

        // 4. Read back compact candidate selector tensors and walk lattice on host.
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;
        let mut ids = vec![0u32; n_slots * top_k];
        let mut vals = vec![0.0_f32; n_slots * top_k];
        let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
        stream.memcpy_dtoh(&self.top_ids, &mut ids)?;
        stream.memcpy_dtoh(&self.top_vals, &mut vals)?;
        stream.memcpy_dtoh(&self.h_proj, &mut h_proj_bytes)?;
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
        &self,
        stream: &Arc<CudaStream>,
        df_kernels: &DflashCudaKernels,
        logits_f32: &CudaSlice<f32>,
        scratch: &mut DflashVerifyScratch,
        vocab: usize,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let blk_size = self.cfg.block_size;
        let n_slots = self.cfg.num_draft_tokens();
        let top_k = self.cfg.selector_top_k;

        let mut flat_q = Vec::with_capacity(n_slots * top_k);
        for row in &draft.proposal_q_rows {
            flat_q.extend_from_slice(&row[..top_k]);
        }
        let mut rng_u = Vec::with_capacity(blk_size * 2);
        for _ in 0..(blk_size * 2) {
            rng_u.push(splitmix64_f32(rng));
        }

        stream.memcpy_htod(
            &draft.draft_tokens,
            &mut scratch.draft_toks.slice_mut(0..n_slots),
        )?;
        stream.memcpy_htod(&flat_q, &mut scratch.q_rows.slice_mut(0..n_slots * top_k))?;
        stream.memcpy_htod(&rng_u, &mut scratch.rng_u.slice_mut(0..blk_size * 2))?;

        let mut sa = KernelArgs::default();
        sa.arg(logits_f32.device_ptr(stream).0)
            .arg(self.top_ids.device_ptr(stream).0)
            .arg(scratch.draft_toks.device_ptr(stream).0)
            .arg(scratch.q_rows.device_ptr(stream).0)
            .arg(scratch.rng_u.device_ptr(stream).0)
            .arg(scratch.out_accept.device_ptr(stream).0)
            .arg(scratch.out_corr.device_ptr(stream).0)
            .arg(scratch.out_bonus.device_ptr(stream).0)
            .arg(blk_size as u32)
            .arg(n_slots as u32)
            .arg(vocab as u32)
            .arg(top_k as u32)
            .arg(sampling.temperature)
            .arg(sampling.top_k)
            .arg(sampling.top_p)
            .arg(sampling.min_p);
        // SAFETY: matches `laminar_sample_topkp_dflash_f32` in `stdlib/core_ops.lam`.
        unsafe {
            sa.launch(
                stream,
                &df_kernels.sample_topkp_dflash,
                lcfg((blk_size as u32, 1, 1), (256, 1, 1)),
            )?;
        }

        let mut acc_flags = vec![0u32; n_slots];
        let mut corr_toks = vec![0u32; n_slots];
        let mut bonus_tok = [0u32; 1];
        stream.memcpy_dtoh(&scratch.out_accept.slice(0..n_slots), &mut acc_flags)?;
        stream.memcpy_dtoh(&scratch.out_corr.slice(0..n_slots), &mut corr_toks)?;
        stream.memcpy_dtoh(&scratch.out_bonus.slice(0..1), &mut bonus_tok)?;

        Ok(verify_dflash2_from_accept_flags(
            &draft.draft_tokens,
            &acc_flags,
            &corr_toks,
            bonus_tok[0],
        ))
    }
}

fn launch_dflash_linear(
    stream: &CudaStream,
    kernels: &GenericCudaKernels,
    df_kernels: &DflashCudaKernels,
    input: u64,
    weight: &DflashLinear<CudaSlice<u8>>,
    output: u64,
    rows: usize,
) -> Result<()> {
    match weight {
        DflashLinear::Nvfp4(lin) => {
            let nvfp4 = kernels
                .nvfp4
                .as_ref()
                .context("NVFP4 DFlash-2 linear weight requires NVFP4 canonical kernels")?;
            launch_nvfp4_linear(stream, nvfp4, input, lin, output, rows)
        }
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => launch_bf16_gemm(
            stream,
            &df_kernels.gemm_bf16,
            input,
            buf.device_ptr(stream).0,
            output,
            rows,
            *out_dim,
            *in_dim,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_dflash_conv(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    base_k: u64,
    delta: u64,
    y: u64,
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(base_k)
        .arg(delta)
        .arg(y)
        .arg(block_len)
        .arg(hidden)
        .arg(group_size)
        .arg(side);
    // SAFETY: matches `laminar_dflash_conv_apply`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((hidden.div_ceil(256), block_len, 1), (256, 1, 1)),
        )
    }
}
