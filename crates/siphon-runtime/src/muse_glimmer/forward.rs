//! Target forward pass (prefill, M=1..16 decode, B=1..16 batched decode, vision splice)
//! for Muse Glimmer 1.5 CUDA.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use cudarc::driver::{CudaSlice, DevicePtr as _, sys};

use crate::{
    gpu::{KernelArgs, capture_graph},
    muse_glimmer_engine::TargetKvMode,
};

use super::{
    CudaMuseGlimmerBackend, LayerKvCache, MAX_MG_LOGIT_ROWS, MgDecodeGraphKey, MuseGlimmerKvMode,
    PrefillPrecision,
    launch::{
        choose_attn_splits, launch_nvfp4_gate_up_swiglu, launch_nvfp4_linear, launch_nvfp4_qkvg,
        launch_nvfp4_qkvg_gemv, launch_nvfp4_w4a4_gate_up_swiglu, launch_nvfp4_w4a4_linear,
        launch_nvfp4_w4a4_qkvg, launch_nvfp4_w4a8_prefill_gate_up_swiglu,
        launch_nvfp4_w4a8_prefill_linear, launch_nvfp4_w4a8_prefill_qkvg,
        launch_post_norm_add_rmsnorm, launch_quant_act_fp8_e4m3, launch_quant_act_nvfp4,
        launch_rmsnorm, lcfg,
    },
};

impl CudaMuseGlimmerBackend {
    /// Checks whether this target forward call can execute via a persistent CUDA graph,
    /// returning the graph cache key plus stack-resident `pos_ids` and `slot_offsets` arrays.
    fn try_plan_decode_graph(
        &self,
        n_toks: usize,
        kv_mode: TargetKvMode<'_>,
        run_argmax: bool,
    ) -> Option<(
        MgDecodeGraphKey,
        [u32; MAX_MG_LOGIT_ROWS],
        [u32; MAX_MG_LOGIT_ROWS],
    )> {
        if n_toks == 0 || n_toks > MAX_MG_LOGIT_ROWS {
            return None;
        }
        let mut pos_host = [0u32; MAX_MG_LOGIT_ROWS];
        let mut off_host = [0u32; MAX_MG_LOGIT_ROWS];

        match kv_mode {
            TargetKvMode::SingleSlot {
                slot: 0,
                pos0,
                global_base,
                ..
            } => {
                if self.kv_mode == MuseGlimmerKvMode::Bf16 && global_base != 0 {
                    return None;
                }
                for i in 0..n_toks {
                    pos_host[i] = (pos0 + i) as u32;
                    off_host[i] = global_base as u32;
                }
                let n_splits_global = match self.kv_mode {
                    MuseGlimmerKvMode::Nvfp4 => choose_attn_splits(pos0 + n_toks, n_toks),
                    MuseGlimmerKvMode::Bf16 => 0,
                };
                Some((
                    MgDecodeGraphKey {
                        batch: n_toks,
                        single_slot_kv: true,
                        n_splits_global,
                        capture_taps: self.dflash.is_some(),
                        run_argmax,
                    },
                    pos_host,
                    off_host,
                ))
            }
            TargetKvMode::BatchedSlots {
                slots,
                positions,
                global_bases,
                ..
            } => {
                let contiguous_prefix = slots.iter().enumerate().all(|(i, &s)| i == s);
                if !contiguous_prefix || slots.len() != n_toks {
                    return None;
                }
                if self.kv_mode == MuseGlimmerKvMode::Bf16 && (n_toks != 1 || global_bases[0] != 0)
                {
                    return None;
                }
                let mut max_seq_end = 1usize;
                for i in 0..n_toks {
                    pos_host[i] = positions[i] as u32;
                    off_host[i] = global_bases[i] as u32;
                    max_seq_end = max_seq_end.max(positions[i] + 1);
                }
                let n_splits_global = match self.kv_mode {
                    MuseGlimmerKvMode::Nvfp4 => choose_attn_splits(max_seq_end, n_toks),
                    MuseGlimmerKvMode::Bf16 => 0,
                };
                Some((
                    MgDecodeGraphKey {
                        batch: n_toks,
                        single_slot_kv: n_toks == 1,
                        n_splits_global,
                        capture_taps: false,
                        run_argmax,
                    },
                    pos_host,
                    off_host,
                ))
            }
            TargetKvMode::SingleSlot { .. } => None,
        }
    }

    /// Enqueues the full 52-layer decode/verify body + final RMSNorm + LM head + optional argmax
    /// into the active CUDA stream for persistent CUDA graph capture.
    ///
    /// Every dynamic per-step coordinate (`pos_ids`, `slot_tok_offsets`) is read from fixed device
    /// buffers (`batch_pos_ids`, `batch_slot_offsets`), and host-dequantized embeddings are already
    /// staged in `residual[..batch * h * 2]` prior to graph launch.
    #[expect(
        clippy::too_many_lines,
        reason = "records full 52-layer Muse Glimmer CUDA decode/verify graph"
    )]
    fn enqueue_decode_graph_body(&self, key: MgDecodeGraphKey) -> Result<()> {
        let n_toks = key.batch;
        let h = self.cfg.hidden_size;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let vocab = self.cfg.vocab_size;
        let stream = self.gpu.stream();
        let w4a4_on = self.use_w4a4 && n_toks > 1;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        // Initial input_layernorm for layer 0 (centered +1)
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            self.weights.layers[0].input_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            1,
        )?;

        let tap_ids: &[usize] = if key.capture_taps {
            self.dflash
                .as_ref()
                .map_or(&[], |d| d.cfg.target_layer_ids.as_slice())
        } else {
            &[]
        };

        for l in 0..self.cfg.num_hidden_layers {
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_ref()
            {
                let row_bytes = h * 2;
                let copy = sys::CUDA_MEMCPY2D_v2 {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    srcHost: std::ptr::null(),
                    srcDevice: self.residual.device_ptr(stream).0,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: row_bytes,
                    dstXInBytes: tap_idx * row_bytes,
                    dstY: 0,
                    dstMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: df.packed_taps.device_ptr(stream).0,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: 5 * row_bytes,
                    WidthInBytes: row_bytes,
                    Height: n_toks,
                };
                // SAFETY: `residual` holds `[n_toks, h]` BF16 and `packed_taps` holds `[max_chunk, 5, h]` BF16.
                unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) }
                    .result()
                    .context("cuMemcpy2DAsync_v2 packing DFlash-2 tap in CUDA graph")?;
            }

            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.is_sliding[l];

            if n_toks == 1 {
                launch_nvfp4_qkvg_gemv(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                )?;
            } else if w4a4_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_qkvg(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_qkvg(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            self.launch_layer_kv_attn_graph(l, is_swa, key, kv_w)?;

            if w4a4_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.o_proj.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                lw.pre_ffn_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                1,
            )?;

            if n_toks == 1 {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    1,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    1,
                )?;
            } else if w4a4_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.mlp_down.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            let has_next = l + 1 < self.cfg.num_hidden_layers;
            let next_w = if has_next {
                self.weights.layers[l + 1].input_norm.device_ptr(stream).0
            } else {
                lw.input_norm.device_ptr(stream).0
            };
            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_ffn_norm.device_ptr(stream).0,
                next_w,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                u32::from(has_next),
            )?;
        }

        // Final RMSNorm + LM head + optional argmax across all `n_toks` rows.
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            self.weights.final_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            0,
        )?;
        if n_toks > 1 && self.lm_head_w4a4 {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                self.normed.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                h,
            )?;
            let mut lm = KernelArgs::default();
            lm.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(self.cfg.output_multiplier)
                .arg(self.cfg.final_logit_softcapping)
                .arg(n_toks as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `laminar_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4_w4a4,
                    lcfg(
                        ((vocab as u32).div_ceil(32), (n_toks as u32).div_ceil(16), 1),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
            let grid_x = if n_toks == 1 {
                (vocab as u32).div_ceil(8)
            } else {
                (vocab as u32).div_ceil(16)
            };
            let grid_y = if n_toks == 1 {
                1
            } else {
                (n_toks as u32).div_ceil(16)
            };
            let mut lm = KernelArgs::default();
            lm.arg(self.normed.device_ptr(stream).0)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(self.cfg.output_multiplier)
                .arg(self.cfg.final_logit_softcapping)
                .arg(n_toks as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            let block_x = if n_toks == 1 { 128 } else { 64 };
            // SAFETY: matches `laminar_lm_head_nvfp4_f32` (128t for M=1 GEMV, 64t for M>1 k256 Split-K).
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4,
                    lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
                )?;
            }
        }
        if key.run_argmax {
            let mut am = KernelArgs::default();
            am.arg(self.logits.device_ptr(stream).0)
                .arg(self.argmax_ids.device_ptr(stream).0)
                .arg(n_toks as u32)
                .arg(vocab as u32);
            // SAFETY: matches `laminar_argmax_f32`.
            unsafe {
                am.launch(
                    stream,
                    &self.kernels.argmax_f32,
                    lcfg((n_toks as u32, 1, 1), (256, 1, 1)),
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches indirect batched KV append and GQA attention inside a captured CUDA graph"
    )]
    fn launch_layer_kv_attn_graph(
        &self,
        layer: usize,
        is_swa: bool,
        key: MgDecodeGraphKey,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let batch = key.batch as u32;
        let q_ptr = self.q_buf.device_ptr(stream).0;
        let k_ptr = self.k_buf.device_ptr(stream).0;
        let v_ptr = self.v_buf.device_ptr(stream).0;
        let g_ptr = self.gate_buf.device_ptr(stream).0;
        let o_ptr = self.attn_out.device_ptr(stream).0;
        let pos_ptr = self.batch_pos_ids.device_ptr(stream).0;
        let off_ptr = self.batch_slot_offsets.device_ptr(stream).0;

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let slot_kv_stride = if key.single_slot_kv {
                    0u32
                } else {
                    (self.swa_ring_cap * kv_w) as u32
                };
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(u32::from(is_swa))
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(self.cfg.sliding_window as u32)
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `laminar_gqa_attn_bf16_batched` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16_batched,
                        lcfg((self.cfg.num_key_value_heads as u32, batch, 1), (128, 1, 1)),
                    )?;
                }
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                // Only reached when `single_slot_kv && global_base == 0`; `is_ring = 0` ignores `kv_cap`.
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(0u32)
                    .arg(1u32)
                    .arg(0u32)
                    .arg(0u32);
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(0u32)
                    .arg(1u32)
                    .arg(0u32)
                    .arg(1u32)
                    .arg(0u32);
                // SAFETY: matches `laminar_gqa_attn_bf16_batched` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16_batched,
                        lcfg((self.cfg.num_key_value_heads as u32, batch, 1), (128, 1, 1)),
                    )?;
                }
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps);
                // SAFETY: matches `laminar_qk_norm_kv_append_nvfp4_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_kv_nvfp4_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch,
                                1,
                            ),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let n_splits = key.n_splits_global;
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(n_splits);
                // SAFETY: matches `laminar_gqa_attn_nvfp4_splitk_batched`.
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_nvfp4_splitk_batched,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, batch, n_splits),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(batch)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(n_splits)
                    .arg(1u32);
                // SAFETY: matches `laminar_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        &self.kernels.gqa_attn_splitk_reduce,
                        lcfg((self.cfg.num_attention_heads as u32, batch, 1), (128, 1, 1)),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches full 52-layer Muse Glimmer CUDA forward pass (single-slot or batched)"
    )]
    pub(super) fn forward_target_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: TargetKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;

        // Fast persistent CUDA graph path for plain/batched decode (`B=1..=16`) and DFlash-2 verify.
        if !self.no_cuda_graph
            && vision_spans.is_empty()
            && compute_logits
            && all_rows_logits
            && let Some((key, pos_host, off_host)) =
                self.try_plan_decode_graph(n_toks, kv_mode, run_argmax)
        {
            let embed_bytes = n_toks * h * 2;
            self.weights.embed_tokens.dequant_rows_to_bf16_bytes(
                tokens,
                true,
                self.cfg.rms_norm_eps,
                &mut self.embed_staging[..embed_bytes],
            )?;
            let stream = Arc::clone(self.gpu.stream());
            stream.memcpy_htod(
                &self.embed_staging[..embed_bytes],
                &mut self.residual.slice_mut(0..embed_bytes),
            )?;
            stream.memcpy_htod(
                &pos_host[..n_toks],
                &mut self.batch_pos_ids.slice_mut(0..n_toks),
            )?;
            if self.kv_mode == MuseGlimmerKvMode::Nvfp4 {
                stream.memcpy_htod(
                    &off_host[..n_toks],
                    &mut self.batch_slot_offsets.slice_mut(0..n_toks),
                )?;
            }
            if !self.decode_graphs.contains_key(&key) {
                let label = format!(
                    "muse_glimmer_decode_b{}_ss{}_sp{}_tap{}_am{}",
                    key.batch,
                    usize::from(key.single_slot_kv),
                    key.n_splits_global,
                    usize::from(key.capture_taps),
                    usize::from(key.run_argmax),
                );
                let graph = capture_graph(&stream, &label, || self.enqueue_decode_graph_body(key))?;
                self.decode_graphs.insert(key, graph);
            }
            self.decode_graphs.launch(&key)?;
            return Ok(());
        }

        let q_w = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let vocab = self.cfg.vocab_size;
        let stream = self.gpu.stream();
        let w4a4_on = self.use_w4a4 && n_toks > 1;
        let w4a4_prefill_on =
            w4a4_on || (self.prefill_prec == PrefillPrecision::W4a4 && n_toks >= 32);
        let w4a8_prefill_on =
            !w4a4_prefill_on && self.prefill_prec == PrefillPrecision::W4a8 && n_toks >= 32;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        // Upload per-slot positions & global KV offsets once for batched decode steps.
        if let TargetKvMode::BatchedSlots {
            positions,
            global_bases,
            ..
        } = kv_mode
        {
            let mut pos_host = [0u32; MAX_MG_LOGIT_ROWS];
            let mut off_host = [0u32; MAX_MG_LOGIT_ROWS];
            for i in 0..positions.len() {
                pos_host[i] = positions[i] as u32;
                off_host[i] = global_bases[i] as u32;
            }
            stream.memcpy_htod(
                &pos_host[..positions.len()],
                &mut self.batch_pos_ids.slice_mut(0..positions.len()),
            )?;
            stream.memcpy_htod(
                &off_host[..global_bases.len()],
                &mut self.batch_slot_offsets.slice_mut(0..global_bases.len()),
            )?;
        }

        // 1. Host-resident NVFP4 embed_tokens + weightless RMSNorm (apply_norm = true) -> upload BF16.
        let embed_bytes = n_toks * h * 2;
        self.weights.embed_tokens.dequant_rows_to_bf16_bytes(
            tokens,
            true,
            self.cfg.rms_norm_eps,
            &mut self.embed_staging[..embed_bytes],
        )?;
        stream.memcpy_htod(
            &self.embed_staging[..embed_bytes],
            &mut self.residual.slice_mut(0..embed_bytes),
        )?;

        // Splice encoded vision patch embeddings (already weightless-RMSNormed BF16) over any
        // `<|patch|>` token positions overlapping `[pos0, pos0 + n_toks)`.
        if !vision_spans.is_empty()
            && let TargetKvMode::SingleSlot { pos0, .. } = kv_mode
        {
            let chunk_end = pos0 + n_toks;
            let row_bytes = h * 2;
            for &(span_start, emb_buf, span_len) in vision_spans {
                let span_end = span_start.saturating_add(span_len);
                let ov_lo = pos0.max(span_start);
                let ov_hi = chunk_end.min(span_end);
                if ov_lo < ov_hi {
                    let src_b = (ov_lo - span_start) * row_bytes;
                    let dst_b = (ov_lo - pos0) * row_bytes;
                    let copy_b = (ov_hi - ov_lo) * row_bytes;
                    stream.memcpy_dtod(
                        &emb_buf.slice(src_b..src_b + copy_b),
                        &mut self.residual.slice_mut(dst_b..dst_b + copy_b),
                    )?;
                }
            }
        }

        // Initial input_layernorm for layer 0 (centered +1)
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            self.weights.layers[0].input_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            1,
        )?;

        let capture_taps = matches!(kv_mode, TargetKvMode::SingleSlot { slot: 0, .. });
        let tap_ids: Vec<usize> = if capture_taps {
            self.dflash
                .as_ref()
                .map(|d| d.cfg.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        for l in 0..self.cfg.num_hidden_layers {
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_mut()
            {
                let row_bytes = h * 2;
                let copy = sys::CUDA_MEMCPY2D_v2 {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    srcHost: std::ptr::null(),
                    srcDevice: self.residual.device_ptr(stream).0,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: row_bytes,
                    dstXInBytes: tap_idx * row_bytes,
                    dstY: 0,
                    dstMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: df.packed_taps.device_ptr(stream).0,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: 5 * row_bytes,
                    WidthInBytes: row_bytes,
                    Height: n_toks,
                };
                // SAFETY: `residual` holds `[n_toks, h]` BF16 and `packed_taps` holds `[max_chunk, 5, h]` BF16.
                unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) }
                    .result()
                    .context("cuMemcpy2DAsync_v2 packing DFlash-2 tap")?;
            }

            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.is_sliding[l];

            if n_toks == 1 {
                launch_nvfp4_qkvg_gemv(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                )?;
            } else if w4a4_prefill_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_qkvg(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            } else if w4a8_prefill_on {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &self.kernels.quant_act_fp8_e4m3,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a8_prefill_qkvg(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_out,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_qkvg(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            match kv_mode {
                TargetKvMode::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } => {
                    self.launch_layer_kv_attn_single(
                        l,
                        is_swa,
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                        n_toks,
                        0,
                        q_w,
                        kv_w,
                    )?;
                }
                TargetKvMode::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    global_limits,
                } => {
                    self.launch_layer_kv_attn_batched(
                        l,
                        is_swa,
                        slots,
                        positions,
                        global_bases,
                        global_limits,
                        q_w,
                        kv_w,
                    )?;
                }
            }

            if w4a4_prefill_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.o_proj.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else if w4a8_prefill_on {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &self.kernels.quant_act_fp8_e4m3,
                    self.attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    lw.o_proj.in_dim,
                )?;
                launch_nvfp4_w4a8_prefill_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_out,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                lw.pre_ffn_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                1,
            )?;

            if n_toks == 1 {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    1,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    1,
                )?;
            } else if w4a4_prefill_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.mlp_down.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else if w4a8_prefill_on {
                launch_quant_act_fp8_e4m3(
                    stream,
                    &self.kernels.quant_act_fp8_e4m3,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a8_prefill_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_out,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_fp8_e4m3(
                    stream,
                    &self.kernels.quant_act_fp8_e4m3,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_out,
                    n_toks,
                    lw.mlp_down.in_dim,
                )?;
                launch_nvfp4_w4a8_prefill_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_out,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            let has_next = l + 1 < self.cfg.num_hidden_layers;
            let next_w = if has_next {
                self.weights.layers[l + 1].input_norm.device_ptr(stream).0
            } else {
                lw.input_norm.device_ptr(stream).0
            };
            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_ffn_norm.device_ptr(stream).0,
                next_w,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                u32::from(has_next),
            )?;
        }

        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.residual.device_ptr(stream).0 + row_byte_off,
                self.weights.final_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.rms_norm_eps,
                h as u32,
                rows as u32,
                0,
            )?;
            if rows > 1 && self.lm_head_w4a4 {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    rows,
                    h,
                )?;
                let mut lm = KernelArgs::default();
                lm.arg(aq_u8)
                    .arg(aq_sc)
                    .arg(aq_out)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                // SAFETY: matches `laminar_lm_head_nvfp4_w4a4_f32`.
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4_w4a4,
                        lcfg(
                            ((vocab as u32).div_ceil(32), (rows as u32).div_ceil(16), 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            } else {
                let grid_x = if rows == 1 {
                    (vocab as u32).div_ceil(8)
                } else {
                    (vocab as u32).div_ceil(16)
                };
                let grid_y = if rows == 1 {
                    1
                } else {
                    (rows as u32).div_ceil(16)
                };
                let mut lm = KernelArgs::default();
                lm.arg(self.normed.device_ptr(stream).0)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                let block_x = if rows == 1 { 128 } else { 64 };
                // SAFETY: matches `laminar_lm_head_nvfp4_f32` (128t for M=1 GEMV, 64t for M>1 k256 Split-K).
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4,
                        lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
                    )?;
                }
            }
            if run_argmax {
                let mut am = KernelArgs::default();
                am.arg(self.logits.device_ptr(stream).0)
                    .arg(self.argmax_ids.device_ptr(stream).0)
                    .arg(rows as u32)
                    .arg(vocab as u32);
                // SAFETY: matches `laminar_argmax_f32`.
                unsafe {
                    am.launch(
                        stream,
                        &self.kernels.argmax_f32,
                        lcfg((rows as u32, 1, 1), (256, 1, 1)),
                    )?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "launches per-layer KV append and GQA attention for one slot slice"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "handles SWA BF16, global BF16, and global NVFP4 Split-K cache paths"
    )]
    pub(super) fn launch_layer_kv_attn_single(
        &self,
        layer: usize,
        is_swa: bool,
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_limit: usize,
        n_toks: usize,
        row_offset: usize,
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let q_ptr = self.q_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let k_ptr = self.k_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let v_ptr = self.v_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let g_ptr = self.gate_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let o_ptr = self.attn_out.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let slot_limit = global_limit.max(pos0 + n_toks);

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let swa_off = (slot * self.swa_slot_bytes) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0 + swa_off)
                    .arg(kv_v.device_ptr(stream).0 + swa_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(u32::from(is_swa))
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32);
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0 + swa_off)
                    .arg(kv_v.device_ptr(stream).0 + swa_off)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(self.cfg.sliding_window as u32)
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(1u32);
                // SAFETY: matches `laminar_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                let g_off = (global_base * kv_w * 2) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0 + g_off)
                    .arg(kv_v.device_ptr(stream).0 + g_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(0u32)
                    .arg(slot_limit as u32)
                    .arg(0u32);
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0 + g_off)
                    .arg(kv_v.device_ptr(stream).0 + g_off)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(0u32)
                    .arg(slot_limit as u32)
                    .arg(0u32)
                    .arg(1u32);
                // SAFETY: matches `laminar_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let data_off = (global_base * self.cfg.num_key_value_heads * 64) as u64;
                let sc_off = (global_base * self.cfg.num_key_value_heads * 8) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps);
                // SAFETY: matches `laminar_qk_norm_kv_append_nvfp4`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_kv_nvfp4,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let seq_end = pos0 + n_toks;
                let n_splits = choose_attn_splits(seq_end, n_toks);
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(n_splits);
                // SAFETY: matches `laminar_gqa_attn_nvfp4_splitk` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_nvfp4_splitk,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, n_splits),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(n_splits)
                    .arg(1u32);
                // SAFETY: matches `laminar_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        &self.kernels.gqa_attn_splitk_reduce,
                        lcfg(
                            (self.cfg.num_attention_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches single-launch batched SWA BF16 and Global NVFP4 Split-K attention"
    )]
    pub(super) fn launch_layer_kv_attn_batched(
        &self,
        layer: usize,
        is_swa: bool,
        slots: &[usize],
        positions: &[usize],
        global_bases: &[usize],
        global_limits: &[usize],
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let batch = slots.len();
        let contiguous_prefix = slots.iter().enumerate().all(|(i, &s)| i == s);
        let q_ptr = self.q_buf.device_ptr(stream).0;
        let k_ptr = self.k_buf.device_ptr(stream).0;
        let v_ptr = self.v_buf.device_ptr(stream).0;
        let g_ptr = self.gate_buf.device_ptr(stream).0;
        let o_ptr = self.attn_out.device_ptr(stream).0;
        let pos_ptr = self.batch_pos_ids.device_ptr(stream).0;
        let off_ptr = self.batch_slot_offsets.device_ptr(stream).0;

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } if contiguous_prefix => {
                let slot_kv_stride = (self.swa_ring_cap * kv_w) as u32;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(u32::from(is_swa))
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `laminar_qk_norm_rope_kv_append_bf16_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(self.cfg.sliding_window as u32)
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `laminar_gqa_attn_bf16_batched` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16_batched,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, batch as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps);
                // SAFETY: matches `laminar_qk_norm_kv_append_nvfp4_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_kv_nvfp4_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch as u32,
                                1,
                            ),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let max_seq_end = positions.iter().map(|&p| p + 1).max().unwrap_or(1);
                let n_splits = choose_attn_splits(max_seq_end, batch);
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(n_splits);
                // SAFETY: matches `laminar_gqa_attn_nvfp4_splitk_batched`.
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_nvfp4_splitk_batched,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, batch as u32, n_splits),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(n_splits)
                    .arg(1u32);
                // SAFETY: matches `laminar_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        &self.kernels.gqa_attn_splitk_reduce,
                        lcfg(
                            (self.cfg.num_attention_heads as u32, batch as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            _ => {
                for (bi, (((&slot, &pos0), &g_base), &g_limit)) in slots
                    .iter()
                    .zip(positions.iter())
                    .zip(global_bases.iter())
                    .zip(global_limits.iter())
                    .enumerate()
                {
                    self.launch_layer_kv_attn_single(
                        layer, is_swa, slot, pos0, g_base, g_limit, 1, bi, q_w, kv_w,
                    )?;
                }
            }
        }
        Ok(())
    }
}
