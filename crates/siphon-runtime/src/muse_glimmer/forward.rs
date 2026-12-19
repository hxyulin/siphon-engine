//! Target forward pass (prefill, M=1..16 decode, B=1..8 batched decode, vision splice)
//! and `BatchModel` integration for Muse Glimmer 1.5 CUDA.

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr as _, sys};
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, SamplingParams, SpecStepOutput,
    vision::PreparedImage,
};

use crate::{gpu::KernelArgs, host_sampling::sample_logits_host};

use super::{
    MAX_MG_LOGIT_ROWS, MuseGlimmerCudaModel, PrefillPrecision,
    kv_pool::{ForwardKvMode, LayerKvCache},
    launch::{
        choose_attn_splits, launch_nvfp4_gate_up_swiglu, launch_nvfp4_linear, launch_nvfp4_qkvg,
        launch_nvfp4_qkvg_gemv, launch_nvfp4_w4a4_gate_up_swiglu, launch_nvfp4_w4a4_linear,
        launch_nvfp4_w4a4_qkvg, launch_nvfp4_w4a8_prefill_gate_up_swiglu,
        launch_nvfp4_w4a8_prefill_linear, launch_nvfp4_w4a8_prefill_qkvg,
        launch_post_norm_add_rmsnorm, launch_quant_act_fp8_e4m3, launch_quant_act_nvfp4,
        launch_rmsnorm, lcfg,
    },
};

impl MuseGlimmerCudaModel {
    /// Prefills `tokens` in chunks on slot 0, committing DFlash-2 context KV if attached, and
    /// returns the last token's FP32 logits (`[vocab_size]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        self.prefill_chunks_for_slot(0, tokens, tokens, &[], true)
    }

    /// Prefills `tokens` on slot 0 and returns logits for EVERY position (`[tokens.len() * vocab_size]`).
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.cfg.vocab_size;
        let logit_chunk = self.max_chunk.min(MAX_MG_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + logit_chunk).min(tokens.len())];
            let pos0 = self.slots[0].pos;
            self.forward_target_chunk(chunk, pos0, true, true, false)?;
            self.slots[0].pos += chunk.len();
            self.slots[0].live_tokens.extend_from_slice(chunk);
            let mut host = vec![0.0_f32; chunk.len() * v];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.logits.slice(0..chunk.len() * v), &mut host)?;
            all.extend_from_slice(&host);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at slot 0's `pos` and returns the FP32 logits vector.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(&[token], pos0, true, true, false)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        let v = self.cfg.vocab_size;
        let mut host = vec![0.0_f32; v];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
        Ok(host)
    }

    /// Runs a single target decode step on slot 0 with GPU-side greedy argmax (copies 4 B DtoH).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(&[token], pos0, true, true, true)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        let mut out = [0u32; 1];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..1), &mut out)?;
        Ok(out[0])
    }

    /// Runs one batched plain decode step across `slots` (`1..=max_batch`), reading all 52 dense
    /// layers + `lm_head` once for the entire batch, and returns one next token ID per slot.
    pub fn step_batch_tokens(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        ensure!(
            !slots.is_empty() && slots.len() == tokens.len() && slots.len() == samplings.len(),
            "step_batch_tokens requires equal non-empty slots/tokens/samplings lengths"
        );
        ensure!(
            slots.len() <= MAX_MG_LOGIT_ROWS,
            "batch size {} exceeds MAX_MG_LOGIT_ROWS ({MAX_MG_LOGIT_ROWS})",
            slots.len()
        );
        for &s in slots {
            ensure!(
                s < self.max_batch,
                "slot {s} out of bounds (max_batch={})",
                self.max_batch
            );
            self.ensure_slot_growth(s, 1)?;
        }

        let all_greedy = samplings.iter().all(|s| s.is_greedy());
        self.forward_target_chunk_with_vision(
            tokens,
            ForwardKvMode::BatchedSlots { slots },
            true,
            true,
            all_greedy,
            &[],
        )?;

        for (&s, &tok) in slots.iter().zip(tokens.iter()) {
            self.slots[s].pos += 1;
            self.slots[s].live_tokens.push(tok);
        }

        let b = slots.len();
        if all_greedy {
            let mut ids = vec![0u32; b];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.argmax_ids.slice(0..b), &mut ids)?;
            Ok(ids)
        } else {
            let v = self.cfg.vocab_size;
            let mut host = vec![0.0_f32; b * v];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.logits.slice(0..b * v), &mut host)?;
            let mut out = Vec::with_capacity(b);
            for (bi, (&s, samp)) in slots.iter().zip(samplings.iter()).enumerate() {
                let row = &host[bi * v..(bi + 1) * v];
                out.push(sample_logits_host(row, samp, &mut self.slots[s].rng_state));
            }
            Ok(out)
        }
    }

    pub(super) fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_target_chunk_with_vision(
            tokens,
            ForwardKvMode::SingleSlot { slot: 0, pos0 },
            compute_logits,
            all_rows_logits,
            run_argmax,
            &[],
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches full 52-layer Muse Glimmer CUDA forward pass (single-slot or batched)"
    )]
    pub(super) fn forward_target_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: ForwardKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;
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
        if let ForwardKvMode::BatchedSlots { slots } = kv_mode {
            let pos_host: Vec<u32> = slots.iter().map(|&s| self.slots[s].pos as u32).collect();
            let off_host: Vec<u32> = slots
                .iter()
                .map(|&s| self.slots[s].global_base as u32)
                .collect();
            stream.memcpy_htod(&pos_host, &mut self.batch_pos_ids.slice_mut(0..slots.len()))?;
            stream.memcpy_htod(
                &off_host,
                &mut self.batch_slot_offsets.slice_mut(0..slots.len()),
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
            && let ForwardKvMode::SingleSlot { pos0, .. } = kv_mode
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

        let capture_taps = matches!(kv_mode, ForwardKvMode::SingleSlot { slot: 0, .. });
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
                ForwardKvMode::SingleSlot { slot, pos0 } => {
                    self.launch_layer_kv_attn_single(l, is_swa, slot, pos0, n_toks, 0, q_w, kv_w)?;
                }
                ForwardKvMode::BatchedSlots { slots } => {
                    self.launch_layer_kv_attn_batched(l, is_swa, slots, q_w, kv_w)?;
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
                // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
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
                // SAFETY: matches `mg_lm_head_nvfp4_f32` (128t for M=1 GEMV, 64t for M>1 k256 Split-K).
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
                // SAFETY: matches `mg_argmax_f32`.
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
        let global_base = self.slots[slot].global_base;
        let slot_limit = self.slots[slot].global_limit().max(pos0 + n_toks);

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
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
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
                // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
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
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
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
                // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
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
                // SAFETY: matches `mg_qk_norm_kv_append_nvfp4`.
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
                // SAFETY: matches `mg_gqa_attn_nvfp4_splitk` (4-warp GQA-16 Tensor Core).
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
                // SAFETY: matches `mg_gqa_attn_splitk_reduce`.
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
        clippy::too_many_lines,
        reason = "dispatches single-launch batched SWA BF16 and Global NVFP4 Split-K attention"
    )]
    pub(super) fn launch_layer_kv_attn_batched(
        &self,
        layer: usize,
        is_swa: bool,
        slots: &[usize],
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
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16_batched`.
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
                // SAFETY: matches `mg_gqa_attn_bf16_batched` (4-warp GQA-16 Tensor Core).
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
                // SAFETY: matches `mg_qk_norm_kv_append_nvfp4_batched`.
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
                let max_seq_end = slots
                    .iter()
                    .map(|&s| self.slots[s].pos + 1)
                    .max()
                    .unwrap_or(1);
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
                // SAFETY: matches `mg_gqa_attn_nvfp4_splitk_batched`.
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
                // SAFETY: matches `mg_gqa_attn_splitk_reduce`.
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
                for (bi, &slot) in slots.iter().enumerate() {
                    let pos0 = self.slots[slot].pos;
                    self.launch_layer_kv_attn_single(layer, is_swa, slot, pos0, 1, bi, q_w, kv_w)?;
                }
            }
        }
        Ok(())
    }
}

impl BatchModel for MuseGlimmerCudaModel {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.dflash.is_some()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> Result<(u32, f64, usize)> {
        let res = self.prefill_slot_cached(slot, prompt, prompt, media, &[], sampling)?;
        Ok((res.first_token, res.vision_seconds, res.vision_cached))
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        self.slots[slot].rng_state = sampling.seed;
        let image_refs: Vec<(usize, &PreparedImage)> =
            media.iter().map(|m| (m.offset, m.image)).collect();
        let (logits, cached_tokens, vision_seconds, vision_cached) =
            self.prefill_slot_cached_internal(slot, prompt, key, &image_refs, save_points)?;
        let first_token = sample_logits_host(&logits, &sampling, &mut self.slots[slot].rng_state);
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds,
            vision_cached,
        })
    }

    fn slot_position(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.pos)
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        if max_remaining <= 1 || self.dflash.is_none() {
            let toks = self.step_batch_tokens(&[0], &[token], &[sampling])?;
            return Ok(SpecStepOutput {
                tokens: toks,
                drafted: 0,
            });
        }
        let mut rng = self.slots[0].rng_state;
        let round = self.step_dflash2(token, &sampling, &mut rng)?;
        self.slots[0].rng_state = rng;
        Ok(SpecStepOutput {
            tokens: round.emitted,
            drafted: round.proposed_drafts,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        self.step_batch_tokens(slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn release_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
        }
    }
}
