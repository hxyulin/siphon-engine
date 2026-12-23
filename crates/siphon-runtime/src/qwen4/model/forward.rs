//! Qwen 4 hyper-connection forward, speculative verify, and prefill chunk passes.

use super::*;

impl Qwen4Model {
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards hyper-connection pre-mix arguments with default un-prequantized state"
    )]
    pub(super) fn run_hc_inner(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
        skip_norm: bool,
    ) -> anyhow::Result<()> {
        Self::run_hc_inner_with_state(
            linear,
            ops,
            fp8_scratch,
            stream,
            cfg,
            hc,
            scratch,
            rows,
            skip_norm,
            false,
            false,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "handles BF16, FP8 small-batch, and pre-quantized prefill hyper-connection paths inline"
    )]
    pub(super) fn run_hc_inner_with_state(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
        skip_norm: bool,
        prequant_ready: bool,
        inj_ready: bool,
        inv_rms_ready: bool,
    ) -> anyhow::Result<()> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        if !skip_norm {
            ops.rms_norm_1p(
                stream,
                &scratch.hyper.slice(..rows * hc_h),
                &hc.hc_norm,
                &mut scratch.hyper_normed.slice_mut(..rows * hc_h),
                rows * cfg.hc_count,
                h,
                cfg.rms_norm_eps,
            )?;
        }

        // Fast fused path for BF16 HC decode (`rows == 1`, `hc_count = 4`, `hc_lowrank = 256`):
        // collapses `hc_silu_div + input_mix_up + hc_mix` into 1 PDL kernel. For `rows >= 2`,
        // `LinearRows` Tensor Core MMA (`rows_bf16_k256`) + vectorized `hc_mix` is faster.
        if let (Some(down_bf), Some(up_bf)) =
            (hc.input_mix_down.as_bf16(), hc.input_mix_up.as_bf16())
            && rows == 1
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            if let Some(inject) = &hc.block_inject {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                linear.gemm_bf16(
                    stream,
                    &mut [
                        Bf16Proj::new(down_bf, &hn, &mut down_v),
                        Bf16Proj::new(inject, &hn, &mut inj_v),
                    ],
                    rows,
                )?;
                ops.hc_up_mix_bf16(
                    stream,
                    up_bf,
                    &scratch.hc_down.slice(..rows * lr),
                    Some(&scratch.hc_inj_logits),
                    &scratch.hyper_normed.slice(..rows * hc_h),
                    Some(&mut scratch.hc_inj_w),
                    &mut scratch.mixed.slice_mut(..rows * h),
                    rows,
                    h,
                    true,
                )?;
            } else {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                linear.gemm_bf16(
                    stream,
                    &mut [Bf16Proj::new(down_bf, &hn, &mut down_v)],
                    rows,
                )?;
                ops.hc_up_mix_bf16(
                    stream,
                    up_bf,
                    &scratch.hc_down.slice(..rows * lr),
                    None,
                    &scratch.hyper_normed.slice(..rows * hc_h),
                    None,
                    &mut scratch.mixed.slice_mut(..rows * h),
                    rows,
                    h,
                    true,
                )?;
            }
            return Ok(());
        }

        // Fast fused 2-kernel PDL Tensor Core path for FP8 HC decode/verify (`rows = 1..=8`,
        // `hidden = 2048`, `hc_count = 4`, `lr = 256`): collapses `hc_down + block_inject +
        // hc_silu_div + input_mix_up + hc_mix` into 2 PDL kernels with 0 `hc_down`/`hc_up` DRAM
        // round-trips and 100% bit-exact row invariance (`rows = 1` == `rows = 2..=8`).
        if let (Qwen4DenseMatrix::Fp8(down_fp8), Qwen4DenseMatrix::Fp8(up_fp8)) =
            (&hc.input_mix_down, &hc.input_mix_up)
            && (1..=64).contains(&rows)
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_w, inj_out) = if let Some(inject) = &hc.block_inject {
                (Some(inject), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_fp8_fused_rows(
                stream,
                &down_fp8.q,
                &down_fp8.scale,
                &up_fp8.q,
                &up_fp8.scale,
                inj_w,
                &hn,
                &mut scratch.hc_down_partials,
                &mut scratch.hc_down,
                &mut mixed,
                inj_out,
                rows,
            );
        }

        if let (Qwen4DenseMatrix::Nvfp4(down_nv), Qwen4DenseMatrix::Nvfp4(up_nv)) =
            (&hc.input_mix_down, &hc.input_mix_up)
            && (1..=64).contains(&rows)
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_w, inj_out) = if let Some(inject) = &hc.block_inject {
                (Some(inject), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_nvfp4_fused_rows(
                stream,
                &down_nv.w,
                &down_nv.s,
                &down_nv.s2,
                &up_nv.w,
                &up_nv.s,
                &up_nv.s2,
                inj_w,
                &hn,
                &mut scratch.hc_down_partials,
                &mut scratch.hc_down,
                &mut mixed,
                inj_out,
                rows,
            );
        }

        let hn = scratch.hyper_normed.slice(..rows * hc_h);
        let mut did_silu_div = false;
        match &hc.input_mix_down {
            Qwen4DenseMatrix::Fp8(down_fp8)
                if (1..=8).contains(&rows) && hc_h.is_multiple_of(16) =>
            {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                if let Some(inject) = &hc.block_inject {
                    ops.hc_down_fp8_rows(
                        stream,
                        &down_fp8.q,
                        &down_fp8.scale,
                        Some(inject),
                        &hn,
                        &mut down_v,
                        Some(&mut scratch.hc_inj_w),
                        rows,
                        lr,
                        cfg.hc_count,
                        hc_h,
                    )?;
                } else {
                    ops.hc_down_fp8_rows(
                        stream,
                        &down_fp8.q,
                        &down_fp8.scale,
                        None,
                        &hn,
                        &mut down_v,
                        None,
                        rows,
                        lr,
                        cfg.hc_count,
                        hc_h,
                    )?;
                }
                did_silu_div = true;
            }
            Qwen4DenseMatrix::Bf16 { w: down_bf, .. } => {
                if let Some(inject) = &hc.block_inject {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                    linear.gemm_bf16(
                        stream,
                        &mut [
                            Bf16Proj::new(down_bf, &hn, &mut down_v),
                            Bf16Proj::new(inject, &hn, &mut inj_v),
                        ],
                        rows,
                    )?;
                } else {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    linear.gemm_bf16(
                        stream,
                        &mut [Bf16Proj::new(down_bf, &hn, &mut down_v)],
                        rows,
                    )?;
                }
            }
            Qwen4DenseMatrix::Fp8(_) | Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => {
                {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    if prequant_ready
                        && rows > 32
                        && hc.input_mix_down.is_fp8()
                        && linear.supports_mxfp8_prequant()
                    {
                        linear.run_quantized(
                            stream,
                            &hc.input_mix_down,
                            &mut down_v,
                            rows,
                            fp8_scratch,
                        )?;
                    } else {
                        linear.run(
                            stream,
                            ops,
                            &mut [DenseProj::new(&hc.input_mix_down, &hn, &mut down_v)],
                            rows,
                            fp8_scratch,
                        )?;
                    }
                }
                if !inj_ready && let Some(inject) = &hc.block_inject {
                    let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                    if rows <= 8 {
                        ops.tiny_gemv_bf16_rows(
                            stream,
                            inject,
                            &hn,
                            &mut inj_v,
                            rows,
                            cfg.hc_count,
                            hc_h,
                        )?;
                    } else {
                        linear.gemm_bf16(
                            stream,
                            &mut [Bf16Proj::new(inject, &hn, &mut inj_v)],
                            rows,
                        )?;
                    }
                }
            }
        }

        // Fast fused sm_89 prefill path: combines `hc_silu_div + FP8 quant + input_mix_up +
        // hc_mix`, eliminating `up_logits [rows, 8192]` DRAM write/read traffic (5.56 GB at L=2048).
        // On sm_120a, TMA `gemm_fp8_tma_128x192` + L2-hot `hc_mix` (96 MB L2) is already ~2x faster.
        if crate::gpu::is_sm89_mode()
            && !did_silu_div
            && rows > 32
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
            && let Qwen4DenseMatrix::Fp8(up_fp8) = &hc.input_mix_up
        {
            let mut slots = fp8_scratch.split_slots_mut(rows, lr, 1)?;
            let (mut x_q, mut x_s) = slots.remove(0);
            let down_in = scratch.hc_down.slice(..rows * lr);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_logits, inj_w) = if hc.block_inject.is_some() {
                (Some(&scratch.hc_inj_logits), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_up_mix_prefill_fp8_sm89(
                stream,
                &down_in,
                inj_logits,
                &mut x_q,
                &mut x_s,
                inj_w,
                &up_fp8.q,
                &up_fp8.scale,
                &hn,
                &mut mixed,
                rows,
            );
        }

        // Fast fused Blackwell (`sm_120a`) prefill MXFP8 HC path: combines `hc_silu_div + MXFP8
        // quant + input_mix_up (mxf8f6f4) + hc_mix_from_hyper / hc_mix`, eliminating 100% of
        // `hc_up [rows, 8192]` global write/read traffic and the separate `hc_mix_from_hyper` kernel.
        if !crate::gpu::is_sm89_mode()
            && !did_silu_div
            && rows > 64
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
            && let Qwen4DenseMatrix::Fp8(up_fp8) = &hc.input_mix_up
        {
            let mut slots = fp8_scratch.split_slots_mut(rows, lr, 1)?;
            let (mut x_q, mut x_s) = slots.remove(0);
            let down_in = scratch.hc_down.slice(..rows * lr);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_logits, inj_w) = if hc.block_inject.is_some() {
                (Some(&scratch.hc_inj_logits), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            if inv_rms_ready {
                let hyper_in = scratch.hyper.slice(..rows * hc_h);
                return ops.hc_up_mix_prefill_mxfp8(
                    stream,
                    &down_in,
                    inj_logits,
                    &mut x_q,
                    &mut x_s,
                    inj_w,
                    &up_fp8.q,
                    &up_fp8.scale,
                    &hyper_in,
                    Some(&hc.hc_norm),
                    Some(&scratch.hc_inv_rms),
                    &mut mixed,
                    rows,
                );
            }
            return ops.hc_up_mix_prefill_mxfp8(
                stream,
                &down_in,
                inj_logits,
                &mut x_q,
                &mut x_s,
                inj_w,
                &up_fp8.q,
                &up_fp8.scale,
                &hn,
                None,
                None,
                &mut mixed,
                rows,
            );
        }

        if !did_silu_div {
            if hc.block_inject.is_some() {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    Some(&scratch.hc_inj_logits),
                    Some(&mut scratch.hc_inj_w),
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    None,
                    None,
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            }
        }

        // Sub-chunk `input_mix_up` + `hc_mix` at 2048 rows when prefilling 4096-row chunks so
        // `hc_up` (32 MiB) + `hyper_normed` (32 MiB) stay inside Blackwell's 96 MiB L2 instead
        // of spilling 128 MiB to DRAM, while `input_mix_down` keeps full-chunk grid width.
        let hc_sub = if rows > HIGH_HEADROOM_QWEN4_CHUNK {
            HIGH_HEADROOM_QWEN4_CHUNK
        } else {
            rows
        };
        for r0 in (0..rows).step_by(hc_sub) {
            let sub = (rows - r0).min(hc_sub);
            {
                let down_in = scratch.hc_down.slice(r0 * lr..(r0 + sub) * lr);
                let mut up_out = scratch.hc_up.slice_mut(..sub * hc_h);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&hc.input_mix_up, &down_in, &mut up_out)],
                    sub,
                    fp8_scratch,
                )?;
            }
            if inv_rms_ready {
                ops.hc_mix_from_hyper(
                    stream,
                    &scratch.hc_up.slice(..sub * hc_h),
                    &scratch.hyper.slice(r0 * hc_h..(r0 + sub) * hc_h),
                    &hc.hc_norm,
                    &scratch
                        .hc_inv_rms
                        .slice(r0 * cfg.hc_count..(r0 + sub) * cfg.hc_count),
                    &mut scratch.mixed.slice_mut(r0 * h..(r0 + sub) * h),
                    sub,
                    h,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_mix(
                    stream,
                    &scratch.hc_up.slice(..sub * hc_h),
                    &scratch.hyper_normed.slice(r0 * hc_h..(r0 + sub) * hc_h),
                    &mut scratch.mixed.slice_mut(r0 * h..(r0 + sub) * h),
                    sub,
                    h,
                    cfg.hc_count,
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper forwarding shared linear/ops/fp8 scratch"
    )]
    pub(super) fn run_hc(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
    ) -> anyhow::Result<()> {
        Self::run_hc_inner(
            linear,
            ops,
            fp8_scratch,
            stream,
            cfg,
            hc,
            scratch,
            rows,
            false,
        )
    }

    /// Read-only target verify forward pass over `rows` (`2..=MAX_QWEN4_VERIFY`) tokens:
    /// leaves live GDN/PLE/QSA-tail states untouched, saves per-token snapshots into `verify.*_hist`,
    /// saves pre-mixer 4-stream hidden states to `mtp.verify_hyper` (when MTP is loaded), records
    /// mean-pooled layer taps into `dflash2.verify_taps` (when DFlash 2 is attached), and computes
    /// logits + argmax for every verify row.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass verify layer sequence keeps CUDA graph capture order explicit"
    )]
    pub(super) fn forward_verify(
        &mut self,
        rows: usize,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());
        let verify = self
            .verify
            .as_mut()
            .context("verify runtime required for verify")?;

        self.ops.embed_repeat(
            &self.stream,
            self.embed_vram
                .as_ref()
                .unwrap_or_else(|| self.weights.embed.slice()),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut hyper_normed_ready = false;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = if rows == 1 { 1.0 } else { 0.8 };
        let dense_is_fp8 = self
            .weights
            .layers
            .first()
            .is_some_and(|lw| match &lw.attn {
                Qwen4AttnWeights::Linear(g) => g.out_proj.is_fp8(),
                Qwen4AttnWeights::Full(q) => q.o_proj.is_fp8(),
            });
        let attn_prefetch_rate: f32 = if rows == 1 && dense_is_fp8 {
            1.35
        } else {
            prefetch_rate
        };
        let enable_prefetch = !crate::gpu::is_sm89_mode() && (1..=MAX_QWEN4_VERIFY).contains(&rows);
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            if let (Some(ple_w), Some(ple_s), Some(ple_hist)) =
                (&lw.ple, &self.ple_states[l], &mut verify.ple_conv_hist)
            {
                run_ple_gather_readonly(
                    &self.ops,
                    &self.stream,
                    &ple_w.ngram_table,
                    self.ple_stage.as_ref(),
                    &self.scratch.token_ids.slice(..rows),
                    &ple_s.token_hist,
                    &ple_w.layer_multipliers,
                    &ple_w.head_vocab_sizes,
                    &ple_w.head_offsets,
                    &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                    Some(&verify.branch_parent_dev),
                    rows,
                    cfg.heads_per_ngram,
                    cfg.ple_head_dim(),
                    eos_i64,
                )?;
                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add_verify(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &ple_s.conv,
                    ple_hist,
                    Some(&verify.branch_parent_dev),
                    rows,
                    hc_h,
                )?;
                hyper_normed_ready = false;
            }

            Self::run_hc_inner(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
            )?;
            if l > 0
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                && let Some(tap_idx) = dflash2.tap_index(l - 1)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.verify_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }

            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            }
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if !gdn_ab_forked {
                                self.linear.gemm_bf16(
                                    &self.stream,
                                    &mut [
                                        Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                        Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                    ],
                                    rows,
                                )?;
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    self.ops.gdn_conv1d_silu_verify(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * conv_dim),
                        &gdn.conv1d,
                        &st.conv,
                        &mut verify.gdn_conv_hist[gdn_idx],
                        &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                        Some(&verify.branch_parent_dev),
                        rows,
                        conv_dim,
                    )?;
                    if gdn_ab_forked {
                        self.stream.wait(&self.join_event)?;
                    }
                    st.recurrent.verify_record(
                        &self.ops,
                        &self.stream,
                        &self.scratch.conv_qkv.slice(..rows * conv_dim),
                        &self.scratch.b_in.slice(..rows * nv),
                        &self.scratch.a_in.slice(..rows * nv),
                        &gdn.a_log,
                        &gdn.dt_bias,
                        &mut verify.gdn_rec_k[gdn_idx],
                        &mut verify.gdn_rec_v[gdn_idx],
                        &mut verify.gdn_rec_db[gdn_idx],
                        &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                        Some(&verify.branch_parent_dev),
                        rows,
                        cfg.linear_num_key_heads,
                        nv,
                    )?;
                    gdn_idx += 1;

                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    {
                        let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].linear_attn_out_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let qsa_forked = (1..=MAX_QWEN4_VERIFY).contains(&rows);
                    let fork_idx_proj = qsa_forked
                        && h == 2048
                        && qsa.q_proj.is_nvfp4()
                        && qsa.idx_qk_proj.is_fp8();
                    if fork_idx_proj {
                        if let Qwen4DenseMatrix::Fp8(idx_f) = &qsa.idx_qk_proj {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            let seg = [(
                                idx_f.q.device_ptr(&self.aux_stream).0,
                                idx_f.scale.device_ptr(&self.aux_stream).0,
                                iq_out.device_ptr_mut(&self.aux_stream).0,
                                idx_dim,
                            )];
                            self.ops.linear_fp8_warp_rows(
                                &self.aux_stream,
                                &seg,
                                x.device_ptr(&self.aux_stream).0,
                                rows,
                                h,
                            )?;
                        }
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        self.ops.qsa_indexer_verify(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &st.idx_tail,
                            &mut verify.qsa_idx_tail_hist[qsa_idx],
                            k_comp_ptr,
                            idx_fp8,
                            Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &self.scratch.pos_dev,
                            Some(&verify.branch_parent_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                        )?;
                        self.join_event.record(&self.aux_stream)?;
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if let Some(lora) = self.lora.as_mut() {
                            let ll = &lora.layers[l];
                            if let Some(pair) = ll.q_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.qkv,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.k_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.k_proj,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.v_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.v_proj,
                                    rows,
                                )?;
                            }
                        }
                        if enable_prefetch {
                            prefetch_dense_list(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                    } else {
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if let Some(lora) = self.lora.as_mut() {
                            let ll = &lora.layers[l];
                            if let Some(pair) = ll.q_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.qkv,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.k_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.k_proj,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.v_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.v_proj,
                                    rows,
                                )?;
                            }
                        }

                        if enable_prefetch {
                            prefetch_dense_list(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        if qsa_forked {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                            let idx_fp8 = st.k_comp_cache.is_fp8();
                            self.ops.qsa_indexer_verify(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.q_idx,
                                &st.idx_tail,
                                &mut verify.qsa_idx_tail_hist[qsa_idx],
                                k_comp_ptr,
                                idx_fp8,
                                Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &self.scratch.pos_dev,
                                Some(&verify.branch_parent_dev),
                                rows,
                                group_budget,
                                self.scratch.max_groups,
                                eps,
                                rope_theta,
                                run_select,
                            )?;
                            self.join_event.record(&self.aux_stream)?;
                        }
                    }
                    st.kv.prep_kv(
                        &self.ops,
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        Some(&verify.branch_parent_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                    // In dense QSA verify (`!run_select`), attention does not read `selected_groups`
                    // or `k_comp_cache`, so defer joining `aux_stream` until after `o_proj` (before
                    // MoE reuses `aux_stream`), hiding `qsa_indexer_update_k_verify` completely.
                    let defer_qsa_join = qsa_forked && !run_select;
                    if qsa_forked && !defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    } else if !qsa_forked {
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        self.ops.qsa_indexer_verify(
                            &self.stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &st.idx_tail,
                            &mut verify.qsa_idx_tail_hist[qsa_idx],
                            k_comp_ptr,
                            idx_fp8,
                            Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &self.scratch.pos_dev,
                            Some(&verify.branch_parent_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                        )?;
                    }
                    qsa_idx += 1;

                    st.kv.attention(
                        &self.ops,
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &self.scratch.selected_groups,
                        self.scratch.qsa_host_stage.as_mut(),
                        self.scratch.qsa_split.as_mut(),
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        Some(&verify.branch_parent_dev),
                        None,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                        !run_select,
                    )?;
                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].o_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                    if defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            self.ops.hc_inject_rms_norm_1p(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                &lw.mlp_hc.hc_norm,
                &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                rows,
                h,
                cfg.hc_count,
                eps,
            )?;

            Self::run_hc_inner(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
            )?;
            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    if rows == 1 {
                        match &next_lw.attn {
                            Qwen4AttnWeights::Linear(g) => {
                                if g.in_proj_qkv.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                            &g.in_proj_z,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                            Qwen4AttnWeights::Full(q) => {
                                if q.q_proj.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                            &q.k_proj,
                                            &q.v_proj,
                                            &q.idx_qk_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                        }
                    } else {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &next_lw.attn_hc.input_mix_down,
                                &next_lw.attn_hc.input_mix_up,
                            ],
                            Pace::Rate(prefetch_rate * 0.75),
                        )?;
                    }
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=MAX_QWEN4_VERIFY).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            let has_shared_gu_lora = self
                .lora
                .as_ref()
                .is_some_and(|la| la.layers[l].has_shared_gate_or_up());
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Fp8(sg_f),
                        Qwen4DenseMatrix::Fp8(su_f),
                        Qwen4DenseMatrix::Fp8(sd_f),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent FP8 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` so it executes concurrently with `router_proj` + `moe_router`
                    // + routed `experts_gate_up` (+ `experts_down_dedup` in T=8).
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Nvfp4(sg_n),
                        Qwen4DenseMatrix::Nvfp4(su_n),
                        Qwen4DenseMatrix::Nvfp4(sd_n),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent NVFP4 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` concurrently with `router_proj` + `moe_router` + routed experts.
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else {
                    if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;
                    if !has_shared_gu_lora
                        && let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                            (&moe.shared_gate_proj, &moe.shared_up_proj)
                        && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                        && h == 2048
                    {
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                            rows,
                            s_inter,
                        )?;
                        fused_shared_swiglu = true;
                    } else {
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                                DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                if let Some(lora) = self.lora.as_mut() {
                    let ll = &lora.layers[l];
                    if let Some(pair) = ll.shared_gate_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_gate_proj,
                            rows,
                        )?;
                    }
                    if let Some(pair) = ll.shared_up_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_up_proj,
                            rows,
                        )?;
                    }
                }
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(lora) = self.lora.as_mut()
                && let Some(pair) = lora.layers[l].shared_down_proj.as_ref()
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                Self::apply_lora_pair(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    &mut lora.scratch,
                    pair,
                    &self.scratch.shared_act,
                    &mut self.scratch.shared_out,
                    rows,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    true,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            let next_norm = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc.hc_norm)
                } else {
                    None
                }
            } else {
                Some(&self.weights.final_hc.hc_norm)
            };
            if let Some(norm_w) = next_norm {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    norm_w,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
            }

            if self.dflash2_slot0_valid
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostLayerHcMean
                && let Some(tap_idx) = dflash2.tap_index(l)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.hc_mean_tap(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &mut dflash2.verify_taps,
                    rows,
                    h,
                    cfg.hc_count,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        // Save pre-mixer 4-stream hidden states for MTP sync after acceptance.
        if let Some(mtp) = &mut self.mtp {
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut mtp.verify_hyper.slice_mut(..rows * hc_h),
            )?;
        }

        // Final HC mixer + batched `lm_head` + batched argmax for all `rows`.
        Self::run_hc_inner(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &self.weights.final_hc,
            &mut self.scratch,
            rows,
            hyper_normed_ready,
        )?;
        if self.dflash2_slot0_valid
            && let Some(dflash2) = &mut self.dflash2
            && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
            && let Some(tap_idx) = dflash2.tap_index(cfg.num_hidden_layers - 1)
        {
            let num_taps = dflash2.weights.target_layer_ids.len();
            self.ops.copy_tap(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &mut dflash2.verify_taps,
                rows,
                h,
                num_taps,
                tap_idx,
            )?;
        }
        let did_fused = if fused_argmax {
            let hidden_all = self.scratch.mixed.slice(..rows * h);
            let mut preds = verify.verify_preds.slice_mut(..rows);
            self.linear.lm_head_argmax(
                &self.stream,
                &self.ops,
                &self.weights.lm_head,
                &hidden_all,
                &mut self.scratch.argmax_vals,
                &mut self.scratch.argmax_idxs,
                &mut preds,
                rows,
            )?
        } else {
            false
        };
        if !did_fused {
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = verify.verify_logits.slice_mut(..rows * cfg.vocab_size);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &hidden_all,
                        &mut logits_all,
                    )],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            if fused_argmax {
                self.ops.argmax_bf16_rows(
                    &self.stream,
                    &verify.verify_logits.slice(..rows * cfg.vocab_size),
                    &mut verify.verify_preds.slice_mut(..rows),
                    rows,
                    cfg.vocab_size,
                )?;
            } else {
                self.sample.run_bf16(
                    &self.stream,
                    &verify.verify_logits.slice(..rows * cfg.vocab_size),
                    cfg.vocab_size,
                    cfg.vocab_size,
                    0.0,
                    &mut self.sample_bufs,
                    &mut verify.verify_sample_out.slice_mut(..rows),
                )?;
            }
        }
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }
        Ok(())
    }

    pub(super) fn forward_chunk(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        self.forward_chunk_mm(rows, compute_logits, run_select, fused_argmax, &[], None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass layer sequence keeps CUDA graph capture order explicit"
    )]
    pub(super) fn forward_chunk_mm(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        fused_argmax: bool,
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());

        // Overlap host-mapped PLE gather on `aux_stream` during layer 0 in prefill
        // (`rows > MAX_QWEN4_VERIFY`), hiding PCIe gather latency completely behind layer 0
        // (`aux_stream` is unused for `rows > MAX_QWEN4_VERIFY`).
        let mut ple_forked_layer: Option<usize> = None;
        if rows > MAX_QWEN4_VERIFY && !self.has_mmap_ple() {
            for l in 1..cfg.num_hidden_layers {
                if let (Some(ple_w), Some(ple_s)) =
                    (&self.weights.layers[l].ple, &mut self.ple_states[l])
                {
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    run_ple_gather(
                        &self.ops,
                        &self.aux_stream,
                        &ple_w.ngram_table,
                        self.ple_stage.as_ref(),
                        &self.scratch.token_ids.slice(..rows),
                        &mut ple_s.token_hist,
                        &ple_w.layer_multipliers,
                        &ple_w.head_vocab_sizes,
                        &ple_w.head_offsets,
                        &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                        rows,
                        cfg.heads_per_ngram,
                        cfg.ple_head_dim(),
                        eos_i64,
                    )?;
                    self.join_event.record(&self.aux_stream)?;
                    ple_forked_layer = Some(l);
                    break;
                }
            }
        }

        // 1. Token embedding + 4-stream expansion into `scratch.hyper` (+ optional visual scatter).
        self.ops.embed_repeat(
            &self.stream,
            self.embed_vram
                .as_ref()
                .unwrap_or_else(|| self.weights.embed.slice()),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;
        for &(dst_row, ref emb, count) in visuals {
            self.ops.scatter_hyper(
                &self.stream,
                emb,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                dst_row,
                count,
                h,
                cfg.hc_count,
            )?;
        }

        // 2. 40 decoder layers.
        let mut hyper_normed_ready = false;
        let mut hyper_prequant_ready = false;
        let mut hyper_inj_ready = false;
        let mut hyper_inv_rms_ready = false;
        let fuse_hc_prefill = rows > 32 && h == 2048 && cfg.hc_count == 4;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = if rows == 1 { 1.0 } else { 0.8 };
        let dense_is_fp8 = self
            .weights
            .layers
            .first()
            .is_some_and(|lw| match &lw.attn {
                Qwen4AttnWeights::Linear(g) => g.out_proj.is_fp8(),
                Qwen4AttnWeights::Full(q) => q.o_proj.is_fp8(),
            });
        let attn_prefetch_rate: f32 = if rows == 1 && dense_is_fp8 {
            1.35
        } else {
            prefetch_rate
        };
        let enable_prefetch = !crate::gpu::is_sm89_mode() && (1..=8).contains(&rows);
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            // Optional PLE layer (layer 1).
            if let (Some(ple_w), Some(ple_s)) = (&lw.ple, &mut self.ple_states[l]) {
                if ple_forked_layer == Some(l) {
                    self.stream.wait(&self.join_event)?;
                    ple_forked_layer = None;
                } else {
                    let active_stage = if self.ple_stage_slot == 0 {
                        self.ple_stage.as_ref()
                    } else {
                        self.ple_stage_alt.as_ref()
                    };
                    run_ple_gather(
                        &self.ops,
                        &self.stream,
                        &ple_w.ngram_table,
                        active_stage,
                        &self.scratch.token_ids.slice(..rows),
                        &mut ple_s.token_hist,
                        &ple_w.layer_multipliers,
                        &ple_w.head_vocab_sizes,
                        &ple_w.head_offsets,
                        &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                        rows,
                        cfg.heads_per_ngram,
                        cfg.ple_head_dim(),
                        eos_i64,
                    )?;
                    if active_stage.is_some() && rows > MAX_QWEN4_VERIFY {
                        self.ple_stage_done[self.ple_stage_slot].record(&self.stream)?;
                    }
                }

                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }

                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &mut ple_s.conv,
                    rows,
                    hc_h,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            // Attention Hyper-Connection pre-mix.
            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
                hyper_prequant_ready,
                hyper_inj_ready,
                hyper_inv_rms_ready,
            )?;
            if l > 0
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                && let Some(tap_idx) = dflash2.tap_index(l - 1)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }

            // Attention block: Gated DeltaNet or Qwen Sparse Attention.
            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let use_fused_gdn = rows == 1
                        && cfg.linear_key_head_dim == 128
                        && cfg.linear_value_head_dim == 128
                        && matches!(
                            st.recurrent,
                            GdnRecurrentBuf::U16 { .. } | GdnRecurrentBuf::Fp8(_)
                        );
                    let fuse_gdn_ba = use_fused_gdn
                        && h == 2048
                        && (gdn.in_proj_qkv.as_bf16().is_none()
                            || gdn.in_proj_z.as_bf16().is_none());
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            if !fuse_gdn_ba && (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            }
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if !fuse_gdn_ba && !gdn_ab_forked {
                                if !use_fused_gdn
                                    && rows > MAX_QWEN4_VERIFY
                                    && ple_forked_layer.is_none()
                                {
                                    // Overlap BF16 `in_proj_b/a` on `aux_stream` with `gdn_conv1d_silu`
                                    // on the main stream; joined before `gdn_chunk64_wy`.
                                    self.fork_event.record(&self.stream)?;
                                    self.aux_stream.wait(&self.fork_event)?;
                                    self.linear.gemm_bf16(
                                        &self.aux_stream,
                                        &mut [
                                            Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                            Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                        ],
                                        rows,
                                    )?;
                                    self.join_event.record(&self.aux_stream)?;
                                    gdn_ab_forked = true;
                                } else {
                                    self.linear.gemm_bf16(
                                        &self.stream,
                                        &mut [
                                            Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                            Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                        ],
                                        rows,
                                    )?;
                                }
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list_with_extra(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    if use_fused_gdn {
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        let x_mixed_slice = self.scratch.mixed.slice(..h);
                        let fused_ba =
                            fuse_gdn_ba.then_some((&x_mixed_slice, &gdn.in_proj_b, &gdn.in_proj_a));
                        match &mut st.recurrent {
                            GdnRecurrentBuf::U16 {
                                buf: state_u16,
                                is_bf16,
                            } => {
                                self.ops.gdn_fused_step_u16(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..conv_dim),
                                    &gdn.conv1d,
                                    &mut st.conv,
                                    &self.scratch.b_in.slice(..nv),
                                    &self.scratch.a_in.slice(..nv),
                                    fused_ba,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &self.scratch.z_or_q.slice(..v_dim),
                                    &gdn.norm,
                                    state_u16,
                                    &mut self.scratch.core_or_gate.slice_mut(..v_dim),
                                    &mut self.scratch.normed_or_attn.slice_mut(..v_dim),
                                    &mut self.scratch.gdn_qk_done,
                                    &mut self.scratch.gdn_head_done,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    eps,
                                    cfg.linear_gate_is_sigmoid(),
                                    *is_bf16,
                                )?;
                            }
                            GdnRecurrentBuf::Fp8(state_fp8) => {
                                self.ops.gdn_fused_step_fp8(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..conv_dim),
                                    &gdn.conv1d,
                                    &mut st.conv,
                                    &self.scratch.b_in.slice(..nv),
                                    &self.scratch.a_in.slice(..nv),
                                    fused_ba,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &self.scratch.z_or_q.slice(..v_dim),
                                    &gdn.norm,
                                    state_fp8,
                                    &mut self.scratch.core_or_gate.slice_mut(..v_dim),
                                    &mut self.scratch.normed_or_attn.slice_mut(..v_dim),
                                    &mut self.scratch.gdn_qk_done,
                                    &mut self.scratch.gdn_head_done,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    eps,
                                    cfg.linear_gate_is_sigmoid(),
                                )?;
                            }
                            GdnRecurrentBuf::F32(_) => unreachable!("checked by matches!"),
                        }
                        let x_out = self.scratch.normed_or_attn.slice(..v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            1,
                            &mut self.fp8_scratch,
                        )?;
                    } else {
                        // Sub-chunk `conv1d + gdn_chunk64` at 2048 rows when prefilling 4096-row
                        // chunks so `conv_qkv` (32 MiB) and GDN chunk intermediates (~48 MiB)
                        // remain L2-resident; `2048 % 64 == 0` preserves exact chunk-64 boundaries
                        // and sequential `conv`/`recurrent` state carry.
                        let gdn_sub = if rows > HIGH_HEADROOM_QWEN4_CHUNK {
                            HIGH_HEADROOM_QWEN4_CHUNK
                        } else {
                            rows
                        };
                        let mut waited_ab = false;
                        for r0 in (0..rows).step_by(gdn_sub) {
                            let sub = (rows - r0).min(gdn_sub);
                            self.ops.gdn_conv1d_silu(
                                &self.stream,
                                &self.scratch.qkv.slice(r0 * conv_dim..(r0 + sub) * conv_dim),
                                &gdn.conv1d,
                                &mut st.conv,
                                &mut self.scratch.conv_qkv.slice_mut(..sub * conv_dim),
                                sub,
                                conv_dim,
                            )?;
                            if gdn_ab_forked && !waited_ab {
                                self.stream.wait(&self.join_event)?;
                                waited_ab = true;
                            }
                            if sub >= 64 {
                                st.recurrent.prefill_chunk64(
                                    &self.ops,
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..sub * conv_dim),
                                    &self.scratch.b_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &self.scratch.a_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &mut self
                                        .scratch
                                        .core_or_gate
                                        .slice_mut(r0 * v_dim..(r0 + sub) * v_dim),
                                    &mut self.scratch.gdn_chunk,
                                    sub,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            } else {
                                st.recurrent.recurrence(
                                    &self.ops,
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..sub * conv_dim),
                                    &self.scratch.b_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &self.scratch.a_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &mut self
                                        .scratch
                                        .core_or_gate
                                        .slice_mut(r0 * v_dim..(r0 + sub) * v_dim),
                                    sub,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            }
                        }
                        let has_gdn_out_lora = self
                            .lora
                            .as_ref()
                            .is_some_and(|la| la.layers[l].has_gdn_out());
                        if !crate::gpu::is_sm89_mode()
                            && !has_gdn_out_lora
                            && rows > 32
                            && self.linear.supports_mxfp8_prequant()
                            && gdn.out_proj.is_fp8()
                        {
                            let mut slots = self.fp8_scratch.split_slots_mut(rows, v_dim, 1)?;
                            let (xq, xs) = &mut slots[0];
                            self.ops.rms_norm_gated_mxfp8(
                                &self.stream,
                                &self.scratch.core_or_gate.slice(..rows * v_dim),
                                &self.scratch.z_or_q.slice(..rows * v_dim),
                                &gdn.norm,
                                xq,
                                xs,
                                rows * nv,
                                eps,
                                cfg.linear_gate_is_sigmoid(),
                            )?;
                            drop(slots);
                            let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                            self.linear.run_quantized(
                                &self.stream,
                                &gdn.out_proj,
                                &mut out_b,
                                rows,
                                &self.fp8_scratch,
                            )?;
                        } else {
                            self.ops.rms_norm_gated(
                                &self.stream,
                                &self.scratch.core_or_gate.slice(..rows * v_dim),
                                &self.scratch.z_or_q.slice(..rows * v_dim),
                                &gdn.norm,
                                &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                                rows * nv,
                                eps,
                                cfg.linear_gate_is_sigmoid(),
                            )?;
                            {
                                let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                                let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                                self.linear.run(
                                    &self.stream,
                                    &self.ops,
                                    &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                                    rows,
                                    &mut self.fp8_scratch,
                                )?;
                            }
                        }
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].linear_attn_out_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let score_groups = if rows > 8 {
                        ((self.pos + rows) / 4).clamp(1, self.scratch.max_groups)
                    } else {
                        self.scratch.max_groups
                    };
                    let fork_idx_proj = (1..=8).contains(&rows)
                        && h == 2048
                        && qsa.q_proj.is_nvfp4()
                        && qsa.idx_qk_proj.is_fp8();
                    let mut defer_qsa_join = false;
                    if fork_idx_proj {
                        if let Qwen4DenseMatrix::Fp8(idx_f) = &qsa.idx_qk_proj {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            let seg = [(
                                idx_f.q.device_ptr(&self.aux_stream).0,
                                idx_f.scale.device_ptr(&self.aux_stream).0,
                                iq_out.device_ptr_mut(&self.aux_stream).0,
                                idx_dim,
                            )];
                            self.ops.linear_fp8_warp_rows(
                                &self.aux_stream,
                                &seg,
                                x.device_ptr(&self.aux_stream).0,
                                rows,
                                h,
                            )?;
                        }
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        if run_select {
                            self.ops.qsa_indexer_mrope_raw(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.q_idx,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &self.scratch.pos_dev,
                                mrope,
                                rows,
                                group_budget,
                                score_groups,
                                eps,
                                rope_theta,
                                true,
                            )?;
                        } else {
                            self.ops.qsa_indexer_update_k_only_mrope_raw(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_k_norm,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &self.scratch.pos_dev,
                                mrope,
                                rows,
                                eps,
                                rope_theta,
                            )?;
                            defer_qsa_join = true;
                        }
                        self.join_event.record(&self.aux_stream)?;
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if let Some(lora) = self.lora.as_mut() {
                            let ll = &lora.layers[l];
                            if let Some(pair) = ll.q_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.qkv,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.k_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.k_proj,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.v_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.v_proj,
                                    rows,
                                )?;
                            }
                        }
                        if enable_prefetch {
                            prefetch_dense_list_with_extra(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        st.kv.prep_kv_mrope(
                            &self.ops,
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * q_dim * 2),
                            &self.scratch.k_proj.slice(..rows * kv_dim),
                            &self.scratch.v_proj.slice(..rows * kv_dim),
                            &qsa.q_norm,
                            &qsa.k_norm,
                            &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                            &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                            &self.scratch.pos_dev,
                            None,
                            mrope,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            eps,
                            rope_theta,
                        )?;
                        if !defer_qsa_join {
                            self.stream.wait(&self.join_event)?;
                        }
                    } else {
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if let Some(lora) = self.lora.as_mut() {
                            let ll = &lora.layers[l];
                            if let Some(pair) = ll.q_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.qkv,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.k_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.k_proj,
                                    rows,
                                )?;
                            }
                            if let Some(pair) = ll.v_proj.as_ref() {
                                Self::apply_lora_pair(
                                    &self.stream,
                                    &self.linear,
                                    &self.ops,
                                    &mut lora.scratch,
                                    pair,
                                    &self.scratch.mixed,
                                    &mut self.scratch.v_proj,
                                    rows,
                                )?;
                            }
                        }

                        if enable_prefetch {
                            prefetch_dense_list_with_extra(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        let fused_prep_idx =
                            !run_select && (1..=8).contains(&rows) && mrope.is_none();
                        if fused_prep_idx
                            && let QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s } = &mut st.kv
                        {
                            let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                            let idx_fp8 = st.k_comp_cache.is_fp8();
                            self.ops.qsa_prep_kv_idx_k_fp8_raw(
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                k_q,
                                k_s,
                                v_q,
                                v_s,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &self.scratch.pos_dev,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                        } else {
                            let qsa_forked = (1..=8).contains(&rows);
                            if qsa_forked {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                let k_comp_ptr =
                                    st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                if run_select {
                                    self.ops.qsa_indexer_mrope_raw(
                                        &self.aux_stream,
                                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                                        &qsa.idx_q_norm,
                                        &qsa.idx_k_norm,
                                        &mut self.scratch.q_idx,
                                        &mut st.idx_tail,
                                        k_comp_ptr,
                                        idx_fp8,
                                        &mut self.scratch.selected_groups,
                                        &mut self.scratch.idx_scores,
                                        &self.scratch.pos_dev,
                                        mrope,
                                        rows,
                                        group_budget,
                                        score_groups,
                                        eps,
                                        rope_theta,
                                        true,
                                    )?;
                                } else {
                                    self.ops.qsa_indexer_update_k_only_mrope_raw(
                                        &self.aux_stream,
                                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                                        &qsa.idx_k_norm,
                                        &mut st.idx_tail,
                                        k_comp_ptr,
                                        idx_fp8,
                                        &self.scratch.pos_dev,
                                        mrope,
                                        rows,
                                        eps,
                                        rope_theta,
                                    )?;
                                    defer_qsa_join = true;
                                }
                                self.join_event.record(&self.aux_stream)?;
                            }
                            st.kv.prep_kv_mrope(
                                &self.ops,
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                &self.scratch.pos_dev,
                                None,
                                mrope,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                            if qsa_forked && !defer_qsa_join {
                                self.stream.wait(&self.join_event)?;
                            } else if !qsa_forked && run_select {
                                let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                self.ops.qsa_indexer_mrope_raw(
                                    &self.stream,
                                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                                    &qsa.idx_q_norm,
                                    &qsa.idx_k_norm,
                                    &mut self.scratch.q_idx,
                                    &mut st.idx_tail,
                                    k_comp_ptr,
                                    idx_fp8,
                                    &mut self.scratch.selected_groups,
                                    &mut self.scratch.idx_scores,
                                    &self.scratch.pos_dev,
                                    mrope,
                                    rows,
                                    group_budget,
                                    score_groups,
                                    eps,
                                    rope_theta,
                                    true,
                                )?;
                            } else if !qsa_forked {
                                let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                self.ops.qsa_indexer_update_k_only_mrope_raw(
                                    &self.stream,
                                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                                    &qsa.idx_k_norm,
                                    &mut st.idx_tail,
                                    k_comp_ptr,
                                    idx_fp8,
                                    &self.scratch.pos_dev,
                                    mrope,
                                    rows,
                                    eps,
                                    rope_theta,
                                )?;
                            }
                        }
                    }
                    st.kv.attention(
                        &self.ops,
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &self.scratch.selected_groups,
                        self.scratch.qsa_host_stage.as_mut(),
                        self.scratch.qsa_split.as_mut(),
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        None,
                        (rows > 8).then_some(self.pos),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                        !run_select,
                    )?;
                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if let Some(lora) = self.lora.as_mut()
                        && let Some(pair) = lora.layers[l].o_proj.as_ref()
                    {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.normed_or_attn,
                            &mut self.scratch.block_out,
                            rows,
                        )?;
                    }
                    if defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            // Fused Attention Hyper-Connection residual injection + MLP HC RMSNorm
            // (+ MXFP8 quant + block_inject in prefill when `rows > 32`).
            let (mlp_prequant, mlp_inj_ready, mlp_inv_rms_ready) = if fuse_hc_prefill {
                let want_quant =
                    self.linear.supports_mxfp8_prequant() && lw.mlp_hc.input_mix_down.is_fp8();
                let skip_hn = !crate::gpu::is_sm89_mode()
                    && want_quant
                    && rows > 64
                    && lw.mlp_hc.block_inject.is_some();
                if want_quant {
                    let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                    let (xq, xs) = &mut slots[0];
                    let inj = lw
                        .mlp_hc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        (!skip_hn).then_some(&mut hn_slice),
                        skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                        Some((xq, xs)),
                        inj,
                        rows,
                        eps,
                    )?;
                    (true, lw.mlp_hc.block_inject.is_some(), skip_hn)
                } else {
                    let inj = lw
                        .mlp_hc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        Some(&mut hn_slice),
                        None,
                        None,
                        inj,
                        rows,
                        eps,
                    )?;
                    (false, lw.mlp_hc.block_inject.is_some(), false)
                }
            } else {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    &lw.mlp_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                (false, false, false)
            };

            // MLP Hyper-Connection pre-mix (norm already computed above).
            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
                mlp_prequant,
                mlp_inj_ready,
                mlp_inv_rms_ready,
            )?;
            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    if rows == 1 {
                        match &next_lw.attn {
                            Qwen4AttnWeights::Linear(g) => {
                                if g.in_proj_qkv.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                            &g.in_proj_z,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                            Qwen4AttnWeights::Full(q) => {
                                if q.q_proj.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                            &q.k_proj,
                                            &q.v_proj,
                                            &q.idx_qk_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                        }
                    } else {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &next_lw.attn_hc.input_mix_down,
                                &next_lw.attn_hc.input_mix_up,
                            ],
                            Pace::Rate(prefetch_rate * 0.75),
                        )?;
                    }
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            // MoE: router + shared expert + NVFP4 routed experts.
            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=MAX_QWEN4_VERIFY).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            let has_shared_gu_lora = self
                .lora
                .as_ref()
                .is_some_and(|la| la.layers[l].has_shared_gate_or_up());
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Fp8(sg_f),
                        Qwen4DenseMatrix::Fp8(su_f),
                        Qwen4DenseMatrix::Fp8(sd_f),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent FP8 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` so it executes concurrently with `router_proj` + `moe_router`
                    // + routed `experts_gate_up` (+ `experts_down_dedup` in T=8).
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else if !has_shared_gu_lora
                    && let (
                        Qwen4DenseMatrix::Nvfp4(sg_n),
                        Qwen4DenseMatrix::Nvfp4(su_n),
                        Qwen4DenseMatrix::Nvfp4(sd_n),
                    ) = (
                        &moe.shared_gate_proj,
                        &moe.shared_up_proj,
                        &moe.shared_down_proj,
                    )
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent NVFP4 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` concurrently with `router_proj` + `moe_router` + routed experts.
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else {
                    if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;
                    if !has_shared_gu_lora
                        && let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                            (&moe.shared_gate_proj, &moe.shared_up_proj)
                        && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                        && h == 2048
                    {
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                            rows,
                            s_inter,
                        )?;
                        fused_shared_swiglu = true;
                    } else if !has_shared_gu_lora
                        && rows > 32
                        && ple_forked_layer.is_none()
                        && matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                        && moe.shared_gate_proj.is_fp8()
                        && moe.shared_up_proj.is_fp8()
                        && moe.shared_down_proj.is_fp8()
                    {
                        // Overlap the entire FP8 shared-expert MLP (`gate/up + swiglu + down`)
                        // on `aux_stream` concurrently with routed NVFP4 experts on `self.stream`.
                        // Routed NVFP4 does not touch `self.fp8_scratch`; joined before
                        // `experts_combine_shared`.
                        self.fork_event.record(&self.stream)?;
                        self.aux_stream.wait(&self.fork_event)?;
                        self.linear.run(
                            &self.aux_stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                                DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                        self.ops.swiglu(
                            &self.aux_stream,
                            &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                            &self.scratch.shared_up_proj.slice(..rows * s_inter),
                            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                            rows * s_inter,
                        )?;
                        {
                            let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                            let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                            self.linear.run(
                                &self.aux_stream,
                                &self.ops,
                                &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        self.join_event.record(&self.aux_stream)?;
                        shared_forked = true;
                        fused_shared_swiglu = true;
                    } else {
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                                DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                if let Some(lora) = self.lora.as_mut() {
                    let ll = &lora.layers[l];
                    if let Some(pair) = ll.shared_gate_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_gate_proj,
                            rows,
                        )?;
                    }
                    if let Some(pair) = ll.shared_up_proj.as_ref() {
                        Self::apply_lora_pair(
                            &self.stream,
                            &self.linear,
                            &self.ops,
                            &mut lora.scratch,
                            pair,
                            &self.scratch.mixed,
                            &mut self.scratch.shared_up_proj,
                            rows,
                        )?;
                    }
                }
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(lora) = self.lora.as_mut()
                && let Some(pair) = lora.layers[l].shared_down_proj.as_ref()
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                Self::apply_lora_pair(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    &mut lora.scratch,
                    pair,
                    &self.scratch.shared_act,
                    &mut self.scratch.shared_out,
                    rows,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    false,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            // MLP Hyper-Connection residual injection (fused with next sublayer norm + prefill
            // MXFP8 quant + block_inject when possible).
            let final_tap_needed = self.dflash2.as_ref().is_some_and(|d| {
                d.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                    && d.tap_index(cfg.num_hidden_layers - 1).is_some()
            });
            let next_hc = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                }
            } else if compute_logits && (rows == 1 || final_tap_needed) {
                Some(&self.weights.final_hc)
            } else {
                None
            };
            if let Some(nhc) = next_hc {
                if fuse_hc_prefill {
                    let want_quant =
                        self.linear.supports_mxfp8_prequant() && nhc.input_mix_down.is_fp8();
                    let skip_hn = !crate::gpu::is_sm89_mode()
                        && want_quant
                        && rows > 64
                        && nhc.block_inject.is_some();
                    let inj = nhc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    if want_quant {
                        let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                        let (xq, xs) = &mut slots[0];
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            (!skip_hn).then_some(&mut hn_slice),
                            skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                            Some((xq, xs)),
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = true;
                        hyper_inv_rms_ready = skip_hn;
                    } else {
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            Some(&mut hn_slice),
                            None,
                            None,
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = false;
                        hyper_inv_rms_ready = false;
                    }
                    hyper_inj_ready = nhc.block_inject.is_some();
                } else {
                    self.ops.hc_inject_rms_norm_1p(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &nhc.hc_norm,
                        &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                        rows,
                        h,
                        cfg.hc_count,
                        eps,
                    )?;
                    hyper_prequant_ready = false;
                    hyper_inj_ready = false;
                    hyper_inv_rms_ready = false;
                }
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            if let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostLayerHcMean
                && let Some(tap_idx) = dflash2.tap_index(l)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.hc_mean_tap(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    cfg.hc_count,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        let final_tap_idx = self.dflash2.as_ref().and_then(|d| {
            (d.weights.feature_source == Dflash2FeatureSource::PostNextHcMix)
                .then(|| d.tap_index(cfg.num_hidden_layers - 1))
                .flatten()
        });

        // 3. Final hyper-connection mixer + LM head on the last row when requested.
        let mut last_row_in_mixed0 = false;
        if compute_logits || final_tap_idx.is_some() {
            if rows > 1 && final_tap_idx.is_none() {
                // Only the final row is needed by `lm_head`: normalize `hyper[rows - 1]` into
                // `hyper_normed[0]` (leaving `scratch.hyper` untouched for post-prefill MTP sync!)
                // and run `final_hc` on 1 row instead of 4096.
                let last_hc_start = (rows - 1) * hc_h;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self
                        .scratch
                        .hyper
                        .slice(last_hc_start..last_hc_start + hc_h),
                    &self.weights.final_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..hc_h),
                    cfg.hc_count,
                    h,
                    eps,
                )?;
                Self::run_hc_inner_with_state(
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.stream,
                    cfg,
                    &self.weights.final_hc,
                    &mut self.scratch,
                    1,
                    true,
                    false,
                    false,
                    false,
                )?;
                last_row_in_mixed0 = true;
            } else {
                Self::run_hc_inner_with_state(
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.stream,
                    cfg,
                    &self.weights.final_hc,
                    &mut self.scratch,
                    rows,
                    hyper_normed_ready,
                    hyper_prequant_ready,
                    hyper_inj_ready,
                    hyper_inv_rms_ready,
                )?;
            }
            if let Some(tap_idx) = final_tap_idx
                && let Some(dflash2) = &mut self.dflash2
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        if compute_logits {
            let last_start = if last_row_in_mixed0 {
                0
            } else {
                (rows - 1) * h
            };
            let last_hidden = self.scratch.mixed.slice(last_start..last_start + h);
            let did_fused = if fused_argmax {
                self.linear.lm_head_argmax(
                    &self.stream,
                    &self.ops,
                    &self.weights.lm_head,
                    &last_hidden,
                    &mut self.scratch.argmax_vals,
                    &mut self.scratch.argmax_idxs,
                    &mut self.scratch.next_token,
                    1,
                )?
            } else {
                false
            };
            if !did_fused {
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &last_hidden,
                        &mut self.scratch.logits,
                    )],
                    1,
                    &mut self.fp8_scratch,
                )?;
                self.ops.argmax_bf16(
                    &self.stream,
                    &self.scratch.logits,
                    &mut self.scratch.next_token,
                    cfg.vocab_size,
                )?;
            }
        }

        // Advance device position counter.
        self.ops.add_i32(
            &self.stream,
            &mut self.scratch.pos_dev,
            i32::try_from(rows)?,
        )?;
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }
        Ok(())
    }
}
