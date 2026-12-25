//! Recurrent mixers (Mamba-2, Mistral-5 GDP/DSA), Dense/MoE FFNs, fused post-norm residual
//! plans, and LoRA delta dispatch on [`DecoderState<B>`].

use anyhow::{Context as _, Result, bail};
use siphon::{FfnSpec, MixerSpec, MoeActivation, RouterKind};

use super::{
    common::{GdpGeom, Mamba2Geom},
    cpu::sigmoid_bias_grouped_topk_cpu,
    driver::{BufSlice, DeviceDriver, DsaSliceArgs, GdpSliceArgs, KernelArgs, KernelId, LinearCtx},
    layer_plan::{
        KvSlotSlice, KvSlotSlices, PostFfnNormPlan, PostMixerNormPlan, plan_post_ffn_norm,
        plan_post_mixer_norm,
    },
    norm_plus_one_flag,
    unified::{DecoderState, launch_add_inplace, launch_rmsnorm},
};
use crate::{
    linear_weights::{
        DeviceBuffer, GenericFfnWeights, GenericMixerWeights, LayerKvCache, LinearWeight,
        StackedExpertWeights,
    },
    lora::LoraTargetModule,
};

impl<B: DeviceBuffer> DecoderState<B> {
    // ========================================================================
    // Mamba-2, GDP, and DSA Sequence Mixers
    // ========================================================================

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "executes Mamba-2 in_proj, per-slice conv1d/ssd_scan/gated_rmsnorm, and out_proj"
    )]
    pub(super) fn run_mamba2_mixer<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        mixer: &MixerSpec,
        eps: f32,
        n_toks: usize,
        kv_slices: &KvSlotSlices,
        allow_fuse_add: bool,
        lctx: LinearCtx,
    ) -> Result<bool> {
        let MixerSpec::Mamba2 {
            num_heads,
            head_dim,
            ssm_state_size,
            n_groups,
            conv_kernel,
            norm_group_size,
            time_step_limit,
            ..
        } = *mixer
        else {
            unreachable!("validated Mamba2 mixer");
        };
        let mg = Mamba2Geom::new(num_heads, head_dim, ssm_state_size, n_groups, conv_kernel);
        let (d_inner, conv_dim, proj_dim) = (mg.d_inner, mg.conv_dim, mg.proj_dim);
        let norm_groups = d_inner / norm_group_size;
        let rows_per_slice = kv_slices.rows_per_slice;
        let caps = driver.caps();

        let GenericMixerWeights::Mamba2(ref mw) = self.layers[local_l].mixer else {
            unreachable!("Mamba2 layer missing Mamba2 weights");
        };
        let _ = driver.linear(
            BufSlice::full(&self.normed),
            &mw.in_proj,
            BufSlice::full(&self.mamba_proj_buf),
            n_toks,
            false,
            lctx,
        )?;

        let mut unaligned_norm_rows: Vec<(usize, Vec<u8>)> = Vec::new();
        for &KvSlotSlice { slot, row_idx, .. } in kv_slices.as_slice() {
            let din_off = row_idx * d_inner * 2;
            let norm_bytes = rows_per_slice * d_inner * 2;
            let norm_aligned = caps.is_storage_offset_aligned(din_off);
            let (conv_st, conv_st_off, ssm_st, ssm_st_off) =
                self.kv.resolve_mamba2_slot(local_l, slot);

            let norm_out_slice = if norm_aligned {
                BufSlice::range(&self.mamba_norm_out, din_off, norm_bytes)
            } else {
                BufSlice::full(&self.mamba_norm_out)
            };

            let mut c_args = KernelArgs::new();
            c_args
                .buf(&self.mamba_proj_buf)
                .buf(&mw.conv1d_w)
                .buf(&mw.conv1d_b)
                .buf_at(conv_st, conv_st_off)
                .buf(&self.mamba_conv_out)
                .u32(rows_per_slice as u32)
                .u32(conv_dim as u32)
                .u32(conv_kernel as u32)
                .u32(proj_dim as u32)
                .u32((row_idx * proj_dim + d_inner) as u32)
                .u32(u32::from(mw.has_conv_bias));
            driver.launch_kernel(
                KernelId::Mamba2Conv1dSilu,
                [(conv_dim as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &c_args,
            )?;

            let mut s_args = KernelArgs::new();
            s_args
                .buf(&self.mamba_conv_out)
                .buf(&self.mamba_proj_buf)
                .buf(&mw.dt_bias)
                .buf(&mw.a_neg)
                .buf(&mw.d_skip)
                .buf_at(ssm_st, ssm_st_off)
                .buf(&self.mamba_ssm_out)
                .u32(rows_per_slice as u32)
                .u32(num_heads as u32)
                .u32(head_dim as u32)
                .u32(ssm_state_size as u32)
                .u32(n_groups as u32)
                .u32(proj_dim as u32)
                .u32((row_idx * proj_dim + d_inner + conv_dim) as u32)
                .f32(time_step_limit.0)
                .f32(time_step_limit.1);
            driver.launch_kernel(
                KernelId::Mamba2SsdScan,
                [(head_dim as u32).div_ceil(4), num_heads as u32, 1],
                [128, 1, 1],
                0,
                &s_args,
            )?;

            let mut g_args = KernelArgs::new();
            g_args
                .buf(&self.mamba_ssm_out)
                .buf(&self.mamba_proj_buf)
                .buf(&mw.norm_w)
                .slice(norm_out_slice)
                .u32(rows_per_slice as u32)
                .u32(norm_groups as u32)
                .u32(norm_group_size as u32)
                .u32(proj_dim as u32)
                .u32((row_idx * proj_dim) as u32)
                .f32(eps);
            driver.launch_kernel(
                KernelId::MambaRmsnormGatedBf16,
                [norm_groups as u32, rows_per_slice as u32, 1],
                [256, 1, 1],
                0,
                &g_args,
            )?;

            if !norm_aligned {
                let mut bytes = vec![0u8; norm_bytes];
                driver.copy_dtoh(&self.mamba_norm_out, 0, &mut bytes)?;
                unaligned_norm_rows.push((din_off, bytes));
            }
        }

        if !unaligned_norm_rows.is_empty() {
            let mut full = vec![0u8; n_toks * d_inner * 2];
            driver.copy_dtoh(&self.mamba_norm_out, 0, &mut full)?;
            for (off, bytes) in unaligned_norm_rows {
                full[off..off + bytes.len()].copy_from_slice(&bytes);
            }
            driver.copy_htod(&full, &mut self.mamba_norm_out, 0)?;
        }

        let GenericMixerWeights::Mamba2(ref mw) = self.layers[local_l].mixer else {
            unreachable!("Mamba2 layer missing Mamba2 weights");
        };
        let use_residual = allow_fuse_add
            && caps.supports_fused_nvfp4_residual_add
            && matches!(mw.out_proj, LinearWeight::Nvfp4(_));
        let dst = if use_residual {
            &self.residual
        } else {
            &self.sub_out
        };
        driver.linear(
            BufSlice::full(&self.mamba_norm_out),
            &mw.out_proj,
            BufSlice::full(dst),
            n_toks,
            use_residual,
            lctx,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "GDP mixer dispatch")]
    pub(super) fn run_gdp_mixer<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        mixer: &MixerSpec,
        eps: f32,
        n_toks: usize,
        kv_slices: &KvSlotSlices,
        lctx: LinearCtx,
    ) -> Result<()> {
        let MixerSpec::Gdp {
            n_qk_heads,
            n_v_heads,
            qk_head_dim,
            v_head_dim,
            num_householder,
            ..
        } = *mixer
        else {
            unreachable!("validated Gdp mixer");
        };
        let gg = GdpGeom::new(
            n_qk_heads,
            n_v_heads,
            qk_head_dim,
            v_head_dim,
            1,
            num_householder,
        );
        let GenericMixerWeights::Gdp(ref gw) = self.layers[local_l].mixer else {
            unreachable!("validated Gdp weights");
        };
        let _ = driver.linear(
            BufSlice::full(&self.normed),
            &gw.wqkv_gate,
            BufSlice::full(&self.gdp_qkv_buf),
            n_toks,
            false,
            lctx,
        )?;
        let _ = driver.linear(
            BufSlice::full(&self.normed),
            &gw.w_decay_beta,
            BufSlice::full(&self.gdp_db_buf),
            n_toks,
            false,
            lctx,
        )?;
        let super::driver::KvStorage::Monolithic(ref caches) = self.kv else {
            bail!("GDP mixer requires monolithic KV storage");
        };
        let LayerKvCache::GdpState {
            conv,
            ssm,
            conv_slot_bytes,
            ssm_slot_bytes,
        } = &caches[local_l]
        else {
            unreachable!("GDP layer missing GdpState");
        };
        let rows_per_slice = kv_slices.rows_per_slice;
        for &KvSlotSlice { slot, row_idx, .. } in kv_slices.as_slice() {
            driver.mistral5_gdp_slice(GdpSliceArgs {
                qkv_buf: &self.gdp_qkv_buf,
                qkv_off: row_idx * gg.qkv_stride * 2,
                db_buf: &self.gdp_db_buf,
                db_off: row_idx * gg.db_stride * 2,
                conv_w: &gw.conv_w,
                a_log: &gw.a_log,
                dt_bias: &gw.dt_bias,
                o_norm_w: &gw.o_norm_w,
                conv_state: conv,
                conv_state_off: slot * *conv_slot_bytes,
                ssm_state: ssm,
                ssm_state_off: slot * *ssm_slot_bytes,
                out_buf: &self.mixer_tmp,
                out_off: row_idx * gg.out_dim * 2,
                num_tokens: rows_per_slice as u32,
                n_v_heads: n_v_heads as u32,
                qk_head_dim: qk_head_dim as u32,
                v_head_dim: v_head_dim as u32,
                num_householder: num_householder as u32,
                conv_dim: gg.conv_dim as u32,
                qkv_stride: gg.qkv_stride as u32,
                db_stride: gg.db_stride as u32,
                eps,
            })?;
        }
        let _ = driver.linear(
            BufSlice::full(&self.mixer_tmp),
            &gw.o_proj,
            BufSlice::full(&self.sub_out),
            n_toks,
            false,
            lctx,
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches DSA QKV projections, indexer, sparse MQA attention, and output projection"
    )]
    pub(super) fn run_dsa_mixer<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        mixer: &MixerSpec,
        n_toks: usize,
        kv_slices: &KvSlotSlices,
        lctx: LinearCtx,
    ) -> Result<()> {
        let MixerSpec::SparseAttn {
            n_q,
            n_kv,
            head_dim,
            top_k,
            indexer_heads,
            indexer_head_dim,
            ..
        } = *mixer
        else {
            unreachable!("validated DSA mixer");
        };
        let h = self.spec.hidden;
        let q_w = n_q * head_dim;
        let kv_w = n_kv * head_dim;
        let qkv_stride = q_w + 2 * kv_w;
        let kw_stride = indexer_head_dim + indexer_heads;

        let GenericMixerWeights::SparseDsa(ref dw) = self.layers[local_l].mixer else {
            unreachable!("validated DSA weights");
        };
        let _ = driver.linear(
            BufSlice::full(&self.normed),
            &dw.wqkv,
            BufSlice::full(&self.gdp_qkv_buf),
            n_toks,
            false,
            lctx,
        )?;
        if let Some(ref idx_w) = dw.indexer {
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                &idx_w.wk_weights_proj,
                BufSlice::full(&self.dsa_idx_kw),
                n_toks,
                false,
                lctx,
            )?;
            driver.mistral5_layernorm(
                &self.normed,
                &idx_w.q_input_norm_w,
                &idx_w.q_input_norm_b,
                &self.dsa_idx_q_norm,
                n_toks as u32,
                h as u32,
                1e-6,
            )?;
            let _ = driver.linear(
                BufSlice::full(&self.dsa_idx_q_norm),
                &idx_w.wq_b,
                BufSlice::full(&self.dsa_idx_q),
                n_toks,
                false,
                lctx,
            )?;
        }

        let super::driver::KvStorage::Monolithic(ref caches) = self.kv else {
            bail!("DSA mixer requires monolithic KV storage");
        };
        let LayerKvCache::DsaBf16 { k, v, idx_k } = &caches[local_l] else {
            unreachable!("DSA layer missing DsaBf16 cache");
        };
        let rows_per_slice = kv_slices.rows_per_slice;
        let eff_topk = if dw.indexer.is_some() {
            top_k as u32
        } else {
            self.capacity as u32
        };
        for &KvSlotSlice {
            pos0,
            global_base,
            row_idx,
            ..
        } in kv_slices.as_slice()
        {
            let has_idx = dw.indexer.is_some() && idx_k.is_some();
            driver.mistral5_dsa_slice(DsaSliceArgs {
                qkv_buf: &self.gdp_qkv_buf,
                qkv_off: row_idx * qkv_stride * 2,
                kv_k: k,
                kv_v: v,
                kv_base: global_base * kv_w * 2,
                idx_q: has_idx.then_some((
                    &self.dsa_idx_q,
                    row_idx * indexer_heads * indexer_head_dim * 2,
                )),
                idx_kw: has_idx.then_some((&self.dsa_idx_kw, row_idx * kw_stride * 2)),
                idx_k_norm_w: dw.indexer.as_ref().map(|iw| &iw.k_norm_w),
                idx_k_norm_b: dw.indexer.as_ref().map(|iw| &iw.k_norm_b),
                idx_k_cache: idx_k
                    .as_ref()
                    .map(|ik| (ik, global_base * indexer_head_dim * 2)),
                idx_scores: has_idx.then_some(&self.dsa_idx_scores),
                topk_buf: &self.dsa_topk,
                topk_off: row_idx * top_k * 4,
                out_buf: &self.mixer_tmp,
                out_off: row_idx * q_w * 2,
                num_tokens: rows_per_slice as u32,
                pos0: pos0 as u32,
                n_q: n_q as u32,
                head_dim: head_dim as u32,
                qkv_stride: qkv_stride as u32,
                q_w: q_w as u32,
                kv_w: kv_w as u32,
                idx_heads: indexer_heads as u32,
                idx_dim: indexer_head_dim as u32,
                kw_stride: kw_stride as u32,
                top_k: top_k as u32,
                eff_topk,
                capacity: self.capacity as u32,
            })?;
        }
        let _ = driver.linear(
            BufSlice::full(&self.mixer_tmp),
            &dw.o_proj,
            BufSlice::full(&self.sub_out),
            n_toks,
            false,
            lctx,
        )?;
        Ok(())
    }

    // ========================================================================
    // Post-Mixer / Post-FFN Norms & Fused Residual Plans
    // ========================================================================

    #[expect(
        clippy::too_many_lines,
        reason = "handles fused post-norm+residual+pre-FFN norm and separate fallback paths"
    )]
    pub(super) fn run_post_mixer_and_pre_ffn_norm<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let has_fused = driver.has_kernel(KernelId::PostNormAddRmsNormBf16);
        match plan_post_mixer_norm(&self.spec, self.stage, &self.layers, local_l)? {
            PostMixerNormPlan::FusedPlusOne {
                post_eps,
                post_w,
                pre_ffn_eps,
                pre_ffn_w,
            } if has_fused => {
                let mut a = KernelArgs::new();
                a.buf(&self.residual)
                    .buf(&self.sub_out)
                    .buf(post_w)
                    .buf(pre_ffn_w)
                    .buf(&self.normed)
                    .f32(post_eps)
                    .f32(pre_ffn_eps)
                    .u32(h as u32)
                    .u32(n_toks as u32)
                    .u32(1);
                driver.launch_kernel(
                    KernelId::PostNormAddRmsNormBf16,
                    [n_toks as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &a,
                )?;
            }
            PostMixerNormPlan::FusedPlusOne {
                post_eps,
                post_w,
                pre_ffn_eps,
                pre_ffn_w,
            } => {
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.sub_out),
                    post_w,
                    &self.normed,
                    post_eps,
                    h,
                    n_toks,
                    1,
                )?;
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.residual),
                    BufSlice::full(&self.normed),
                    n_toks * h,
                )?;
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.residual),
                    pre_ffn_w,
                    &self.normed,
                    pre_ffn_eps,
                    h,
                    n_toks,
                    1,
                )?;
            }
            PostMixerNormPlan::Separate { post, pre_ffn } => {
                if let Some((post_spec, post_w)) = post {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.sub_out),
                        post_w,
                        &self.normed,
                        post_spec.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(post_spec.kind),
                    )?;
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.residual),
                        BufSlice::full(&self.normed),
                        n_toks * h,
                    )?;
                } else {
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.residual),
                        BufSlice::full(&self.sub_out),
                        n_toks * h,
                    )?;
                }
                if let Some((pre_ffn_spec, pre_ffn_w)) = pre_ffn {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.residual),
                        pre_ffn_w,
                        &self.normed,
                        pre_ffn_spec.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_ffn_spec.kind),
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn run_post_ffn_and_next_norm<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        n_toks: usize,
    ) -> Result<bool> {
        let h = self.spec.hidden;
        let has_fused = driver.has_kernel(KernelId::PostNormAddRmsNormBf16);
        match plan_post_ffn_norm(&self.spec, self.stage, &self.layers, local_l) {
            PostFfnNormPlan::FusedPlusOne {
                post_eps,
                post_w,
                next_eps,
                next_w,
                fuse_next,
            } if has_fused => {
                let mut a = KernelArgs::new();
                a.buf(&self.residual)
                    .buf(&self.sub_out)
                    .buf(post_w)
                    .buf(next_w)
                    .buf(&self.normed)
                    .f32(post_eps)
                    .f32(next_eps)
                    .u32(h as u32)
                    .u32(n_toks as u32)
                    .u32(u32::from(fuse_next));
                driver.launch_kernel(
                    KernelId::PostNormAddRmsNormBf16,
                    [n_toks as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &a,
                )?;
                Ok(fuse_next)
            }
            PostFfnNormPlan::FusedPlusOne {
                post_eps, post_w, ..
            } => {
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.sub_out),
                    post_w,
                    &self.normed,
                    post_eps,
                    h,
                    n_toks,
                    1,
                )?;
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.residual),
                    BufSlice::full(&self.normed),
                    n_toks * h,
                )?;
                Ok(false)
            }
            PostFfnNormPlan::Separate { post } => {
                if let Some((post_spec, post_w)) = post {
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.sub_out),
                        post_w,
                        &self.normed,
                        post_spec.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(post_spec.kind),
                    )?;
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.residual),
                        BufSlice::full(&self.normed),
                        n_toks * h,
                    )?;
                } else {
                    launch_add_inplace(
                        driver,
                        BufSlice::full(&self.residual),
                        BufSlice::full(&self.sub_out),
                        n_toks * h,
                    )?;
                }
                Ok(false)
            }
        }
    }

    // ========================================================================
    // Dense SwiGLU, Dense ReLU² / Clamped-ReLU², and MoE FFNs
    // ========================================================================

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches DenseSwiGlu, DenseRelu2, and Moe FFNs across BF16/NVFP4/Clamped paths"
    )]
    pub(super) fn run_layer_ffn<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        ffn_spec: &FfnSpec,
        n_toks: usize,
        allow_fuse_add: bool,
        lctx: LinearCtx,
    ) -> Result<bool> {
        let global_l = self.stage.start_layer + local_l;
        match (ffn_spec, self.layers[local_l].ffn.as_ref()) {
            (FfnSpec::DenseSwiGlu { intermediate_size }, Some(GenericFfnWeights::Dense(dw))) => {
                let has_gu_lora = self
                    .lora
                    .as_ref()
                    .is_some_and(|la| la.has_gate_or_up(global_l));
                let fused = if !has_gu_lora
                    && let (Some(LinearWeight::Nvfp4(wg)), LinearWeight::Nvfp4(wu)) =
                        (dw.gate.as_ref(), &dw.up)
                {
                    driver.linear_nvfp4_gate_up_swiglu(
                        BufSlice::full(&self.normed),
                        wg,
                        wu,
                        BufSlice::full(&self.mlp_act),
                        n_toks,
                        lctx,
                    )?
                } else {
                    false
                };
                if !fused {
                    let gate_w = dw
                        .gate
                        .as_ref()
                        .context("DenseSwiGlu layer missing gate projection")?;
                    let _ = driver.linear(
                        BufSlice::full(&self.normed),
                        gate_w,
                        BufSlice::full(&self.mlp_gate_buf),
                        n_toks,
                        false,
                        lctx,
                    )?;
                    dispatch_lora_with_driver(
                        driver,
                        self.lora.as_ref(),
                        self.lora_token_mask.as_deref(),
                        global_l,
                        &LoraTargetModule::GateProj,
                        &self.normed,
                        &self.mlp_gate_buf,
                        n_toks,
                    )?;
                    let _ = driver.linear(
                        BufSlice::full(&self.normed),
                        &dw.up,
                        BufSlice::full(&self.mlp_up_buf),
                        n_toks,
                        false,
                        lctx,
                    )?;
                    dispatch_lora_with_driver(
                        driver,
                        self.lora.as_ref(),
                        self.lora_token_mask.as_deref(),
                        global_l,
                        &LoraTargetModule::UpProj,
                        &self.normed,
                        &self.mlp_up_buf,
                        n_toks,
                    )?;
                    let n_inter = (n_toks * *intermediate_size) as u32;
                    let mut sw = KernelArgs::new();
                    sw.buf(&self.mlp_gate_buf)
                        .buf(&self.mlp_up_buf)
                        .buf(&self.mlp_act)
                        .u32(n_inter);
                    driver.launch_kernel(
                        KernelId::SwigluBf16,
                        [n_inter.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &sw,
                    )?;
                }
                let use_residual = allow_fuse_add
                    && driver.caps().supports_fused_nvfp4_residual_add
                    && matches!(dw.down, LinearWeight::Nvfp4(_));
                let dst = if use_residual {
                    &self.residual
                } else {
                    &self.sub_out
                };
                let added = driver.linear(
                    BufSlice::full(&self.mlp_act),
                    &dw.down,
                    BufSlice::full(dst),
                    n_toks,
                    use_residual,
                    lctx,
                )?;
                if !added {
                    dispatch_lora_with_driver(
                        driver,
                        self.lora.as_ref(),
                        self.lora_token_mask.as_deref(),
                        global_l,
                        &LoraTargetModule::DownProj,
                        &self.mlp_act,
                        &self.sub_out,
                        n_toks,
                    )?;
                }
                Ok(added)
            }
            (
                FfnSpec::DenseRelu2 {
                    intermediate_size,
                    tanh_clamp,
                },
                Some(GenericFfnWeights::Dense(dw)),
            ) => {
                let _ = driver.linear(
                    BufSlice::full(&self.normed),
                    &dw.up,
                    BufSlice::full(&self.mlp_up_buf),
                    n_toks,
                    false,
                    lctx,
                )?;
                dispatch_lora_with_driver(
                    driver,
                    self.lora.as_ref(),
                    self.lora_token_mask.as_deref(),
                    global_l,
                    &LoraTargetModule::UpProj,
                    &self.normed,
                    &self.mlp_up_buf,
                    n_toks,
                )?;
                let n_inter = (n_toks * *intermediate_size) as u32;
                let act_is_up = if let Some(cs) = *tanh_clamp {
                    driver.mistral5_clamped_relu2_inplace(&self.mlp_up_buf, n_inter, cs)?;
                    true
                } else {
                    let mut r2 = KernelArgs::new();
                    r2.buf(&self.mlp_up_buf).buf(&self.mlp_act).u32(n_inter);
                    driver.launch_kernel(
                        KernelId::Relu2Bf16,
                        [n_inter.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &r2,
                    )?;
                    false
                };
                let act_buf = if act_is_up {
                    &self.mlp_up_buf
                } else {
                    &self.mlp_act
                };
                let use_residual = allow_fuse_add
                    && driver.caps().supports_fused_nvfp4_residual_add
                    && matches!(dw.down, LinearWeight::Nvfp4(_));
                let dst = if use_residual {
                    &self.residual
                } else {
                    &self.sub_out
                };
                let mut sparse_done = false;
                if n_toks == 1
                    && !use_residual
                    && self.lora.is_none()
                    && driver.supports_relu2_sparse_colmajor()
                    && let Some(sp) = ensure_relu2_sparse_col_weight(
                        driver,
                        &dw.down,
                        &mut self.relu2_sparse_down_w[local_l],
                    )?
                {
                    sparse_done = driver.linear_relu2_sparse_colmajor(
                        BufSlice::full(act_buf),
                        sp.w_kn,
                        sp.int8_scales,
                        BufSlice::full(dst),
                        sp.out_d,
                        sp.in_d,
                    )?;
                }
                let added = if sparse_done {
                    false
                } else {
                    driver.linear(
                        BufSlice::full(act_buf),
                        &dw.down,
                        BufSlice::full(dst),
                        n_toks,
                        use_residual,
                        lctx,
                    )?
                };
                if !added {
                    dispatch_lora_with_driver(
                        driver,
                        self.lora.as_ref(),
                        self.lora_token_mask.as_deref(),
                        global_l,
                        &LoraTargetModule::DownProj,
                        act_buf,
                        &self.sub_out,
                        n_toks,
                    )?;
                }
                Ok(added)
            }
            (FfnSpec::Moe { .. }, Some(GenericFfnWeights::Moe(_))) => {
                self.run_moe_ffn(driver, local_l, ffn_spec, n_toks, lctx)?;
                Ok(false)
            }
            _ => bail!(
                "{} unsupported FFN spec/weights at layer {}",
                driver.caps().backend_name,
                global_l
            ),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes MoE router GEMM, top-k routing, optional latent bottleneck, routed experts, and shared expert"
    )]
    fn run_moe_ffn<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        ffn_spec: &FfnSpec,
        n_toks: usize,
        lctx: LinearCtx,
    ) -> Result<()> {
        let FfnSpec::Moe {
            num_experts,
            top_k,
            expert_intermediate_size,
            shared_intermediate_size,
            latent_dim,
            activation,
            router,
            route_scale,
            norm_topk_prob,
            ..
        } = *ffn_spec
        else {
            unreachable!("validated Moe spec");
        };
        let clamp_scale = match activation {
            MoeActivation::ClampedRelu2 { tanh_clamp } => Some(tanh_clamp),
            MoeActivation::Relu2 => None,
            MoeActivation::ClippedSwiGlu { .. } | MoeActivation::SwiGlu => {
                return self.run_hy41_moe_ffn(driver, local_l, ffn_spec, n_toks, lctx);
            }
            other @ MoeActivation::SoftcappedSwiGlu { .. } => bail!(
                "{} MoE unsupported activation {other:?}",
                driver.caps().backend_name
            ),
        };
        let h = self.spec.hidden;
        let Some(GenericFfnWeights::Moe(ref mw)) = self.layers[local_l].ffn else {
            unreachable!("validated Moe weights");
        };
        let routed_in = if mw.shortcut_read.is_some() {
            &self.wide_normed2
        } else {
            &self.normed
        };

        // 1. Router logits -> FP32 `[n_toks, num_experts]`.
        match &mw.router_w {
            LinearWeight::Bf16 { w, .. } => {
                let mut rg = KernelArgs::new();
                rg.buf(routed_in)
                    .buf(w)
                    .buf(&self.moe_router_logits)
                    .u32(n_toks as u32)
                    .u32(num_experts as u32)
                    .u32(h as u32);
                driver.launch_kernel(
                    KernelId::MoeRouterGemmBf16F32,
                    [num_experts as u32, n_toks as u32, 1],
                    [32, 1, 1],
                    0,
                    &rg,
                )?;
            }
            LinearWeight::Nvfp4(nv) => {
                driver.lm_head_nvfp4_f32(
                    BufSlice::full(routed_in),
                    nv,
                    BufSlice::full(&self.moe_router_logits),
                    n_toks,
                    num_experts,
                    h,
                    1.0,
                    0.0,
                    lctx,
                )?;
            }
            other => bail!(
                "{} MoE router supports BF16/NVFP4, got {:?}",
                driver.caps().backend_name,
                other.format()
            ),
        }

        // 2. Top-K routing.
        match router {
            RouterKind::SigmoidBias {
                n_group,
                topk_group,
            } => {
                if n_group <= 1
                    && (norm_topk_prob || top_k == 1)
                    && driver.has_kernel(KernelId::MoeRouterSigmoidBiasTopk)
                {
                    let mut ra = KernelArgs::new();
                    ra.buf(&self.moe_router_logits)
                        .buf(&mw.router_bias)
                        .buf(&self.moe_topk_ids)
                        .buf(&self.moe_topk_weights)
                        .u32(n_toks as u32)
                        .u32(num_experts as u32)
                        .u32(top_k as u32)
                        .u32(0)
                        .f32(route_scale);
                    driver.launch_kernel(
                        KernelId::MoeRouterSigmoidBiasTopk,
                        [n_toks as u32, 1, 1],
                        [128, 1, 1],
                        0,
                        &ra,
                    )?;
                } else if num_experts <= 512
                    && n_group <= 64
                    && driver.has_kernel(KernelId::MoeRouterGroupTopk)
                {
                    let ng = n_group.max(1);
                    let tkg = topk_group.clamp(1, ng);
                    let mut ra = KernelArgs::new();
                    ra.buf(&self.moe_router_logits)
                        .buf(&mw.router_bias)
                        .buf(&self.moe_topk_ids)
                        .buf(&self.moe_topk_weights)
                        .u32(n_toks as u32)
                        .u32(num_experts as u32)
                        .u32(top_k as u32)
                        .u32(ng as u32)
                        .u32(tkg as u32)
                        .u32(1)
                        .u32(1)
                        .u32(u32::from(norm_topk_prob))
                        .f32(route_scale);
                    driver.launch_kernel(
                        KernelId::MoeRouterGroupTopk,
                        [n_toks as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        &ra,
                    )?;
                } else {
                    let mut lg_bytes = vec![0u8; n_toks * num_experts * 4];
                    driver.copy_dtoh(&self.moe_router_logits, 0, &mut lg_bytes)?;
                    let mut bias_bytes = vec![0u8; num_experts * 4];
                    if mw.router_bias.byte_len() >= num_experts * 4 {
                        driver.copy_dtoh(&mw.router_bias, 0, &mut bias_bytes)?;
                    }
                    let mut id_b = vec![0u8; n_toks * top_k * 4];
                    let mut wt_b = vec![0u8; n_toks * top_k * 4];
                    sigmoid_bias_grouped_topk_cpu(
                        &lg_bytes,
                        &bias_bytes,
                        &mut id_b,
                        &mut wt_b,
                        n_toks,
                        num_experts,
                        top_k,
                        n_group,
                        topk_group,
                        route_scale,
                        norm_topk_prob,
                    );
                    driver.copy_htod(&id_b, &mut self.moe_topk_ids, 0)?;
                    driver.copy_htod(&wt_b, &mut self.moe_topk_weights, 0)?;
                }
            }
            RouterKind::Softmax => {
                let mut ra = KernelArgs::new();
                ra.buf(&self.moe_router_logits)
                    .buf(&self.moe_topk_ids)
                    .buf(&self.moe_topk_weights)
                    .u32(n_toks as u32)
                    .u32(num_experts as u32)
                    .u32(top_k as u32)
                    .u32(u32::from(norm_topk_prob))
                    .f32(route_scale);
                driver.launch_kernel(
                    KernelId::MoeRouterSoftmaxTopk,
                    [n_toks as u32, 1, 1],
                    [128, 1, 1],
                    0,
                    &ra,
                )?;
            }
            RouterKind::SqrtSoftplusBias => {
                bail!(
                    "{} does not yet support SqrtSoftplusBias MoE router",
                    driver.caps().backend_name
                );
            }
        }

        // 2b. Optional latent down-projection `[n_toks, H] -> [n_toks, latent_dim]`.
        let exp_in_dim = if let (Some(ld), Some(ldown)) = (latent_dim, mw.latent_down.as_ref()) {
            let _ = driver.linear(
                BufSlice::full(routed_in),
                ldown,
                BufSlice::full(&self.moe_latent_in),
                n_toks,
                false,
                lctx,
            )?;
            ld
        } else {
            h
        };
        let exp_in_buf = if latent_dim.is_some() {
            &self.moe_latent_in
        } else {
            routed_in
        };
        let exp_out_buf = if latent_dim.is_some() {
            &self.moe_latent_out
        } else {
            &self.sub_out
        };

        // 3. Routed expert W1 + activation + W2 combine.
        match (&mw.expert_up_slab, &mw.expert_down_slab, clamp_scale) {
            (
                StackedExpertWeights::Bf16 { w: w1, .. },
                StackedExpertWeights::Bf16 { w: w2, .. },
                None,
            ) => {
                let mut a1 = KernelArgs::new();
                a1.buf(exp_in_buf)
                    .buf(&self.moe_topk_ids)
                    .buf(w1)
                    .buf(&self.moe_expert_hidden)
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(exp_in_dim as u32)
                    .u32(expert_intermediate_size as u32);
                driver.launch_kernel(
                    KernelId::MoeBf16W1Relu2,
                    [
                        (expert_intermediate_size as u32).div_ceil(4),
                        top_k as u32,
                        n_toks as u32,
                    ],
                    [128, 1, 1],
                    0,
                    &a1,
                )?;

                let mut a2 = KernelArgs::new();
                a2.buf(&self.moe_expert_hidden)
                    .buf(&self.moe_topk_ids)
                    .buf(&self.moe_topk_weights)
                    .buf(w2)
                    .buf(exp_out_buf)
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(exp_in_dim as u32)
                    .u32(expert_intermediate_size as u32);
                driver.launch_kernel(
                    KernelId::MoeBf16DownCombine,
                    [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                    [128, 1, 1],
                    0,
                    &a2,
                )?;
            }
            (
                StackedExpertWeights::Bf16 { w: w1, .. },
                StackedExpertWeights::Bf16 { w: w2, .. },
                Some(cs),
            ) => {
                let mut h_in = vec![0u8; n_toks * exp_in_dim * 2];
                let mut h_ids = vec![0u8; n_toks * top_k * 4];
                let mut h_w1 = vec![0u8; w1.byte_len()];
                driver.copy_dtoh(exp_in_buf, 0, &mut h_in)?;
                driver.copy_dtoh(&self.moe_topk_ids, 0, &mut h_ids)?;
                driver.copy_dtoh(w1, 0, &mut h_w1)?;
                let mut h_hidden = vec![0u8; n_toks * top_k * expert_intermediate_size * 2];
                super::mistral5_cpu::moe_bf16_w1_clamped_relu2_cpu(
                    &h_in,
                    &h_ids,
                    &h_w1,
                    &mut h_hidden,
                    n_toks,
                    top_k,
                    exp_in_dim,
                    expert_intermediate_size,
                    cs,
                );
                driver.copy_htod(&h_hidden, &mut self.moe_expert_hidden, 0)?;
                let mut a2 = KernelArgs::new();
                a2.buf(&self.moe_expert_hidden)
                    .buf(&self.moe_topk_ids)
                    .buf(&self.moe_topk_weights)
                    .buf(w2)
                    .buf(exp_out_buf)
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(exp_in_dim as u32)
                    .u32(expert_intermediate_size as u32);
                driver.launch_kernel(
                    KernelId::MoeBf16DownCombine,
                    [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                    [128, 1, 1],
                    0,
                    &a2,
                )?;
            }
            (
                StackedExpertWeights::Nvfp4 {
                    w_u8: w1_u8,
                    sc_u8: w1_sc,
                    gs2: gs1,
                    ..
                },
                StackedExpertWeights::Nvfp4 {
                    w_u8: w2_u8,
                    sc_u8: w2_sc,
                    gs2,
                    ..
                },
                clamp_opt,
            ) => {
                if let Some(cs) = clamp_opt {
                    driver.mistral5_moe_nvfp4_w1_clamped(
                        exp_in_buf,
                        &self.moe_topk_ids,
                        w1_u8,
                        w1_sc,
                        &self.moe_expert_hidden,
                        n_toks as u32,
                        top_k as u32,
                        exp_in_dim as u32,
                        expert_intermediate_size as u32,
                        *gs1,
                        cs,
                    )?;
                } else {
                    let mut a1 = KernelArgs::new();
                    a1.buf(exp_in_buf)
                        .buf(&self.moe_topk_ids)
                        .buf(w1_u8)
                        .buf(w1_sc)
                        .buf(&self.moe_expert_hidden)
                        .u32(n_toks as u32)
                        .u32(top_k as u32)
                        .u32(exp_in_dim as u32)
                        .u32(expert_intermediate_size as u32)
                        .f32(*gs1);
                    driver.launch_kernel(
                        KernelId::MoeNvfp4W1Relu2,
                        [
                            (expert_intermediate_size as u32).div_ceil(4),
                            top_k as u32,
                            n_toks as u32,
                        ],
                        [128, 1, 1],
                        0,
                        &a1,
                    )?;
                }
                let mut a2 = KernelArgs::new();
                a2.buf(&self.moe_expert_hidden)
                    .buf(&self.moe_topk_ids)
                    .buf(&self.moe_topk_weights)
                    .buf(w2_u8)
                    .buf(w2_sc)
                    .buf(exp_out_buf)
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(exp_in_dim as u32)
                    .u32(expert_intermediate_size as u32)
                    .f32(*gs2);
                driver.launch_kernel(
                    KernelId::MoeNvfp4W2Combine,
                    [(exp_in_dim as u32).div_ceil(4), n_toks as u32, 1],
                    [128, 1, 1],
                    0,
                    &a2,
                )?;
            }
            _ => bail!("MoE mismatched expert_up_slab / expert_down_slab formats"),
        }

        // 3b. Optional latent up-projection `[n_toks, latent_dim] -> [n_toks, H]`.
        if let Some(ref lup) = mw.latent_up {
            let _ = driver.linear(
                BufSlice::full(&self.moe_latent_out),
                lup,
                BufSlice::full(&self.sub_out),
                n_toks,
                false,
                lctx,
            )?;
        }

        // 4. Optional shared expert (`up -> ReLU²/ClampedRelu2 -> down` + add to `sub_out`).
        if let (Some(sh_up), Some(sh_down)) = (mw.shared_up.as_ref(), mw.shared_down.as_ref()) {
            let _ = driver.linear(
                BufSlice::full(&self.normed),
                sh_up,
                BufSlice::full(&self.mlp_up_buf),
                n_toks,
                false,
                lctx,
            )?;
            let n_sh = (n_toks * shared_intermediate_size) as u32;
            let sh_act = if let Some(cs) = clamp_scale {
                driver.mistral5_clamped_relu2_inplace(&self.mlp_up_buf, n_sh, cs)?;
                &self.mlp_up_buf
            } else {
                let mut r2 = KernelArgs::new();
                r2.buf(&self.mlp_up_buf).buf(&self.mlp_act).u32(n_sh);
                driver.launch_kernel(
                    KernelId::Relu2Bf16,
                    [n_sh.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    &r2,
                )?;
                &self.mlp_act
            };
            let mut sparse_done = false;
            if n_toks == 1
                && driver.supports_relu2_sparse_colmajor()
                && let Some(sp) = ensure_relu2_sparse_col_weight(
                    driver,
                    sh_down,
                    &mut self.relu2_sparse_shared_w[local_l],
                )?
            {
                sparse_done = driver.linear_relu2_sparse_colmajor(
                    BufSlice::full(sh_act),
                    sp.w_kn,
                    sp.int8_scales,
                    BufSlice::full(&self.moe_shared_out),
                    sp.out_d,
                    sp.in_d,
                )?;
            }
            if !sparse_done {
                let _ = driver.linear(
                    BufSlice::full(sh_act),
                    sh_down,
                    BufSlice::full(&self.moe_shared_out),
                    n_toks,
                    false,
                    lctx,
                )?;
            }
            if self.layers[local_l].ffn_wide.is_none() {
                launch_add_inplace(
                    driver,
                    BufSlice::full(&self.sub_out),
                    BufSlice::full(&self.moe_shared_out),
                    n_toks * h,
                )?;
            }
        }
        Ok(())
    }
}

/// Applies a LoRA `(A, B * scale)` low-rank delta over active FuseSpec token runs.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows driver, LoRA state, mask, and input/output slices disjointly"
)]
pub(super) fn dispatch_lora_with_driver<D: DeviceDriver>(
    driver: &mut D,
    lora: Option<&super::layer_plan::DeviceLoraState<D::Buf>>,
    mask: Option<&[bool]>,
    global_l: usize,
    module: &LoraTargetModule,
    input: &D::Buf,
    output: &D::Buf,
    n_toks: usize,
) -> Result<()> {
    let Some(lora) = lora else {
        return Ok(());
    };
    let Some((pair, runs)) = lora.active_pair_and_runs(global_l, module, n_toks, mask) else {
        return Ok(());
    };
    let in_f = pair.in_features;
    let out_f = pair.out_features;
    let r_pad = pair.padded_rank;
    for run in runs {
        let m = run.end - run.start;
        let in_off = run.start * in_f * 2;
        let mid_off = run.start * r_pad * 2;
        let out_off = run.start * out_f * 2;
        driver.gemm_bf16(
            BufSlice::at(input, in_off),
            BufSlice::full(&pair.a),
            BufSlice::at(&lora.mid, mid_off),
            m,
            r_pad,
            in_f,
        )?;
        driver.gemm_bf16(
            BufSlice::at(&lora.mid, mid_off),
            BufSlice::full(&pair.b_scaled),
            BufSlice::at(&lora.delta, out_off),
            m,
            out_f,
            r_pad,
        )?;
        launch_add_inplace(
            driver,
            BufSlice::at(output, out_off),
            BufSlice::at(&lora.delta, out_off),
            m * out_f,
        )?;
    }
    Ok(())
}

pub(super) struct Relu2SparseColRef<'a, B> {
    pub(super) w_kn: &'a B,
    pub(super) int8_scales: Option<&'a B>,
    pub(super) out_d: usize,
    pub(super) in_d: usize,
}

/// Lazily transposes a row-major `[N, K]` `BF16` or per-row `INT8` `down_proj` weight into a
/// contiguous column-major `[K, N]` device buffer for experimental ReLU² active-K zero-skipping.
pub(super) fn ensure_relu2_sparse_col_weight<'a, D: DeviceDriver>(
    driver: &mut D,
    w: &'a LinearWeight<D::Buf>,
    slot: &'a mut Option<(D::Buf, usize, usize)>,
) -> Result<Option<Relu2SparseColRef<'a, D::Buf>>> {
    let (src_buf, sc_opt, elem_bytes, out_d, in_d) = match w {
        LinearWeight::Bf16 { w, out_dim, in_dim } => (w, None, 2usize, *out_dim, *in_dim),
        LinearWeight::Int8 {
            q,
            s,
            out_dim,
            in_dim,
        } => (q, Some(s), 1usize, *out_dim, *in_dim),
        _ => return Ok(None),
    };
    if !out_d.is_multiple_of(4) || out_d < 256 || in_d < 256 {
        return Ok(None);
    }
    if slot.is_none() {
        let total_bytes = out_d * in_d * elem_bytes;
        let mut src = vec![0u8; total_bytes];
        driver.copy_dtoh(src_buf, 0, &mut src)?;
        let mut dst = vec![0u8; total_bytes];
        if elem_bytes == 2 {
            for r in 0..out_d {
                let r_off = r * in_d * 2;
                for c in 0..in_d {
                    let si = r_off + c * 2;
                    let di = (c * out_d + r) * 2;
                    dst[di] = src[si];
                    dst[di + 1] = src[si + 1];
                }
            }
        } else {
            for r in 0..out_d {
                let r_off = r * in_d;
                for c in 0..in_d {
                    dst[c * out_d + r] = src[r_off + c];
                }
            }
        }
        let dev_kn = driver.upload_bytes(&dst)?;
        *slot = Some((dev_kn, out_d, in_d));
    }
    let (ref w_kn, n, k) = *slot.as_ref().expect("populated relu2 sparse weight");
    Ok(Some(Relu2SparseColRef {
        w_kn,
        int8_scales: sc_opt,
        out_d: n,
        in_d: k,
    }))
}
