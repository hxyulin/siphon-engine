//! Per-layer GQA attention and orchestration methods on [`DecoderState<B>`]:
//! single-slot, batched, Split-K, NVFP4 KV, host fallback, and decode-graph attention.

use anyhow::{Context as _, Result, bail};
use siphon::{MixerSpec, NormKind, PosEncSpec, QkNormSpec, SparseAttnKind};

use super::{
    DecoderKvAddressing,
    common::{AttnGeom, is_full_rope, run_host_kv_and_attn_slices},
    driver::{
        BufSlice, DecodeGraphKey, DeviceDriver, GraphMode, KernelArgs, KernelId, LinearCtx,
        WideResidualArgs,
    },
    hy41_ops::IhcPreMixTarget,
    layer_plan::{KvSlotSlice, KvSlotSlices, can_use_gpu_qk_128},
    norm_plus_one_flag,
    unified::{DecoderState, launch_rmsnorm},
    unified_ffn::dispatch_lora_with_driver,
};
use crate::{
    linear_weights::{DeviceBuffer, GenericFfnWeights, GenericMixerWeights, LinearWeight},
    lora::LoraTargetModule,
};

impl<B: DeviceBuffer> DecoderState<B> {
    /// Executes one transformer layer (`local_l`) and returns whether `normed` already holds the
    /// next layer's pre-mixer normalized residual (`pre_normed_ready`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches wide-residual read, sequence mixer, post-mixer norm, FFN, and post-FFN norm"
    )]
    pub(super) fn run_single_layer<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        kv_slices: &KvSlotSlices,
        mut pre_normed_ready: bool,
        num_streams: usize,
        max_forget: f32,
        lctx: LinearCtx,
    ) -> Result<bool> {
        let global_l = self.stage.start_layer + local_l;
        let h = self.spec.hidden;

        // 0. Optional DFlash-2 target tap capture before layer `global_l`.
        if let Some(ref mut df) = self.dflash {
            df.capture_tap(driver, global_l, &self.residual, h, n_toks)?;
        }

        let lspec = self.spec.layers[global_l].clone();
        let has_wide = self.layers[local_l].attn_wide.is_some();
        let has_ihc_attn = self.layers[local_l].attn_ihc.is_some();
        let has_ihc_ffn = self.layers[local_l].ffn_ihc.is_some();

        // 1a. Optional Hy4.1 iHC 4-stream pre-mix for mixer sub-block (skipped if already fused
        //     with the previous layer's FFN post-inject!).
        if let Some(ref attn_ihc) = self.layers[local_l].attn_ihc {
            if self.ihc_attn_pre_mixed {
                pre_normed_ready = self.ihc_attn_normed_ready;
            } else {
                let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
                self.run_ihc_pre_mix(driver, attn_ihc, n_toks, pre_mixer_eps)?;
                pre_normed_ready = false;
            }
            self.ihc_attn_pre_mixed = false;
            self.ihc_attn_normed_ready = false;
        }

        // 1. Optional Mistral-5 wide-residual block-start read.
        if let Some(attn_wide) = self.layers[local_l].attn_wide {
            let pre_mixer_eps = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm).eps;
            let input_norm = self.layers[local_l]
                .input_norm
                .as_ref()
                .context("wide-residual layer missing input_norm")?;
            let shortcut = match &self.layers[local_l].ffn {
                Some(GenericFfnWeights::Moe(mw)) => {
                    mw.shortcut_read.zip(mw.shortcut_norm_w.as_ref())
                }
                _ => None,
            };
            let (flags, norm2_w, read2) = match shortcut {
                Some((sr, sn)) => (4 | 8, sn, sr),
                None => (4, input_norm, [0.0; 4]),
            };
            driver.mistral5_wide_residual(WideResidualArgs {
                streams: &self.wide_streams,
                sub_out1: &self.sub_out,
                sub_out2: &self.moe_shared_out,
                norm1_w: input_norm,
                out1: &self.normed,
                norm2_w,
                out2: &self.wide_normed2,
                num_tokens: n_toks as u32,
                dim: h as u32,
                num_streams: num_streams as u32,
                flags,
                eps: pre_mixer_eps,
                max_forget,
                write_logit: [0.0; 4],
                retention_logit: [0.0; 4],
                read1_logit: attn_wide.read,
                read2_logit: read2,
            })?;
            pre_normed_ready = true;
        }

        // 2. Sequence mixer (`None`, `GqaAttn`, `Mamba2`, `Gdp`, `SparseAttn(Dsa)`).
        let mut mixer_added_inplace = false;
        let mut ihc_ffn_pre_mixed = false;
        let has_mixer = !matches!(lspec.mixer, MixerSpec::None);
        if has_mixer {
            let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
            if !pre_normed_ready {
                let input_norm = self.layers[local_l]
                    .input_norm
                    .as_ref()
                    .context("mixer layer missing input_norm")?;
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.residual),
                    input_norm,
                    &self.normed,
                    pre_mixer.eps,
                    h,
                    n_toks,
                    norm_plus_one_flag(pre_mixer.kind),
                )?;
            }

            match &lspec.mixer {
                MixerSpec::None => {}
                MixerSpec::GqaAttn { pos_enc, .. } => {
                    let g = AttnGeom::from_mixer(&lspec.mixer);
                    self.run_gqa_qkv_projections(driver, local_l, n_toks, lctx)?;
                    self.run_gqa_kv_and_attn(
                        driver, local_l, g, pos_enc, n_toks, kv_mode, kv_slices,
                    )?;
                    let allow_fuse_add = !has_wide
                        && !has_ihc_attn
                        && lspec.post_mixer_norm.is_none()
                        && self.tp_world_size <= 1
                        && !self
                            .lora
                            .as_ref()
                            .is_some_and(|la| la.has_module(global_l, &LoraTargetModule::OProj));
                    mixer_added_inplace =
                        self.run_gqa_o_proj(driver, local_l, n_toks, allow_fuse_add, lctx)?;
                }
                MixerSpec::Mla { .. } => {
                    self.run_mla_mixer(
                        driver,
                        local_l,
                        &lspec.mixer,
                        pre_mixer.eps,
                        n_toks,
                        kv_slices,
                        lctx,
                    )?;
                }
                MixerSpec::Mamba2 { .. } => {
                    let allow_fuse_add = !has_wide
                        && !has_ihc_attn
                        && lspec.post_mixer_norm.is_none()
                        && self.tp_world_size <= 1;
                    mixer_added_inplace = self.run_mamba2_mixer(
                        driver,
                        local_l,
                        &lspec.mixer,
                        pre_mixer.eps,
                        n_toks,
                        kv_slices,
                        allow_fuse_add,
                        lctx,
                    )?;
                }
                MixerSpec::Gdp { .. } => {
                    self.run_gdp_mixer(
                        driver,
                        local_l,
                        &lspec.mixer,
                        pre_mixer.eps,
                        n_toks,
                        kv_slices,
                        lctx,
                    )?;
                }
                MixerSpec::SparseAttn {
                    kind: SparseAttnKind::Dsa,
                    ..
                } => {
                    self.run_dsa_mixer(driver, local_l, &lspec.mixer, n_toks, kv_slices, lctx)?;
                }
                other => {
                    bail!(
                        "{} does not support mixer {other:?}",
                        driver.caps().backend_name
                    );
                }
            }

            if !mixer_added_inplace {
                driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
            }

            if has_ihc_attn {
                let post_norm_info = lspec.post_mixer_norm.and_then(|pn_spec| {
                    self.layers[local_l].post_attn_norm.as_ref().map(|pn_w| {
                        (
                            std::ptr::from_ref(pn_w),
                            pn_spec.eps,
                            norm_plus_one_flag(pn_spec.kind),
                        )
                    })
                });
                if lspec.ffn.is_some()
                    && has_ihc_ffn
                    && driver.has_kernel(KernelId::IhcPostInjectPreMixBf16)
                    && let Some(w) = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].post_attn_norm.as_ref())
                        .or(self.layers[local_l].input_norm.as_ref())
                {
                    let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                    let w_ptr = std::ptr::from_ref(w);
                    // SAFETY: `w` and `pn_w` live in `self.layers[local_l]` which is immutable
                    // during `run_ihc_post_inject_pre_mix_or_norm`.
                    let post_norm = post_norm_info.map(|(p, eps, p1)| (unsafe { &*p }, eps, p1));
                    let fused_norm = self.run_ihc_post_inject_pre_mix_or_norm(
                        driver,
                        IhcPreMixTarget::LayerFfn(local_l),
                        n_toks,
                        post_norm,
                        None,
                        pre_ffn.eps,
                        unsafe { &*w_ptr },
                        pre_ffn.eps,
                        norm_plus_one_flag(pre_ffn.kind),
                    )?;
                    pre_normed_ready = fused_norm;
                    ihc_ffn_pre_mixed = true;
                } else {
                    let from_normed = if let Some((p, eps, p1)) = post_norm_info {
                        // SAFETY: `self.layers[local_l].post_attn_norm` is immutable here.
                        launch_rmsnorm(
                            driver,
                            BufSlice::full(&self.sub_out),
                            unsafe { &*p },
                            &self.normed,
                            eps,
                            h,
                            n_toks,
                            p1,
                        )?;
                        true
                    } else {
                        false
                    };
                    if lspec.ffn.is_some()
                        && has_ihc_ffn
                        && driver.has_kernel(KernelId::IhcPostInjectPreMixBf16)
                    {
                        let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                        self.run_ihc_post_inject_pre_mix(
                            driver,
                            IhcPreMixTarget::LayerFfn(local_l),
                            n_toks,
                            from_normed,
                            pre_ffn.eps,
                        )?;
                        ihc_ffn_pre_mixed = true;
                    } else {
                        self.run_ihc_post_inject(driver, n_toks, from_normed)?;
                    }
                    pre_normed_ready = false;
                }
            } else if has_wide {
                let attn_wide = self.layers[local_l].attn_wide.expect("wide present");
                let ffn_wide = self.layers[local_l].ffn_wide;
                let (flags, norm1_w, read1) = if let (Some(fw), Some(pre_ffn_w)) = (
                    ffn_wide,
                    self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].post_attn_norm.as_ref()),
                ) {
                    (1 | 4, pre_ffn_w, fw.read)
                } else {
                    (
                        1,
                        self.layers[local_l].input_norm.as_ref().unwrap(),
                        [0.0; 4],
                    )
                };
                let pre_ffn_eps = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm).eps;
                driver.mistral5_wide_residual(WideResidualArgs {
                    streams: &self.wide_streams,
                    sub_out1: &self.sub_out,
                    sub_out2: &self.sub_out,
                    norm1_w,
                    out1: &self.normed,
                    norm2_w: norm1_w,
                    out2: &self.wide_normed2,
                    num_tokens: n_toks as u32,
                    dim: h as u32,
                    num_streams: num_streams as u32,
                    flags,
                    eps: pre_ffn_eps,
                    max_forget,
                    write_logit: attn_wide.write,
                    retention_logit: attn_wide.retention,
                    read1_logit: read1,
                    read2_logit: [0.0; 4],
                })?;
                pre_normed_ready = flags & 4 != 0;
            } else if !mixer_added_inplace {
                self.run_post_mixer_and_pre_ffn_norm(driver, local_l, n_toks)?;
                pre_normed_ready = lspec.ffn.is_some();
            } else if lspec.ffn.is_some() {
                let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = self.layers[local_l]
                    .pre_ffn_norm
                    .as_ref()
                    .or(self.layers[local_l].post_attn_norm.as_ref())
                    .context("FFN layer missing pre_ffn_norm / post_attn_norm")?;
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
                pre_normed_ready = true;
            } else {
                pre_normed_ready = false;
            }
        }

        // 3. Feed-forward network (`None`, `DenseSwiGlu`, `DenseRelu2`, `Moe`).
        if let Some(ffn_spec) = lspec.ffn.as_ref() {
            if let Some(ref ffn_ihc) = self.layers[local_l].ffn_ihc {
                let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                if !ihc_ffn_pre_mixed {
                    self.run_ihc_pre_mix(driver, ffn_ihc, n_toks, pre_ffn.eps)?;
                }
                if !pre_normed_ready {
                    let w = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].post_attn_norm.as_ref())
                        .or(self.layers[local_l].input_norm.as_ref())
                        .context("iHC FFN layer missing pre_ffn_norm")?;
                    launch_rmsnorm(
                        driver,
                        BufSlice::full(&self.residual),
                        w,
                        &self.normed,
                        pre_ffn.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_ffn.kind),
                    )?;
                }
            } else if !has_mixer && !pre_normed_ready {
                let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let w = self.layers[local_l]
                    .pre_ffn_norm
                    .as_ref()
                    .or(self.layers[local_l].input_norm.as_ref())
                    .context("FFN-only layer missing norm weight")?;
                launch_rmsnorm(
                    driver,
                    BufSlice::full(&self.residual),
                    w,
                    &self.normed,
                    pre_ffn.eps,
                    h,
                    n_toks,
                    norm_plus_one_flag(pre_ffn.kind),
                )?;
            }
            let allow_fuse_add = !has_wide
                && !has_ihc_ffn
                && lspec.post_ffn_norm.is_none()
                && self.tp_world_size <= 1
                && !self
                    .lora
                    .as_ref()
                    .is_some_and(|la| la.has_module(global_l, &LoraTargetModule::DownProj));
            self.moe_shared_pending = false;
            let ffn_added_inplace =
                self.run_layer_ffn(driver, local_l, ffn_spec, n_toks, allow_fuse_add, lctx)?;
            let moe_shared_pending = std::mem::take(&mut self.moe_shared_pending);

            if !ffn_added_inplace {
                driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
            }

            if has_ihc_ffn {
                let post_norm_info = lspec.post_ffn_norm.and_then(|pn_spec| {
                    self.layers[local_l].post_ffn_norm.as_ref().map(|pn_w| {
                        (
                            std::ptr::from_ref(pn_w),
                            pn_spec.eps,
                            norm_plus_one_flag(pn_spec.kind),
                        )
                    })
                });
                let next_l = local_l + 1;
                let next_has_engram = self
                    .hy41_engram
                    .as_ref()
                    .is_some_and(|e| e.has_layer(global_l + 1));
                if driver.has_kernel(KernelId::IhcPostInjectPreMixBf16)
                    && self.dflash.is_none()
                    && next_l < self.layers.len()
                    && !next_has_engram
                    && self.layers[next_l].attn_ihc.is_some()
                    && let Some(next_in_norm) = self.layers[next_l].input_norm.as_ref()
                {
                    let next_norm_spec = self.spec.layers[global_l + 1]
                        .pre_mixer_norm
                        .unwrap_or(self.spec.final_norm);
                    let nw_ptr = std::ptr::from_ref(next_in_norm);
                    let rhs_ptr =
                        moe_shared_pending.then(|| std::ptr::from_ref(&self.moe_shared_out));
                    // SAFETY: `self.layers[local_l]`, `self.layers[next_l]`, and `self.moe_shared_out`
                    // are immutable during `run_ihc_post_inject_pre_mix_or_norm`.
                    let post_norm = post_norm_info.map(|(p, eps, p1)| (unsafe { &*p }, eps, p1));
                    let add_rhs = rhs_ptr.map(|p| unsafe { &*p });
                    let fused_norm = self.run_ihc_post_inject_pre_mix_or_norm(
                        driver,
                        IhcPreMixTarget::LayerAttn(next_l),
                        n_toks,
                        post_norm,
                        add_rhs,
                        next_norm_spec.eps,
                        unsafe { &*nw_ptr },
                        next_norm_spec.eps,
                        norm_plus_one_flag(next_norm_spec.kind),
                    )?;
                    self.ihc_attn_normed_ready = fused_norm;
                    self.ihc_attn_pre_mixed = true;
                } else {
                    if moe_shared_pending {
                        super::unified::launch_add_inplace(
                            driver,
                            BufSlice::full(&self.sub_out),
                            BufSlice::full(&self.moe_shared_out),
                            n_toks * h,
                        )?;
                    }
                    let from_normed = if let Some((p, eps, p1)) = post_norm_info {
                        // SAFETY: `self.layers[local_l].post_ffn_norm` is immutable here.
                        launch_rmsnorm(
                            driver,
                            BufSlice::full(&self.sub_out),
                            unsafe { &*p },
                            &self.normed,
                            eps,
                            h,
                            n_toks,
                            p1,
                        )?;
                        true
                    } else {
                        false
                    };
                    if driver.has_kernel(KernelId::IhcPostInjectPreMixBf16)
                        && self.dflash.is_none()
                        && next_l < self.layers.len()
                        && !next_has_engram
                        && self.layers[next_l].attn_ihc.is_some()
                    {
                        let next_norm_spec = self.spec.layers[global_l + 1]
                            .pre_mixer_norm
                            .unwrap_or(self.spec.final_norm);
                        self.run_ihc_post_inject_pre_mix(
                            driver,
                            IhcPreMixTarget::LayerAttn(next_l),
                            n_toks,
                            from_normed,
                            next_norm_spec.eps,
                        )?;
                        self.ihc_attn_pre_mixed = true;
                        self.ihc_attn_normed_ready = false;
                    } else if driver.has_kernel(KernelId::IhcPostInjectPreMixBf16)
                        && next_l == self.layers.len()
                        && self.stage.has_lm_head
                        && self.hc_head.is_some()
                    {
                        self.run_ihc_post_inject_pre_mix(
                            driver,
                            IhcPreMixTarget::Head,
                            n_toks,
                            from_normed,
                            self.spec.final_norm.eps,
                        )?;
                        self.ihc_attn_pre_mixed = true;
                        self.ihc_attn_normed_ready = false;
                    } else {
                        self.run_ihc_post_inject(driver, n_toks, from_normed)?;
                        self.ihc_attn_normed_ready = false;
                    }
                }
                Ok(false)
            } else if has_wide {
                let fw = self.layers[local_l]
                    .ffn_wide
                    .context("wide-residual FFN layer missing ffn_wide")?;
                let has_shared = matches!(
                    &self.layers[local_l].ffn,
                    Some(GenericFfnWeights::Moe(mw)) if mw.shared_up.is_some()
                );
                let flags = if has_shared { 1 | 2 } else { 1 };
                let dummy_w = self.layers[local_l]
                    .pre_ffn_norm
                    .as_ref()
                    .or(self.layers[local_l].input_norm.as_ref())
                    .context("wide-residual write missing norm placeholder")?;
                driver.mistral5_wide_residual(WideResidualArgs {
                    streams: &self.wide_streams,
                    sub_out1: &self.sub_out,
                    sub_out2: &self.moe_shared_out,
                    norm1_w: dummy_w,
                    out1: &self.normed,
                    norm2_w: dummy_w,
                    out2: &self.wide_normed2,
                    num_tokens: n_toks as u32,
                    dim: h as u32,
                    num_streams: num_streams as u32,
                    flags,
                    eps: self.spec.final_norm.eps,
                    max_forget,
                    write_logit: fw.write,
                    retention_logit: fw.retention,
                    read1_logit: [0.0; 4],
                    read2_logit: [0.0; 4],
                })?;
                Ok(false)
            } else if ffn_added_inplace {
                Ok(false)
            } else {
                self.run_post_ffn_and_next_norm(driver, local_l, n_toks)
            }
        } else {
            Ok(false)
        }
    }

    // ========================================================================
    // GQA Attention: Projections, Single/Batched/Graph KV+Attn, Host Fallback
    // ========================================================================

    pub(super) fn run_gqa_qkv_projections<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        n_toks: usize,
        lctx: LinearCtx,
    ) -> Result<()> {
        let global_l = self.stage.start_layer + local_l;
        let GenericMixerWeights::GqaAttn(ref aw) = self.layers[local_l].mixer else {
            unreachable!("validated GqaAttn weights");
        };
        driver.linear_qkvg(
            BufSlice::full(&self.normed),
            &aw.q_proj,
            &aw.k_proj,
            &aw.v_proj,
            aw.attn_gate_proj.as_ref(),
            BufSlice::full(&self.q_buf),
            BufSlice::full(&self.k_buf),
            BufSlice::full(&self.v_buf),
            BufSlice::full(&self.gate_buf),
            n_toks,
            lctx,
        )?;
        dispatch_lora_with_driver(
            driver,
            self.lora.as_ref(),
            self.lora_token_mask.as_deref(),
            global_l,
            &LoraTargetModule::QProj,
            &self.normed,
            &self.q_buf,
            n_toks,
        )?;
        dispatch_lora_with_driver(
            driver,
            self.lora.as_ref(),
            self.lora_token_mask.as_deref(),
            global_l,
            &LoraTargetModule::KProj,
            &self.normed,
            &self.k_buf,
            n_toks,
        )?;
        dispatch_lora_with_driver(
            driver,
            self.lora.as_ref(),
            self.lora_token_mask.as_deref(),
            global_l,
            &LoraTargetModule::VProj,
            &self.normed,
            &self.v_buf,
            n_toks,
        )?;
        Ok(())
    }

    pub(super) fn run_gqa_o_proj<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        local_l: usize,
        n_toks: usize,
        allow_fuse_add: bool,
        lctx: LinearCtx,
    ) -> Result<bool> {
        let global_l = self.stage.start_layer + local_l;
        let GenericMixerWeights::GqaAttn(ref aw) = self.layers[local_l].mixer else {
            unreachable!("validated GqaAttn weights");
        };
        let use_residual = allow_fuse_add
            && driver.caps().supports_fused_nvfp4_residual_add
            && matches!(aw.o_proj, LinearWeight::Nvfp4(_));
        let dst = if use_residual {
            &self.residual
        } else {
            &self.sub_out
        };
        let added = driver.linear(
            BufSlice::full(&self.attn_out),
            &aw.o_proj,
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
                &LoraTargetModule::OProj,
                &self.attn_out,
                &self.sub_out,
                n_toks,
            )?;
        }
        Ok(added)
    }

    fn can_run_gpu_gqa<D: DeviceDriver<Buf = B>>(
        driver: &D,
        g: AttnGeom,
        pos_enc: &PosEncSpec,
        global_base: usize,
        is_windowed: bool,
    ) -> (bool, bool) {
        let caps = driver.caps();
        let align_ok =
            is_windowed || caps.is_storage_offset_aligned(global_base * g.n_kv * g.head_dim * 2);
        let use_gpu_attn = align_ok
            && if caps.gpu_attn_exact_128 {
                g.head_dim == 128 && (g.n_q / g.n_kv) <= 16
            } else {
                g.head_dim <= caps.max_gpu_attn_head_dim
            };
        let use_gpu_qk = align_ok
            && if caps.gpu_attn_exact_128 {
                can_use_gpu_qk_128(
                    g,
                    pos_enc,
                    caps.gpu_weighted_qk_norm && driver.has_kernel(KernelId::DflashQkNormRopeKv),
                    caps.allow_none_global_nope_qk,
                )
            } else {
                let rope_ok = matches!(pos_enc, PosEncSpec::None) || is_full_rope(pos_enc);
                let qk_ok = match g.qk_norm {
                    QkNormSpec::Weightless { .. } => true,
                    QkNormSpec::RmsNorm {
                        norm_kind: NormKind::Standard,
                        ..
                    } => {
                        caps.gpu_weighted_qk_norm && driver.has_kernel(KernelId::DflashQkNormRopeKv)
                    }
                    _ => false,
                };
                rope_ok && qk_ok
            };
        (use_gpu_qk, use_gpu_attn)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "selects GPU single-slot, batched, or host-fallback GQA attention"
    )]
    fn run_gqa_kv_and_attn<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        pos_enc: &PosEncSpec,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        kv_slices: &KvSlotSlices,
    ) -> Result<()> {
        let is_windowed = g.window > 0;
        let first_global_base = match kv_mode {
            DecoderKvAddressing::SingleSlot { global_base, .. } => global_base,
            DecoderKvAddressing::BatchedSlots { global_bases, .. } => global_bases[0],
        };
        let (use_gpu_qk, use_gpu_attn) =
            Self::can_run_gpu_gqa(driver, g, pos_enc, first_global_base, is_windowed);

        if use_gpu_qk && use_gpu_attn {
            match kv_mode {
                DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } => {
                    return self.launch_gqa_single(
                        driver,
                        local_l,
                        g,
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                        n_toks,
                        0,
                    );
                }
                DecoderKvAddressing::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    global_limits,
                } => {
                    let caps = driver.caps();
                    if driver.has_kernel(KernelId::QkNormRopeKvBf16Batched)
                        || (self.kv.as_global_nvfp4(local_l).is_some()
                            && driver.has_kernel(KernelId::QkNormKvNvfp4Batched))
                    {
                        return self.launch_gqa_batched(
                            driver,
                            local_l,
                            g,
                            slots,
                            positions,
                            global_bases,
                            global_limits,
                        );
                    }
                    if caps.per_slot_kv
                        && global_bases.iter().all(|&gb| {
                            is_windowed
                                || caps.is_storage_offset_aligned(gb * g.n_kv * g.head_dim * 2)
                        })
                        && caps.is_storage_offset_aligned(g.n_q * g.head_dim * 2)
                        && caps.is_storage_offset_aligned(g.n_kv * g.head_dim * 2)
                    {
                        for t in 0..slots.len() {
                            self.launch_gqa_single(
                                driver,
                                local_l,
                                g,
                                slots[t],
                                positions[t],
                                global_bases[t],
                                global_limits[t],
                                1,
                                t,
                            )?;
                        }
                        return Ok(());
                    }
                }
            }
        }

        self.run_gqa_host_fallback(driver, local_l, g, pos_enc, kv_slices, use_gpu_attn)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "launches single-slot BF16/NVFP4 QK-append + GQA/Split-K attention with K/V bindings"
    )]
    fn launch_gqa_single<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_limit: usize,
        rows: usize,
        row_idx: usize,
    ) -> Result<()> {
        let q_w = g.n_q * g.head_dim;
        let kv_w = g.n_kv * g.head_dim;
        let q_off = row_idx * q_w * 2;
        let kv_off = row_idx * kv_w * 2;
        let q_bytes = rows * q_w * 2;
        let kv_bytes = rows * kv_w * 2;

        if let Some((k_u8, k_sc, v_u8, v_sc)) = self.kv.as_global_nvfp4(local_l) {
            let eps = g.weightless_eps(self.spec.final_norm.eps);
            let d_off = global_base * g.n_kv * (g.head_dim / 2);
            let s_off = global_base * g.n_kv * (g.head_dim / 16);
            let mut qa = KernelArgs::new();
            qa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                .slice(BufSlice::range(&self.k_buf, kv_off, kv_bytes))
                .slice(BufSlice::range(&self.v_buf, kv_off, kv_bytes))
                .buf_at(k_u8, d_off)
                .buf_at(k_sc, s_off)
                .buf_at(v_u8, d_off)
                .buf_at(v_sc, s_off)
                .u32(pos0 as u32)
                .u32(rows as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(eps);
            driver.launch_kernel(
                KernelId::QkNormKvNvfp4,
                [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                [128, 1, 1],
                0,
                &qa,
            )?;

            let n_splits = driver.choose_attn_splits(pos0 + rows, rows);
            let (grid, block) = driver.attn_launch_geometry(
                KernelId::GqaAttnNvfp4Splitk,
                g.n_q,
                g.n_kv,
                rows,
                n_splits,
            );
            let mut sa = KernelArgs::new();
            sa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                .buf_at(k_u8, d_off)
                .buf_at(k_sc, s_off)
                .buf_at(v_u8, d_off)
                .buf_at(v_sc, s_off)
                .buf(&self.part_o)
                .buf(&self.part_ml)
                .u32(pos0 as u32)
                .u32(rows as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(n_splits);
            driver.launch_kernel(KernelId::GqaAttnNvfp4Splitk, grid, block, 0, &sa)?;

            return self.launch_splitk_reduce(driver, q_off, q_bytes, rows, g, n_splits);
        }

        let global_kv_cap = global_limit
            .max(pos0 + rows)
            .min(self.capacity.saturating_sub(global_base));
        let (kv_k, kv_v, kv_base, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
            local_l,
            slot,
            global_base,
            global_kv_cap,
            self.swa_ring_cap,
            kv_w,
        );
        let kv_span_bytes = kv_cap * kv_w * 2;
        let kv_k_slice = BufSlice::range(kv_k, kv_base, kv_span_bytes);
        let kv_v_slice = BufSlice::range(kv_v, kv_base, kv_span_bytes);

        match g.qk_norm {
            QkNormSpec::None if g.use_rope == 0 && !is_ring => {
                let row_bytes = kv_w * 2;
                let dst = kv_base + pos0 * row_bytes;
                let copy_bytes = rows * row_bytes;
                let (k_mut, v_mut, _, _, _) = self.kv.resolve_bf16_gqa_mut(
                    local_l,
                    slot,
                    global_base,
                    global_kv_cap,
                    self.swa_ring_cap,
                    kv_w,
                );
                driver.copy_dtod(&self.k_buf, kv_off, k_mut, dst, copy_bytes)?;
                driver.copy_dtod(&self.v_buf, kv_off, v_mut, dst, copy_bytes)?;
            }
            QkNormSpec::Weightless { eps, .. } => {
                let mut qa = KernelArgs::new();
                qa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                    .slice(BufSlice::range(&self.k_buf, kv_off, kv_bytes))
                    .slice(BufSlice::range(&self.v_buf, kv_off, kv_bytes))
                    .slice(kv_k_slice)
                    .slice(kv_v_slice)
                    .u32(pos0 as u32)
                    .u32(rows as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(eps)
                    .f32(g.rope_theta)
                    .u32(g.use_rope)
                    .u32(kv_cap as u32)
                    .u32(u32::from(is_ring));
                driver.launch_kernel(
                    KernelId::QkNormRopeKvBf16,
                    [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                    [64, 1, 1],
                    0,
                    &qa,
                )?;
            }
            QkNormSpec::RmsNorm { eps, .. } => {
                let GenericMixerWeights::GqaAttn(ref aw) = self.layers[local_l].mixer else {
                    unreachable!("validated GqaAttn weights");
                };
                let qn = aw
                    .q_norm
                    .as_ref()
                    .context("RmsNorm QK-norm missing q_norm")?;
                let kn = aw
                    .k_norm
                    .as_ref()
                    .context("RmsNorm QK-norm missing k_norm")?;
                let mut qa = KernelArgs::new();
                qa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                    .slice(BufSlice::range(&self.k_buf, kv_off, kv_bytes))
                    .slice(BufSlice::range(&self.v_buf, kv_off, kv_bytes))
                    .buf(qn)
                    .buf(kn)
                    .slice(kv_k_slice)
                    .slice(kv_v_slice)
                    .u32(pos0 as u32)
                    .u32(rows as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(eps)
                    .f32(g.rope_theta)
                    .u32(kv_cap as u32)
                    .u32(1)
                    .u32(1);
                driver.launch_kernel(
                    KernelId::DflashQkNormRopeKv,
                    [(g.n_q + g.n_kv) as u32, rows as u32, 1],
                    [64, 1, 1],
                    0,
                    &qa,
                )?;
            }
            _ => unreachable!("guarded by can_run_gpu_gqa"),
        }

        let eff_kv = if is_ring && g.window > 0 {
            (pos0 + rows).min(g.window)
        } else {
            pos0 + rows
        };
        let n_splits = if driver.has_kernel(KernelId::GqaAttnBf16Splitk)
            && (g.window == 0 || g.window >= 128)
        {
            driver.choose_attn_splits(eff_kv, rows)
        } else {
            1
        };
        let (kv_k, kv_v, kv_base, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
            local_l,
            slot,
            global_base,
            global_kv_cap,
            self.swa_ring_cap,
            kv_w,
        );
        let kv_span_bytes = kv_cap * kv_w * 2;
        let kv_k_slice = BufSlice::range(kv_k, kv_base, kv_span_bytes);
        let kv_v_slice = BufSlice::range(kv_v, kv_base, kv_span_bytes);

        if n_splits > 1 {
            let (grid, block) = driver.attn_launch_geometry(
                KernelId::GqaAttnBf16Splitk,
                g.n_q,
                g.n_kv,
                rows,
                n_splits,
            );
            let mut sa = KernelArgs::new();
            sa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                .slice(kv_k_slice)
                .slice(kv_v_slice)
                .buf(&self.part_o)
                .buf(&self.part_ml)
                .u32(pos0 as u32)
                .u32(rows as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(if is_ring { g.window as u32 } else { 0 })
                .u32(kv_cap as u32)
                .u32(u32::from(is_ring))
                .u32(n_splits);
            driver.launch_kernel(KernelId::GqaAttnBf16Splitk, grid, block, 0, &sa)?;
            self.launch_splitk_reduce(driver, q_off, q_bytes, rows, g, n_splits)
        } else {
            let (grid, block) =
                driver.attn_launch_geometry(KernelId::GqaAttnBf16, g.n_q, g.n_kv, rows, 1);
            let mut aa = KernelArgs::new();
            aa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes))
                .slice(kv_k_slice)
                .slice(kv_v_slice)
                .slice(BufSlice::range(&self.gate_buf, q_off, q_bytes))
                .slice(BufSlice::range(&self.attn_out, q_off, q_bytes))
                .u32(pos0 as u32)
                .u32(rows as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(if is_ring { g.window as u32 } else { 0 })
                .u32(kv_cap as u32)
                .u32(u32::from(is_ring))
                .u32(u32::from(g.output_gate));
            driver.launch_kernel(KernelId::GqaAttnBf16, grid, block, 0, &aa)
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "launches indirect batched multi-slot BF16/NVFP4 KV append + GQA attention"
    )]
    fn launch_gqa_batched<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        slots: &[usize],
        positions: &[usize],
        global_bases: &[usize],
        global_limits: &[usize],
    ) -> Result<()> {
        let batch = slots.len();
        let caps = driver.caps();

        if let Some((k_u8, k_sc, v_u8, v_sc)) = self.kv.as_global_nvfp4(local_l) {
            let eps = g.weightless_eps(self.spec.final_norm.eps);
            let mut qa = KernelArgs::new();
            qa.buf(&self.q_buf)
                .buf(&self.k_buf)
                .buf(&self.v_buf)
                .buf(k_u8)
                .buf(k_sc)
                .buf(v_u8)
                .buf(v_sc)
                .buf(&self.batch_pos_ids)
                .buf(&self.batch_slot_offsets)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(eps);
            driver.launch_kernel(
                KernelId::QkNormKvNvfp4Batched,
                [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                [128, 1, 1],
                0,
                &qa,
            )?;

            let max_seq = positions.iter().copied().max().unwrap_or(0) + 1;
            let n_splits = driver.choose_attn_splits(max_seq, batch);
            let (grid, block) = driver.attn_launch_geometry(
                KernelId::GqaAttnNvfp4SplitkBatched,
                g.n_q,
                g.n_kv,
                batch,
                n_splits,
            );
            let mut sa = KernelArgs::new();
            sa.buf(&self.q_buf)
                .buf(k_u8)
                .buf(k_sc)
                .buf(v_u8)
                .buf(v_sc)
                .buf(&self.part_o)
                .buf(&self.part_ml)
                .buf(&self.batch_pos_ids)
                .buf(&self.batch_slot_offsets)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(n_splits);
            driver.launch_kernel(KernelId::GqaAttnNvfp4SplitkBatched, grid, block, 0, &sa)?;
            return self.launch_splitk_reduce(
                driver,
                0,
                batch * g.n_q * g.head_dim * 2,
                batch,
                g,
                n_splits,
            );
        }

        if !caps.per_slot_kv
            && g.window > 0
            && matches!(g.qk_norm, QkNormSpec::Weightless { .. })
            && let Some(first_slot) = super::common::first_of_slot_run(slots)
        {
            let kv_w = g.n_kv * g.head_dim;
            let (kv_k, kv_v, kv_base, kv_cap, _) =
                self.kv
                    .resolve_bf16_gqa(local_l, first_slot, 0, 0, self.swa_ring_cap, kv_w);
            let slot_kv_stride = (kv_cap * kv_w) as u32;
            let eps = g.weightless_eps(self.spec.final_norm.eps);
            let mut qa = KernelArgs::new();
            qa.buf(&self.q_buf)
                .buf(&self.k_buf)
                .buf(&self.v_buf)
                .buf_at(kv_k, kv_base)
                .buf_at(kv_v, kv_base)
                .buf(&self.batch_pos_ids)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(eps)
                .f32(g.rope_theta)
                .u32(g.use_rope)
                .u32(kv_cap as u32)
                .u32(1)
                .u32(slot_kv_stride);
            driver.launch_kernel(
                KernelId::QkNormRopeKvBf16Batched,
                [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                [64, 1, 1],
                0,
                &qa,
            )?;

            let max_swa = positions
                .iter()
                .map(|&p| (p + 1).min(g.window))
                .max()
                .unwrap_or(1);
            let n_splits = if driver.has_kernel(KernelId::GqaAttnBf16BatchedSplitk) {
                driver.choose_attn_splits(max_swa, batch)
            } else {
                1
            };
            if n_splits > 1 {
                let (grid, block) = driver.attn_launch_geometry(
                    KernelId::GqaAttnBf16BatchedSplitk,
                    g.n_q,
                    g.n_kv,
                    batch,
                    n_splits,
                );
                let mut sa = KernelArgs::new();
                sa.buf(&self.q_buf)
                    .buf_at(kv_k, kv_base)
                    .buf_at(kv_v, kv_base)
                    .buf(&self.part_o)
                    .buf(&self.part_ml)
                    .buf(&self.batch_pos_ids)
                    .u32(batch as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(g.scale)
                    .u32(g.window as u32)
                    .u32(kv_cap as u32)
                    .u32(1)
                    .u32(n_splits)
                    .u32(slot_kv_stride);
                driver.launch_kernel(KernelId::GqaAttnBf16BatchedSplitk, grid, block, 0, &sa)?;
                return self.launch_splitk_reduce(
                    driver,
                    0,
                    batch * g.n_q * g.head_dim * 2,
                    batch,
                    g,
                    n_splits,
                );
            }
            let (grid, block) =
                driver.attn_launch_geometry(KernelId::GqaAttnBf16Batched, g.n_q, g.n_kv, batch, 1);
            let mut aa = KernelArgs::new();
            aa.buf(&self.q_buf)
                .buf_at(kv_k, kv_base)
                .buf_at(kv_v, kv_base)
                .buf(&self.gate_buf)
                .buf(&self.attn_out)
                .buf(&self.batch_pos_ids)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(g.window as u32)
                .u32(kv_cap as u32)
                .u32(1)
                .u32(u32::from(g.output_gate))
                .u32(slot_kv_stride);
            return driver.launch_kernel(KernelId::GqaAttnBf16Batched, grid, block, 0, &aa);
        }

        for t in 0..batch {
            self.launch_gqa_single(
                driver,
                local_l,
                g,
                slots[t],
                positions[t],
                global_bases[t],
                global_limits[t],
                1,
                t,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches decode-graph KV append and attention across NVFP4, BF16 Split-K, and patched-pos modes"
    )]
    pub(super) fn run_gqa_kv_attn_graph<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        key: DecodeGraphKey,
        pos0: usize,
    ) -> Result<()> {
        let caps = driver.caps();
        if caps.graph_mode == GraphMode::SingleSlotPatchedPos {
            return self.launch_gqa_single(
                driver,
                local_l,
                g,
                key.first_slot,
                pos0,
                key.global_base,
                key.global_kv_cap,
                1,
                0,
            );
        }

        let batch = key.batch;
        let eps = g.weightless_eps(self.spec.final_norm.eps);
        let q_bytes = batch * g.n_q * g.head_dim * 2;

        if let Some((k_u8, k_sc, v_u8, v_sc)) = self.kv.as_global_nvfp4(local_l) {
            let mut qa = KernelArgs::new();
            qa.buf(&self.q_buf)
                .buf(&self.k_buf)
                .buf(&self.v_buf)
                .buf(k_u8)
                .buf(k_sc)
                .buf(v_u8)
                .buf(v_sc)
                .buf(&self.batch_pos_ids)
                .buf(&self.batch_slot_offsets)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(eps);
            driver.launch_kernel(
                KernelId::QkNormKvNvfp4Batched,
                [(g.n_q + g.n_kv) as u32, batch as u32, 1],
                [128, 1, 1],
                0,
                &qa,
            )?;

            let n_splits = key.n_splits_global.max(1);
            let (grid, block) = driver.attn_launch_geometry(
                KernelId::GqaAttnNvfp4SplitkBatched,
                g.n_q,
                g.n_kv,
                batch,
                n_splits,
            );
            let mut sa = KernelArgs::new();
            sa.buf(&self.q_buf)
                .buf(k_u8)
                .buf(k_sc)
                .buf(v_u8)
                .buf(v_sc)
                .buf(&self.part_o)
                .buf(&self.part_ml)
                .buf(&self.batch_pos_ids)
                .buf(&self.batch_slot_offsets)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(n_splits);
            driver.launch_kernel(KernelId::GqaAttnNvfp4SplitkBatched, grid, block, 0, &sa)?;
            return self.launch_splitk_reduce(driver, 0, q_bytes, batch, g, n_splits);
        }

        let kv_w = g.n_kv * g.head_dim;
        let (kv_k, kv_v, kv_base, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
            local_l,
            key.first_slot,
            key.global_base,
            key.global_kv_cap,
            self.swa_ring_cap,
            kv_w,
        );
        let slot_kv_stride = if key.single_slot_kv || !is_ring {
            0u32
        } else {
            (kv_cap * kv_w) as u32
        };
        let mut qa = KernelArgs::new();
        qa.buf(&self.q_buf)
            .buf(&self.k_buf)
            .buf(&self.v_buf)
            .buf_at(kv_k, kv_base)
            .buf_at(kv_v, kv_base)
            .buf(&self.batch_pos_ids)
            .u32(batch as u32)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(eps)
            .f32(g.rope_theta)
            .u32(g.use_rope)
            .u32(kv_cap as u32)
            .u32(u32::from(is_ring))
            .u32(slot_kv_stride);
        driver.launch_kernel(
            KernelId::QkNormRopeKvBf16Batched,
            [(g.n_q + g.n_kv) as u32, batch as u32, 1],
            [64, 1, 1],
            0,
            &qa,
        )?;

        if key.n_splits_global > 1 && driver.has_kernel(KernelId::GqaAttnBf16BatchedSplitk) {
            let n_splits = key.n_splits_global;
            let (grid, block) = driver.attn_launch_geometry(
                KernelId::GqaAttnBf16BatchedSplitk,
                g.n_q,
                g.n_kv,
                batch,
                n_splits,
            );
            let mut sa = KernelArgs::new();
            sa.buf(&self.q_buf)
                .buf_at(kv_k, kv_base)
                .buf_at(kv_v, kv_base)
                .buf(&self.part_o)
                .buf(&self.part_ml)
                .buf(&self.batch_pos_ids)
                .u32(batch as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(if is_ring { g.window as u32 } else { 0 })
                .u32(kv_cap as u32)
                .u32(u32::from(is_ring))
                .u32(n_splits)
                .u32(slot_kv_stride);
            driver.launch_kernel(KernelId::GqaAttnBf16BatchedSplitk, grid, block, 0, &sa)?;
            return self.launch_splitk_reduce(driver, 0, q_bytes, batch, g, n_splits);
        }

        let (grid, block) =
            driver.attn_launch_geometry(KernelId::GqaAttnBf16Batched, g.n_q, g.n_kv, batch, 1);
        let mut aa = KernelArgs::new();
        aa.buf(&self.q_buf)
            .buf_at(kv_k, kv_base)
            .buf_at(kv_v, kv_base)
            .buf(&self.gate_buf)
            .buf(&self.attn_out)
            .buf(&self.batch_pos_ids)
            .u32(batch as u32)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(g.scale)
            .u32(if is_ring { g.window as u32 } else { 0 })
            .u32(kv_cap as u32)
            .u32(u32::from(is_ring))
            .u32(u32::from(g.output_gate))
            .u32(slot_kv_stride);
        driver.launch_kernel(KernelId::GqaAttnBf16Batched, grid, block, 0, &aa)
    }

    fn launch_splitk_reduce<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &mut D,
        q_off: usize,
        q_bytes: usize,
        rows: usize,
        g: AttnGeom,
        n_splits: u32,
    ) -> Result<()> {
        let (grid, block) = driver.attn_launch_geometry(
            KernelId::GqaAttnSplitkReduce,
            g.n_q,
            g.n_kv,
            rows,
            n_splits,
        );
        let mut ra = KernelArgs::new();
        ra.buf(&self.part_o)
            .buf(&self.part_ml)
            .slice(BufSlice::range(&self.gate_buf, q_off, q_bytes))
            .slice(BufSlice::range(&self.attn_out, q_off, q_bytes))
            .u32(rows as u32)
            .u32(g.n_q as u32)
            .u32(g.head_dim as u32)
            .u32(n_splits)
            .u32(u32::from(g.output_gate));
        driver.launch_kernel(KernelId::GqaAttnSplitkReduce, grid, block, 0, &ra)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "host fallback for non-GPU QK-norm/partial-RoPE/head-dim layers with optional GPU attention"
    )]
    fn run_gqa_host_fallback<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        pos_enc: &PosEncSpec,
        kv_slices: &KvSlotSlices,
        use_gpu_attn: bool,
    ) -> Result<()> {
        let q_w = g.n_q * g.head_dim;
        let kv_w = g.n_kv * g.head_dim;
        let rows_per_slice = kv_slices.rows_per_slice;
        let can_gpu_attn = use_gpu_attn
            && driver.has_kernel(KernelId::GqaAttnBf16)
            && driver.caps().is_storage_offset_aligned(q_w * 2);

        for &slice in kv_slices.as_slice() {
            let KvSlotSlice {
                slot,
                pos0,
                global_base,
                global_limit,
                row_idx,
            } = slice;
            let q_off = row_idx * q_w * 2;
            let kv_off = row_idx * kv_w * 2;
            let q_bytes_len = rows_per_slice * q_w * 2;
            let kv_bytes_len = rows_per_slice * kv_w * 2;

            let global_kv_cap = global_limit
                .max(pos0 + rows_per_slice)
                .min(self.capacity.saturating_sub(global_base));
            let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
                local_l,
                slot,
                global_base,
                global_kv_cap,
                self.swa_ring_cap,
                kv_w,
            );
            let kv_span_bytes = kv_cap * kv_w * 2;
            let mut h_q = vec![0u8; q_bytes_len];
            let mut h_k = vec![0u8; kv_bytes_len];
            let mut h_v = vec![0u8; kv_bytes_len];
            let mut h_kv_k = vec![0u8; kv_span_bytes];
            let mut h_kv_v = vec![0u8; kv_span_bytes];
            driver.copy_dtoh(&self.q_buf, q_off, &mut h_q)?;
            driver.copy_dtoh(&self.k_buf, kv_off, &mut h_k)?;
            driver.copy_dtoh(&self.v_buf, kv_off, &mut h_v)?;
            driver.copy_dtoh(kv_k, kv_base_bytes, &mut h_kv_k)?;
            driver.copy_dtoh(kv_v, kv_base_bytes, &mut h_kv_v)?;

            let h_gate = if !can_gpu_attn && g.output_gate {
                let mut gb = vec![0u8; q_bytes_len];
                driver.copy_dtoh(&self.gate_buf, q_off, &mut gb)?;
                Some(gb)
            } else {
                None
            };
            let mut h_out = (!can_gpu_attn).then(|| vec![0u8; q_bytes_len]);
            run_host_kv_and_attn_slices(
                &mut h_q,
                &mut h_k,
                &h_v,
                &mut h_kv_k,
                &mut h_kv_v,
                h_gate.as_deref(),
                h_out.as_deref_mut(),
                pos0,
                rows_per_slice,
                g,
                pos_enc,
                self.host_qk_norms[local_l].q.as_deref(),
                self.host_qk_norms[local_l].k.as_deref(),
                kv_cap,
                is_ring,
            );

            driver.copy_htod(&h_q, &mut self.q_buf, q_off)?;
            let (kv_k_m, kv_v_m, kv_base_bytes, _, _) = self.kv.resolve_bf16_gqa_mut(
                local_l,
                slot,
                global_base,
                global_kv_cap,
                self.swa_ring_cap,
                kv_w,
            );
            driver.copy_htod(&h_kv_k, kv_k_m, kv_base_bytes)?;
            driver.copy_htod(&h_kv_v, kv_v_m, kv_base_bytes)?;

            if let Some(out) = h_out {
                driver.copy_htod(&out, &mut self.attn_out, q_off)?;
            } else {
                let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
                    local_l,
                    slot,
                    global_base,
                    global_kv_cap,
                    self.swa_ring_cap,
                    kv_w,
                );
                let (grid, block) = driver.attn_launch_geometry(
                    KernelId::GqaAttnBf16,
                    g.n_q,
                    g.n_kv,
                    rows_per_slice,
                    1,
                );
                let mut aa = KernelArgs::new();
                aa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes_len))
                    .slice(BufSlice::range(kv_k, kv_base_bytes, kv_span_bytes))
                    .slice(BufSlice::range(kv_v, kv_base_bytes, kv_span_bytes))
                    .slice(BufSlice::range(&self.gate_buf, q_off, q_bytes_len))
                    .slice(BufSlice::range(&self.attn_out, q_off, q_bytes_len))
                    .u32(pos0 as u32)
                    .u32(rows_per_slice as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(g.scale)
                    .u32(if is_ring { g.window as u32 } else { 0 })
                    .u32(kv_cap as u32)
                    .u32(u32::from(is_ring))
                    .u32(u32::from(g.output_gate));
                driver.launch_kernel(KernelId::GqaAttnBf16, grid, block, 0, &aa)?;
            }
        }
        Ok(())
    }
}
