//! Persistent decode-graph eligibility, key planning, and body recording for
//! [`super::unified::DecoderState`] (`GraphMode::BatchedDevicePos` on CUDA/ROCm and
//! `GraphMode::SingleSlotPatchedPos` on Vulkan).

use anyhow::{Context as _, Result};
use siphon::{DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec};

use super::{
    DecoderKvAddressing, MAX_DECODER_LOGIT_ROWS, StageRange,
    common::{AttnGeom, bucketed_attn_splits_16, first_of_slot_run},
    driver::{BufSlice, DecodeGraphKey, DeviceDriver, GraphMode, KernelId, LinearCtx},
    layer_plan::{can_use_gpu_attn, can_use_gpu_qk, can_use_gpu_qk_batched},
    norm_plus_one_flag,
    unified::{DecoderState, launch_rmsnorm},
};
use crate::linear_weights::{DeviceBuffer, LinearWeight};

/// Determines whether `spec[stage]` can execute inside `driver`'s persistent decode graph.
pub(super) fn can_use_decode_graph<D: DeviceDriver>(
    driver: &D,
    spec: &DecoderArchSpec,
    stage: StageRange,
    lm_head: Option<&LinearWeight<D::Buf>>,
) -> bool {
    if !driver.graphs_enabled() || spec.residual_streams > 1 {
        return false;
    }
    let caps = driver.caps();
    let has = |id| driver.has_kernel(id);
    match caps.graph_mode {
        GraphMode::None => false,
        GraphMode::BatchedDevicePos => {
            let lm_ok = !stage.has_lm_head
                || matches!(
                    lm_head,
                    Some(LinearWeight::Nvfp4(_) | LinearWeight::Bf16 { .. })
                );
            let layers_ok = spec.layers[stage.start_layer..stage.end_layer]
                .iter()
                .all(|lspec| {
                    let mixer_ok = match &lspec.mixer {
                        MixerSpec::None => caps.max_graph_batch == 1,
                        MixerSpec::GqaAttn { pos_enc, .. } => {
                            let g = AttnGeom::from_mixer(&lspec.mixer);
                            can_use_gpu_attn(&caps, g)
                                && can_use_gpu_qk_batched(&caps, &has, g, pos_enc)
                        }
                        _ => false,
                    };
                    let ffn_ok = match &lspec.ffn {
                        None | Some(FfnSpec::Moe { .. }) => caps.max_graph_batch == 1,
                        Some(FfnSpec::DenseSwiGlu { .. }) => true,
                        Some(FfnSpec::DenseRelu2 { tanh_clamp, .. }) => {
                            caps.max_graph_batch == 1 && tanh_clamp.is_none()
                        }
                    };
                    mixer_ok && ffn_ok
                });
            lm_ok && layers_ok && driver.has_kernel(KernelId::GqaAttnBf16Batched)
        }
        GraphMode::SingleSlotPatchedPos => {
            let lm_ok = !stage.has_lm_head
                || matches!(
                    lm_head,
                    Some(LinearWeight::Nvfp4(_) | LinearWeight::Bf16 { .. })
                );
            let layers_ok = spec.layers[stage.start_layer..stage.end_layer]
                .iter()
                .all(|lspec| {
                    let mixer_ok = match &lspec.mixer {
                        MixerSpec::GqaAttn { pos_enc, .. } => {
                            let g = AttnGeom::from_mixer(&lspec.mixer);
                            can_use_gpu_attn(&caps, g) && can_use_gpu_qk(&caps, &has, g, pos_enc)
                        }
                        _ => false,
                    };
                    mixer_ok && matches!(lspec.ffn, Some(FfnSpec::DenseSwiGlu { .. }))
                });
            lm_ok && layers_ok
        }
    }
}

impl<B: DeviceBuffer> DecoderState<B> {
    /// Plans a persistent decode graph when supported by `driver` and the current addressing mode.
    #[expect(
        clippy::too_many_lines,
        reason = "validates decode-graph eligibility across BatchedDevicePos and SingleSlotPatchedPos modes"
    )]
    pub(super) fn try_plan_decode_graph<D: DeviceDriver<Buf = B>>(
        &self,
        driver: &D,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Option<(
        DecodeGraphKey,
        usize,
        [u32; MAX_DECODER_LOGIT_ROWS],
        [u32; MAX_DECODER_LOGIT_ROWS],
    )> {
        let caps = driver.caps();
        if !self.can_use_decode_graph
            || !driver.graphs_enabled()
            || self.lora_token_mask.is_some()
            || n_toks == 0
            || n_toks > caps.max_graph_batch.min(MAX_DECODER_LOGIT_ROWS)
        {
            return None;
        }
        let mut pos_host = [0u32; MAX_DECODER_LOGIT_ROWS];
        let mut off_host = [0u32; MAX_DECODER_LOGIT_ROWS];
        let tail_logits = compute_logits && self.stage.has_lm_head;

        match caps.graph_mode {
            GraphMode::None => None,
            GraphMode::SingleSlotPatchedPos => {
                if n_toks != 1 {
                    return None;
                }
                let DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } = kv_mode
                else {
                    return None;
                };
                for lspec in &self.spec.layers[self.stage.start_layer..self.stage.end_layer] {
                    if let MixerSpec::GqaAttn {
                        n_kv,
                        head_dim,
                        window: None,
                        ..
                    } = lspec.mixer
                        && !caps.is_storage_offset_aligned(global_base * n_kv * head_dim * 2)
                    {
                        return None;
                    }
                }
                pos_host[0] = pos0 as u32;
                off_host[0] = global_base as u32;
                Some((
                    DecodeGraphKey {
                        batch: 1,
                        single_slot_kv: true,
                        first_slot: slot,
                        global_base,
                        global_kv_cap: global_limit,
                        n_splits_global: bucketed_attn_splits_16(pos0),
                        capture_taps: self.dflash.is_some(),
                        compute_logits: tail_logits,
                        run_argmax: tail_logits && run_argmax,
                    },
                    pos0,
                    pos_host,
                    off_host,
                ))
            }
            GraphMode::BatchedDevicePos => {
                let graph_tail_ok = !self.stage.has_lm_head
                    || (compute_logits && all_rows_logits)
                    || (!compute_logits && caps.max_graph_batch == 1);
                if !graph_tail_ok {
                    return None;
                }
                match kv_mode {
                    DecoderKvAddressing::SingleSlot {
                        slot,
                        pos0,
                        global_base,
                        global_limit,
                    } => {
                        if !caps.per_slot_kv
                            && (slot != 0
                                || (self.kv_mode == DecoderKvMode::Bf16 && global_base != 0))
                        {
                            return None;
                        }
                        for i in 0..n_toks {
                            pos_host[i] = (pos0 + i) as u32;
                            off_host[i] = global_base as u32;
                        }
                        let n_splits_global = match self.kv_mode {
                            DecoderKvMode::Nvfp4 => {
                                driver.choose_attn_splits(pos0 + n_toks, n_toks)
                            }
                            DecoderKvMode::Bf16 if caps.per_slot_kv => {
                                bucketed_attn_splits_16(pos0)
                            }
                            DecoderKvMode::Bf16 => 0,
                        };
                        Some((
                            DecodeGraphKey {
                                batch: n_toks,
                                single_slot_kv: true,
                                first_slot: slot,
                                global_base,
                                global_kv_cap: global_limit,
                                n_splits_global,
                                capture_taps: self.dflash.is_some(),
                                compute_logits: tail_logits,
                                run_argmax: tail_logits && run_argmax,
                            },
                            pos0,
                            pos_host,
                            off_host,
                        ))
                    }
                    DecoderKvAddressing::BatchedSlots {
                        slots,
                        positions,
                        global_bases,
                        global_limits,
                    } => {
                        let first_slot = first_of_slot_run(slots)?;
                        if slots.len() != n_toks {
                            return None;
                        }
                        if !caps.per_slot_kv
                            && self.kv_mode == DecoderKvMode::Bf16
                            && (n_toks != 1 || global_bases[0] != 0)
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
                            DecoderKvMode::Nvfp4 => driver.choose_attn_splits(max_seq_end, n_toks),
                            DecoderKvMode::Bf16 if caps.per_slot_kv => {
                                bucketed_attn_splits_16(positions[0])
                            }
                            DecoderKvMode::Bf16 => 0,
                        };
                        Some((
                            DecodeGraphKey {
                                batch: n_toks,
                                single_slot_kv: n_toks == 1,
                                first_slot,
                                global_base: global_bases[0],
                                global_kv_cap: global_limits[0],
                                n_splits_global,
                                capture_taps: self.dflash.is_some(),
                                compute_logits: tail_logits,
                                run_argmax: tail_logits && run_argmax,
                            },
                            positions[0],
                            pos_host,
                            off_host,
                        ))
                    }
                }
            }
        }
    }

    /// Executes the body of a persistent decode graph (`BatchedDevicePos` or `SingleSlotPatchedPos`).
    #[expect(
        clippy::too_many_lines,
        reason = "records full decode-graph body across layers, taps, norms, and LM head"
    )]
    pub(super) fn run_graph_body<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        key: DecodeGraphKey,
        pos0: usize,
    ) -> Result<()> {
        let n_toks = key.batch;
        let h = self.spec.hidden;
        let lctx = LinearCtx {
            in_graph: true,
            is_dflash: false,
        };
        let mut pre_normed_ready = false;

        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            if key.capture_taps
                && let Some(ref mut df) = self.dflash
            {
                df.capture_tap(driver, global_l, &self.residual, h, n_toks)?;
            }

            let lspec = self.spec.layers[global_l].clone();
            if !matches!(lspec.mixer, MixerSpec::None) {
                let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                if !pre_normed_ready {
                    let input_norm = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("graph layer missing input_norm")?;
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
                let g = AttnGeom::from_mixer(&lspec.mixer);
                self.run_gqa_qkv_projections(driver, local_l, n_toks, lctx)?;
                self.run_gqa_kv_attn_graph(driver, local_l, g, key, pos0)?;
                self.run_gqa_o_proj(driver, local_l, n_toks, false, lctx)?;
                if !self.try_fused_tp_post_mixer(driver, local_l, n_toks)? {
                    driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
                    self.run_post_mixer_and_pre_ffn_norm(driver, local_l, n_toks)?;
                }
            }

            if let Some(ffn_spec) = lspec.ffn.as_ref() {
                if matches!(lspec.mixer, MixerSpec::None) && !pre_normed_ready {
                    let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                    let w = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].input_norm.as_ref())
                        .context("FFN-only graph layer missing norm")?;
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
                let _ = self.run_layer_ffn(driver, local_l, ffn_spec, n_toks, false, lctx)?;
                pre_normed_ready = if self.try_fused_tp_post_ffn(driver, local_l, n_toks)? {
                    true
                } else {
                    driver.tp_all_reduce_bf16(&mut self.sub_out, n_toks * h)?;
                    self.run_post_ffn_and_next_norm(driver, local_l, n_toks)?
                };
            } else {
                pre_normed_ready = false;
            }
        }

        if key.compute_logits && self.stage.has_lm_head {
            let final_norm = self
                .final_norm
                .as_ref()
                .context("tail stage missing final_norm")?;
            launch_rmsnorm(
                driver,
                BufSlice::full(&self.residual),
                final_norm,
                &self.normed,
                self.spec.final_norm.eps,
                h,
                n_toks,
                norm_plus_one_flag(self.spec.final_norm.kind),
            )?;
            let vocab = self.spec.vocab;
            let lm = self
                .lm_head
                .as_ref()
                .context("tail stage missing lm_head")?;
            match lm {
                LinearWeight::Nvfp4(nv) => {
                    driver.lm_head_nvfp4_f32(
                        BufSlice::full(&self.normed),
                        nv,
                        BufSlice::full(&self.logits_f32),
                        n_toks,
                        vocab,
                        h,
                        self.spec.lm_head.output_multiplier,
                        self.spec.lm_head.logit_softcap.unwrap_or(0.0),
                        lctx,
                    )?;
                    if key.run_argmax {
                        self.launch_argmax(driver, n_toks, vocab)?;
                    }
                }
                LinearWeight::Bf16 { .. } => {
                    let _ = driver.linear(
                        BufSlice::full(&self.normed),
                        lm,
                        BufSlice::full(&self.logits_bf16),
                        n_toks,
                        false,
                        lctx,
                    )?;
                }
                other => {
                    anyhow::bail!(
                        "decode graph LM head does not support weight format {:?}",
                        other.format()
                    );
                }
            }
        }
        Ok(())
    }
}
