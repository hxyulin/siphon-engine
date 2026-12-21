//! Single-recipe and multi-recipe streaming CPU/GPU orchestration for DeepSeek-V4.1 evaluation.

use std::{collections::BTreeMap, fmt::Write as _, path::Path, sync::Arc, time::Instant};

use anyhow::{Result, ensure};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use super::gpu_eval::{build_init_h_bf16, eval_dsv41_streaming_gpu, run_multi_recipe_layer_gpu};
use super::{
    Dsv41EvalQuantOverride, Dsv41MultiRecipeEvalConfig, Dsv41RefLogits, Dsv41StreamingEvalConfig,
    Dsv41StreamingEvalReport, compare_logits_against_ref, estimate_dsv41_size,
    quant_sim::quantize_expert_slab_on_the_fly_with_cfg,
    ref_logits::DEFAULT_REF_TOP_K,
    runner::{CpuDenseNvfp4Overrides, StreamingDsv41Runner},
};
use crate::{
    absvq::MoeMatrixFormat,
    dsv41::{
        Dsv41Config,
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41ModelWeights, SafetensorsShardIndex},
    },
    dsv41_ldlq::{Dsv41LdlqConfig, LdlqExpertProj, collect_layer_ldlq_factors_with_config},
    dsv41_pack::{AutoAbsVqQuantizer, Dsv41QuantManifest},
    engram::{EngramDiskStore, load_or_build_compressed_token_map},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::dsv41::cuda::Dsv41CudaStreamEval;

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time**, auto-selecting the CUDA GPU 1-layer streaming engine on Linux/Windows when
/// `eval_cfg.use_gpu_forward` is enabled and a CUDA device is available, with automatic fallback
/// to [`eval_dsv41_streaming_cpu`].
pub fn eval_dsv41_streaming(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if eval_cfg.use_gpu_forward {
        match eval_dsv41_streaming_gpu(eval_cfg, tokens) {
            Ok(rep) => return Ok(rep),
            Err(err) => {
                if eval_cfg.verbose {
                    eprintln!(
                        "[eval-dsv41] CUDA 1-layer GPU streaming unavailable ({err:#}); falling back to CPU"
                    );
                }
            }
        }
    }
    eval_dsv41_streaming_cpu(eval_cfg, tokens)
}

/// Canonical per-projection routed-expert slab identity at one decoder layer so identical
/// `(proj, format, group_shift, ldlq)` slabs are quantized and uploaded ONCE across all recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum MoeSlabKey {
    Raw,
    Quant {
        fmt: MoeMatrixFormat,
        group_shift: u32,
        ldlq: bool,
    },
}

pub(super) const fn is_absvq_format(fmt: MoeMatrixFormat) -> bool {
    matches!(
        fmt,
        MoeMatrixFormat::AbsVq4d256
            | MoeMatrixFormat::AbsVq4096
            | MoeMatrixFormat::AbsVq8d256
            | MoeMatrixFormat::AbsVq8d16
            | MoeMatrixFormat::QtipV2K3
            | MoeMatrixFormat::QtipV2K4
            | MoeMatrixFormat::QtipV2K5
            | MoeMatrixFormat::QtipV2K6
            | MoeMatrixFormat::QtipV2K7
            | MoeMatrixFormat::T16K2
            | MoeMatrixFormat::T16K3
            | MoeMatrixFormat::T16K4
            | MoeMatrixFormat::T16K5
            | MoeMatrixFormat::T16K6
            | MoeMatrixFormat::T16K7
            | MoeMatrixFormat::T16K8
    )
}

pub(super) fn canonical_slab_key(
    raw: &Dsv41ExpertWeight,
    req: Option<(MoeMatrixFormat, u32)>,
    use_ldlq: bool,
) -> MoeSlabKey {
    let ldlq = use_ldlq && req.is_some_and(|(fmt, _)| is_absvq_format(fmt));
    match (raw, req) {
        (_, None)
        | (Dsv41ExpertWeight::Nvfp4 { .. }, Some((MoeMatrixFormat::Nvfp4, _)))
        | (Dsv41ExpertWeight::Mxfp4 { .. }, Some((MoeMatrixFormat::Mxfp4, _))) => MoeSlabKey::Raw,
        (
            Dsv41ExpertWeight::AbsVq4d256 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq4d256, gs)),
        )
        | (
            Dsv41ExpertWeight::AbsVq4096 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq4096, gs)),
        )
        | (
            Dsv41ExpertWeight::AbsVq8d256 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq8d256, gs)),
        )
        | (
            Dsv41ExpertWeight::AbsVq8d16 { group_shift, .. },
            Some((MoeMatrixFormat::AbsVq8d16, gs)),
        )
        | (
            Dsv41ExpertWeight::QtipV2K3 { group_shift, .. },
            Some((MoeMatrixFormat::QtipV2K3, gs)),
        )
        | (
            Dsv41ExpertWeight::QtipV2K4 { group_shift, .. },
            Some((MoeMatrixFormat::QtipV2K4, gs)),
        )
        | (
            Dsv41ExpertWeight::QtipV2K5 { group_shift, .. },
            Some((MoeMatrixFormat::QtipV2K5, gs)),
        )
        | (
            Dsv41ExpertWeight::QtipV2K6 { group_shift, .. },
            Some((MoeMatrixFormat::QtipV2K6, gs)),
        )
        | (
            Dsv41ExpertWeight::QtipV2K7 { group_shift, .. },
            Some((MoeMatrixFormat::QtipV2K7, gs)),
        )
        | (Dsv41ExpertWeight::T16K2 { group_shift, .. }, Some((MoeMatrixFormat::T16K2, gs)))
        | (Dsv41ExpertWeight::T16K3 { group_shift, .. }, Some((MoeMatrixFormat::T16K3, gs)))
        | (Dsv41ExpertWeight::T16K4 { group_shift, .. }, Some((MoeMatrixFormat::T16K4, gs)))
        | (Dsv41ExpertWeight::T16K5 { group_shift, .. }, Some((MoeMatrixFormat::T16K5, gs)))
        | (Dsv41ExpertWeight::T16K6 { group_shift, .. }, Some((MoeMatrixFormat::T16K6, gs)))
        | (Dsv41ExpertWeight::T16K7 { group_shift, .. }, Some((MoeMatrixFormat::T16K7, gs)))
        | (Dsv41ExpertWeight::T16K8 { group_shift, .. }, Some((MoeMatrixFormat::T16K8, gs)))
            if *group_shift == gs && !ldlq =>
        {
            MoeSlabKey::Raw
        }
        (_, Some((fmt, gs))) => MoeSlabKey::Quant {
            fmt,
            group_shift: gs,
            ldlq,
        },
    }
}

pub(super) fn recipe_slab_triple(
    lw: &Dsv41LayerWeights,
    ov: Option<&Dsv41EvalQuantOverride>,
    num_hidden_layers: usize,
) -> (MoeSlabKey, MoeSlabKey, MoeSlabKey) {
    if let Some(ov) = ov
        && let Some((w1_f, w3_f, w2_f, gs)) = ov.layer_moe_formats(lw.layer_id, num_hidden_layers)
    {
        let use_ldlq = ov.uses_ldlq();
        (
            canonical_slab_key(&lw.ffn.experts_w1, Some((w1_f, gs)), use_ldlq),
            canonical_slab_key(&lw.ffn.experts_w3, Some((w3_f, gs)), use_ldlq),
            canonical_slab_key(&lw.ffn.experts_w2, Some((w2_f, gs)), use_ldlq),
        )
    } else {
        (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)
    }
}

pub(super) const fn proj_from_idx(p_idx: u8) -> LdlqExpertProj {
    match p_idx {
        0 => LdlqExpertProj::W1,
        1 => LdlqExpertProj::W3,
        2 => LdlqExpertProj::W2,
        _ => unreachable!(),
    }
}

pub(super) fn merge_active_mask(dst: &mut Vec<bool>, src: &[bool]) {
    if dst.is_empty() {
        dst.extend_from_slice(src);
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d |= s;
        }
    }
}

/// Runs ONE decoder layer `lw` across all `R` recipes on CPU, sharing every unique
/// `(proj, format, group_shift, ldlq)` quantized expert slab, LayerLdlqFactors, and dense NVFP4
/// simulation ONCE.
#[expect(
    clippy::too_many_lines,
    reason = "coordinates per-recipe pre-MoE, shared Hybrid LDLQ factor collection, deduplicated slab quantization, and O(1) swap MoE execution"
)]
fn run_multi_recipe_layer_cpu(
    cfg: &Dsv41Config,
    lw: &mut Dsv41LayerWeights,
    recipes: &[Option<Dsv41EvalQuantOverride>],
    runners: &mut [StreamingDsv41Runner],
    auto_quant: &AutoAbsVqQuantizer,
    ldlq_cfg: &Dsv41LdlqConfig,
    mut cal_runner: Option<&mut StreamingDsv41Runner>,
) -> Result<(f64, f64)> {
    let layer_id = lw.layer_id;
    let r_count = recipes.len();
    let dense_modes: Vec<super::DenseQuantMode> = recipes
        .iter()
        .map(|r| {
            r.as_ref().map_or(
                super::DenseQuantMode::Fp8,
                Dsv41EvalQuantOverride::dense_mode,
            )
        })
        .collect();
    let any_dense_nvfp4 = dense_modes.contains(&super::DenseQuantMode::Nvfp4);
    let any_dense_t16k8 = dense_modes.contains(&super::DenseQuantMode::T16K8);

    let q_t0 = Instant::now();
    let mut dense_nvfp4_ov = any_dense_nvfp4
        .then(|| CpuDenseNvfp4Overrides::from_layer(lw, super::DenseQuantMode::Nvfp4));
    let mut dense_t16k8_ov = any_dense_t16k8
        .then(|| CpuDenseNvfp4Overrides::from_layer(lw, super::DenseQuantMode::T16K8));
    let mut quant_secs = q_t0.elapsed().as_secs_f64();

    // 1. Pre-MoE (Engram + Attention + Post-Attn + FFN pre-norm + active-expert detection).
    let fwd_t0 = Instant::now();
    let mut pre_states = Vec::with_capacity(r_count);
    for r in 0..r_count {
        let ov_ref = match dense_modes[r] {
            super::DenseQuantMode::Fp8 => None,
            super::DenseQuantMode::Nvfp4 => dense_nvfp4_ov.as_ref(),
            super::DenseQuantMode::T16K8 => dense_t16k8_ov.as_ref(),
        };
        pre_states.push(runners[r].run_layer_pre_moe(cfg, lw, ov_ref)?);
    }
    let cal_pre = if let Some(cr) = cal_runner.as_mut() {
        Some(cr.run_layer_pre_moe(cfg, lw, None)?)
    } else {
        None
    };
    let mut fwd_secs = fwd_t0.elapsed().as_secs_f64();

    // 2. Collect unique quantized `(proj, key)` slabs and union their active-expert masks.
    let triples: Vec<(MoeSlabKey, MoeSlabKey, MoeSlabKey)> = recipes
        .iter()
        .map(|r| recipe_slab_triple(lw, r.as_ref(), cfg.num_hidden_layers))
        .collect();
    let mut union_active: BTreeMap<(u8, MoeSlabKey), Vec<bool>> = BTreeMap::new();
    let mut any_ldlq = false;
    let mut w2_ldlq_active: Vec<bool> = Vec::new();
    for (r, &(k1, k3, k2)) in triples.iter().enumerate() {
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            if key != MoeSlabKey::Raw {
                merge_active_mask(
                    union_active.entry((p_idx, key)).or_default(),
                    &pre_states[r].active_mask,
                );
                if matches!(key, MoeSlabKey::Quant { ldlq: true, .. }) {
                    any_ldlq = true;
                    if p_idx == 2 {
                        merge_active_mask(&mut w2_ldlq_active, &pre_states[r].active_mask);
                    }
                }
            }
        }
    }

    // Build shared Hybrid LDLQ factors ONCE per layer if any recipe uses LDLQ.
    let q_t1 = Instant::now();
    let ldlq_factors = if any_ldlq {
        let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
        if let (Some(cr), Some(cpre)) = (cal_runner.as_deref(), cal_pre.as_ref()) {
            let cal_len = cr.seq_len.min(ldlq_cfg.cal_tokens.max(1));
            Some(collect_layer_ldlq_factors_with_config(
                cfg,
                lw,
                &cpre.x_in[..cal_len * cfg.hidden_size],
                cal_len,
                ldlq_cfg,
                w2_mask,
            ))
        } else {
            let ref_idx = recipes.iter().position(Option::is_none).unwrap_or(0);
            let cal_len = runners[ref_idx].seq_len.min(ldlq_cfg.cal_tokens.max(1));
            Some(collect_layer_ldlq_factors_with_config(
                cfg,
                lw,
                &pre_states[ref_idx].x_in[..cal_len * cfg.hidden_size],
                cal_len,
                ldlq_cfg,
                w2_mask,
            ))
        }
    } else {
        None
    };
    // Capture calibration x_in slice before consuming `cal_pre` when scale distillation is active.
    let distill_x_cal: Option<(Vec<f32>, usize)> =
        if ldlq_cfg.scale_distill == crate::dsv41_scale_distill::ScaleDistillMode::Off {
            None
        } else if let (Some(cr), Some(cpre)) = (cal_runner.as_deref(), cal_pre.as_ref()) {
            let cal_len = cr.seq_len.min(ldlq_cfg.cal_tokens.max(1));
            Some((cpre.x_in[..cal_len * cfg.hidden_size].to_vec(), cal_len))
        } else {
            let ref_idx = recipes.iter().position(Option::is_none).unwrap_or(0);
            let cal_len = runners[ref_idx].seq_len.min(ldlq_cfg.cal_tokens.max(1));
            Some((
                pre_states[ref_idx].x_in[..cal_len * cfg.hidden_size].to_vec(),
                cal_len,
            ))
        };

    if let (Some(cr), Some(cpre)) = (cal_runner, cal_pre) {
        let ft = Instant::now();
        cr.run_layer_moe(cfg, &lw.ffn, layer_id, cpre);
        fwd_secs += ft.elapsed().as_secs_f64();
    }

    // Quantize every unique `(proj, fmt, gs, ldlq)` slab ONCE at this layer.
    let mut quant_slabs: BTreeMap<(u8, MoeSlabKey), Dsv41ExpertWeight> = BTreeMap::new();
    for ((p_idx, key), mask) in &union_active {
        if let MoeSlabKey::Quant {
            fmt,
            group_shift: gs,
            ldlq,
        } = *key
        {
            let src_slab = match *p_idx {
                0 => &lw.ffn.experts_w1,
                1 => &lw.ffn.experts_w3,
                2 => &lw.ffn.experts_w2,
                _ => unreachable!(),
            };
            let ldlq_ctx = if ldlq {
                ldlq_factors.as_ref().map(|f| (proj_from_idx(*p_idx), f))
            } else {
                None
            };
            let q = quantize_expert_slab_on_the_fly_with_cfg(
                src_slab,
                fmt,
                gs,
                auto_quant,
                Some(mask),
                ldlq_ctx,
                ldlq_cfg,
            )?;
            quant_slabs.insert((*p_idx, *key), q);
        }
    }
    // Optional 0.00 bpw post-SwiGLU scale distillation per unique quantized triple `(k1, k3, k2)`.
    let mut distilled_triples: BTreeMap<
        (MoeSlabKey, MoeSlabKey, MoeSlabKey),
        (Dsv41ExpertWeight, Dsv41ExpertWeight, Dsv41ExpertWeight),
    > = BTreeMap::new();
    if let Some((ref x_cal, cal_len)) = distill_x_cal {
        let mut all_mask = Vec::new();
        for (r, &t) in triples.iter().enumerate() {
            if t != (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw) {
                merge_active_mask(&mut all_mask, &pre_states[r].active_mask);
            }
        }
        let ref_cache = crate::dsv41_scale_distill::prepare_layer_distill_ref(
            cfg,
            layer_id,
            &lw.ffn,
            x_cal,
            cal_len,
            (!all_mask.is_empty()).then_some(all_mask.as_slice()),
        )?;
        for &(k1, k3, k2) in &triples {
            if (k1, k3, k2) == (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)
                || distilled_triples.contains_key(&(k1, k3, k2))
            {
                continue;
            }
            let mut q1 = quant_slabs
                .get(&(0, k1))
                .cloned()
                .unwrap_or_else(|| lw.ffn.experts_w1.clone());
            let mut q3 = quant_slabs
                .get(&(1, k3))
                .cloned()
                .unwrap_or_else(|| lw.ffn.experts_w3.clone());
            let mut q2 = quant_slabs
                .get(&(2, k2))
                .cloned()
                .unwrap_or_else(|| lw.ffn.experts_w2.clone());
            let mut mask = Vec::new();
            for (r, &t) in triples.iter().enumerate() {
                if t == (k1, k3, k2) {
                    merge_active_mask(&mut mask, &pre_states[r].active_mask);
                }
            }
            let _ = crate::dsv41_scale_distill::distill_layer_moe_scales_with_ref(
                cfg,
                &ref_cache,
                &mut q1,
                &mut q3,
                &mut q2,
                ldlq_cfg.scale_distill,
                (!mask.is_empty()).then_some(mask.as_slice()),
            )?;
            distilled_triples.insert((k1, k3, k2), (q1, q3, q2));
        }
    }
    quant_secs += q_t1.elapsed().as_secs_f64();

    // 3. Run MoE for every recipe via O(1) slab swap into `lw.ffn` (zero cloning!).
    let fwd_t1 = Instant::now();
    for (r, (pre, &(k1, k3, k2))) in pre_states.into_iter().zip(&triples).enumerate() {
        let swapped_dense_mode = dense_modes[r];
        let dov_opt = match swapped_dense_mode {
            super::DenseQuantMode::Fp8 => None,
            super::DenseQuantMode::Nvfp4 => dense_nvfp4_ov.as_mut(),
            super::DenseQuantMode::T16K8 => dense_t16k8_ov.as_mut(),
        };
        if let Some(dov) = dov_opt {
            std::mem::swap(&mut lw.ffn.shared_w1, &mut dov.shared_w1);
            std::mem::swap(&mut lw.ffn.shared_w2, &mut dov.shared_w2);
            std::mem::swap(&mut lw.ffn.shared_w3, &mut dov.shared_w3);
        }
        if let Some((q1, q3, q2)) = distilled_triples.get_mut(&(k1, k3, k2)) {
            std::mem::swap(&mut lw.ffn.experts_w1, q1);
            std::mem::swap(&mut lw.ffn.experts_w3, q3);
            std::mem::swap(&mut lw.ffn.experts_w2, q2);
            runners[r].run_layer_moe(cfg, &lw.ffn, layer_id, pre);
            std::mem::swap(&mut lw.ffn.experts_w2, q2);
            std::mem::swap(&mut lw.ffn.experts_w3, q3);
            std::mem::swap(&mut lw.ffn.experts_w1, q1);
        } else {
            if let Some(q1) = quant_slabs.get_mut(&(0, k1)) {
                std::mem::swap(&mut lw.ffn.experts_w1, q1);
            }
            if let Some(q3) = quant_slabs.get_mut(&(1, k3)) {
                std::mem::swap(&mut lw.ffn.experts_w3, q3);
            }
            if let Some(q2) = quant_slabs.get_mut(&(2, k2)) {
                std::mem::swap(&mut lw.ffn.experts_w2, q2);
            }

            runners[r].run_layer_moe(cfg, &lw.ffn, layer_id, pre);

            if let Some(q2) = quant_slabs.get_mut(&(2, k2)) {
                std::mem::swap(&mut lw.ffn.experts_w2, q2);
            }
            if let Some(q3) = quant_slabs.get_mut(&(1, k3)) {
                std::mem::swap(&mut lw.ffn.experts_w3, q3);
            }
            if let Some(q1) = quant_slabs.get_mut(&(0, k1)) {
                std::mem::swap(&mut lw.ffn.experts_w1, q1);
            }
        }
        let dov_restore = match swapped_dense_mode {
            super::DenseQuantMode::Fp8 => None,
            super::DenseQuantMode::Nvfp4 => dense_nvfp4_ov.as_mut(),
            super::DenseQuantMode::T16K8 => dense_t16k8_ov.as_mut(),
        };
        if let Some(dov) = dov_restore {
            std::mem::swap(&mut lw.ffn.shared_w1, &mut dov.shared_w1);
            std::mem::swap(&mut lw.ffn.shared_w2, &mut dov.shared_w2);
            std::mem::swap(&mut lw.ffn.shared_w3, &mut dov.shared_w3);
        }
    }
    fwd_secs += fwd_t1.elapsed().as_secs_f64();
    Ok((quant_secs, fwd_secs))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes final PPL/KL/Top-1/Top-5 reports for all recipes from shared logits and optional reference"
)]
fn finalize_multi_recipe_reports(
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    all_logits: &[Vec<f32>],
    explicit_ref: Option<&Dsv41RefLogits>,
    ref_logits_path: Option<&Path>,
    elapsed_secs: f64,
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    ensure!(recipes.len() == all_logits.len());

    // When evaluating a pre-packed quantized checkpoint on disk (`manifest.is_some()`, no
    // on-the-fly `--recipe` override) against an existing `--ref-logits` file, load and compare
    // against that reference instead of overwriting it with the packed checkpoint's own logits.
    let packed_against_existing_ref = recipes.len() == 1
        && recipes[0].is_none()
        && manifest.is_some()
        && ref_logits_path.is_some_and(Path::is_file);
    let raw_idx = if packed_against_existing_ref {
        None
    } else {
        recipes.iter().position(Option::is_none)
    };
    let owned_ref: Option<Dsv41RefLogits> = if explicit_ref.is_some() {
        None
    } else if let Some(ri) = raw_idx {
        let ref_obj = Dsv41RefLogits::from_full_logits(
            tokens,
            &all_logits[ri],
            cfg.vocab_size,
            DEFAULT_REF_TOP_K,
        )?;
        if let Some(p) = ref_logits_path {
            ref_obj.save(p)?;
        }
        Some(ref_obj)
    } else if let Some(p) = ref_logits_path
        && p.is_file()
    {
        let ref_obj = Dsv41RefLogits::load(p)?;
        ensure!(
            ref_obj.tokens == tokens,
            "token sequence mismatch between current run (len {}) and ref logits {} (len {})",
            tokens.len(),
            p.display(),
            ref_obj.tokens.len()
        );
        Some(ref_obj)
    } else {
        None
    };
    let active_ref = explicit_ref.or(owned_ref.as_ref());

    let mut reports = Vec::with_capacity(recipes.len());
    for (r, ov) in recipes.iter().enumerate() {
        let size_estimate = estimate_dsv41_size(cfg, ov.as_ref(), manifest);
        let label = ov.as_ref().map_or_else(
            || {
                if packed_against_existing_ref {
                    manifest.map_or_else(|| "packed".to_owned(), |m| m.recipe.as_str().to_owned())
                } else {
                    "reference".to_owned()
                }
            },
            Dsv41EvalQuantOverride::label,
        );
        let is_self_ref = explicit_ref.is_none() && raw_idx == Some(r);

        let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
            if is_self_ref && let Some(ref_obj) = active_ref {
                (
                    ref_obj.mean_nll,
                    ref_obj.ppl,
                    Some(ref_obj.ppl),
                    Some(0.0),
                    Some(0.0),
                    Some(0.0),
                    Some(100.0),
                    Some(100.0),
                )
            } else if let Some(ref_obj) = active_ref {
                let m = compare_logits_against_ref(ref_obj, &all_logits[r])?;
                (
                    m.mean_nll,
                    m.ppl,
                    Some(m.ref_ppl),
                    Some(m.delta_ppl),
                    Some(m.mean_kl),
                    Some(m.max_kl),
                    Some(m.top1_agree_pct),
                    Some(m.top5_agree_pct),
                )
            } else {
                let obj = Dsv41RefLogits::from_full_logits(
                    tokens,
                    &all_logits[r],
                    cfg.vocab_size,
                    DEFAULT_REF_TOP_K,
                )?;
                (obj.mean_nll, obj.ppl, None, None, None, None, None, None)
            };

        reports.push(Dsv41StreamingEvalReport {
            label,
            num_tokens: tokens.len(),
            num_scored_positions: tokens.len() - 1,
            mean_nll,
            ppl,
            ref_ppl,
            delta_ppl,
            mean_kl,
            max_kl,
            top1_agree_pct,
            top5_agree_pct,
            size_estimate,
            elapsed_secs,
        });
    }
    Ok(reports)
}

/// Evaluates multiple quantization recipes in **ONE single NVMe read pass** over a disk
/// DeepSeek-V4.1 checkpoint (streaming 1 layer at a time, sharing every unique quantized expert
/// slab and dense variant across recipes, auto-selecting CUDA GPU forward on Linux/Windows unless
/// `eval_cfg.use_gpu_forward == false`).
pub fn eval_dsv41_multi_recipe_streaming(
    eval_cfg: &Dsv41MultiRecipeEvalConfig,
    tokens: &[u32],
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    eval_dsv41_multi_recipe_streaming_inner(eval_cfg, tokens, false)
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates single-pass multi-recipe NVMe streaming on CUDA GPU or CPU with shard eviction and unified reference scoring"
)]
pub(super) fn eval_dsv41_multi_recipe_streaming_inner(
    eval_cfg: &Dsv41MultiRecipeEvalConfig,
    tokens: &[u32],
    require_gpu: bool,
) -> Result<Vec<Dsv41StreamingEvalReport>> {
    let t0 = Instant::now();
    ensure!(
        tokens.len() >= 2,
        "streaming eval requires at least 2 tokens (got {})",
        tokens.len()
    );
    ensure!(
        !eval_cfg.recipes.is_empty(),
        "multi-recipe eval requires at least one recipe"
    );

    let cfg = Dsv41Config::from_dir(&eval_cfg.model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(&eval_cfg.model_dir)?;
    let mut reader = SafetensorsShardIndex::open(&eval_cfg.model_dir)?;

    let engram_layers = cfg.engram_layer_ids.clone();
    let engram_store = if engram_layers.is_empty() {
        None
    } else {
        Some(Arc::new(EngramDiskStore::open_from_dir(
            &eval_cfg.model_dir,
            &engram_layers,
            eval_cfg.engram_cache_bytes,
        )?))
    };
    let engram_token_map = if engram_layers.is_empty() {
        None
    } else {
        Some(load_or_build_compressed_token_map(&eval_cfg.model_dir)?)
    };

    let effective_recipes: Vec<Option<Dsv41EvalQuantOverride>> = eval_cfg
        .recipes
        .iter()
        .map(|opt| {
            opt.as_ref().map(|ov| {
                if eval_cfg.ldlq.enabled {
                    ov.clone().with_ldlq(true)
                } else {
                    ov.clone()
                }
            })
        })
        .collect();
    let any_quant = effective_recipes.iter().any(Option::is_some);
    let any_ldlq = effective_recipes
        .iter()
        .any(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq));
    let need_cal = any_ldlq
        || (any_quant
            && eval_cfg.ldlq.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off);
    let auto_quant = AutoAbsVqQuantizer::new(eval_cfg.use_gpu_quant && any_quant);

    // Load `embed` ONCE, initialize GPU or CPU recipe states, drop `embed` immediately.
    let embed = reader.load_linear("embed")?;

    let cal_tokens_slice = eval_cfg.cal_tokens.as_deref();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut gpu_ctx = if eval_cfg.use_gpu_forward {
        let cap_seq = tokens.len().max(cal_tokens_slice.map_or(0, <[u32]>::len));
        match Dsv41CudaStreamEval::new_with_cap_seq(
            &cfg,
            tokens,
            cap_seq,
            engram_token_map.as_ref(),
            0,
        ) {
            Ok(eval) => {
                let init_h = build_init_h_bf16(&cfg, &embed, tokens)?;
                let mut states = Vec::with_capacity(effective_recipes.len());
                for _ in 0..effective_recipes.len() {
                    states.push(eval.new_recipe_state(&init_h)?);
                }
                let (cal_state, cal_states_q, cal_seq_len) = if need_cal {
                    if let Some(ct) = cal_tokens_slice {
                        let init_cal_h = build_init_h_bf16(&cfg, &embed, ct)?;
                        let ref_st = eval.new_recipe_state_for_tokens(ct, &init_cal_h)?;
                        let q_sts = if eval_cfg.ldlq.compensated {
                            let mut v = Vec::with_capacity(effective_recipes.len());
                            for ov in &effective_recipes {
                                if ov.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq) {
                                    v.push(Some(
                                        eval.new_recipe_state_for_tokens(ct, &init_cal_h)?,
                                    ));
                                } else {
                                    v.push(None);
                                }
                            }
                            v
                        } else {
                            Vec::new()
                        };
                        (Some(ref_st), q_sts, ct.len())
                    } else if eval_cfg.ldlq.compensated
                        || !effective_recipes.iter().any(Option::is_none)
                    {
                        let ref_st = eval.new_recipe_state(&init_h)?;
                        let q_sts = if eval_cfg.ldlq.compensated {
                            let mut v = Vec::with_capacity(effective_recipes.len());
                            for ov in &effective_recipes {
                                if ov.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq) {
                                    v.push(Some(eval.new_recipe_state(&init_h)?));
                                } else {
                                    v.push(None);
                                }
                            }
                            v
                        } else {
                            Vec::new()
                        };
                        (Some(ref_st), q_sts, tokens.len())
                    } else {
                        (None, Vec::new(), 0)
                    }
                } else {
                    (None, Vec::new(), 0)
                };
                Some((eval, states, cal_state, cal_states_q, cal_seq_len))
            }
            Err(err) => {
                if require_gpu {
                    return Err(err);
                }
                if eval_cfg.verbose {
                    eprintln!(
                        "[eval-dsv41] CUDA 1-layer GPU streaming unavailable ({err:#}); falling back to CPU"
                    );
                }
                None
            }
        }
    } else {
        None
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (any_ldlq, need_cal);
        if require_gpu {
            anyhow::bail!("CUDA 1-layer GPU streaming is only supported on Linux/Windows");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut cpu_runners = if gpu_ctx.is_none() {
        let mut rs = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            rs.push(StreamingDsv41Runner::new(
                &cfg,
                &embed,
                tokens,
                engram_token_map.as_ref(),
            )?);
        }
        Some(rs)
    } else {
        None
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let mut cpu_runners = {
        let mut rs = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            rs.push(StreamingDsv41Runner::new(
                &cfg,
                &embed,
                tokens,
                engram_token_map.as_ref(),
            )?);
        }
        Some(rs)
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut cpu_cal_runner = if gpu_ctx.is_none() && need_cal {
        cal_tokens_slice
            .map(|ct| StreamingDsv41Runner::new(&cfg, &embed, ct, engram_token_map.as_ref()))
            .transpose()?
    } else {
        None
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let mut cpu_cal_runner = if any_ldlq {
        cal_tokens_slice
            .map(|ct| StreamingDsv41Runner::new(&cfg, &embed, ct, engram_token_map.as_ref()))
            .transpose()?
    } else {
        None
    };
    drop(embed);

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let backend_tag = if gpu_ctx.is_some() { "GPU" } else { "CPU" };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let backend_tag = "CPU";

    // Stream 1 layer at a time (`l = 0..num_hidden_layers`), reading NVMe ONCE for all recipes.
    for l in 0..cfg.num_hidden_layers {
        let lt0 = Instant::now();
        let mut lw = reader.load_single_layer(
            l,
            &cfg,
            manifest.as_ref(),
            engram_store.as_ref(),
            &engram_layers,
        )?;
        let io_secs = lt0.elapsed().as_secs_f64();

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let (quant_secs, fwd_secs) = if let Some((
            ref mut cuda_eval,
            ref mut states,
            ref mut cal_state,
            ref mut cal_states_q,
            cal_seq_len,
        )) = gpu_ctx
        {
            run_multi_recipe_layer_gpu(
                &cfg,
                &lw,
                &effective_recipes,
                cuda_eval,
                states,
                &auto_quant,
                &eval_cfg.ldlq,
                cal_state.as_mut(),
                cal_states_q,
                cal_seq_len,
            )?
        } else {
            let runners = cpu_runners.as_mut().expect("cpu runners initialized");
            run_multi_recipe_layer_cpu(
                &cfg,
                &mut lw,
                &effective_recipes,
                runners,
                &auto_quant,
                &eval_cfg.ldlq,
                cpu_cal_runner.as_mut(),
            )?
        };
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let (quant_secs, fwd_secs) = {
            let runners = cpu_runners.as_mut().expect("cpu runners initialized");
            run_multi_recipe_layer_cpu(
                &cfg,
                &mut lw,
                &effective_recipes,
                runners,
                &auto_quant,
                &eval_cfg.ldlq,
                cpu_cal_runner.as_mut(),
            )?
        };
        drop(lw);

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = reader.shard_paths_needed_after(l + 1, cfg.num_hidden_layers, true);
            reader.evict_shard_files_not_in(&keep);
        }

        if eval_cfg.verbose {
            eprintln!(
                "[eval-dsv41] layer {}/{} ({} recipe{}, {backend_tag}) done in {:.2}s (nvme={io_secs:.2}s quant={quant_secs:.2}s fwd={fwd_secs:.2}s, elapsed {:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                effective_recipes.len(),
                if effective_recipes.len() == 1 {
                    ""
                } else {
                    "s"
                },
                lt0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Load `norm.weight` + `head` ONCE after layer N-1, compute exact [T, V] logits for all recipes.
    let norm_w = reader.load_f32_vec("norm.weight")?;
    let head_w = reader.load_linear("head")?;

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let all_logits: Vec<Vec<f32>> =
        if let Some((ref mut cuda_eval, ref mut states, _, _, _)) = gpu_ctx {
            cuda_eval.finish_logits(&norm_w, &head_w, states)?
        } else {
            let runners = cpu_runners.as_ref().expect("cpu runners initialized");
            runners
                .iter()
                .map(|r| r.finish_logits(&cfg, &norm_w, &head_w))
                .collect()
        };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let all_logits: Vec<Vec<f32>> = {
        let runners = cpu_runners.as_ref().expect("cpu runners initialized");
        runners
            .iter()
            .map(|r| r.finish_logits(&cfg, &norm_w, &head_w))
            .collect()
    };

    finalize_multi_recipe_reports(
        &cfg,
        manifest.as_ref(),
        tokens,
        &effective_recipes,
        &all_logits,
        None,
        eval_cfg.ref_logits_path.as_deref(),
        t0.elapsed().as_secs_f64(),
    )
}

/// Formats a clean comparison table (`recipe | GiB | active_GB/tok | PPL | ΔPPL | mean_KL |
/// max_KL | top1% | top5%`) for multi-recipe streaming evaluation reports.
#[must_use]
pub fn format_multi_recipe_table(reports: &[Dsv41StreamingEvalReport]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<24} | {:>6} | {:>13} | {:>8} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6}",
        "recipe", "GiB", "active_GB/tok", "PPL", "ΔPPL", "mean_KL", "max_KL", "top1%", "top5%"
    );
    let _ = writeln!(
        out,
        "{:-<24}-+-{:-<6}-+-{:-<13}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<6}-+-{:-<6}",
        "", "", "", "", "", "", "", "", ""
    );
    for r in reports {
        let active_gb = (r.size_estimate.active_bytes_per_tok as f64) / 1e9;
        let dppl = r
            .delta_ppl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:+.4}"));
        let mkl = r
            .mean_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
        let xkl = r
            .max_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
        let t1 = r
            .top1_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}%"));
        let t5 = r
            .top5_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}%"));
        let _ = writeln!(
            out,
            "{:<24} | {:>6.1} | {:>13.3} | {:>8.4} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6}",
            r.label, r.size_estimate.estimated_total_gib, active_gb, r.ppl, dppl, mkl, xkl, t1, t5
        );
    }
    out
}

/// Evaluates multiple recipes in ONE single pass over an in-memory [`Dsv41ModelWeights`] (on CUDA
/// GPU when `use_gpu == true` on Linux/Windows, or on CPU otherwise), returning both reports and
/// full `[seq_len * vocab_size]` logits per recipe.
pub fn eval_dsv41_multi_recipe_weights(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    ref_logits: Option<&Dsv41RefLogits>,
    use_gpu: bool,
) -> Result<(Vec<Dsv41StreamingEvalReport>, Vec<Vec<f32>>)> {
    eval_dsv41_multi_recipe_weights_with_ldlq(
        model,
        tokens,
        recipes,
        ref_logits,
        use_gpu,
        &Dsv41LdlqConfig::default(),
    )
}

/// Evaluates multiple recipes in ONE single pass over an in-memory [`Dsv41ModelWeights`] with
/// explicit [`Dsv41LdlqConfig`].
#[expect(
    clippy::too_many_lines,
    reason = "runs multi-recipe streaming evaluation over in-memory model weights on CUDA GPU or CPU with optional Hybrid LDLQ"
)]
pub fn eval_dsv41_multi_recipe_weights_with_ldlq(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    recipes: &[Option<Dsv41EvalQuantOverride>],
    ref_logits: Option<&Dsv41RefLogits>,
    use_gpu: bool,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<(Vec<Dsv41StreamingEvalReport>, Vec<Vec<f32>>)> {
    let t0 = Instant::now();
    let cfg = &model.config;
    ensure!(!recipes.is_empty(), "recipes must be non-empty");
    ensure!(
        model.stage_start == 0 && model.stage_end == cfg.num_hidden_layers,
        "eval_dsv41_multi_recipe_weights requires full model layers 0..{}",
        cfg.num_hidden_layers
    );
    let embed = model
        .embed
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing embed"))?;
    let norm_w = model
        .norm
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing final norm"))?;
    let head_w = model
        .head
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing head"))?;

    let effective_recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipes
        .iter()
        .map(|opt| {
            opt.as_ref().map(|ov| {
                if ldlq_cfg.enabled {
                    ov.clone().with_ldlq(true)
                } else {
                    ov.clone()
                }
            })
        })
        .collect();
    let any_quant = effective_recipes.iter().any(Option::is_some);
    let any_ldlq = effective_recipes
        .iter()
        .any(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq));
    let auto_quant = AutoAbsVqQuantizer::new(use_gpu && any_quant);

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let all_logits: Vec<Vec<f32>> = if use_gpu {
        let mut cuda_eval =
            Dsv41CudaStreamEval::new(cfg, tokens, model.engram_token_map.as_ref(), 0)?;
        let init_h = build_init_h_bf16(cfg, embed, tokens)?;
        let mut states = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            states.push(cuda_eval.new_recipe_state(&init_h)?);
        }
        let (mut cal_state, mut cal_states_q, cal_seq_len) = if any_ldlq
            && (ldlq_cfg.compensated || !effective_recipes.iter().any(Option::is_none))
        {
            let ref_st = cuda_eval.new_recipe_state(&init_h)?;
            let q_sts = if ldlq_cfg.compensated {
                let mut v = Vec::with_capacity(effective_recipes.len());
                for ov in &effective_recipes {
                    if ov.as_ref().is_some_and(Dsv41EvalQuantOverride::uses_ldlq) {
                        v.push(Some(cuda_eval.new_recipe_state(&init_h)?));
                    } else {
                        v.push(None);
                    }
                }
                v
            } else {
                Vec::new()
            };
            (Some(ref_st), q_sts, tokens.len())
        } else {
            (None, Vec::new(), 0)
        };
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            run_multi_recipe_layer_gpu(
                cfg,
                layer,
                &effective_recipes,
                &mut cuda_eval,
                &mut states,
                &auto_quant,
                ldlq_cfg,
                cal_state.as_mut(),
                &mut cal_states_q,
                cal_seq_len,
            )?;
        }
        cuda_eval.finish_logits(norm_w, head_w, &mut states)?
    } else {
        let mut runners = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            runners.push(StreamingDsv41Runner::new(
                cfg,
                embed,
                tokens,
                model.engram_token_map.as_ref(),
            )?);
        }
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            let mut lw = layer.clone();
            run_multi_recipe_layer_cpu(
                cfg,
                &mut lw,
                &effective_recipes,
                &mut runners,
                &auto_quant,
                ldlq_cfg,
                None,
            )?;
        }
        runners
            .iter()
            .map(|r| r.finish_logits(cfg, norm_w, head_w))
            .collect()
    };
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let all_logits: Vec<Vec<f32>> = {
        let _ = any_ldlq;
        ensure!(!use_gpu, "CUDA GPU eval is only supported on Linux/Windows");
        let mut runners = Vec::with_capacity(effective_recipes.len());
        for _ in 0..effective_recipes.len() {
            runners.push(StreamingDsv41Runner::new(
                cfg,
                embed,
                tokens,
                model.engram_token_map.as_ref(),
            )?);
        }
        for layer in model.layers.iter().take(cfg.num_hidden_layers) {
            let mut lw = layer.clone();
            run_multi_recipe_layer_cpu(
                cfg,
                &mut lw,
                &effective_recipes,
                &mut runners,
                &auto_quant,
                ldlq_cfg,
                None,
            )?;
        }
        runners
            .iter()
            .map(|r| r.finish_logits(cfg, norm_w, head_w))
            .collect()
    };

    let reports = finalize_multi_recipe_reports(
        cfg,
        None,
        tokens,
        &effective_recipes,
        &all_logits,
        ref_logits,
        None,
        t0.elapsed().as_secs_f64(),
    )?;
    Ok((reports, all_logits))
}

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time** on CPU (`< 15 GiB` peak RAM, zero extra disk writes for quantized recipes).
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates header-only index, embed, 1-layer-at-a-time streaming with OS page cache eviction, LM head, and ref-logits save/compare"
)]
pub fn eval_dsv41_streaming_cpu(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    if eval_cfg.cal_tokens.is_some() {
        let multi_cfg = Dsv41MultiRecipeEvalConfig {
            model_dir: eval_cfg.model_dir.clone(),
            recipes: vec![eval_cfg.quant_override.clone()],
            ref_logits_path: eval_cfg.ref_logits_path.clone(),
            engram_cache_bytes: eval_cfg.engram_cache_bytes,
            use_gpu_forward: false,
            use_gpu_quant: eval_cfg.use_gpu_quant,
            ldlq: eval_cfg.ldlq.clone(),
            cal_tokens: eval_cfg.cal_tokens.clone(),
            verbose: eval_cfg.verbose,
        };
        let mut reps = eval_dsv41_multi_recipe_streaming_inner(&multi_cfg, tokens, false)?;
        return Ok(reps.remove(0));
    }
    let t0 = Instant::now();
    ensure!(
        tokens.len() >= 2,
        "streaming eval requires at least 2 tokens (got {})",
        tokens.len()
    );

    let cfg = Dsv41Config::from_dir(&eval_cfg.model_dir)?;
    let manifest = Dsv41QuantManifest::load_optional(&eval_cfg.model_dir)?;
    let mut reader = SafetensorsShardIndex::open(&eval_cfg.model_dir)?;

    let engram_layers = cfg.engram_layer_ids.clone();
    let engram_store = if engram_layers.is_empty() {
        None
    } else {
        Some(Arc::new(EngramDiskStore::open_from_dir(
            &eval_cfg.model_dir,
            &engram_layers,
            eval_cfg.engram_cache_bytes,
        )?))
    };
    let engram_token_map = if engram_layers.is_empty() {
        None
    } else {
        Some(load_or_build_compressed_token_map(&eval_cfg.model_dir)?)
    };

    // Load `embed` once, embed prompt, drop `embed` immediately.
    let mut runner = {
        let embed = reader.load_linear("embed")?;
        StreamingDsv41Runner::new(&cfg, &embed, tokens, engram_token_map.as_ref())?
    };

    let effective_override = eval_cfg.quant_override.as_ref().map(|ov| {
        if eval_cfg.ldlq.enabled {
            ov.clone().with_ldlq(true)
        } else {
            ov.clone()
        }
    });
    let auto_quant =
        AutoAbsVqQuantizer::new(eval_cfg.use_gpu_quant && effective_override.is_some());

    // Stream 1 layer at a time (`l = 0..num_hidden_layers`), dropping each layer immediately.
    for l in 0..cfg.num_hidden_layers {
        let lt0 = Instant::now();
        let mut lw = reader.load_single_layer(
            l,
            &cfg,
            manifest.as_ref(),
            engram_store.as_ref(),
            &engram_layers,
        )?;
        runner.run_layer(
            &cfg,
            &mut lw,
            effective_override.as_ref(),
            &auto_quant,
            &eval_cfg.ldlq,
        )?;
        drop(lw);

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = reader.shard_paths_needed_after(l + 1, cfg.num_hidden_layers, true);
            reader.evict_shard_files_not_in(&keep);
        }

        if eval_cfg.verbose {
            eprintln!(
                "[eval-dsv41] layer {}/{} done in {:.2}s (elapsed {:.1}s)",
                l + 1,
                cfg.num_hidden_layers,
                lt0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Load final norm + head once at the end.
    let norm_w = reader.load_f32_vec("norm.weight")?;
    let head_w = reader.load_linear("head")?;
    let full_logits = runner.finish_logits(&cfg, &norm_w, &head_w);

    let size_estimate = estimate_dsv41_size(&cfg, effective_override.as_ref(), manifest.as_ref());
    let label = effective_override
        .as_ref()
        .map_or_else(|| "reference".to_owned(), Dsv41EvalQuantOverride::label);

    let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
        if eval_cfg.quant_override.is_none() {
            let ref_obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            if let Some(ref p) = eval_cfg.ref_logits_path {
                ref_obj.save(p)?;
            }
            (
                ref_obj.mean_nll,
                ref_obj.ppl,
                Some(ref_obj.ppl),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(100.0),
                Some(100.0),
            )
        } else if let Some(ref p) = eval_cfg.ref_logits_path
            && p.is_file()
        {
            let ref_obj = Dsv41RefLogits::load(p)?;
            ensure!(
                ref_obj.tokens == tokens,
                "token sequence mismatch between current run (len {}) and ref logits {} (len {})",
                tokens.len(),
                p.display(),
                ref_obj.tokens.len()
            );
            let m = compare_logits_against_ref(&ref_obj, &full_logits)?;
            (
                m.mean_nll,
                m.ppl,
                Some(m.ref_ppl),
                Some(m.delta_ppl),
                Some(m.mean_kl),
                Some(m.max_kl),
                Some(m.top1_agree_pct),
                Some(m.top5_agree_pct),
            )
        } else {
            let obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            (obj.mean_nll, obj.ppl, None, None, None, None, None, None)
        };

    Ok(Dsv41StreamingEvalReport {
        label,
        num_tokens: tokens.len(),
        num_scored_positions: tokens.len() - 1,
        mean_nll,
        ppl,
        ref_ppl,
        delta_ppl,
        mean_kl,
        max_kl,
        top1_agree_pct,
        top5_agree_pct,
        size_estimate,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Evaluates an in-memory [`Dsv41ModelWeights`] by streaming 1 layer at a time (cloning and
/// immediately dropping 1 layer per iteration), returning both the [`Dsv41StreamingEvalReport`]
/// and the full `[seq_len * vocab_size]` FP32 logits.
pub fn eval_dsv41_streaming_weights(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    quant_override: Option<&Dsv41EvalQuantOverride>,
    ref_logits: Option<&Dsv41RefLogits>,
) -> Result<(Dsv41StreamingEvalReport, Vec<f32>)> {
    let t0 = Instant::now();
    let cfg = &model.config;
    ensure!(
        model.stage_start == 0 && model.stage_end == cfg.num_hidden_layers,
        "eval_dsv41_streaming_weights requires full model layers 0..{}",
        cfg.num_hidden_layers
    );
    let embed = model
        .embed
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing embed"))?;
    let norm_w = model
        .norm
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing final norm"))?;
    let head_w = model
        .head
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("model missing head"))?;

    let mut runner =
        StreamingDsv41Runner::new(cfg, embed, tokens, model.engram_token_map.as_ref())?;
    let auto_quant = AutoAbsVqQuantizer::new(false);
    let default_ldlq = Dsv41LdlqConfig::default();

    for layer in model.layers.iter().take(cfg.num_hidden_layers) {
        let mut lw = layer.clone();
        runner.run_layer(cfg, &mut lw, quant_override, &auto_quant, &default_ldlq)?;
        drop(lw);
    }

    let full_logits = runner.finish_logits(cfg, norm_w, head_w);
    let size_estimate = estimate_dsv41_size(cfg, quant_override, None);
    let label =
        quant_override.map_or_else(|| "reference".to_owned(), Dsv41EvalQuantOverride::label);

    let (mean_nll, ppl, ref_ppl, delta_ppl, mean_kl, max_kl, top1_agree_pct, top5_agree_pct) =
        if let Some(ref_obj) = ref_logits {
            let m = compare_logits_against_ref(ref_obj, &full_logits)?;
            (
                m.mean_nll,
                m.ppl,
                Some(m.ref_ppl),
                Some(m.delta_ppl),
                Some(m.mean_kl),
                Some(m.max_kl),
                Some(m.top1_agree_pct),
                Some(m.top5_agree_pct),
            )
        } else {
            let obj = Dsv41RefLogits::from_full_logits(
                tokens,
                &full_logits,
                cfg.vocab_size,
                DEFAULT_REF_TOP_K,
            )?;
            (
                obj.mean_nll,
                obj.ppl,
                Some(obj.ppl),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(100.0),
                Some(100.0),
            )
        };

    Ok((
        Dsv41StreamingEvalReport {
            label,
            num_tokens: tokens.len(),
            num_scored_positions: tokens.len() - 1,
            mean_nll,
            ppl,
            ref_ppl,
            delta_ppl,
            mean_kl,
            max_kl,
            top1_agree_pct,
            top5_agree_pct,
            size_estimate,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        },
        full_logits,
    ))
}
