//! CUDA GPU 1-layer-at-a-time streaming evaluator helpers and entrypoints.

use std::{collections::BTreeMap, time::Instant};

use anyhow::Result;
use half::bf16;

use super::{
    DenseQuantMode, Dsv41EvalQuantOverride, Dsv41MultiRecipeEvalConfig, Dsv41RefLogits,
    Dsv41StreamingEvalConfig, Dsv41StreamingEvalReport,
    cpu_eval::{
        MoeSlabKey, eval_dsv41_multi_recipe_streaming_inner, eval_dsv41_multi_recipe_weights,
        merge_active_mask, proj_from_idx, recipe_slab_triple,
    },
    quant_sim::quantize_expert_slab_on_the_fly_with_cfg,
};
use crate::{
    dsv41::{
        Dsv41Config,
        cuda::{Dsv41CudaStreamEval, Dsv41CudaStreamExpertSlab},
        weights::{Dsv41ExpertWeight, Dsv41LayerWeights, Dsv41LinearWeight, Dsv41ModelWeights},
    },
    dsv41_ldlq::{
        Block256LdlqFactors, Dsv41LdlqConfig, LayerLdlqFactors,
        collect_layer_ldlq_factors_from_gpu_swiglu_with_config,
        collect_layer_ldlq_factors_with_config,
        collect_w2_ldlq_factors_from_gpu_swiglu_with_config, collect_w13_ldlq_factors_compensated,
    },
    dsv41_pack::AutoAbsVqQuantizer,
};

/// Evaluates Perplexity & KL-Divergence on a disk DeepSeek-V4.1 checkpoint by streaming **1 layer
/// at a time** on CUDA GPU (`~0.1s` GPU compute/layer, `< 15 GiB` peak GPU RAM for compact slabs,
/// 100% reuse of verified Laminar CUDA kernels).
pub fn eval_dsv41_streaming_gpu(
    eval_cfg: &Dsv41StreamingEvalConfig,
    tokens: &[u32],
) -> Result<Dsv41StreamingEvalReport> {
    let multi_cfg = Dsv41MultiRecipeEvalConfig {
        model_dir: eval_cfg.model_dir.clone(),
        recipes: vec![eval_cfg.quant_override.clone()],
        ref_logits_path: eval_cfg.ref_logits_path.clone(),
        engram_cache_bytes: eval_cfg.engram_cache_bytes,
        use_gpu_forward: true,
        use_gpu_quant: eval_cfg.use_gpu_quant,
        ldlq: eval_cfg.ldlq.clone(),
        cal_tokens: eval_cfg.cal_tokens.clone(),
        verbose: eval_cfg.verbose,
    };
    let mut reps = eval_dsv41_multi_recipe_streaming_inner(&multi_cfg, tokens, true)?;
    Ok(reps.remove(0))
}

const fn slab_triple_priority(triple: (MoeSlabKey, MoeSlabKey, MoeSlabKey)) -> u8 {
    if matches!(triple, (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)) {
        0
    } else {
        1
    }
}

pub(super) fn build_init_h_bf16(
    cfg: &Dsv41Config,
    embed: &Dsv41LinearWeight,
    tokens: &[u32],
) -> Result<Vec<u16>> {
    let seq_len = tokens.len();
    let d = cfg.hidden_size;
    let hc = cfg.hc_mult;
    let mut init_h = vec![0u16; seq_len * hc * d];
    let mut row = vec![0.0_f32; d];
    let mut row_bf16 = vec![0u16; d];
    for (t, &tok) in tokens.iter().enumerate() {
        embed.embed_row(tok as usize, &mut row)?;
        for (dst, &v) in row_bf16.iter_mut().zip(&row) {
            *dst = bf16::from_f32(v).to_bits();
        }
        for c in 0..hc {
            init_h[(t * hc + c) * d..(t * hc + c + 1) * d].copy_from_slice(&row_bf16);
        }
    }
    Ok(init_h)
}

/// Runs ONE decoder layer `lw` across all `R` recipes on CUDA GPU, uploading each dense variant
/// and each unique `(proj, format, group_shift, ldlq)` routed-expert slab ONCE and evicting GPU
/// slabs immediately after their last group finishes (`< 15 GiB` peak GPU RAM for compact slabs).
///
/// When `ldlq_cfg.compensated` is enabled and `cal_state` + `cal_states_q` are provided, each
/// `+ldlq` recipe maintains its own drifted calibration trajectory `cal_states_q[r]` (initialized
/// with the exact same disjoint `cal_tokens` as `cal_state`, zero eval leakage) and applies
/// Cross-Layer Ridge Drift Compensation on `W1`/`W3` plus Intra-Layer quantized-SwiGLU `H_w2`
/// calibration on `W2`.
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "coordinates GPU dense upload, per-recipe pre-MoE + router active masks, optional Hybrid LDLQ + drift-compensated calibration, VRAM-ordered slab sharing, and immediate GPU slab eviction"
)]
pub(super) fn run_multi_recipe_layer_gpu(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    recipes: &[Option<Dsv41EvalQuantOverride>],
    cuda_eval: &mut Dsv41CudaStreamEval,
    recipe_states: &mut [crate::dsv41::cuda::Dsv41CudaStreamRecipeState],
    auto_quant: &AutoAbsVqQuantizer,
    ldlq_cfg: &Dsv41LdlqConfig,
    mut cal_state: Option<&mut crate::dsv41::cuda::Dsv41CudaStreamRecipeState>,
    cal_states_q: &mut [Option<crate::dsv41::cuda::Dsv41CudaStreamRecipeState>],
    cal_seq_len: usize,
) -> Result<(f64, f64)> {
    let r_count = recipes.len();
    let dense_modes: Vec<DenseQuantMode> = recipes
        .iter()
        .map(|r| {
            r.as_ref()
                .map_or(DenseQuantMode::Fp8, Dsv41EvalQuantOverride::dense_mode)
        })
        .collect();
    let raw_recipe_idx = recipes.iter().position(Option::is_none);
    let use_compensated =
        ldlq_cfg.compensated && cal_state.is_some() && cal_states_q.len() == r_count;
    let is_comp_recipe: Vec<bool> = (0..r_count)
        .map(|r| use_compensated && cal_states_q[r].is_some())
        .collect();
    let any_comp_recipe = is_comp_recipe.iter().any(|&b| b);

    let need_dense_raw = dense_modes.contains(&DenseQuantMode::Fp8) || cal_state.is_some();
    let need_dense_nvfp4 = dense_modes.contains(&DenseQuantMode::Nvfp4);
    let need_dense_t16k8 = dense_modes.contains(&DenseQuantMode::T16K8);

    let q_t0 = Instant::now();
    let dense_raw = if need_dense_raw {
        Some(cuda_eval.upload_dense_layer(lw, DenseQuantMode::Fp8)?)
    } else {
        None
    };
    let dense_nvfp4 = if need_dense_nvfp4 {
        Some(cuda_eval.upload_dense_layer(lw, DenseQuantMode::Nvfp4)?)
    } else {
        None
    };
    let dense_t16k8 = if need_dense_t16k8 {
        Some(cuda_eval.upload_dense_layer(lw, DenseQuantMode::T16K8)?)
    } else {
        None
    };
    let select_dense = |mode: DenseQuantMode| match mode {
        DenseQuantMode::Fp8 => dense_raw.as_ref().expect("dense_raw uploaded"),
        DenseQuantMode::Nvfp4 => dense_nvfp4.as_ref().expect("dense_nvfp4 uploaded"),
        DenseQuantMode::T16K8 => dense_t16k8.as_ref().expect("dense_t16k8 uploaded"),
    };
    let mut quant_secs = q_t0.elapsed().as_secs_f64();

    // 1. Run GPU pre-MoE for every recipe (and drifted calibration states when compensated),
    //    collecting exact active-expert masks from the GPU router.
    let fwd_t0 = Instant::now();
    let mut active_masks = Vec::with_capacity(r_count);
    for r in 0..r_count {
        let dense = select_dense(dense_modes[r]);
        active_masks.push(cuda_eval.run_layer_pre_moe(dense, &mut recipe_states[r])?);
    }
    if let Some(cs) = cal_state.as_mut() {
        let _ = cuda_eval.run_layer_pre_moe(dense_raw.as_ref().expect("dense_raw uploaded"), cs)?;
    }
    let mut cal_q_masks: Vec<Option<Vec<bool>>> = vec![None; r_count];
    if any_comp_recipe {
        for r in 0..r_count {
            if let Some(cs_q) = cal_states_q[r].as_mut() {
                let dense = select_dense(dense_modes[r]);
                cal_q_masks[r] = Some(cuda_eval.run_layer_pre_moe(dense, cs_q)?);
            }
        }
    }
    let mut fwd_secs = fwd_t0.elapsed().as_secs_f64();

    // 2. Group non-compensated recipes by `(w1_key, w3_key, w2_key)`, ordered Raw -> Compact Quant.
    let mut group_map: BTreeMap<(u8, MoeSlabKey, MoeSlabKey, MoeSlabKey), Vec<usize>> =
        BTreeMap::new();
    for (r, ov) in recipes.iter().enumerate() {
        if is_comp_recipe[r] {
            continue;
        }
        let t = recipe_slab_triple(lw, ov.as_ref(), cfg.num_hidden_layers);
        let prio = slab_triple_priority(t);
        group_map.entry((prio, t.0, t.1, t.2)).or_default().push(r);
    }
    let groups: Vec<((MoeSlabKey, MoeSlabKey, MoeSlabKey), Vec<usize>)> = group_map
        .into_iter()
        .map(|((_, k1, k3, k2), rs)| ((k1, k3, k2), rs))
        .collect();

    // Compute active-expert union and last-use group index for every `(proj_idx, key)`.
    let mut union_active: BTreeMap<(u8, MoeSlabKey), Vec<bool>> = BTreeMap::new();
    let mut last_group: BTreeMap<(u8, MoeSlabKey), usize> = BTreeMap::new();
    let mut any_ldlq = false;
    let mut w2_ldlq_active: Vec<bool> = Vec::new();
    for (gi, &((k1, k3, k2), ref rs)) in groups.iter().enumerate() {
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            last_group.insert((p_idx, key), gi);
            if key != MoeSlabKey::Raw {
                let entry = union_active.entry((p_idx, key)).or_default();
                for &r in rs {
                    merge_active_mask(entry, &active_masks[r]);
                }
                if matches!(key, MoeSlabKey::Quant { ldlq: true, .. }) {
                    any_ldlq = true;
                    if p_idx == 2 {
                        for &r in rs {
                            merge_active_mask(&mut w2_ldlq_active, &active_masks[r]);
                        }
                    }
                }
            }
        }
    }

    // Advance `cal_state` FIRST on GPU with raw NVFP4 weights so we capture GPU-computed routed
    // SwiGLU activations (`~0.15s` GPU vs `~8-10s` CPU `W1`/`W3` replay) for Hybrid LDLQ, and
    // download reference `x_ref` for Cross-Layer Ridge Drift Compensation when enabled.
    let mut gpu_slabs: BTreeMap<(u8, MoeSlabKey), Dsv41CudaStreamExpertSlab> = BTreeMap::new();
    let cal_reuses_raw_group = cal_state.is_some()
        && groups.first().is_some_and(|&(t, _)| {
            matches!(t, (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw))
        });

    let mut x_ref_cal: Option<(Vec<f32>, usize)> = None;
    let mut probe_raw_w2: Option<Dsv41CudaStreamExpertSlab> = None;

    let ldlq_factors = if let Some(cs) = cal_state.as_mut() {
        let qt = Instant::now();
        let raw_w1 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w1)?;
        let raw_w3 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w3)?;
        let raw_w2 = cuda_eval.upload_expert_slab(&lw.ffn.experts_w2)?;
        quant_secs += qt.elapsed().as_secs_f64();
        let ft = Instant::now();
        cuda_eval.run_layer_moe(
            dense_raw.as_ref().expect("dense_raw uploaded"),
            &raw_w1,
            &raw_w2,
            &raw_w3,
            cs,
        )?;
        cuda_eval.synchronize()?;
        fwd_secs += ft.elapsed().as_secs_f64();
        if any_comp_recipe
            || ldlq_cfg.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off
        {
            let qt = Instant::now();
            x_ref_cal = Some(cuda_eval.download_recipe_x_in_f32(cs, ldlq_cfg.cal_tokens)?);
            quant_secs += qt.elapsed().as_secs_f64();
        }
        let factors = if any_ldlq {
            let qt = Instant::now();
            let capture = cuda_eval.capture_last_moe_swiglu(
                cs,
                lw.layer_id,
                lw.ffn.experts_w1.num_experts(),
                ldlq_cfg.cal_tokens,
            )?;
            let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
            let f = collect_layer_ldlq_factors_from_gpu_swiglu_with_config(
                cfg, &capture, ldlq_cfg, w2_mask,
            );
            quant_secs += qt.elapsed().as_secs_f64();
            Some(f)
        } else {
            None
        };
        if cal_reuses_raw_group {
            gpu_slabs.insert((0, MoeSlabKey::Raw), raw_w1);
            gpu_slabs.insert((1, MoeSlabKey::Raw), raw_w3);
            gpu_slabs.insert((2, MoeSlabKey::Raw), raw_w2);
        } else if any_comp_recipe {
            probe_raw_w2 = Some(raw_w2);
        }
        factors
    } else if any_ldlq {
        let qt = Instant::now();
        let cal_src = if let Some(raw_idx) = raw_recipe_idx {
            &recipe_states[raw_idx]
        } else {
            &recipe_states[0]
        };
        let (x_ffn, cal_seq_n) =
            cuda_eval.download_recipe_x_in_f32(cal_src, ldlq_cfg.cal_tokens)?;
        let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
        let factors =
            collect_layer_ldlq_factors_with_config(cfg, lw, &x_ffn, cal_seq_n, ldlq_cfg, w2_mask);
        if ldlq_cfg.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off {
            x_ref_cal = Some((x_ffn, cal_seq_n));
        }
        quant_secs += qt.elapsed().as_secs_f64();
        Some(factors)
    } else {
        if ldlq_cfg.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off {
            let qt = Instant::now();
            let cal_src = if let Some(raw_idx) = raw_recipe_idx {
                &recipe_states[raw_idx]
            } else {
                &recipe_states[0]
            };
            x_ref_cal = Some(cuda_eval.download_recipe_x_in_f32(cal_src, ldlq_cfg.cal_tokens)?);
            quant_secs += qt.elapsed().as_secs_f64();
        }
        None
    };

    // 3. Execute each non-compensated group, quantizing & uploading each unique slab ONCE and
    //    dropping as soon as its last consumer group completes.
    let use_distill = ldlq_cfg.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off;
    let distill_ref_cache = if use_distill
        && let Some((ref x_cal, cal_n)) = x_ref_cal
        && groups
            .iter()
            .any(|&(t, _)| t != (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw))
    {
        let qt = Instant::now();
        let mut all_distill_active: Vec<bool> = Vec::new();
        for &(t, ref rs) in &groups {
            if t != (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw) {
                for &r in rs {
                    merge_active_mask(&mut all_distill_active, &active_masks[r]);
                }
            }
        }
        let ref_c = crate::dsv41_scale_distill::prepare_layer_distill_ref(
            cfg,
            lw.layer_id,
            &lw.ffn,
            x_cal,
            cal_n,
            (!all_distill_active.is_empty()).then_some(all_distill_active.as_slice()),
        )?;
        quant_secs += qt.elapsed().as_secs_f64();
        Some(ref_c)
    } else {
        None
    };
    let mut host_slab_cache: BTreeMap<(u8, MoeSlabKey), Dsv41ExpertWeight> = BTreeMap::new();

    for (gi, &((k1, k3, k2), ref rs)) in groups.iter().enumerate() {
        if use_distill && (k1, k3, k2) != (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw) {
            let qt = Instant::now();
            let mut group_mask: Vec<bool> = Vec::new();
            for &r in rs {
                merge_active_mask(&mut group_mask, &active_masks[r]);
            }
            let mask_opt = (!group_mask.is_empty()).then_some(group_mask.as_slice());

            // Quantize each unique base `(proj, MoeSlabKey)` ONCE across all distilled groups in
            // this layer, cloning the compact compressed slab before per-group scale distillation.
            for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
                if let MoeSlabKey::Quant {
                    fmt,
                    group_shift: gs,
                    ldlq,
                } = key
                    && let std::collections::btree_map::Entry::Vacant(entry) =
                        host_slab_cache.entry((p_idx, key))
                {
                    let src = match p_idx {
                        0 => &lw.ffn.experts_w1,
                        1 => &lw.ffn.experts_w3,
                        2 => &lw.ffn.experts_w2,
                        _ => unreachable!(),
                    };
                    let mask = union_active.get(&(p_idx, key)).map(Vec::as_slice);
                    let ldlq_ctx = if ldlq {
                        ldlq_factors.as_ref().map(|f| (proj_from_idx(p_idx), f))
                    } else {
                        None
                    };
                    let q_host = quantize_expert_slab_on_the_fly_with_cfg(
                        src, fmt, gs, auto_quant, mask, ldlq_ctx, ldlq_cfg,
                    )?;
                    entry.insert(q_host);
                }
            }

            let take_base = |p_idx: u8,
                             key: MoeSlabKey,
                             src: &Dsv41ExpertWeight,
                             cache: &mut BTreeMap<(u8, MoeSlabKey), Dsv41ExpertWeight>|
             -> Dsv41ExpertWeight {
                if key == MoeSlabKey::Raw {
                    src.clone()
                } else if last_group.get(&(p_idx, key)).copied() == Some(gi) {
                    cache
                        .remove(&(p_idx, key))
                        .expect("base host slab cached for distilled group")
                } else {
                    cache[&(p_idx, key)].clone()
                }
            };
            let mut q1_host = take_base(0, k1, &lw.ffn.experts_w1, &mut host_slab_cache);
            let mut q3_host = take_base(1, k3, &lw.ffn.experts_w3, &mut host_slab_cache);
            let mut q2_host = take_base(2, k2, &lw.ffn.experts_w2, &mut host_slab_cache);
            if let Some(ref ref_c) = distill_ref_cache {
                let _ = crate::dsv41_scale_distill::distill_layer_moe_scales_with_ref(
                    cfg,
                    ref_c,
                    &mut q1_host,
                    &mut q3_host,
                    &mut q2_host,
                    ldlq_cfg.scale_distill,
                    mask_opt,
                )?;
            }
            let w1_gpu = cuda_eval.upload_expert_slab(&q1_host)?;
            let w3_gpu = cuda_eval.upload_expert_slab(&q3_host)?;
            let w2_gpu = cuda_eval.upload_expert_slab(&q2_host)?;
            drop(q1_host);
            drop(q3_host);
            drop(q2_host);
            quant_secs += qt.elapsed().as_secs_f64();

            let ft = Instant::now();
            for &r in rs {
                let dense = select_dense(dense_modes[r]);
                cuda_eval.run_layer_moe(dense, &w1_gpu, &w2_gpu, &w3_gpu, &mut recipe_states[r])?;
            }
            cuda_eval.synchronize()?;
            fwd_secs += ft.elapsed().as_secs_f64();
            continue;
        }
        for (p_idx, key) in [(0u8, k1), (1u8, k3), (2u8, k2)] {
            if let std::collections::btree_map::Entry::Vacant(entry) = gpu_slabs.entry((p_idx, key))
            {
                let src_slab = match p_idx {
                    0 => &lw.ffn.experts_w1,
                    1 => &lw.ffn.experts_w3,
                    2 => &lw.ffn.experts_w2,
                    _ => unreachable!(),
                };
                let qt = Instant::now();
                let uploaded = match key {
                    MoeSlabKey::Raw => cuda_eval.upload_expert_slab(src_slab)?,
                    MoeSlabKey::Quant {
                        fmt,
                        group_shift: gs,
                        ldlq,
                    } => {
                        let mask = union_active.get(&(p_idx, key)).map(Vec::as_slice);
                        let ldlq_ctx = if ldlq {
                            ldlq_factors.as_ref().map(|f| (proj_from_idx(p_idx), f))
                        } else {
                            None
                        };
                        let q_host = quantize_expert_slab_on_the_fly_with_cfg(
                            src_slab, fmt, gs, auto_quant, mask, ldlq_ctx, ldlq_cfg,
                        )?;
                        let slab = cuda_eval.upload_expert_slab(&q_host)?;
                        drop(q_host);
                        slab
                    }
                };
                quant_secs += qt.elapsed().as_secs_f64();
                entry.insert(uploaded);
            }
        }

        let ft = Instant::now();
        let w1_gpu = &gpu_slabs[&(0, k1)];
        let w3_gpu = &gpu_slabs[&(1, k3)];
        let w2_gpu = &gpu_slabs[&(2, k2)];
        for &r in rs {
            let dense = select_dense(dense_modes[r]);
            cuda_eval.run_layer_moe(dense, w1_gpu, w2_gpu, w3_gpu, &mut recipe_states[r])?;
        }
        cuda_eval.synchronize()?;
        fwd_secs += ft.elapsed().as_secs_f64();

        // Immediately evict slabs whose last consumer group was `gi` (retaining `(2, Raw)` if
        // compensated recipes still need `raw_w2` for intra-layer SwiGLU probing).
        let evict_keys: Vec<(u8, MoeSlabKey)> = gpu_slabs
            .keys()
            .copied()
            .filter(|k| {
                last_group.get(k).copied() == Some(gi)
                    && !(any_comp_recipe && *k == (2, MoeSlabKey::Raw))
            })
            .collect();
        for ek in evict_keys {
            gpu_slabs.remove(&ek);
        }
    }

    if any_comp_recipe && probe_raw_w2.is_none() {
        probe_raw_w2 = gpu_slabs.remove(&(2, MoeSlabKey::Raw));
    }
    drop(gpu_slabs);
    drop(host_slab_cache);
    drop(distill_ref_cache);

    // 4. Execute each drift-compensated `+ldlq` recipe `r` with its own drifted calibration
    //    trajectory `cal_states_q[r]`:
    //    - Stage A: build `w13` (`H_qq` Cholesky + shrinkage-safe `comp_rot` from `(x_q, x_ref)`)
    //      and quantize/upload `q_w1` & `q_w3`.
    //    - Stage B: probe `(q_w1, raw_w2, q_w3)` on `cal_states_q[r]` (non-mutating) to capture
    //      exact intra-layer quantized SwiGLU activations for per-expert Block-256 `H_w2`, then
    //      quantize/upload `q_w2`.
    //    - Stage C: advance both `recipe_states[r]` (eval) and `cal_states_q[r]` (drifted cal)
    //      through `run_layer_moe` using `(q_w1, q_w2, q_w3)` and immediately evict the slabs.
    if any_comp_recipe {
        let (x_ref_full, ref_seq_len) = x_ref_cal
            .as_ref()
            .expect("x_ref_cal downloaded for compensated LDLQ");
        let raw_w2_for_probe = if let Some(slab) = probe_raw_w2 {
            slab
        } else {
            cuda_eval.upload_expert_slab(&lw.ffn.experts_w2)?
        };
        let dummy_ref_h = vec![0.0f32; cal_seq_len * cfg.hc_mult * cfg.hidden_size];
        let n_exp = lw.ffn.experts_w1.num_experts();
        let inter_dim = lw.ffn.experts_w1.out_dim();

        for r in 0..r_count {
            if !is_comp_recipe[r] {
                continue;
            }
            let cs_q = cal_states_q[r]
                .as_mut()
                .expect("compensated recipe has cal_state_q");
            let dense_r = select_dense(dense_modes[r]);
            let (k1, k3, k2) = recipe_slab_triple(lw, recipes[r].as_ref(), cfg.num_hidden_layers);

            // Merge BOTH eval active mask and drifted-cal active mask so zero experts routed by
            // `cs_q` are dropped when advancing `cs_q` through `run_layer_moe`.
            let mut merged_mask = active_masks[r].clone();
            if let Some(ref cm) = cal_q_masks[r] {
                merge_active_mask(&mut merged_mask, cm);
            }

            let qt = Instant::now();
            let (x_q_full, q_seq_len) =
                cuda_eval.download_recipe_x_in_f32(cs_q, ldlq_cfg.cal_tokens)?;
            let comp_seq = q_seq_len.min(*ref_seq_len);
            let comp_elems = comp_seq * cfg.hidden_size;
            let w13 = collect_w13_ldlq_factors_compensated(
                &x_q_full[..comp_elems],
                &x_ref_full[..comp_elems],
                comp_seq,
                cfg.hidden_size,
                ldlq_cfg.damp,
                ldlq_cfg.comp_alpha,
                ldlq_cfg.comp_damp,
            );
            let mut comp_factors = LayerLdlqFactors {
                w13,
                w2_pooled: Block256LdlqFactors::identity(inter_dim, ldlq_cfg.effective_w2_damp()),
                w2_experts: Vec::new(),
                num_dedicated_w2_experts: 0,
                num_pooled_w2_experts: n_exp,
            };

            let (mut q1_host_opt, mut slab_w1) = match k1 {
                MoeSlabKey::Raw => (None, cuda_eval.upload_expert_slab(&lw.ffn.experts_w1)?),
                MoeSlabKey::Quant {
                    fmt,
                    group_shift: gs,
                    ldlq,
                } => {
                    let ldlq_ctx = ldlq.then_some((proj_from_idx(0), &comp_factors));
                    let q_host = quantize_expert_slab_on_the_fly_with_cfg(
                        &lw.ffn.experts_w1,
                        fmt,
                        gs,
                        auto_quant,
                        Some(&merged_mask),
                        ldlq_ctx,
                        ldlq_cfg,
                    )?;
                    let slab = cuda_eval.upload_expert_slab(&q_host)?;
                    (use_distill.then_some(q_host), slab)
                }
            };
            let (mut q3_host_opt, mut slab_w3) = match k3 {
                MoeSlabKey::Raw => (None, cuda_eval.upload_expert_slab(&lw.ffn.experts_w3)?),
                MoeSlabKey::Quant {
                    fmt,
                    group_shift: gs,
                    ldlq,
                } => {
                    let ldlq_ctx = ldlq.then_some((proj_from_idx(1), &comp_factors));
                    let q_host = quantize_expert_slab_on_the_fly_with_cfg(
                        &lw.ffn.experts_w3,
                        fmt,
                        gs,
                        auto_quant,
                        Some(&merged_mask),
                        ldlq_ctx,
                        ldlq_cfg,
                    )?;
                    let slab = cuda_eval.upload_expert_slab(&q_host)?;
                    (use_distill.then_some(q_host), slab)
                }
            };
            quant_secs += qt.elapsed().as_secs_f64();

            let mut slab_w2 = match k2 {
                MoeSlabKey::Raw => None,
                MoeSlabKey::Quant {
                    fmt,
                    group_shift: gs,
                    ldlq,
                } => {
                    let qt_w2 = Instant::now();
                    if ldlq {
                        // Non-mutating GPU probe with `(slab_w1, raw_w2, slab_w3)` on `cs_q` captures
                        // exact intra-layer quantized SwiGLU activations `silu(Q_W1 x_q)*(Q_W3 x_q)`.
                        let _ = cuda_eval.eval_layer_moe_probe_rel_err(
                            dense_r,
                            &slab_w1,
                            &raw_w2_for_probe,
                            &slab_w3,
                            cs_q,
                            &dummy_ref_h,
                        )?;
                        cuda_eval.synchronize()?;
                        let capture_q = cuda_eval.capture_last_moe_swiglu(
                            cs_q,
                            lw.layer_id,
                            n_exp,
                            ldlq_cfg.cal_tokens,
                        )?;
                        let (w2_pooled, w2_experts, n_ded, n_pool) =
                            collect_w2_ldlq_factors_from_gpu_swiglu_with_config(
                                cfg,
                                &capture_q,
                                ldlq_cfg,
                                Some(&merged_mask),
                            );
                        comp_factors.w2_pooled = w2_pooled;
                        comp_factors.w2_experts = w2_experts;
                        comp_factors.num_dedicated_w2_experts = n_ded;
                        comp_factors.num_pooled_w2_experts = n_pool;
                    }
                    let ldlq_ctx = ldlq.then_some((proj_from_idx(2), &comp_factors));
                    let mut q2_host = quantize_expert_slab_on_the_fly_with_cfg(
                        &lw.ffn.experts_w2,
                        fmt,
                        gs,
                        auto_quant,
                        Some(&merged_mask),
                        ldlq_ctx,
                        ldlq_cfg,
                    )?;
                    if use_distill {
                        let mut q1_h = q1_host_opt
                            .take()
                            .unwrap_or_else(|| lw.ffn.experts_w1.clone());
                        let mut q3_h = q3_host_opt
                            .take()
                            .unwrap_or_else(|| lw.ffn.experts_w3.clone());
                        let _ = crate::dsv41_scale_distill::distill_layer_moe_scales(
                            cfg,
                            lw.layer_id,
                            &lw.ffn,
                            &mut q1_h,
                            &mut q3_h,
                            &mut q2_host,
                            &x_q_full[..comp_elems],
                            comp_seq,
                            ldlq_cfg.scale_distill,
                            Some(&merged_mask),
                        )?;
                        if ldlq_cfg.scale_distill
                            == crate::dsv41_scale_distill::ScaleDistillMode::BlockAdam
                        {
                            if k1 != MoeSlabKey::Raw {
                                slab_w1 = cuda_eval.upload_expert_slab(&q1_h)?;
                            }
                            if k3 != MoeSlabKey::Raw {
                                slab_w3 = cuda_eval.upload_expert_slab(&q3_h)?;
                            }
                        }
                    }
                    let slab = cuda_eval.upload_expert_slab(&q2_host)?;
                    quant_secs += qt_w2.elapsed().as_secs_f64();
                    Some(slab)
                }
            };
            drop(q1_host_opt);
            drop(q3_host_opt);
            let _ = &mut slab_w2;

            let ft = Instant::now();
            let w2_ref = slab_w2.as_ref().unwrap_or(&raw_w2_for_probe);
            cuda_eval.run_layer_moe(dense_r, &slab_w1, w2_ref, &slab_w3, &mut recipe_states[r])?;
            cuda_eval.run_layer_moe(dense_r, &slab_w1, w2_ref, &slab_w3, cs_q)?;
            cuda_eval.synchronize()?;
            fwd_secs += ft.elapsed().as_secs_f64();
            drop(slab_w2);
            drop(slab_w3);
            drop(slab_w1);
        }
        drop(raw_w2_for_probe);
    } else {
        drop(probe_raw_w2);
    }

    cuda_eval.synchronize()?;
    drop(dense_raw);
    drop(dense_nvfp4);
    drop(dense_t16k8);
    Ok((quant_secs, fwd_secs))
}

/// Evaluates an in-memory [`Dsv41ModelWeights`] on CUDA GPU by streaming 1 layer at a time.
pub fn eval_dsv41_streaming_weights_gpu(
    model: &Dsv41ModelWeights,
    tokens: &[u32],
    quant_override: Option<&Dsv41EvalQuantOverride>,
    ref_logits: Option<&Dsv41RefLogits>,
) -> Result<(Dsv41StreamingEvalReport, Vec<f32>)> {
    let recipes = vec![quant_override.cloned()];
    let (mut reps, mut logits) =
        eval_dsv41_multi_recipe_weights(model, tokens, &recipes, ref_logits, true)?;
    Ok((reps.remove(0), logits.remove(0)))
}
