//! CUDA GPU 1-layer-at-a-time streaming evaluator helpers and entrypoints.

use std::{collections::BTreeMap, time::Instant};

use anyhow::Result;
use half::bf16;

use super::{
    Dsv41EvalQuantOverride, Dsv41MultiRecipeEvalConfig, Dsv41RefLogits, Dsv41StreamingEvalConfig,
    Dsv41StreamingEvalReport,
    cpu_eval::{
        MoeSlabKey, eval_dsv41_multi_recipe_streaming_inner, eval_dsv41_multi_recipe_weights,
        merge_active_mask, proj_from_idx, recipe_slab_triple,
    },
    quant_sim::{encode_expert_slab_absvq_on_the_fly, quantize_expert_slab_on_the_fly},
    runner::StreamingDsv41Runner,
};
use crate::{
    absvq::MoeMatrixFormat,
    dsv41::{
        Dsv41Config,
        cuda::{Dsv41CudaStreamEval, Dsv41CudaStreamExpertSlab},
        weights::{Dsv41LayerWeights, Dsv41LinearWeight, Dsv41ModelWeights},
    },
    dsv41_ldlq::{Dsv41LdlqConfig, collect_layer_ldlq_factors},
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
        verbose: eval_cfg.verbose,
    };
    let mut reps = eval_dsv41_multi_recipe_streaming_inner(&multi_cfg, tokens, true)?;
    Ok(reps.remove(0))
}

const fn is_bf16_sim_key(key: MoeSlabKey) -> bool {
    matches!(
        key,
        MoeSlabKey::Quant {
            fmt: MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16,
            ..
        }
    )
}

const fn slab_triple_priority(triple: (MoeSlabKey, MoeSlabKey, MoeSlabKey)) -> u8 {
    if is_bf16_sim_key(triple.0) || is_bf16_sim_key(triple.1) || is_bf16_sim_key(triple.2) {
        2
    } else if matches!(triple, (MoeSlabKey::Raw, MoeSlabKey::Raw, MoeSlabKey::Raw)) {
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
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "coordinates GPU dense upload, per-recipe pre-MoE + router active masks, optional Hybrid LDLQ calibration, VRAM-ordered slab sharing, and immediate GPU slab eviction"
)]
pub(super) fn run_multi_recipe_layer_gpu(
    cfg: &Dsv41Config,
    lw: &Dsv41LayerWeights,
    recipes: &[Option<Dsv41EvalQuantOverride>],
    cuda_eval: &mut Dsv41CudaStreamEval,
    recipe_states: &mut [crate::dsv41::cuda::Dsv41CudaStreamRecipeState],
    auto_quant: &AutoAbsVqQuantizer,
    ldlq_cfg: &Dsv41LdlqConfig,
    cal_runner: Option<&mut StreamingDsv41Runner>,
) -> Result<(f64, f64)> {
    let r_count = recipes.len();
    let dense_flags: Vec<bool> = recipes
        .iter()
        .map(|r| r.as_ref().is_some_and(Dsv41EvalQuantOverride::dense_nvfp4))
        .collect();
    let need_dense_raw = dense_flags.iter().any(|&f| !f);
    let need_dense_nvfp4 = dense_flags.iter().any(|&f| f);

    let q_t0 = Instant::now();
    let dense_raw = if need_dense_raw {
        Some(cuda_eval.upload_dense_layer(lw, false)?)
    } else {
        None
    };
    let dense_nvfp4 = if need_dense_nvfp4 {
        Some(cuda_eval.upload_dense_layer(lw, true)?)
    } else {
        None
    };
    let mut quant_secs = q_t0.elapsed().as_secs_f64();

    // 1. Run GPU pre-MoE for every recipe, collecting exact active-expert masks from GPU router.
    let fwd_t0 = Instant::now();
    let mut active_masks = Vec::with_capacity(r_count);
    for r in 0..r_count {
        let dense = if dense_flags[r] {
            dense_nvfp4.as_ref().expect("dense_nvfp4 uploaded")
        } else {
            dense_raw.as_ref().expect("dense_raw uploaded")
        };
        active_masks.push(cuda_eval.run_layer_pre_moe(dense, &mut recipe_states[r])?);
    }
    let mut fwd_secs = fwd_t0.elapsed().as_secs_f64();

    // 2. Group recipes by `(w1_key, w3_key, w2_key)`, ordered Raw -> Compact -> Bf16Sim so
    //    compact slabs are evicted before any large simulated BF16 slab (`AbsVq8d256/8d16`).
    let mut group_map: BTreeMap<(u8, MoeSlabKey, MoeSlabKey, MoeSlabKey), Vec<usize>> =
        BTreeMap::new();
    for (r, ov) in recipes.iter().enumerate() {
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

    // Collect Hybrid LDLQ factors once per layer when any recipe in the sweep uses LDLQ.
    let ldlq_factors = if let Some(cal) = cal_runner {
        let qt = Instant::now();
        let cal_pre = cal.run_layer_pre_moe(cfg, lw, None)?;
        let factors = if any_ldlq {
            let w2_mask = (!w2_ldlq_active.is_empty()).then_some(w2_ldlq_active.as_slice());
            Some(collect_layer_ldlq_factors(
                cfg,
                lw,
                &cal_pre.x_in,
                cal.seq_len,
                ldlq_cfg.damp,
                ldlq_cfg.min_expert_tokens,
                w2_mask,
            ))
        } else {
            None
        };
        cal.run_layer_moe(cfg, &lw.ffn, lw.layer_id, cal_pre);
        quant_secs += qt.elapsed().as_secs_f64();
        factors
    } else {
        None
    };

    // 3. Execute each group, quantizing & uploading each unique slab ONCE and dropping as soon as
    //    its last consumer group completes.
    let mut gpu_slabs: BTreeMap<(u8, MoeSlabKey), Dsv41CudaStreamExpertSlab> = BTreeMap::new();
    for (gi, &((k1, k3, k2), ref rs)) in groups.iter().enumerate() {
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
                        fmt: fmt @ (MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16),
                        group_shift: gs,
                        ldlq,
                    } => {
                        let mask = union_active.get(&(p_idx, key)).map(Vec::as_slice);
                        let ldlq_ctx = if ldlq {
                            ldlq_factors.as_ref().map(|f| (proj_from_idx(p_idx), f))
                        } else {
                            None
                        };
                        let enc = encode_expert_slab_absvq_on_the_fly(
                            src_slab, fmt, gs, auto_quant, mask, ldlq_ctx,
                        )?;
                        cuda_eval.upload_absvq8d_as_bf16(
                            &enc.codes,
                            &enc.scales,
                            fmt == MoeMatrixFormat::AbsVq8d16,
                            src_slab.num_experts(),
                            enc.active_list.as_deref(),
                            src_slab.out_dim(),
                            src_slab.in_dim(),
                            gs,
                        )?
                    }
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
                        let q_host = quantize_expert_slab_on_the_fly(
                            src_slab, fmt, gs, auto_quant, mask, ldlq_ctx,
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
            let dense = if dense_flags[r] {
                dense_nvfp4.as_ref().expect("dense_nvfp4 uploaded")
            } else {
                dense_raw.as_ref().expect("dense_raw uploaded")
            };
            cuda_eval.run_layer_moe(dense, w1_gpu, w2_gpu, w3_gpu, &mut recipe_states[r])?;
        }
        cuda_eval.synchronize()?;
        fwd_secs += ft.elapsed().as_secs_f64();

        // Immediately evict slabs whose last consumer group was `gi`.
        let evict_keys: Vec<(u8, MoeSlabKey)> = gpu_slabs
            .keys()
            .copied()
            .filter(|k| last_group.get(k).copied() == Some(gi))
            .collect();
        for ek in evict_keys {
            gpu_slabs.remove(&ek);
        }
    }

    cuda_eval.synchronize()?;
    drop(gpu_slabs);
    drop(dense_raw);
    drop(dense_nvfp4);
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
