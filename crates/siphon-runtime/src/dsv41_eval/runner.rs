//! 1-layer-at-a-time streaming CPU forward engine for DeepSeek-V4.1.

use anyhow::{Result, ensure};

use super::{
    DenseQuantMode, Dsv41EvalQuantOverride,
    quant_sim::{
        detect_active_experts, quantize_expert_slab_on_the_fly_with_cfg, simulate_linear_nvfp4,
        simulate_linear_t16k8,
    },
};
use crate::{
    dsv41::{
        Dsv41Config,
        cpu::{
            apply_rope_inplace, grouped_wo_a_wo_b, hc_mixes, hc_post, hc_pre, moe_forward_token,
            precompute_rope_inv_freq, rms_norm_f32, select_candidate_blocks, sigmoid_f32,
            sparse_attn_single_token,
        },
        weights::{Dsv41LayerWeights, Dsv41LinearWeight, Dsv41MoeWeights},
    },
    dsv41_ldlq::{Dsv41LdlqConfig, LdlqExpertProj, collect_layer_ldlq_factors_with_config},
    dsv41_pack::AutoAbsVqQuantizer,
    engram::NgramHashState,
};

// ---------------------------------------------------------------------------
// 1-Layer-at-a-Time Streaming Forward Engine
// ---------------------------------------------------------------------------

/// Pre-computed dense simulated weights (`NVFP4` or `T16K8`) shared across all recipes using
/// that dense mode at one layer on CPU (zero cloning of routed expert slabs).
pub(super) struct CpuDenseNvfp4Overrides {
    wq_b: Dsv41LinearWeight,
    wo_a: Dsv41LinearWeight,
    wo_b: Dsv41LinearWeight,
    pub(super) shared_w1: Dsv41LinearWeight,
    pub(super) shared_w2: Dsv41LinearWeight,
    pub(super) shared_w3: Dsv41LinearWeight,
}

impl CpuDenseNvfp4Overrides {
    pub(super) fn from_layer(lw: &Dsv41LayerWeights, mode: DenseQuantMode) -> Self {
        let sim = |lin: &Dsv41LinearWeight| match mode {
            DenseQuantMode::Nvfp4 => simulate_linear_nvfp4(lin),
            DenseQuantMode::T16K8 => simulate_linear_t16k8(lin),
            DenseQuantMode::Fp8 => lin.clone(),
        };
        Self {
            wq_b: sim(&lw.attn.wq_b),
            wo_a: sim(&lw.attn.wo_a),
            wo_b: sim(&lw.attn.wo_b),
            shared_w1: sim(&lw.ffn.shared_w1),
            shared_w2: sim(&lw.ffn.shared_w2),
            shared_w3: sim(&lw.ffn.shared_w3),
        }
    }
}

/// Intermediate per-recipe activation state between CPU pre-MoE and MoE execution.
pub(super) struct CpuPreMoeState {
    pub(super) x_in: Vec<f32>,
    next_pre_mix: Vec<f32>,
    ffn_posts: Vec<f32>,
    ffn_combs: Vec<f32>,
    pub(super) active_mask: Vec<bool>,
}

pub(super) struct StreamingDsv41Runner {
    pub(super) seq_len: usize,
    h: Vec<f32>,
    pre_mix: Vec<f32>,
    swa_inv_freq: Vec<f32>,
    compress_inv_freq: Vec<f32>,
    engram_hashes: Option<Vec<Vec<u64>>>,
    active_compress_kv: Vec<f32>,
    active_index_k: Vec<f32>,
    active_topk_idxs: Vec<Vec<usize>>,
    active_candidates: Vec<Vec<bool>>,
}

impl StreamingDsv41Runner {
    pub(super) fn new(
        cfg: &Dsv41Config,
        embed: &Dsv41LinearWeight,
        tokens: &[u32],
        engram_token_map: Option<&(Vec<i32>, usize)>,
    ) -> Result<Self> {
        let seq_len = tokens.len();
        ensure!(seq_len > 0, "tokens must be non-empty");
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;

        let mut h = vec![0.0_f32; seq_len * hc * d];
        let mut row = vec![0.0_f32; d];
        for (t, &tok) in tokens.iter().enumerate() {
            embed.embed_row(tok as usize, &mut row)?;
            for c in 0..hc {
                h[(t * hc + c) * d..(t * hc + c + 1) * d].copy_from_slice(&row);
            }
        }
        let mut pre_mix = vec![0.0_f32; seq_len * hc];
        for t in 0..seq_len {
            pre_mix[t * hc] = 1.0;
        }

        let swa_inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            0,
            1.0,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let compress_inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.compress_rope_theta,
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );

        let engram_hashes = if let Some(layout) = cfg.engram_layout()? {
            let (token_map, compressed_vocab) = engram_token_map
                .ok_or_else(|| anyhow::anyhow!("engram layers configured without token map"))?;
            let mut hash_state = NgramHashState::new(
                layout,
                token_map.clone(),
                *compressed_vocab,
                cfg.engram_pad_token_id,
            )?;
            Some(hash_state.hash_tokens(tokens, 0, None)?)
        } else {
            None
        };

        Ok(Self {
            seq_len,
            h,
            pre_mix,
            swa_inv_freq,
            compress_inv_freq,
            engram_hashes,
            active_compress_kv: Vec::new(),
            active_index_k: Vec::new(),
            active_topk_idxs: vec![Vec::new(); seq_len],
            active_candidates: vec![Vec::new(); seq_len],
        })
    }

    /// Executes one backbone layer `lw` across all `seq_len` tokens with optional on-the-fly
    /// quantization (including Hybrid Hessian LDLQ), updating `self.h`, `self.pre_mix`, and
    /// active shared KV/indexer state.
    pub(super) fn run_layer(
        &mut self,
        cfg: &Dsv41Config,
        lw: &mut Dsv41LayerWeights,
        quant_override: Option<&Dsv41EvalQuantOverride>,
        auto_quant: &AutoAbsVqQuantizer,
        ldlq_cfg: &Dsv41LdlqConfig,
    ) -> Result<()> {
        let layer_id = lw.layer_id;
        match quant_override.map_or(DenseQuantMode::Fp8, Dsv41EvalQuantOverride::dense_mode) {
            DenseQuantMode::Fp8 => {}
            DenseQuantMode::Nvfp4 => {
                lw.attn.wq_b = simulate_linear_nvfp4(&lw.attn.wq_b);
                lw.attn.wo_a = simulate_linear_nvfp4(&lw.attn.wo_a);
                lw.attn.wo_b = simulate_linear_nvfp4(&lw.attn.wo_b);
                lw.ffn.shared_w1 = simulate_linear_nvfp4(&lw.ffn.shared_w1);
                lw.ffn.shared_w2 = simulate_linear_nvfp4(&lw.ffn.shared_w2);
                lw.ffn.shared_w3 = simulate_linear_nvfp4(&lw.ffn.shared_w3);
            }
            DenseQuantMode::T16K8 => {
                lw.attn.wq_b = simulate_linear_t16k8(&lw.attn.wq_b);
                lw.attn.wo_a = simulate_linear_t16k8(&lw.attn.wo_a);
                lw.attn.wo_b = simulate_linear_t16k8(&lw.attn.wo_b);
                lw.ffn.shared_w1 = simulate_linear_t16k8(&lw.ffn.shared_w1);
                lw.ffn.shared_w2 = simulate_linear_t16k8(&lw.ffn.shared_w2);
                lw.ffn.shared_w3 = simulate_linear_t16k8(&lw.ffn.shared_w3);
            }
        }
        let pre = self.run_layer_pre_moe(cfg, lw, None)?;
        if let Some(ov) = quant_override
            && let Some((w1_f, w3_f, w2_f, gs)) =
                ov.layer_moe_formats(layer_id, cfg.num_hidden_layers)
        {
            let use_ldlq = ldlq_cfg.enabled || ov.uses_ldlq();
            let needs_ldlq = use_ldlq
                && [w1_f, w3_f, w2_f]
                    .iter()
                    .any(|&f| f.rotated_chunk_bytes().is_some());
            let ldlq_factors = if needs_ldlq {
                let cal_len = self.seq_len.min(ldlq_cfg.cal_tokens.max(1));
                Some(collect_layer_ldlq_factors_with_config(
                    cfg,
                    lw,
                    &pre.x_in[..cal_len * cfg.hidden_size],
                    cal_len,
                    ldlq_cfg,
                    Some(&pre.active_mask),
                ))
            } else {
                None
            };
            let q_w1 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w1,
                w1_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W1, f)),
                ldlq_cfg,
            )?;
            let q_w3 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w3,
                w3_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W3, f)),
                ldlq_cfg,
            )?;
            let q_w2 = quantize_expert_slab_on_the_fly_with_cfg(
                &lw.ffn.experts_w2,
                w2_f,
                gs,
                auto_quant,
                Some(&pre.active_mask),
                ldlq_factors.as_ref().map(|f| (LdlqExpertProj::W2, f)),
                ldlq_cfg,
            )?;
            let mut q_w1 = q_w1;
            let mut q_w3 = q_w3;
            let mut q_w2 = q_w2;
            if ldlq_cfg.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off {
                let cal_len = self.seq_len.min(ldlq_cfg.cal_tokens.max(1));
                let _ = crate::dsv41_scale_distill::distill_layer_moe_scales(
                    cfg,
                    layer_id,
                    &lw.ffn,
                    &mut q_w1,
                    &mut q_w3,
                    &mut q_w2,
                    &pre.x_in[..cal_len * cfg.hidden_size],
                    cal_len,
                    ldlq_cfg.scale_distill,
                    Some(&pre.active_mask),
                )?;
            }
            lw.ffn.experts_w1 = q_w1;
            lw.ffn.experts_w3 = q_w3;
            lw.ffn.experts_w2 = q_w2;
        }
        self.run_layer_moe(cfg, &lw.ffn, layer_id, pre);
        Ok(())
    }

    /// Runs Engram + Attention + Post-Attn + FFN pre-norm + router active-expert detection on CPU
    /// without mutating `lw` (reusable across multiple recipes at layer `l`).
    #[expect(
        clippy::too_many_lines,
        reason = "implements exact 1-layer DeepSeek-V4.1 streaming pre-MoE forward (Engram + mHC + SWA/Compressor/Indexer + grouped Wo + FFN pre-norm) matching Dsv41CpuEngine"
    )]
    pub(super) fn run_layer_pre_moe(
        &mut self,
        cfg: &Dsv41Config,
        lw: &Dsv41LayerWeights,
        dense_ov: Option<&CpuDenseNvfp4Overrides>,
    ) -> Result<CpuPreMoeState> {
        let layer_id = lw.layer_id;
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();
        let query_b_w = dense_ov.map_or(&lw.attn.wq_b, |o| &o.wq_b);
        let o_proj_first = dense_ov.map_or(&lw.attn.wo_a, |o| &o.wo_a);
        let o_proj_second = dense_ov.map_or(&lw.attn.wo_b, |o| &o.wo_b);

        // 1. Engram (exact match to Dsv41CpuEngine).
        if let Some(ref eng) = lw.engram {
            let hashes = self
                .engram_hashes
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("layer {layer_id}: missing engram hashes"))?
                [eng.layer_hash_index]
                .as_slice();
            let n_cols = hashes.len() / seq_len;
            let e_hd = cfg.engram_head_dim;
            let mut rows_f32 = vec![0.0_f32; hashes.len() * e_hd];
            eng.table.fetch_rows_f32(hashes, &mut rows_f32)?;
            let mut kv_out = vec![0.0_f32; (hc + 1) * d];
            let inv_sqrt_d = 1.0 / (d as f32).sqrt();
            for t in 0..seq_len {
                let emb_slice = &rows_f32[t * n_cols * e_hd..(t + 1) * n_cols * e_hd];
                eng.wkv.matvec(emb_slice, &mut kv_out);
                let value = &kv_out[hc * d..(hc + 1) * d];
                for c in 0..hc {
                    let key_c = &kv_out[c * d..(c + 1) * d];
                    let h_c = &mut self.h[(t * hc + c) * d..(t * hc + c + 1) * d];
                    let qw = &eng.q_weight[c * d..(c + 1) * d];
                    let kw = &eng.k_weight[c * d..(c + 1) * d];
                    let mut h_ss = 0.0_f32;
                    let mut k_ss = 0.0_f32;
                    let mut dot = 0.0_f32;
                    for j in 0..d {
                        h_ss = h_c[j].mul_add(h_c[j], h_ss);
                        k_ss = key_c[j].mul_add(key_c[j], k_ss);
                        dot += h_c[j] * (qw[j] * kw[j]) * key_c[j];
                    }
                    let rstd = (h_ss / (d as f32) + cfg.rms_norm_eps).sqrt().recip()
                        * (k_ss / (d as f32) + cfg.rms_norm_eps).sqrt().recip();
                    let scaled = dot * rstd * inv_sqrt_d;
                    let gate = sigmoid_f32(scaled.abs().max(1e-6).sqrt().copysign(scaled));
                    for j in 0..d {
                        h_c[j] += gate * value[j];
                    }
                }
            }
        }

        // 2. Attention pre-projections (parallel over tokens t).
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let is_idx_src = cfg.is_index_source(layer_id);
        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);
        let inv_freq: &[f32] = if ratio > 0 {
            &self.compress_inv_freq
        } else {
            &self.swa_inv_freq
        };

        let mut attn_pres = vec![0.0_f32; seq_len * hc];
        let mut attn_posts = vec![0.0_f32; seq_len * hc];
        let mut attn_combs = vec![0.0_f32; seq_len * hc * hc];
        let mut x_in = vec![0.0_f32; seq_len * d];
        let mut q_lora_all = vec![0.0_f32; seq_len * qr_dim];
        let mut query_all = vec![0.0_f32; seq_len * nh * hd];
        let mut swa_kv_all = vec![0.0_f32; seq_len * hd];

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);

        {
            let h_ref = &self.h;
            let pre_mix_ref = &self.pre_mix;
            let lw_ref = lw;
            std::thread::scope(|scope| {
                let mut pre_rem = attn_pres.as_mut_slice();
                let mut post_rem = attn_posts.as_mut_slice();
                let mut comb_rem = attn_combs.as_mut_slice();
                let mut xin_rem = x_in.as_mut_slice();
                let mut q_lora_rem = q_lora_all.as_mut_slice();
                let mut query_rem = query_all.as_mut_slice();
                let mut kv_rem = swa_kv_all.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (pre_chunk, pre_next) = pre_rem.split_at_mut(take * hc);
                    let (post_chunk, post_next) = post_rem.split_at_mut(take * hc);
                    let (comb_chunk, comb_next) = comb_rem.split_at_mut(take * hc * hc);
                    let (xin_chunk, xin_next) = xin_rem.split_at_mut(take * d);
                    let (q_lora_chunk, q_lora_next) = q_lora_rem.split_at_mut(take * qr_dim);
                    let (query_chunk, query_next) = query_rem.split_at_mut(take * nh * hd);
                    let (kv_chunk, kv_next) = kv_rem.split_at_mut(take * hd);
                    pre_rem = pre_next;
                    post_rem = post_next;
                    comb_rem = comb_next;
                    xin_rem = xin_next;
                    q_lora_rem = q_lora_next;
                    query_rem = query_next;
                    kv_rem = kv_next;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut norm_tmp = vec![0.0_f32; d];
                        let mut qr_raw = vec![0.0_f32; qr_dim];
                        let mut wkv_raw = vec![0.0_f32; hd];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            let ht = &h_ref[pos * hc * d..(pos + 1) * hc * d];
                            let (ap, apo, ac) = hc_mixes(
                                ht,
                                hc,
                                &lw_ref.hc_attn,
                                cfg.hc_sinkhorn_iters,
                                cfg.hc_eps,
                                cfg.rms_norm_eps,
                            );
                            pre_chunk[lt * hc..(lt + 1) * hc].copy_from_slice(&ap);
                            post_chunk[lt * hc..(lt + 1) * hc].copy_from_slice(&apo);
                            comb_chunk[lt * hc * hc..(lt + 1) * hc * hc].copy_from_slice(&ac);

                            hc_pre(
                                ht,
                                &pre_mix_ref[pos * hc..(pos + 1) * hc],
                                hc,
                                d,
                                &mut norm_tmp,
                            );
                            let xt = &mut xin_chunk[lt * d..(lt + 1) * d];
                            rms_norm_f32(&norm_tmp, &lw_ref.attn_norm, cfg.rms_norm_eps, xt);

                            lw_ref.attn.wq_a.matvec(xt, &mut qr_raw);
                            let qrt = &mut q_lora_chunk[lt * qr_dim..(lt + 1) * qr_dim];
                            rms_norm_f32(&qr_raw, &lw_ref.attn.q_norm, cfg.rms_norm_eps, qrt);
                            let qt = &mut query_chunk[lt * nh * hd..(lt + 1) * nh * hd];
                            query_b_w.matvec(qrt, qt);
                            for head_i in 0..nh {
                                apply_rope_inplace(
                                    &mut qt[head_i * hd..(head_i + 1) * hd],
                                    inv_freq,
                                    pos,
                                    false,
                                );
                            }

                            lw_ref.attn.wkv.matvec(xt, &mut wkv_raw);
                            let kvt = &mut kv_chunk[lt * hd..(lt + 1) * hd];
                            rms_norm_f32(&wkv_raw, &lw_ref.attn.kv_norm, cfg.rms_norm_eps, kvt);
                            apply_rope_inplace(kvt, inv_freq, pos, false);
                        }
                    });
                }
            });
        }

        // 3. Build shared compressed KV & Indexer K when `is_kv_src`, then compute topk_idxs when `is_idx_src`.
        if ratio > 0 {
            if is_kv_src {
                let comp = lw.attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                let indexer_k = if is_idx_src {
                    lw.attn.indexer.as_ref().filter(|ix| ix.owns_k)
                } else {
                    None
                };
                self.active_compress_kv.clear();
                self.active_index_k.clear();

                let mut comp_kv_state = if ratio > 1 {
                    vec![0.0_f32; ratio * hd]
                } else {
                    Vec::new()
                };
                let mut comp_score_state = if ratio > 1 {
                    vec![f32::NEG_INFINITY; ratio * hd]
                } else {
                    Vec::new()
                };

                for t in 0..seq_len {
                    let xt = &x_in[t * d..(t + 1) * d];
                    let mut pre_rope_latent: Option<Vec<f32>> = None;
                    if ratio == 1 {
                        let mut raw = vec![0.0_f32; hd];
                        let mut normed = vec![0.0_f32; hd];
                        comp.wkv.matvec(xt, &mut raw);
                        rms_norm_f32(&raw, &comp.norm, cfg.rms_norm_eps, &mut normed);
                        pre_rope_latent = Some(normed);
                    } else {
                        let wgate = comp
                            .wgate
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                        let mut kv_t = vec![0.0_f32; hd];
                        let mut sc_t = vec![0.0_f32; hd];
                        comp.wkv.matvec(xt, &mut kv_t);
                        wgate.matvec(xt, &mut sc_t);
                        let c_slot = t % ratio;
                        comp_kv_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&kv_t);
                        comp_score_state[c_slot * hd..(c_slot + 1) * hd].copy_from_slice(&sc_t);
                        if (t + 1).is_multiple_of(ratio) {
                            let mut pooled = vec![0.0_f32; hd];
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0_f32;
                                let mut val = 0.0_f32;
                                for s in 0..ratio {
                                    let e = (comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            let mut normed = vec![0.0_f32; hd];
                            rms_norm_f32(&pooled, &comp.norm, cfg.rms_norm_eps, &mut normed);
                            pre_rope_latent = Some(normed);
                        }
                    }

                    if let Some(mut latent) = pre_rope_latent {
                        if let Some(ix) = indexer_k {
                            let idx_hd = cfg.index_head_dim;
                            let wk = ix.wk.as_ref().expect("indexer owns wk");
                            let kn = ix.k_norm.as_ref().expect("indexer owns k_norm");
                            let mut k_raw = vec![0.0_f32; idx_hd];
                            let mut k_vec = vec![0.0_f32; idx_hd];
                            wk.matvec(&latent, &mut k_raw);
                            rms_norm_f32(&k_raw, kn, cfg.rms_norm_eps, &mut k_vec);
                            apply_rope_inplace(&mut k_vec, inv_freq, t + 1 - ratio, false);
                            self.active_index_k.extend_from_slice(&k_vec);
                        }
                        apply_rope_inplace(&mut latent, inv_freq, t + 1 - ratio, false);
                        self.active_compress_kv.extend_from_slice(&latent);
                    }
                }
            }

            if is_idx_src {
                let indexer = lw.attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;
                let w_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                let index_k_ref = &self.active_index_k;
                let x_in_ref = &x_in;
                let qr_all_ref = &q_lora_all;
                let cands_read = &self.active_candidates;

                let mut new_topks = vec![Vec::new(); seq_len];
                let mut new_cands = if is_cand_src {
                    vec![Vec::new(); seq_len]
                } else {
                    Vec::new()
                };

                std::thread::scope(|scope| {
                    let mut tk_rem = new_topks.as_mut_slice();
                    let mut cd_rem = new_cands.as_mut_slice();
                    let mut t0 = 0usize;
                    while t0 < seq_len {
                        let take = chunk_t.min(seq_len - t0);
                        let (tk_c, tk_n) = tk_rem.split_at_mut(take);
                        tk_rem = tk_n;
                        let cd_c = if is_cand_src {
                            let (c, n) = cd_rem.split_at_mut(take);
                            cd_rem = n;
                            Some(c)
                        } else {
                            None
                        };
                        let start_t = t0;
                        t0 += take;
                        scope.spawn(move || {
                            let mut iq = vec![0.0_f32; idx_nh * idx_hd];
                            let mut iw = vec![0.0_f32; idx_nh];
                            let mut cd_c = cd_c;
                            for lt in 0..take {
                                let pos = start_t + lt;
                                let comp_len = (pos + 1) / ratio;
                                if comp_len == 0 {
                                    continue;
                                }
                                let qrt = &qr_all_ref[pos * qr_dim..(pos + 1) * qr_dim];
                                let xt = &x_in_ref[pos * d..(pos + 1) * d];
                                indexer.wq_b.matvec(qrt, &mut iq);
                                for head_i in 0..idx_nh {
                                    apply_rope_inplace(
                                        &mut iq[head_i * idx_hd..(head_i + 1) * idx_hd],
                                        inv_freq,
                                        pos,
                                        false,
                                    );
                                }
                                indexer.weights_proj.matvec(xt, &mut iw);
                                for w in &mut iw {
                                    *w *= w_scale;
                                }
                                let mut scores = vec![0.0_f32; comp_len];
                                for j in 0..comp_len {
                                    let kj = &index_k_ref[j * idx_hd..(j + 1) * idx_hd];
                                    let mut s = 0.0_f32;
                                    for head_i in 0..idx_nh {
                                        let qh = &iq[head_i * idx_hd..(head_i + 1) * idx_hd];
                                        let mut dot = 0.0_f32;
                                        for (&qv, &kv) in qh.iter().zip(kj) {
                                            dot = qv.mul_add(kv, dot);
                                        }
                                        if dot > 0.0 {
                                            s = dot.mul_add(iw[head_i], s);
                                        }
                                    }
                                    scores[j] = s;
                                }
                                if let Some(ref mut cands_slice) = cd_c {
                                    cands_slice[lt] = select_candidate_blocks(
                                        &scores,
                                        comp_len,
                                        cfg.candidate_topk_blocks,
                                        cfg.candidate_block_size,
                                    );
                                } else if uses_cands {
                                    let cands = &cands_read[pos];
                                    for (j, sc) in scores.iter_mut().enumerate().take(comp_len) {
                                        if !cands.get(j).copied().unwrap_or(false) {
                                            *sc = f32::NEG_INFINITY;
                                        }
                                    }
                                }
                                let mut ranked: Vec<(usize, f32)> = scores
                                    .iter()
                                    .copied()
                                    .enumerate()
                                    .filter(|&(_, s)| s.is_finite())
                                    .collect();
                                ranked.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                let keep = cfg.index_topk.min(ranked.len());
                                let mut picks: Vec<usize> =
                                    ranked[..keep].iter().map(|&(idx, _)| idx).collect();
                                picks.sort_unstable();
                                tk_c[lt] = picks;
                            }
                        });
                    }
                });
                self.active_topk_idxs = new_topks;
                if is_cand_src {
                    self.active_candidates = new_cands;
                }
            }
        }

        // 4. Sparse attention + inverse RoPE + grouped wo_a/wo_b + hc_post (parallel over tokens).
        let mut h_next = vec![0.0_f32; seq_len * hc * d];
        {
            let h_ref = &self.h;
            let q_ref = &query_all;
            let swa_ref = &swa_kv_all;
            let comp_ref = &self.active_compress_kv;
            let topk_ref = &self.active_topk_idxs;
            let apo_ref = &attn_posts;
            let ac_ref = &attn_combs;
            let lw_ref = lw;

            std::thread::scope(|scope| {
                let mut hn_rem = h_next.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (hn_c, hn_n) = hn_rem.split_at_mut(take * hc * d);
                    hn_rem = hn_n;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut attn_o = vec![0.0_f32; nh * hd];
                        let mut sub_out = vec![0.0_f32; d];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            let win_valid = (pos + 1).min(win);
                            let comp_picks: &[usize] = if ratio > 0 { &topk_ref[pos] } else { &[] };
                            let mut key_slices: Vec<&[f32]> =
                                Vec::with_capacity(win_valid + comp_picks.len());
                            // Match Dsv41CpuEngine's exact ring-buffer slot order 0..win_valid!
                            for s in 0..win_valid {
                                let src_pos = if pos < win {
                                    s
                                } else {
                                    // Most recent position <= pos with (p % win) == s.
                                    let rem = pos % win;
                                    if s <= rem {
                                        pos - (rem - s)
                                    } else {
                                        pos - (win - (s - rem))
                                    }
                                };
                                key_slices.push(&swa_ref[src_pos * hd..(src_pos + 1) * hd]);
                            }
                            for &c_idx in comp_picks {
                                key_slices.push(&comp_ref[c_idx * hd..(c_idx + 1) * hd]);
                            }
                            sparse_attn_single_token(
                                &q_ref[pos * nh * hd..(pos + 1) * nh * hd],
                                nh,
                                hd,
                                &key_slices,
                                &lw_ref.attn.attn_sink,
                                scale,
                                &mut attn_o,
                            );
                            grouped_wo_a_wo_b(
                                &mut attn_o,
                                nh,
                                hd,
                                inv_freq,
                                pos,
                                cfg.o_groups,
                                cfg.o_lora_rank,
                                o_proj_first,
                                o_proj_second,
                                &mut sub_out,
                            );
                            hc_post(
                                &sub_out,
                                &h_ref[pos * hc * d..(pos + 1) * hc * d],
                                &apo_ref[pos * hc..(pos + 1) * hc],
                                &ac_ref[pos * hc * hc..(pos + 1) * hc * hc],
                                hc,
                                d,
                                &mut hn_c[lt * hc * d..(lt + 1) * hc * d],
                            );
                        }
                    });
                }
            });
        }
        std::mem::swap(&mut self.h, &mut h_next);

        // 5. FFN/MoE pre-norm + router detection -> optional on-the-fly MoE quantization -> parallel MoE!
        let mut next_pre_mix = vec![0.0_f32; seq_len * hc];
        let mut ffn_posts = vec![0.0_f32; seq_len * hc];
        let mut ffn_combs = vec![0.0_f32; seq_len * hc * hc];
        let mut norm_tmp = vec![0.0_f32; d];
        for t in 0..seq_len {
            let ht = &self.h[t * hc * d..(t + 1) * hc * d];
            let (fp, fpo, fc) = hc_mixes(
                ht,
                hc,
                &lw.hc_ffn,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            );
            next_pre_mix[t * hc..(t + 1) * hc].copy_from_slice(&fp);
            ffn_posts[t * hc..(t + 1) * hc].copy_from_slice(&fpo);
            ffn_combs[t * hc * hc..(t + 1) * hc * hc].copy_from_slice(&fc);
            hc_pre(ht, &attn_pres[t * hc..(t + 1) * hc], hc, d, &mut norm_tmp);
            rms_norm_f32(
                &norm_tmp,
                &lw.ffn_norm,
                cfg.rms_norm_eps,
                &mut x_in[t * d..(t + 1) * d],
            );
        }

        let active_mask = detect_active_experts(cfg, lw, &x_in, seq_len);
        Ok(CpuPreMoeState {
            x_in,
            next_pre_mix,
            ffn_posts,
            ffn_combs,
            active_mask,
        })
    }

    /// Runs parallel CPU MoE + FFN residual `hc_post` consuming `pre` from [`Self::run_layer_pre_moe`].
    pub(super) fn run_layer_moe(
        &mut self,
        cfg: &Dsv41Config,
        ffn: &Dsv41MoeWeights,
        layer_id: usize,
        pre: CpuPreMoeState,
    ) {
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);
        let mut h_next = vec![0.0_f32; seq_len * hc * d];
        {
            let h_ref = &self.h;
            let x_ref = &pre.x_in;
            let fpo_ref = &pre.ffn_posts;
            let fc_ref = &pre.ffn_combs;
            std::thread::scope(|scope| {
                let mut hn_rem = h_next.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let take = chunk_t.min(seq_len - t0);
                    let (hn_c, hn_n) = hn_rem.split_at_mut(take * hc * d);
                    hn_rem = hn_n;
                    let start_t = t0;
                    t0 += take;
                    scope.spawn(move || {
                        let mut sub_out = vec![0.0_f32; d];
                        for lt in 0..take {
                            let pos = start_t + lt;
                            moe_forward_token(
                                &x_ref[pos * d..(pos + 1) * d],
                                ffn,
                                topk_exp,
                                cfg.scoring_func,
                                cfg.gate_temp,
                                cfg.norm_topk_prob,
                                cfg.routed_scaling_factor,
                                cfg.swiglu_limit,
                                &mut sub_out,
                            );
                            hc_post(
                                &sub_out,
                                &h_ref[pos * hc * d..(pos + 1) * hc * d],
                                &fpo_ref[pos * hc..(pos + 1) * hc],
                                &fc_ref[pos * hc * hc..(pos + 1) * hc * hc],
                                hc,
                                d,
                                &mut hn_c[lt * hc * d..(lt + 1) * hc * d],
                            );
                        }
                    });
                }
            });
        }
        std::mem::swap(&mut self.h, &mut h_next);
        self.pre_mix = pre.next_pre_mix;
    }

    pub(super) fn finish_logits(
        &self,
        cfg: &Dsv41Config,
        norm_w: &[f32],
        head_w: &Dsv41LinearWeight,
    ) -> Vec<f32> {
        let seq_len = self.seq_len;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let vocab = cfg.vocab_size;
        let mut logits = vec![0.0_f32; seq_len * vocab];

        let n_threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(seq_len.max(1));
        let chunk_t = seq_len.div_ceil(n_threads);
        let h_ref = &self.h;
        let pm_ref = &self.pre_mix;

        std::thread::scope(|scope| {
            let mut l_rem = logits.as_mut_slice();
            let mut t0 = 0usize;
            while t0 < seq_len {
                let take = chunk_t.min(seq_len - t0);
                let (l_c, l_n) = l_rem.split_at_mut(take * vocab);
                l_rem = l_n;
                let start_t = t0;
                t0 += take;
                scope.spawn(move || {
                    let mut collapsed = vec![0.0_f32; d];
                    let mut normed = vec![0.0_f32; d];
                    for lt in 0..take {
                        let pos = start_t + lt;
                        hc_pre(
                            &h_ref[pos * hc * d..(pos + 1) * hc * d],
                            &pm_ref[pos * hc..(pos + 1) * hc],
                            hc,
                            d,
                            &mut collapsed,
                        );
                        rms_norm_f32(&collapsed, norm_w, cfg.rms_norm_eps, &mut normed);
                        head_w.matvec(&normed, &mut l_c[lt * vocab..(lt + 1) * vocab]);
                    }
                });
            }
        });
        logits
    }
}
