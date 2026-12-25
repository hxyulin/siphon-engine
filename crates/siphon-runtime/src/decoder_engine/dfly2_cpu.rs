//! Portable CPU `DFly2.1` KV-share / Index-share speculative drafter.
//!
//! Shares the target model's compressed MLA KV caches and latest sparse top-K context indices
//! via the exact reference operators in [`super::hy41_cpu`].

use std::path::Path;

use anyhow::{Result, ensure};
use siphon::{Dfly2Spec, SamplingParams};

use super::hy41_cpu::{
    apply_interleaved_rope_bf16_token, attn_sigmoid_gate_bf16_cpu, cpu_linear_hy41,
    cpu_rmsnorm_bf16, mla_sparse_kv_share_attn_sink_bf16_cpu, read_bf16_at, read_f32_at,
    sigmoid_f32, silu_f32, write_bf16_at,
};
use crate::{
    host_sampling::sample_logits_host,
    linear_weights::{LayerKvCache, LinearWeight},
    weight_loader::{HostAllocator, HostEmbedTable, ShardIndex},
    weight_loader_hy41::{Dfly2Weights, load_dfly2_weights},
};

/// Output of one `DFly2.1` KV-share / Index-share parallel block draft round.
#[derive(Debug, Clone)]
pub struct Dfly2DraftOutput {
    /// Proposed draft tokens for slots `1..block_size` (length `block_size - 1`).
    pub draft_tokens: Vec<u32>,
    /// Per-slot confidence probabilities in `(0, 1)` for all `block_size` slots.
    pub confidences: Vec<f32>,
    /// Draft FP32 logits for slots `1..block_size` (`(block_size - 1) * vocab`).
    pub draft_logits: Vec<f32>,
}

/// Reference CPU implementation of `laminar_dfly_mtp_fusion_bf16`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "exact laminar_dfly_mtp_fusion_bf16 ABI"
)]
fn dfly_mtp_fusion_bf16_cpu(
    emb: &[u8],
    hidden: &[u8],
    enorm_w: &[u8],
    hnorm_w: &[u8],
    gate_e: &[u8],
    gate_h: &[u8],
    out_cat: &mut [u8],
    n_rows: usize,
    dim: usize,
    eps: f32,
    gate_e_scale: f32,
    gate_h_scale: f32,
) {
    for r in 0..n_rows {
        let in_base = r * dim;
        let out_base = r * dim * 2;
        let mut sum_sq_e = 0.0_f32;
        let mut sum_sq_h = 0.0_f32;
        for d in 0..dim {
            let ev = read_bf16_at(emb, in_base + d);
            let hv = read_bf16_at(hidden, in_base + d);
            sum_sq_e = ev.mul_add(ev, sum_sq_e);
            sum_sq_h = hv.mul_add(hv, sum_sq_h);
        }
        let inv_e = 1.0 / (sum_sq_e / (dim as f32) + eps).sqrt();
        let inv_h = 1.0 / (sum_sq_h / (dim as f32) + eps).sqrt();
        for d in 0..dim {
            let ev = read_bf16_at(emb, in_base + d) * inv_e * read_bf16_at(enorm_w, d);
            let hv = read_bf16_at(hidden, in_base + d) * inv_h * read_bf16_at(hnorm_w, d);
            write_bf16_at(
                out_cat,
                out_base + d,
                ev * read_f32_at(gate_e, d) * gate_e_scale,
            );
            write_bf16_at(
                out_cat,
                out_base + dim + d,
                hv * read_f32_at(gate_h, d) * gate_h_scale,
            );
        }
    }
}

/// Reference CPU implementation of `laminar_dfly_slot_scale_residual_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_dfly_slot_scale_residual_bf16 ABI"
)]
fn dfly_slot_scale_residual_bf16_cpu(
    h: &[u8],
    norm_w: &[u8],
    corr_out: &[u8],
    slot_scale: &[u8],
    conf_w: &[u8],
    out_hidden: &mut [u8],
    out_conf: &mut [f32],
    n_slots: usize,
    dim: usize,
    eps: f32,
    conf_bias: f32,
) {
    for (slot, out_c) in out_conf.iter_mut().enumerate().take(n_slots) {
        let row_base = slot * dim;
        let mut sum_sq = 0.0_f32;
        for d in 0..dim {
            let hv = read_bf16_at(h, row_base + d);
            sum_sq = hv.mul_add(hv, sum_sq);
        }
        let inv_rms = 1.0 / (sum_sq / (dim as f32) + eps).sqrt();
        let s_scale = read_f32_at(slot_scale, slot);
        let mut pdot = 0.0_f32;
        for d in 0..dim {
            let hn = read_bf16_at(h, row_base + d) * inv_rms * read_bf16_at(norm_w, d);
            let cv = read_bf16_at(corr_out, row_base + d);
            let comb = s_scale.mul_add(cv, hn);
            write_bf16_at(out_hidden, row_base + d, comb);
            pdot = comb.mul_add(read_f32_at(conf_w, d), pdot);
        }
        *out_c = sigmoid_f32(pdot + conf_bias);
    }
}

/// Portable CPU `DFly2.1` speculative drafter sharing the target model's compressed MLA KV caches
/// and sparse indexer top-K indices.
pub(super) struct Dfly2CpuState {
    pub(super) spec: Dfly2Spec,
    weights: Dfly2Weights<Vec<u8>>,
}

impl Dfly2CpuState {
    pub(super) fn load(dir: &Path) -> Result<Self> {
        let spec = Dfly2Spec::load(dir)?;
        let index = ShardIndex::open(dir)?;
        let weights = load_dfly2_weights(&index, &HostAllocator, &spec)?;
        Ok(Self { spec, weights })
    }

    #[inline]
    pub(super) const fn total_bytes(&self) -> usize {
        self.weights.total_bytes
    }

    /// Runs one `DFly2.1` parallel block draft round on CPU sharing target MLA KV caches and
    /// latest sparse top-K index lists.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "complete DFly2.1 CPU draft round: mtp_fusion -> shared-KV MLA layers -> logit_correction + confidence_head -> target lm_head"
    )]
    pub(super) fn draft_block(
        &self,
        embed: &HostEmbedTable,
        lm_head: &LinearWeight<Vec<u8>>,
        target_kv_caches: &[LayerKvCache<Vec<u8>>],
        target_anchor_hidden: &[u8],
        slot: usize,
        pos_anchor: usize,
        global_base: usize,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
        need_logits: bool,
    ) -> Result<Dfly2DraftOutput> {
        let cfg = &self.spec;
        let b = cfg.block_size;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let latent_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;

        // 1. Draft token embeddings `[anchor, mask, ..., mask]` + MTP fusion.
        let mut blk_toks = vec![cfg.mask_token_id; b];
        blk_toks[0] = anchor_tok;
        let mut draft_emb = vec![0u8; b * h * 2];
        embed.gather_rows_to_bf16_bytes(&blk_toks, None, None, &mut draft_emb)?;

        ensure!(
            target_anchor_hidden.len() >= h * 2,
            "DFly2.1 requires target anchor hidden state ({} bytes)",
            h * 2
        );

        let mut hidden = vec![0u8; b * h * 2];
        if let Some(ref slot_gates) = self.weights.mtp_slot_gates {
            // AngelSpec `MTPFusion` (`fuse012` / `slot0`):
            //   f = eh_proj(enorm(E(anchor_tok)) :: hnorm(h_prev))
            //   hidden[s] = E(blk_toks[s]) + slot_gates[s] * f  (for s < slot_gates.len())
            let mut cat_1 = vec![0u8; 2 * h * 2];
            dfly_mtp_fusion_bf16_cpu(
                &draft_emb[..h * 2],
                &target_anchor_hidden[..h * 2],
                &self.weights.enorm,
                &self.weights.hnorm,
                &self.weights.gate_e,
                &self.weights.gate_h,
                &mut cat_1,
                1,
                h,
                eps,
                1.0,
                1.0,
            );
            let mut f_vec = vec![0u8; h * 2];
            cpu_linear_hy41(&cat_1, &self.weights.eh_proj, &mut f_vec, 1)?;
            hidden.copy_from_slice(&draft_emb);
            for (s, g) in slot_gates.iter().enumerate().take(b) {
                for (d, &gv) in g.iter().enumerate().take(h) {
                    let cur = read_bf16_at(&hidden, s * h + d);
                    let fv = read_bf16_at(&f_vec, d);
                    write_bf16_at(&mut hidden, s * h + d, gv.mul_add(fv, cur));
                }
            }
        } else {
            let mut target_h_b = vec![0u8; b * h * 2];
            for s in 0..b {
                target_h_b[s * h * 2..(s + 1) * h * 2]
                    .copy_from_slice(&target_anchor_hidden[..h * 2]);
            }
            let mut cat_buf = vec![0u8; b * 2 * h * 2];
            dfly_mtp_fusion_bf16_cpu(
                &draft_emb,
                &target_h_b,
                &self.weights.enorm,
                &self.weights.hnorm,
                &self.weights.gate_e,
                &self.weights.gate_h,
                &mut cat_buf,
                b,
                h,
                eps,
                1.0,
                1.0,
            );
            cpu_linear_hy41(&cat_buf, &self.weights.eh_proj, &mut hidden, b)?;
        }

        // 3. Draft layers sharing target compressed MLA KV caches & top-K indices.
        let ctx_len = pos_anchor + 1;
        for (dl_idx, lw) in self.weights.layers.iter().enumerate() {
            let kv_layer = cfg.target_kv_layers[dl_idx];
            let idx_layer = cfg.target_index_layers[dl_idx];
            let LayerKvCache::MlaBf16 { kv: target_kv, .. } = &target_kv_caches[kv_layer] else {
                anyhow::bail!("DFly2.1 target_kv_layer {kv_layer} is not MlaBf16");
            };
            let LayerKvCache::MlaBf16 {
                last_topk: target_topk,
                ..
            } = &target_kv_caches[idx_layer]
            else {
                anyhow::bail!("DFly2.1 target_index_layer {idx_layer} is not MlaBf16");
            };

            let mut normed = vec![0u8; b * h * 2];
            cpu_rmsnorm_bf16(&hidden, &lw.input_norm, &mut normed, b, h, eps);

            let mla = &lw.mla;
            let n_q = cfg.num_attention_heads;
            let mut q_buf = vec![0u8; b * n_q * qk_dim * 2];
            if let (Some(qr), Some(qa), Some(qn)) = (
                cfg.q_lora_rank,
                mla.q_a_proj.as_ref(),
                mla.q_a_norm.as_ref(),
            ) {
                let mut q_raw = vec![0u8; b * qr * 2];
                let mut q_res = vec![0u8; b * qr * 2];
                cpu_linear_hy41(&normed, qa, &mut q_raw, b)?;
                cpu_rmsnorm_bf16(&q_raw, qn, &mut q_res, b, qr, eps);
                cpu_linear_hy41(&q_res, &mla.q_b_proj, &mut q_buf, b)?;
            } else {
                cpu_linear_hy41(&normed, &mla.q_b_proj, &mut q_buf, b)?;
            }

            // Draft block's own compressed KV latents appended right after target context KV.
            let mut shared_kv = vec![0u8; (ctx_len + b) * latent_dim * 2];
            let ctx_bytes = ctx_len * latent_dim * 2;
            let ctx_off = global_base * latent_dim * 2;
            shared_kv[..ctx_bytes].copy_from_slice(&target_kv[ctx_off..ctx_off + ctx_bytes]);

            let mut d_kv_a = vec![0u8; b * latent_dim * 2];
            cpu_linear_hy41(&normed, &mla.kv_a_proj_with_mqa, &mut d_kv_a, b)?;
            let mut pass_raw = vec![0u8; cfg.kv_lora_rank * 2];
            let mut pass_n = vec![0u8; cfg.kv_lora_rank * 2];
            let mut krot = vec![0u8; cfg.qk_rope_head_dim * 2];
            for s in 0..b {
                let pos = ctx_len + s;
                let off = s * latent_dim * 2;
                pass_raw.copy_from_slice(&d_kv_a[off..off + cfg.kv_lora_rank * 2]);
                cpu_rmsnorm_bf16(
                    &pass_raw,
                    &mla.kv_a_norm,
                    &mut pass_n,
                    1,
                    cfg.kv_lora_rank,
                    eps,
                );
                krot.copy_from_slice(&d_kv_a[off + cfg.kv_lora_rank * 2..off + latent_dim * 2]);
                apply_interleaved_rope_bf16_token(
                    &mut krot,
                    1,
                    cfg.qk_rope_head_dim,
                    0,
                    cfg.qk_rope_head_dim,
                    cfg.rope_theta,
                    pos,
                );
                let dst = (ctx_len + s) * latent_dim * 2;
                shared_kv[dst..dst + cfg.kv_lora_rank * 2].copy_from_slice(&pass_n);
                shared_kv[dst + cfg.kv_lora_rank * 2..dst + latent_dim * 2].copy_from_slice(&krot);

                let q_off = s * n_q * qk_dim * 2;
                apply_interleaved_rope_bf16_token(
                    &mut q_buf[q_off..q_off + n_q * qk_dim * 2],
                    n_q,
                    qk_dim,
                    cfg.qk_nope_head_dim,
                    cfg.qk_rope_head_dim,
                    cfg.rope_theta,
                    pos,
                );
            }

            // Absorb Q_nope with stacked `W_kc^T` (`[n_q, kv_lora, qk_nope]` BF16).
            let mut q_abs = vec![0u8; b * n_q * latent_dim * 2];
            for s in 0..b {
                for head in 0..n_q {
                    let qn_base = (s * n_q + head) * qk_dim;
                    let dst_base = (s * n_q + head) * latent_dim;
                    let w_h_base = head * cfg.kv_lora_rank * cfg.qk_nope_head_dim;
                    for col in 0..cfg.kv_lora_rank {
                        let w_row = w_h_base + col * cfg.qk_nope_head_dim;
                        let mut acc = 0.0_f32;
                        for c in 0..cfg.qk_nope_head_dim {
                            acc = read_bf16_at(&q_buf, qn_base + c)
                                .mul_add(read_bf16_at(&mla.w_kc_t, w_row + c), acc);
                        }
                        write_bf16_at(&mut q_abs, dst_base + col, acc);
                    }
                    let src_r = (qn_base + cfg.qk_nope_head_dim) * 2;
                    let dst_r = (dst_base + cfg.kv_lora_rank) * 2;
                    q_abs[dst_r..dst_r + cfg.qk_rope_head_dim * 2]
                        .copy_from_slice(&q_buf[src_r..src_r + cfg.qk_rope_head_dim * 2]);
                }
            }

            // Shared context top-K indices + draft block's own keys.
            let ctx_idx = target_topk.get(slot).map_or(&[][..], Vec::as_slice);
            let ctx_k_len = ctx_idx.len().min(cfg.index_topk);
            let total_k = ctx_k_len + b;
            let mut draft_indices = vec![-1i32; b * total_k];
            for s in 0..b {
                let row = &mut draft_indices[s * total_k..(s + 1) * total_k];
                for j in 0..ctx_k_len {
                    let idx = ctx_idx[j];
                    if let Ok(uidx) = usize::try_from(idx)
                        && uidx < ctx_len
                    {
                        row[j] = idx;
                    }
                }
                let draft_lim = if cfg.causal_block { s + 1 } else { b };
                for j in 0..draft_lim {
                    row[ctx_k_len + j] = i32::try_from(ctx_len + j).unwrap_or(i32::MAX);
                }
            }

            let mut lat_out = vec![0u8; b * n_q * cfg.kv_lora_rank * 2];
            let scale = 1.0 / (qk_dim as f32).sqrt();
            mla_sparse_kv_share_attn_sink_bf16_cpu(
                &q_abs,
                &shared_kv,
                &draft_indices,
                &mla.sinks,
                &mut lat_out,
                b,
                n_q,
                latent_dim,
                cfg.kv_lora_rank,
                ctx_len + b,
                total_k,
                0,
                false,
                scale,
            );

            let mut attn_out = vec![0u8; b * n_q * cfg.v_head_dim * 2];
            for s in 0..b {
                for head in 0..n_q {
                    let lat_base = (s * n_q + head) * cfg.kv_lora_rank;
                    let dst_base = (s * n_q + head) * cfg.v_head_dim;
                    let w_h_base = head * cfg.v_head_dim * cfg.kv_lora_rank;
                    for col in 0..cfg.v_head_dim {
                        let w_row = w_h_base + col * cfg.kv_lora_rank;
                        let mut acc = 0.0_f32;
                        for c in 0..cfg.kv_lora_rank {
                            acc = read_bf16_at(&lat_out, lat_base + c)
                                .mul_add(read_bf16_at(&mla.w_vc, w_row + c), acc);
                        }
                        write_bf16_at(&mut attn_out, dst_base + col, acc);
                    }
                }
            }

            let mut sub_out = vec![0u8; b * h * 2];
            if let Some(ref wg) = mla.gate_proj {
                let mut g_buf = vec![0u8; b * n_q * cfg.v_head_dim * 2];
                let mut gated = vec![0u8; b * n_q * cfg.v_head_dim * 2];
                cpu_linear_hy41(&normed, wg, &mut g_buf, b)?;
                attn_sigmoid_gate_bf16_cpu(&attn_out, &g_buf, &mut gated, b * n_q * cfg.v_head_dim);
                cpu_linear_hy41(&gated, &mla.o_proj, &mut sub_out, b)?;
            } else {
                cpu_linear_hy41(&attn_out, &mla.o_proj, &mut sub_out, b)?;
            }
            if let Some(ref pn) = lw.post_attn_norm {
                let mut tmp = vec![0u8; b * h * 2];
                cpu_rmsnorm_bf16(&sub_out, pn, &mut tmp, b, h, eps);
                sub_out = tmp;
            }
            for i in 0..b * h {
                let sum = read_bf16_at(&hidden, i) + read_bf16_at(&sub_out, i);
                write_bf16_at(&mut hidden, i, sum);
            }

            // Dense SwiGLU FFN.
            cpu_rmsnorm_bf16(&hidden, &lw.pre_ffn_norm, &mut normed, b, h, eps);
            let inter = cfg.intermediate_size;
            let mut g_f = vec![0u8; b * inter * 2];
            let mut u_f = vec![0u8; b * inter * 2];
            let mut act = vec![0u8; b * inter * 2];
            cpu_linear_hy41(&normed, &lw.mlp_gate, &mut g_f, b)?;
            cpu_linear_hy41(&normed, &lw.mlp_up, &mut u_f, b)?;
            for i in 0..b * inter {
                write_bf16_at(
                    &mut act,
                    i,
                    silu_f32(read_bf16_at(&g_f, i)) * read_bf16_at(&u_f, i),
                );
            }
            cpu_linear_hy41(&act, &lw.mlp_down, &mut sub_out, b)?;
            if let Some(ref pn) = lw.post_ffn_norm {
                let mut tmp = vec![0u8; b * h * 2];
                cpu_rmsnorm_bf16(&sub_out, pn, &mut tmp, b, h, eps);
                sub_out = tmp;
            }
            for i in 0..b * h {
                let sum = read_bf16_at(&hidden, i) + read_bf16_at(&sub_out, i);
                write_bf16_at(&mut hidden, i, sum);
            }
        }

        // 4. Final norm + logit correction + confidence head + LM head.
        let n_draft = b - 1;
        let vocab = cfg.vocab_size;
        let active_lm_head = self.weights.own_lm_head.as_ref().unwrap_or(lm_head);
        let slot_off = std::env::var("SIPHON_DFLY2_SLOT_OFFSET")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(usize::from(!cfg.sample_from_anchor))
            .min(1);

        if let Some(ref lc) = self.weights.low_rank_lc {
            let max_drafts = std::env::var("SIPHON_DFLY2_MAX_DRAFTS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(1, n_draft);
            let conf_thresh = std::env::var("SIPHON_DFLY2_CONF_THRESH")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.70_f32);
            let disable_lc = std::env::var("SIPHON_DFLY2_DISABLE_LC").ok().as_deref() == Some("1");

            let mut out_hidden = vec![0u8; b * h * 2];
            cpu_rmsnorm_bf16(
                &hidden,
                &self.weights.final_norm,
                &mut out_hidden,
                b,
                h,
                eps,
            );
            let active_h = &out_hidden[slot_off * h * 2..(slot_off + max_drafts) * h * 2];
            let mut base_lg_bf16 = vec![0u8; max_drafts * vocab * 2];
            cpu_linear_hy41(active_h, active_lm_head, &mut base_lg_bf16, max_drafts)?;
            let mut normed_h = vec![0u8; max_drafts * h * 2];
            cpu_rmsnorm_bf16(active_h, &lc.hidden_norm, &mut normed_h, max_drafts, h, eps);

            let want_logits = need_logits || sampling.temperature > 0.0;
            let mut draft_logits = if want_logits {
                Vec::with_capacity(max_drafts * vocab)
            } else {
                Vec::new()
            };
            let mut draft_tokens = Vec::with_capacity(max_drafts);
            let mut confidences = vec![0.0_f32; b];
            let mut prev_tok = anchor_tok;
            let mut prev_emb = vec![0u8; h * 2];
            let mut prev_emb_norm = vec![0u8; h * 2];
            let mut lc_in = vec![0u8; 2 * h * 2];
            let mut lc_gate = vec![0u8; lc.inter_dim * 2];
            let mut lc_up = vec![0u8; lc.inter_dim * 2];
            let mut lc_act = vec![0u8; lc.inter_dim * 2];
            let mut lc_feat = vec![0u8; lc.rank * 2];
            let mut lc_delta = vec![0u8; vocab * 2];
            let mut slot_logits_tmp = vec![0.0_f32; vocab];

            for k in 0..max_drafts {
                let scale = if disable_lc {
                    0.0
                } else {
                    lc.slot_scale_f32.get(k).copied().unwrap_or(1.0)
                };
                if scale != 0.0 || !self.weights.conf_w_f32.is_empty() {
                    embed.gather_rows_to_bf16_bytes(&[prev_tok], None, None, &mut prev_emb)?;
                    cpu_rmsnorm_bf16(&prev_emb, &lc.embed_norm, &mut prev_emb_norm, 1, h, eps);
                    lc_in[..h * 2].copy_from_slice(&normed_h[k * h * 2..(k + 1) * h * 2]);
                    lc_in[h * 2..].copy_from_slice(&prev_emb_norm);
                    cpu_linear_hy41(&lc_in, &lc.gate_proj, &mut lc_gate, 1)?;
                    cpu_linear_hy41(&lc_in, &lc.up_proj, &mut lc_up, 1)?;
                    for i in 0..lc.inter_dim {
                        write_bf16_at(
                            &mut lc_act,
                            i,
                            silu_f32(read_bf16_at(&lc_gate, i)) * read_bf16_at(&lc_up, i),
                        );
                    }
                    cpu_linear_hy41(&lc_act, &lc.down_proj, &mut lc_feat, 1)?;
                    if scale != 0.0 {
                        cpu_linear_hy41(&lc_feat, &lc.out_proj, &mut lc_delta, 1)?;
                    }
                }
                let base_row = k * vocab;
                if scale == 0.0 {
                    for (v, dst) in slot_logits_tmp.iter_mut().enumerate() {
                        *dst = read_bf16_at(&base_lg_bf16, base_row + v);
                    }
                } else {
                    for (v, dst) in slot_logits_tmp.iter_mut().enumerate() {
                        let bv = read_bf16_at(&base_lg_bf16, base_row + v);
                        let dv = read_bf16_at(&lc_delta, v);
                        *dst = scale.mul_add(dv, bv);
                    }
                }
                if want_logits {
                    draft_logits.extend_from_slice(&slot_logits_tmp);
                }
                let tok = sample_logits_host(&slot_logits_tmp, sampling, rng);
                draft_tokens.push(tok);
                prev_tok = tok;

                let h_slot = slot_off + k;
                let mut slot_conf = 1.0_f32;
                if !self.weights.conf_w_f32.is_empty() {
                    let cw = &self.weights.conf_w_f32;
                    let mut dot = self.weights.conf_bias;
                    for (d, &w) in cw.iter().enumerate().take(h) {
                        dot = w.mul_add(read_bf16_at(&out_hidden, h_slot * h + d), dot);
                    }
                    if cw.len() >= h + lc.rank {
                        for r in 0..lc.rank {
                            dot = cw[h + r].mul_add(read_bf16_at(&lc_feat, r), dot);
                        }
                    }
                    slot_conf = sigmoid_f32(dot);
                    confidences[h_slot] = slot_conf;
                }
                if conf_thresh > 0.0 && slot_conf < conf_thresh {
                    break;
                }
            }
            return Ok(Dfly2DraftOutput {
                draft_tokens,
                confidences,
                draft_logits,
            });
        }

        // Legacy single-shot path (`laminar_dfly_slot_scale_residual_bf16`).
        let mut corr_out = vec![0u8; b * h * 2];
        if let Some(ref cp) = self.weights.corr_proj {
            cpu_linear_hy41(&hidden, cp, &mut corr_out, b)?;
        }
        let mut out_hidden = vec![0u8; b * h * 2];
        let mut confidences = vec![0.0_f32; b];
        dfly_slot_scale_residual_bf16_cpu(
            &hidden,
            &self.weights.final_norm,
            &corr_out,
            &self.weights.slot_scale,
            &self.weights.conf_w,
            &mut out_hidden,
            &mut confidences,
            b,
            h,
            eps,
            self.weights.conf_bias,
        );

        let mut logits_bf16 = vec![0u8; n_draft * vocab * 2];
        cpu_linear_hy41(
            &out_hidden[slot_off * h * 2..(slot_off + n_draft) * h * 2],
            active_lm_head,
            &mut logits_bf16,
            n_draft,
        )?;
        let mut draft_logits = vec![0.0_f32; n_draft * vocab];
        let mut draft_tokens = Vec::with_capacity(n_draft);
        for s in 0..n_draft {
            let row = &mut draft_logits[s * vocab..(s + 1) * vocab];
            for (v, dst) in row.iter_mut().enumerate() {
                *dst = read_bf16_at(&logits_bf16, s * vocab + v);
            }
            draft_tokens.push(sample_logits_host(row, sampling, rng));
        }

        Ok(Dfly2DraftOutput {
            draft_tokens,
            confidences,
            draft_logits,
        })
    }
}
