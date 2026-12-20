//! Built-in DSpark drafter (`mtp.0..2`, `block_size = 5`, 128-token SWA, MXFP4 MoE experts,
//! rank-256 bigram Markov head, and confidence head for adaptive block length), matching
//! `/tmp/ds41_ref/model.py` (`DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`,
//! `DSparkConfidenceHead`).

use std::sync::Arc;

use anyhow::{Result, ensure};
use siphon::SamplingParams;

use crate::{
    dsv41::{
        cpu::{
            apply_rope_inplace, grouped_wo_a_wo_b, hc_mixes, hc_post, hc_pre, moe_forward_token,
            precompute_rope_inv_freq, rms_norm_f32, sigmoid_f32, sparse_attn_single_token,
        },
        weights::Dsv41ModelWeights,
    },
    host_sampling::{argmax_f32, sample_logits_host},
};

/// Mutable SWA KV state for the built-in DSpark (`mtp.*`) layers.
#[derive(Debug, Clone)]
pub struct DSparkState {
    /// Per-MTP-layer SWA ring buffer (`[window_size * head_dim]`).
    window_kv: Vec<Vec<f32>>,
    /// Number of target positions committed to the SWA ring (`0..kv_len`).
    pub kv_len: usize,
}

impl DSparkState {
    /// Resets DSpark SWA ring buffers for a new sequence.
    pub fn reset(&mut self) {
        for buf in &mut self.window_kv {
            buf.fill(0.0);
        }
        self.kv_len = 0;
    }
}

/// Output of one DSpark parallel block draft round.
#[derive(Debug, Clone)]
pub struct DSparkDraftOutput {
    /// Drafted tokens (length `1..=eff_block_size`; truncated if adaptive confidence fires).
    pub tokens: Vec<u32>,
    /// Full post-Markov logit rows corresponding to `tokens`.
    pub logits: Vec<Vec<f32>>,
    /// Raw FP32 confidence logits for all slots (`sigmoid(c[i])` = accept prob).
    pub confidence: Vec<f32>,
    /// Exact post-Markov top-1 softmax probability (`max_v softmax(logits)[v]`) per slot.
    pub top1_probs: Vec<f32>,
    /// Exact post-Markov runner-up (`top2`) token ID per slot (from the same `markov_head` logits).
    pub top2_tokens: Vec<u32>,
    /// Exact post-Markov runner-up (`top2`) softmax probability per slot.
    pub top2_probs: Vec<f32>,
}

#[inline]
#[expect(
    clippy::float_cmp,
    reason = "exact bit tie-break by smaller token index"
)]
fn top2_softmax_probs_f32(logits: &[f32]) -> (f32, u32, f32) {
    if logits.is_empty() {
        return (0.0, 0, 0.0);
    }
    let mut v1 = f32::NEG_INFINITY;
    let mut i1 = 0u32;
    let mut v2 = f32::NEG_INFINITY;
    let mut i2 = 0u32;
    for (idx, &v) in logits.iter().enumerate() {
        let i = idx as u32;
        if v > v1 || (v == v1 && i < i1) {
            v2 = v1;
            i2 = i1;
            v1 = v;
            i1 = i;
        } else if v > v2 || (v == v2 && i < i2) {
            v2 = v;
            i2 = i;
        }
    }
    let mut sum_e = 0.0f32;
    for &v in logits {
        sum_e += (v - v1).exp();
    }
    if sum_e > 0.0 {
        let inv = 1.0 / sum_e;
        let p2 = if logits.len() > 1 {
            (v2 - v1).exp() * inv
        } else {
            0.0
        };
        (inv, i2, p2)
    } else {
        (0.0, i2, 0.0)
    }
}

/// Built-in DeepSeek-V4.1 DSpark drafter sharing the target model's `embed` and `head`.
pub struct DSparkDrafter {
    weights: Arc<Dsv41ModelWeights>,
    inv_freq: Vec<f32>,
}

impl DSparkDrafter {
    /// Creates a [`DSparkDrafter`] from `weights` (which must include `mtp.*`, `embed`, `head`).
    pub fn new(weights: Arc<Dsv41ModelWeights>) -> Result<Self> {
        let cfg = &weights.config;
        ensure!(
            cfg.dspark_block_size > 0 && !weights.mtp.is_empty(),
            "DSparkDrafter requires dspark_block_size > 0 and loaded mtp layers"
        );
        ensure!(
            weights.embed.is_some(),
            "DSparkDrafter requires embed weights"
        );
        ensure!(
            weights.head.is_some(),
            "DSparkDrafter requires head weights"
        );
        let inv_freq = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            0,
            1.0,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        Ok(Self { weights, inv_freq })
    }

    /// Allocates fresh per-sequence DSpark SWA ring state.
    #[must_use]
    pub fn new_state(&self) -> DSparkState {
        let cfg = &self.weights.config;
        let n_mtp = self.weights.mtp.len();
        DSparkState {
            window_kv: vec![vec![0.0f32; cfg.sliding_window * cfg.head_dim]; n_mtp],
            kv_len: 0,
        }
    }

    /// Seeds all `mtp` SWA ring buffers from prefill target hidden states (`[seq_len, n_targets * dim]`).
    pub fn seed_prefill(
        &self,
        state: &mut DSparkState,
        main_hidden: &[f32],
        seq_len: usize,
    ) -> Result<()> {
        state.reset();
        self.commit_accepted(state, main_hidden, seq_len, 0)
    }

    /// Writes `n_accepted` accepted target hidden rows (`[n_accepted, n_targets * dim]`) at
    /// positions `start_pos .. start_pos + n_accepted` into every `mtp` layer's SWA ring.
    pub fn commit_accepted(
        &self,
        state: &mut DSparkState,
        accepted_main_hiddens: &[f32],
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let win = cfg.sliding_window;
        let in_dim = cfg.dspark_target_layer_ids.len() * d;
        ensure!(
            accepted_main_hiddens.len() >= n_accepted * in_dim,
            "accepted_main_hiddens too short ({} < {})",
            accepted_main_hiddens.len(),
            n_accepted * in_dim
        );
        let mtp0 = &self.weights.mtp[0];
        let main_proj = mtp0
            .main_proj
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_proj"))?;
        let main_norm = mtp0
            .main_norm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_norm"))?;

        let mut proj_raw = vec![0.0f32; d];
        let mut main_x = vec![0.0f32; d];
        let mut kv_raw = vec![0.0f32; hd];
        let mut kv_normed = vec![0.0f32; hd];

        for t in 0..n_accepted {
            let pos = start_pos + t;
            let slot = pos % win;
            let row = &accepted_main_hiddens[t * in_dim..(t + 1) * in_dim];
            main_proj.matvec(row, &mut proj_raw);
            rms_norm_f32(&proj_raw, main_norm, cfg.rms_norm_eps, &mut main_x);

            for (m, mtp_layer) in self.weights.mtp.iter().enumerate() {
                mtp_layer.attn.wkv.matvec(&main_x, &mut kv_raw);
                rms_norm_f32(
                    &kv_raw,
                    &mtp_layer.attn.kv_norm,
                    cfg.rms_norm_eps,
                    &mut kv_normed,
                );
                apply_rope_inplace(&mut kv_normed, &self.inv_freq, pos, false);
                state.window_kv[m][slot * hd..(slot + 1) * hd].copy_from_slice(&kv_normed);
            }
        }
        state.kv_len = state.kv_len.max(start_pos + n_accepted);
        Ok(())
    }

    /// Runs one DSpark draft round from `(anchor_tok, anchor_main_hidden)` where
    /// `anchor_main_hidden` is the target tap vector from `last_pos = anchor_pos - 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "implements full DSpark embed -> mtp layers -> Markov head -> confidence head adaptive truncation"
    )]
    pub fn draft_block(
        &self,
        state: &mut DSparkState,
        anchor_tok: u32,
        anchor_main_hidden: &[f32],
        last_pos: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        self.draft_block_with_len(
            state,
            anchor_tok,
            anchor_main_hidden,
            last_pos,
            self.weights.config.dspark_block_size,
            temperature,
            adaptive_conf_threshold,
            rng,
        )
    }

    /// Runs one DSpark draft round proposing up to `draft_len` parallel slots (supporting adaptive
    /// `T_TILE=8` draft lengths such as `5..=6` in addition to the default `dspark_block_size`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "implements full DSpark embed -> mtp layers -> Markov head -> confidence head adaptive truncation"
    )]
    pub fn draft_block_with_len(
        &self,
        state: &mut DSparkState,
        anchor_tok: u32,
        anchor_main_hidden: &[f32],
        last_pos: usize,
        draft_len: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        let cfg = &self.weights.config;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let hc = cfg.hc_mult;
        let win = cfg.sliding_window;
        let block_size = draft_len.max(1);
        let scale = 1.0 / (hd as f32).sqrt();

        let embed = self.weights.embed.as_ref().expect("embed present");
        let head = self.weights.head.as_ref().expect("head present");
        let mtp0 = &self.weights.mtp[0];
        let main_proj = mtp0
            .main_proj
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_proj"))?;
        let main_norm = mtp0
            .main_norm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_norm"))?;

        // 1. Project anchor target hidden -> main_x, and embed [anchor, noise, ...].
        let mut proj_raw = vec![0.0f32; d];
        let mut main_x = vec![0.0f32; d];
        main_proj.matvec(anchor_main_hidden, &mut proj_raw);
        rms_norm_f32(&proj_raw, main_norm, cfg.rms_norm_eps, &mut main_x);

        let mut h = vec![0.0f32; block_size * hc * d];
        let mut row_buf = vec![0.0f32; d];
        for s in 0..block_size {
            let tok = if s == 0 {
                anchor_tok
            } else {
                cfg.dspark_noise_token_id
            };
            embed.embed_row(tok as usize, &mut row_buf)?;
            for c in 0..hc {
                h[(s * hc + c) * d..(s * hc + c + 1) * d].copy_from_slice(&row_buf);
            }
        }
        let mut pre_mix = vec![0.0f32; block_size * hc];
        for s in 0..block_size {
            pre_mix[s * hc] = 1.0;
        }

        // 2. Run all mtp layers with bidirectional [ring_window, draft_block] SWA + MoE.
        let valid_ring = (last_pos + 1).min(win);
        let main_slot = last_pos % win;
        let mut h_next = vec![0.0f32; block_size * hc * d];
        let mut norm_tmp = vec![0.0f32; d];
        let mut x_in = vec![0.0f32; block_size * d];
        let mut q_all = vec![0.0f32; block_size * nh * hd];
        let mut draft_kv = vec![0.0f32; block_size * hd];
        let mut attn_o = vec![0.0f32; nh * hd];
        let mut sub_out = vec![0.0f32; d];

        for (m, mtp_layer) in self.weights.mtp.iter().enumerate() {
            // Write last_pos main_kv into this mtp layer's SWA ring (idempotent if already seeded).
            let mut mkv_raw = vec![0.0f32; hd];
            let mut mkv = vec![0.0f32; hd];
            mtp_layer.attn.wkv.matvec(&main_x, &mut mkv_raw);
            rms_norm_f32(
                &mkv_raw,
                &mtp_layer.attn.kv_norm,
                cfg.rms_norm_eps,
                &mut mkv,
            );
            apply_rope_inplace(&mut mkv, &self.inv_freq, last_pos, false);
            state.window_kv[m][main_slot * hd..(main_slot + 1) * hd].copy_from_slice(&mkv);

            let mut attn_pres = vec![0.0f32; block_size * hc];
            let mut attn_posts = vec![0.0f32; block_size * hc];
            let mut attn_combs = vec![0.0f32; block_size * hc * hc];
            let mut qr_raw = vec![0.0f32; qr_dim];
            let mut qr = vec![0.0f32; qr_dim];
            let mut dkv_raw = vec![0.0f32; hd];

            for s in 0..block_size {
                let pos = last_pos + 1 + s;
                let hs = &h[s * hc * d..(s + 1) * hc * d];
                let (ap, apo, ac) = hc_mixes(
                    hs,
                    hc,
                    &mtp_layer.hc_attn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                attn_pres[s * hc..(s + 1) * hc].copy_from_slice(&ap);
                attn_posts[s * hc..(s + 1) * hc].copy_from_slice(&apo);
                attn_combs[s * hc * hc..(s + 1) * hc * hc].copy_from_slice(&ac);

                hc_pre(hs, &pre_mix[s * hc..(s + 1) * hc], hc, d, &mut norm_tmp);
                let xs = &mut x_in[s * d..(s + 1) * d];
                rms_norm_f32(&norm_tmp, &mtp_layer.attn_norm, cfg.rms_norm_eps, xs);

                mtp_layer.attn.wq_a.matvec(xs, &mut qr_raw);
                rms_norm_f32(&qr_raw, &mtp_layer.attn.q_norm, cfg.rms_norm_eps, &mut qr);
                let qs = &mut q_all[s * nh * hd..(s + 1) * nh * hd];
                mtp_layer.attn.wq_b.matvec(&qr, qs);
                for head_i in 0..nh {
                    apply_rope_inplace(
                        &mut qs[head_i * hd..(head_i + 1) * hd],
                        &self.inv_freq,
                        pos,
                        false,
                    );
                }

                mtp_layer.attn.wkv.matvec(xs, &mut dkv_raw);
                let dkvs = &mut draft_kv[s * hd..(s + 1) * hd];
                rms_norm_f32(&dkv_raw, &mtp_layer.attn.kv_norm, cfg.rms_norm_eps, dkvs);
                apply_rope_inplace(dkvs, &self.inv_freq, pos, false);
            }

            let mut key_slices: Vec<&[f32]> = Vec::with_capacity(valid_ring + block_size);
            for slot_i in 0..valid_ring {
                key_slices.push(&state.window_kv[m][slot_i * hd..(slot_i + 1) * hd]);
            }
            for s in 0..block_size {
                key_slices.push(&draft_kv[s * hd..(s + 1) * hd]);
            }

            for s in 0..block_size {
                let pos = last_pos + 1 + s;
                sparse_attn_single_token(
                    &q_all[s * nh * hd..(s + 1) * nh * hd],
                    nh,
                    hd,
                    &key_slices,
                    &mtp_layer.attn.attn_sink,
                    scale,
                    &mut attn_o,
                );
                grouped_wo_a_wo_b(
                    &mut attn_o,
                    nh,
                    hd,
                    &self.inv_freq,
                    pos,
                    cfg.o_groups,
                    cfg.o_lora_rank,
                    &mtp_layer.attn.wo_a,
                    &mtp_layer.attn.wo_b,
                    &mut sub_out,
                );
                hc_post(
                    &sub_out,
                    &h[s * hc * d..(s + 1) * hc * d],
                    &attn_posts[s * hc..(s + 1) * hc],
                    &attn_combs[s * hc * hc..(s + 1) * hc * hc],
                    hc,
                    d,
                    &mut h_next[s * hc * d..(s + 1) * hc * d],
                );
            }
            std::mem::swap(&mut h, &mut h_next);

            // FFN/MoE sub-block.
            let (_, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
            let mut next_pre_mix = vec![0.0f32; block_size * hc];
            for s in 0..block_size {
                let hs = &h[s * hc * d..(s + 1) * hc * d];
                let (fp, fpo, fc) = hc_mixes(
                    hs,
                    hc,
                    &mtp_layer.hc_ffn,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                next_pre_mix[s * hc..(s + 1) * hc].copy_from_slice(&fp);
                hc_pre(hs, &attn_pres[s * hc..(s + 1) * hc], hc, d, &mut norm_tmp);
                rms_norm_f32(
                    &norm_tmp,
                    &mtp_layer.ffn_norm,
                    cfg.rms_norm_eps,
                    &mut x_in[s * d..(s + 1) * d],
                );
                moe_forward_token(
                    &x_in[s * d..(s + 1) * d],
                    &mtp_layer.ffn,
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
                    hs,
                    &fpo,
                    &fc,
                    hc,
                    d,
                    &mut h_next[s * hc * d..(s + 1) * hc * d],
                );
            }
            std::mem::swap(&mut h, &mut h_next);
            pre_mix = next_pre_mix;
        }
        state.kv_len = state.kv_len.max(last_pos + 1);

        // 3. Final collapse + norm + LM head + autoregressive Markov head + Confidence head.
        let last_mtp = self.weights.mtp.last().expect("non-empty mtp");
        let final_norm = last_mtp
            .final_norm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("last mtp layer missing norm"))?;
        let markov = last_mtp
            .markov_head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("last mtp layer missing markov_head"))?;
        let conf_head = last_mtp
            .confidence_head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("last mtp layer missing confidence_head"))?;

        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let sampling = SamplingParams {
            temperature,
            ..SamplingParams::default()
        };

        let mut tokens = Vec::with_capacity(block_size);
        let mut logits_out = Vec::with_capacity(block_size);
        let mut confidence = Vec::with_capacity(block_size);
        let mut top1_probs = Vec::with_capacity(block_size);
        let mut top2_tokens = Vec::with_capacity(block_size);
        let mut top2_probs = Vec::with_capacity(block_size);

        let mut x_slot = vec![0.0f32; d];
        let mut x_normed = vec![0.0f32; d];
        let mut m_emb = vec![0.0f32; mrank];
        let mut m_bias = vec![0.0f32; vocab];

        let mut prev_tok = anchor_tok;
        for s in 0..block_size {
            hc_pre(
                &h[s * hc * d..(s + 1) * hc * d],
                &pre_mix[s * hc..(s + 1) * hc],
                hc,
                d,
                &mut x_slot,
            );
            rms_norm_f32(&x_slot, final_norm, cfg.rms_norm_eps, &mut x_normed);
            let mut slot_logits = vec![0.0f32; vocab];
            head.matvec(&x_normed, &mut slot_logits);

            markov.embed.embed_row(prev_tok as usize, &mut m_emb)?;
            markov.head.matvec(&m_emb, &mut m_bias);
            for (l, &b) in slot_logits.iter_mut().zip(&m_bias) {
                *l += b;
            }

            let (top1_p, top2_tok, top2_p) = top2_softmax_probs_f32(&slot_logits);
            let tok = if temperature <= 0.0 {
                argmax_f32(&slot_logits)
            } else {
                sample_logits_host(&slot_logits, &sampling, rng)
            };

            // Confidence head operates on pre-norm `x_slot` concatenated with `m_emb`.
            let mut conf = 0.0f32;
            for (i, &v) in x_slot.iter().enumerate() {
                conf = v.mul_add(conf_head.proj[i], conf);
            }
            for (i, &v) in m_emb.iter().enumerate() {
                conf = v.mul_add(conf_head.proj[d + i], conf);
            }
            confidence.push(conf);
            top1_probs.push(top1_p);
            top2_tokens.push(top2_tok);
            top2_probs.push(top2_p);
            tokens.push(tok);
            logits_out.push(slot_logits);
            prev_tok = tok;
        }

        // Optional adaptive confidence early-truncation (always keeps at least 1 draft token).
        if let Some(thresh) = adaptive_conf_threshold {
            let mut keep = 1usize;
            while keep < tokens.len() && sigmoid_f32(confidence[keep]) >= thresh {
                keep += 1;
            }
            tokens.truncate(keep);
            logits_out.truncate(keep);
        }

        Ok(DSparkDraftOutput {
            tokens,
            logits: logits_out,
            confidence,
            top1_probs,
            top2_tokens,
            top2_probs,
        })
    }
}
