//! Portable pure-Rust CPU reference operators for `Hy4.1-flash-INT4` (`iHC`, absorbed Gated MLA +
//! 4× compressed gated indexer, block-128×128 FP8, symmetric INT4 group-128 linear & 3D stacked
//! LatentMoE) and `DFly2.1` KV-share / Index-share speculative drafters.
//!
//! Matches the exact math of `/tmp/modeling_hy_v4_flash.py`, `/tmp/angelspec_*.py`, and Laminar's
//! 12 canonical `Hy4.1-flash` + `DFly2.1` kernels.

use anyhow::{Context as _, Result};
use half::bf16;
use laminar_runtime::cpu_rust::{FP8_E4M3_LUT, bf16_to_f32, f32_to_bf16};
use siphon::MixerSpec;

use crate::linear_weights::{GenericMlaWeights, LayerKvCache, LinearWeight, StackedExpertWeights};

#[inline]
pub(super) fn read_bf16_at(bytes: &[u8], idx: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
    bf16_to_f32(bits)
}

#[inline]
pub(super) fn write_bf16_at(bytes: &mut [u8], idx: usize, v: f32) {
    let b = f32_to_bf16(v).to_le_bytes();
    bytes[idx * 2] = b[0];
    bytes[idx * 2 + 1] = b[1];
}

#[inline]
pub(super) fn read_f32_at(bytes: &[u8], idx: usize) -> f32 {
    f32::from_le_bytes([
        bytes[idx * 4],
        bytes[idx * 4 + 1],
        bytes[idx * 4 + 2],
        bytes[idx * 4 + 3],
    ])
}

#[inline]
pub(super) fn write_f32_at(bytes: &mut [u8], idx: usize, v: f32) {
    let b = v.to_le_bytes();
    bytes[idx * 4..idx * 4 + 4].copy_from_slice(&b);
}

#[inline]
pub(super) fn read_u32_at(bytes: &[u8], idx: usize) -> u32 {
    u32::from_le_bytes([
        bytes[idx * 4],
        bytes[idx * 4 + 1],
        bytes[idx * 4 + 2],
        bytes[idx * 4 + 3],
    ])
}

#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

// ============================================================================
// 1–2. iHC 4-Stream Independent Hyper-Connections
// ============================================================================

/// Replicates `[n_tokens, dim]` BF16 embeddings across `num_streams` parallel iHC streams
/// (`[n_tokens, num_streams, dim]` BF16).
pub(super) fn ihc_embed_expand_bf16_cpu(
    emb: &[u8],
    streams: &mut [u8],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) {
    let row_b = dim * 2;
    for t in 0..n_tokens {
        let src = &emb[t * row_b..(t + 1) * row_b];
        for s in 0..num_streams {
            let dst_off = (t * num_streams + s) * row_b;
            streams[dst_off..dst_off + row_b].copy_from_slice(src);
        }
    }
}

/// Reference CPU implementation of `laminar_ihc_pre_mix_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_ihc_pre_mix_bf16 ABI"
)]
pub(super) fn ihc_pre_mix_bf16_cpu(
    streams: &[u8],
    fn_w: &[u8],
    base: &[u8],
    scale: &[u8],
    out_hidden: &mut [u8],
    out_post: &mut [u8],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_mag: f32,
) {
    let flat_dim = num_streams * dim;
    let pre_scale = read_f32_at(scale, 0);
    let post_scale = read_f32_at(scale, 1);
    let mut pre_vals = vec![0.0_f32; num_streams];

    for t in 0..n_tokens {
        let tok_base = t * flat_dim;
        let mut sum_sq = 0.0_f32;
        for i in 0..flat_dim {
            let v = read_bf16_at(streams, tok_base + i);
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv_rms = 1.0 / (sum_sq / (flat_dim as f32) + rms_eps).sqrt();

        for (s, pre_slot) in pre_vals.iter_mut().enumerate() {
            let fn_pre_base = s * flat_dim;
            let fn_post_base = (num_streams + s) * flat_dim;
            let mut dot_pre = 0.0_f32;
            let mut dot_post = 0.0_f32;
            for i in 0..flat_dim {
                let v = read_bf16_at(streams, tok_base + i);
                dot_pre = read_f32_at(fn_w, fn_pre_base + i).mul_add(v, dot_pre);
                dot_post = read_f32_at(fn_w, fn_post_base + i).mul_add(v, dot_post);
            }
            *pre_slot = sigmoid_f32(dot_pre * inv_rms * pre_scale + read_f32_at(base, s)) + hc_eps;
            let post_val = hc_mag
                * sigmoid_f32(dot_post * inv_rms * post_scale + read_f32_at(base, num_streams + s))
                + hc_eps;
            write_f32_at(out_post, t * num_streams + s, post_val);
        }

        let out_base = t * dim;
        for d in 0..dim {
            let mut acc = 0.0_f32;
            for (s, &pv) in pre_vals.iter().enumerate() {
                let xv = read_bf16_at(streams, tok_base + s * dim + d);
                acc = pv.mul_add(xv, acc);
            }
            write_bf16_at(out_hidden, out_base + d, acc);
        }
    }
}

/// Reference CPU implementation of `laminar_ihc_post_inject_bf16`.
pub(super) fn ihc_post_inject_bf16_cpu(
    streams: &mut [u8],
    block_out: &[u8],
    post: &[u8],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) {
    for t in 0..n_tokens {
        for s in 0..num_streams {
            let pv = read_f32_at(post, t * num_streams + s);
            let s_base = (t * num_streams + s) * dim;
            let b_base = t * dim;
            for d in 0..dim {
                let cur = read_bf16_at(streams, s_base + d);
                let blk = read_bf16_at(block_out, b_base + d);
                write_bf16_at(streams, s_base + d, pv.mul_add(blk, cur));
            }
        }
    }
}

// ============================================================================
// 3–5. Compressed 4× Gated Indexer & Attention Sigmoid Gate
// ============================================================================

/// Applies interleaved complex RoPE `(x[2i], x[2i+1])` in FP32 over `[rot_offset .. rot_offset+rot_dim]`
/// of every head in a single token BF16 buffer `[n_heads, head_dim]`.
pub(super) fn apply_interleaved_rope_bf16_token(
    buf: &mut [u8],
    n_heads: usize,
    head_dim: usize,
    rot_offset: usize,
    rot_dim: usize,
    theta: f64,
    pos: usize,
) {
    let half = rot_dim / 2;
    let pos_f = pos as f64;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
        let angle = pos_f * freq;
        let cos = angle.cos() as f32;
        let sin = angle.sin() as f32;
        for h in 0..n_heads {
            let base = h * head_dim + rot_offset + 2 * i;
            let x0 = read_bf16_at(buf, base);
            let x1 = read_bf16_at(buf, base + 1);
            write_bf16_at(buf, base, x0 * cos - x1 * sin);
            write_bf16_at(buf, base + 1, x1 * cos + x0 * sin);
        }
    }
}

/// Applies interleaved complex RoPE `(x[2i], x[2i+1])` in FP32 over `[rot_offset .. rot_offset+rot_dim]`
/// of every head in a single token FP32 buffer `[n_heads, head_dim]`.
pub(super) fn apply_interleaved_rope_f32_token(
    buf: &mut [u8],
    n_heads: usize,
    head_dim: usize,
    rot_offset: usize,
    rot_dim: usize,
    theta: f64,
    pos: usize,
) {
    let half = rot_dim / 2;
    let pos_f = pos as f64;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
        let angle = pos_f * freq;
        let cos = angle.cos() as f32;
        let sin = angle.sin() as f32;
        for h in 0..n_heads {
            let base = h * head_dim + rot_offset + 2 * i;
            let x0 = read_f32_at(buf, base);
            let x1 = read_f32_at(buf, base + 1);
            write_f32_at(buf, base, x0 * cos - x1 * sin);
            write_f32_at(buf, base + 1, x1 * cos + x0 * sin);
        }
    }
}

/// Reference CPU implementation of `laminar_compressed_indexer_key_pool_f32`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_compressed_indexer_key_pool_f32 ABI"
)]
pub(super) fn compressed_indexer_key_pool_f32_cpu(
    grouped_keys: &[u8],
    w_v: &[u8],
    w_g: &[u8],
    pos_bias: &[u8],
    norm_w: &[u8],
    pooled_out: &mut [u8],
    n_groups: usize,
    group_size: usize,
    head_dim: usize,
    eps: f32,
) {
    let mut vals = vec![0.0_f32; group_size];
    let mut gates = vec![0.0_f32; group_size];
    for g in 0..n_groups {
        let out_base = g * head_dim;
        let mut sum_sq = 0.0_f32;
        for d in 0..head_dim {
            let w_row = d * head_dim;
            let mut max_g = f32::NEG_INFINITY;
            for r in 0..group_size {
                let k_base = (g * group_size + r) * head_dim;
                let mut v_dot = 0.0_f32;
                let mut g_dot = read_f32_at(pos_bias, r * head_dim + d);
                for k in 0..head_dim {
                    let kv = read_f32_at(grouped_keys, k_base + k);
                    v_dot = read_f32_at(w_v, w_row + k).mul_add(kv, v_dot);
                    g_dot = read_f32_at(w_g, w_row + k).mul_add(kv, g_dot);
                }
                vals[r] = v_dot;
                gates[r] = g_dot;
                if g_dot > max_g {
                    max_g = g_dot;
                }
            }
            let mut sum_e = 0.0_f32;
            let mut acc_v = 0.0_f32;
            for r in 0..group_size {
                let e = (gates[r] - max_g).exp();
                sum_e += e;
                acc_v = e.mul_add(vals[r], acc_v);
            }
            let pooled = acc_v / sum_e;
            write_f32_at(pooled_out, out_base + d, pooled);
            sum_sq = pooled.mul_add(pooled, sum_sq);
        }
        let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + eps).sqrt();
        for d in 0..head_dim {
            let p = read_f32_at(pooled_out, out_base + d);
            write_f32_at(
                pooled_out,
                out_base + d,
                p * inv_rms * read_f32_at(norm_w, d),
            );
        }
    }
}

/// Reference CPU implementation of `laminar_compressed_indexer_group_score_f32`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_compressed_indexer_group_score_f32 ABI"
)]
pub(super) fn compressed_indexer_group_score_f32_cpu(
    q: &[u8],
    k_group: &[u8],
    weights: &[u8],
    scores_out: &mut [u8],
    n_queries: usize,
    n_groups: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    for q_idx in 0..n_queries {
        let w_row = q_idx * n_heads;
        let q_tok = w_row * head_dim;
        for g in 0..n_groups {
            let k_base = g * head_dim;
            let mut total = 0.0_f32;
            for h in 0..n_heads {
                let q_base = q_tok + h * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot = read_f32_at(q, q_base + d).mul_add(read_f32_at(k_group, k_base + d), dot);
                }
                let w_val = read_f32_at(weights, w_row + h) * scale;
                total = dot.max(0.0).mul_add(w_val, total);
            }
            write_f32_at(scores_out, q_idx * n_groups + g, total);
        }
    }
}

/// Selects top-K prior complete groups (expanded to `kpool` tokens each) + own group's causal
/// tokens, padded with `-1` to `index_topk` entries (matching `select_compression_indices`).
pub(super) fn select_compressed_topk_indices(
    group_scores: &[f32],
    pos: usize,
    kpool: usize,
    index_topk: usize,
    out_indices: &mut [i32],
) {
    out_indices.fill(-1);
    let own_group = pos / kpool;
    let prior_budget = index_topk.saturating_sub(kpool);
    let prior_group_budget = prior_budget / kpool;

    let mut cursor = 0usize;
    if own_group > 0 && prior_group_budget > 0 {
        let avail = own_group.min(group_scores.len());
        let take = prior_group_budget.min(avail);
        let mut order: Vec<usize> = (0..avail).collect();
        order.sort_by(|&a, &b| {
            group_scores[b]
                .total_cmp(&group_scores[a])
                .then_with(|| a.cmp(&b))
        });
        for &g in order.iter().take(take) {
            for r in 0..kpool {
                if cursor < prior_budget && cursor < out_indices.len() {
                    out_indices[cursor] = i32::try_from(g * kpool + r).unwrap_or(i32::MAX);
                    cursor += 1;
                }
            }
        }
    }

    // Own group's causal tokens unconditionally placed at `[prior_budget .. index_topk)`.
    let own_start = own_group * kpool;
    for r in 0..kpool {
        let tok_pos = own_start + r;
        let slot = prior_budget + r;
        if tok_pos <= pos && slot < out_indices.len() {
            out_indices[slot] = i32::try_from(tok_pos).unwrap_or(i32::MAX);
        }
    }
}

/// Builds sliding-window causal token index list `[max(0, pos+1-window)..=pos]` padded with `-1`.
pub(super) fn build_swa_topk_indices(pos: usize, window: usize, out_indices: &mut [i32]) {
    out_indices.fill(-1);
    let start = (pos + 1).saturating_sub(window);
    for (j, p) in (start..=pos).enumerate() {
        if j < out_indices.len() {
            out_indices[j] = i32::try_from(p).unwrap_or(i32::MAX);
        }
    }
}

/// Reference CPU implementation of `laminar_attn_sigmoid_gate_bf16`.
pub(super) fn attn_sigmoid_gate_bf16_cpu(attn: &[u8], gate: &[u8], y: &mut [u8], n_elems: usize) {
    for i in 0..n_elems {
        let a = read_bf16_at(attn, i);
        let g = read_bf16_at(gate, i);
        write_bf16_at(y, i, a * sigmoid_f32(g));
    }
}

// ============================================================================
// 6–9. FP8-B128 GEMM, INT4-G128 GEMM, and 3D Stacked INT4-G128 MoE
// ============================================================================

/// Reference CPU implementation of `laminar_gemm_fp8_b128_bf16`.
#[expect(clippy::many_single_char_names, reason = "standard GEMM dimensions")]
pub(super) fn gemm_fp8_b128_bf16_cpu(
    x: &[u8],
    w_fp8: &[u8],
    scales_f32: &[u8],
    y: &mut [u8],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_blocks = k.div_ceil(128);
    for row in 0..m {
        let x_base = row * k;
        for col in 0..n {
            let w_base = col * k;
            let s_row = (col >> 7) * k_blocks;
            let mut acc = 0.0_f32;
            for blk in 0..k_blocks {
                let sc = read_f32_at(scales_f32, s_row + blk);
                let k0 = blk << 7;
                let k1 = (k0 + 128).min(k);
                let mut b_acc = 0.0_f32;
                for kk in k0..k1 {
                    let xv = read_bf16_at(x, x_base + kk);
                    let wv = FP8_E4M3_LUT[usize::from(w_fp8[w_base + kk])];
                    b_acc = xv.mul_add(wv, b_acc);
                }
                acc = b_acc.mul_add(sc, acc);
            }
            write_bf16_at(y, row * n + col, acc);
        }
    }
}

/// Reference CPU implementation of `laminar_gemm_int4_g128_bf16`.
#[expect(clippy::many_single_char_names, reason = "standard GEMM dimensions")]
pub(super) fn gemm_int4_g128_bf16_cpu(
    x: &[u8],
    w_packed: &[u8],
    scales_bf16: &[u8],
    y: &mut [u8],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_words = k.div_ceil(8);
    let k_groups = k.div_ceil(128);
    for row in 0..m {
        let x_base = row * k;
        for col in 0..n {
            let w_base = col * k_words;
            let s_base = col * k_groups;
            let mut acc = 0.0_f32;
            for w_idx in 0..k_words {
                let word = read_u32_at(w_packed, w_base + w_idx);
                let sc = read_bf16_at(scales_bf16, s_base + (w_idx >> 4));
                let k0 = w_idx << 3;
                let mut w_acc = 0.0_f32;
                for j in 0..8 {
                    let kk = k0 + j;
                    if kk < k {
                        let qv = ((word >> (j * 4)) & 0xF) as f32 - 8.0;
                        w_acc = read_bf16_at(x, x_base + kk).mul_add(qv, w_acc);
                    }
                }
                acc = w_acc.mul_add(sc, acc);
            }
            write_bf16_at(y, row * n + col, acc);
        }
    }
}

/// Exact `HYV4FlashTopkRouter` grouped sigmoid+bias top-K router (`topk(2)` group sum).
#[expect(clippy::too_many_arguments, reason = "router parameters")]
pub(super) fn hy41_router_group_topk_cpu(
    logits_bytes: &[u8],
    bias_bytes: &[u8],
    out_ids: &mut [u8],
    out_weights: &mut [u8],
    n_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    route_scale: f32,
    norm_topk_prob: bool,
) {
    let ng = n_group.max(1);
    let group_sz = (num_experts / ng).max(1);
    let tkg = topk_group.clamp(1, ng);
    let has_bias = bias_bytes.len() >= num_experts * 4;
    let mut scores = vec![0.0_f32; num_experts];
    let mut choice = vec![0.0_f32; num_experts];

    for t in 0..n_tokens {
        for e in 0..num_experts {
            let s = sigmoid_f32(read_f32_at(logits_bytes, t * num_experts + e));
            scores[e] = s;
            let b = if has_bias {
                read_f32_at(bias_bytes, e)
            } else {
                0.0
            };
            choice[e] = s + b;
        }

        if ng > 1 {
            let mut g_scores: Vec<(usize, f32)> = (0..ng)
                .map(|g| {
                    let s0 = g * group_sz;
                    let s1 = (s0 + group_sz).min(num_experts);
                    let mut m1 = f32::NEG_INFINITY;
                    let mut m2 = f32::NEG_INFINITY;
                    for &v in &choice[s0..s1] {
                        if v > m1 {
                            m2 = m1;
                            m1 = v;
                        } else if v > m2 {
                            m2 = v;
                        }
                    }
                    let sum = if group_sz >= 2 { m1 + m2 } else { m1 };
                    (g, sum)
                })
                .collect();
            g_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut keep_group = vec![false; ng];
            for &(g, _) in g_scores.iter().take(tkg) {
                keep_group[g] = true;
            }
            for e in 0..num_experts {
                if !keep_group[(e / group_sz).min(ng - 1)] {
                    choice[e] = f32::NEG_INFINITY;
                }
            }
        }

        let mut order: Vec<usize> = (0..num_experts).collect();
        order.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then_with(|| a.cmp(&b)));

        let mut denom = 0.0_f32;
        for &eid in order.iter().take(top_k) {
            denom += scores[eid];
        }
        let inv_denom = if norm_topk_prob {
            1.0 / (denom + 1e-20)
        } else {
            1.0
        };
        for (s, &eid) in order.iter().take(top_k).enumerate() {
            let w = scores[eid] * inv_denom * route_scale;
            let idx = t * top_k + s;
            out_ids[idx * 4..idx * 4 + 4].copy_from_slice(&(eid as u32).to_le_bytes());
            write_f32_at(out_weights, idx, w);
        }
    }
}

/// Reference CPU implementation of `laminar_moe_int4_g128_gate_up_swiglu_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_moe_int4_g128_gate_up_swiglu_bf16 ABI"
)]
pub(super) fn moe_int4_g128_gate_up_swiglu_bf16_cpu(
    x: &[u8],
    gate_up_packed: &[u8],
    gate_up_scales: &[u8],
    topk_ids: &[u8],
    y: &mut [u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    num_experts: usize,
    swiglu_limit: f32,
) {
    let k_words = hidden_dim.div_ceil(8);
    let k_groups = hidden_dim.div_ceil(128);
    let two_inter = inter_dim * 2;
    for tok in 0..num_tokens {
        let x_base = tok * hidden_dim;
        for slot in 0..topk {
            let slot_idx = tok * topk + slot;
            let eid = read_u32_at(topk_ids, slot_idx) as usize;
            let out_base = slot_idx * inter_dim;
            if eid >= num_experts {
                for c in 0..inter_dim {
                    write_bf16_at(y, out_base + c, 0.0);
                }
                continue;
            }
            for col in 0..inter_dim {
                let g_row = eid * two_inter + col;
                let u_row = g_row + inter_dim;
                let mut g_acc = 0.0_f32;
                let mut u_acc = 0.0_f32;
                for w_idx in 0..k_words {
                    let g_word = read_u32_at(gate_up_packed, g_row * k_words + w_idx);
                    let u_word = read_u32_at(gate_up_packed, u_row * k_words + w_idx);
                    let grp = w_idx >> 4;
                    let g_sc = read_bf16_at(gate_up_scales, g_row * k_groups + grp);
                    let u_sc = read_bf16_at(gate_up_scales, u_row * k_groups + grp);
                    let k0 = w_idx << 3;
                    let mut gw = 0.0_f32;
                    let mut uw = 0.0_f32;
                    for j in 0..8 {
                        let kk = k0 + j;
                        if kk < hidden_dim {
                            let xv = read_bf16_at(x, x_base + kk);
                            let sh = j * 4;
                            let gq = ((g_word >> sh) & 0xF) as f32 - 8.0;
                            let uq = ((u_word >> sh) & 0xF) as f32 - 8.0;
                            gw = xv.mul_add(gq, gw);
                            uw = xv.mul_add(uq, uw);
                        }
                    }
                    g_acc = gw.mul_add(g_sc, g_acc);
                    u_acc = uw.mul_add(u_sc, u_acc);
                }
                let g_c = if swiglu_limit > 0.0 {
                    g_acc.min(swiglu_limit)
                } else {
                    g_acc
                };
                let u_c = if swiglu_limit > 0.0 {
                    u_acc.clamp(-swiglu_limit, swiglu_limit)
                } else {
                    u_acc
                };
                write_bf16_at(y, out_base + col, silu_f32(g_c) * u_c);
            }
        }
    }
}

/// Reference CPU implementation of `laminar_moe_int4_g128_down_combine_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_moe_int4_g128_down_combine_bf16 ABI"
)]
pub(super) fn moe_int4_g128_down_combine_bf16_cpu(
    h: &[u8],
    down_packed: &[u8],
    down_scales: &[u8],
    topk_ids: &[u8],
    topk_weights: &[u8],
    y: &mut [u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    num_experts: usize,
) {
    let i_words = inter_dim.div_ceil(8);
    let i_groups = inter_dim.div_ceil(128);
    for tok in 0..num_tokens {
        for col in 0..hidden_dim {
            let mut combined = 0.0_f32;
            for slot in 0..topk {
                let slot_idx = tok * topk + slot;
                let eid = read_u32_at(topk_ids, slot_idx) as usize;
                let w_tok = read_f32_at(topk_weights, slot_idx);
                if eid >= num_experts {
                    continue;
                }
                let h_base = slot_idx * inter_dim;
                let row_id = eid * hidden_dim + col;
                let mut acc = 0.0_f32;
                for w_idx in 0..i_words {
                    let word = read_u32_at(down_packed, row_id * i_words + w_idx);
                    let sc = read_bf16_at(down_scales, row_id * i_groups + (w_idx >> 4));
                    let k0 = w_idx << 3;
                    let mut w_acc = 0.0_f32;
                    for j in 0..8 {
                        let kk = k0 + j;
                        if kk < inter_dim {
                            let qv = ((word >> (j * 4)) & 0xF) as f32 - 8.0;
                            w_acc = read_bf16_at(h, h_base + kk).mul_add(qv, w_acc);
                        }
                    }
                    acc = w_acc.mul_add(sc, acc);
                }
                combined = w_tok.mul_add(acc, combined);
            }
            write_bf16_at(y, tok * hidden_dim + col, combined);
        }
    }
}

/// Reference CPU 3D stacked BF16 `gate_up_proj` + clipped SwiGLU.
#[expect(clippy::too_many_arguments, reason = "3D BF16 MoE gate_up ABI")]
pub(super) fn moe_bf16_gate_up_clipped_swiglu_cpu(
    x: &[u8],
    gate_up_bf16: &[u8],
    topk_ids: &[u8],
    y: &mut [u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    num_experts: usize,
    swiglu_limit: f32,
) {
    let two_inter = inter_dim * 2;
    for tok in 0..num_tokens {
        let x_base = tok * hidden_dim;
        for slot in 0..topk {
            let slot_idx = tok * topk + slot;
            let eid = read_u32_at(topk_ids, slot_idx) as usize;
            let out_base = slot_idx * inter_dim;
            if eid >= num_experts {
                for c in 0..inter_dim {
                    write_bf16_at(y, out_base + c, 0.0);
                }
                continue;
            }
            for col in 0..inter_dim {
                let g_base = (eid * two_inter + col) * hidden_dim;
                let u_base = (eid * two_inter + inter_dim + col) * hidden_dim;
                let mut g_acc = 0.0_f32;
                let mut u_acc = 0.0_f32;
                for k in 0..hidden_dim {
                    let xv = read_bf16_at(x, x_base + k);
                    g_acc = xv.mul_add(read_bf16_at(gate_up_bf16, g_base + k), g_acc);
                    u_acc = xv.mul_add(read_bf16_at(gate_up_bf16, u_base + k), u_acc);
                }
                let g_c = if swiglu_limit > 0.0 {
                    g_acc.min(swiglu_limit)
                } else {
                    g_acc
                };
                let u_c = if swiglu_limit > 0.0 {
                    u_acc.clamp(-swiglu_limit, swiglu_limit)
                } else {
                    u_acc
                };
                write_bf16_at(y, out_base + col, silu_f32(g_c) * u_c);
            }
        }
    }
}

// ============================================================================
// 10. Sparse Shared-KV MLA Attention with Learnable Sinks
// ============================================================================

/// Reference CPU implementation of `laminar_mla_sparse_kv_share_attn_sink_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "exact laminar_mla_sparse_kv_share_attn_sink_bf16 ABI"
)]
pub(super) fn mla_sparse_kv_share_attn_sink_bf16_cpu(
    q: &[u8],
    kv_cache: &[u8],
    topk_indices: &[i32],
    attn_sink: &[u8],
    out: &mut [u8],
    n_tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    kv_len: usize,
    topk: usize,
    q_pos0: usize,
    causal: bool,
    softmax_scale: f32,
) {
    let mut acc = vec![0.0_f32; v_dim];
    for t in 0..n_tokens {
        let max_valid_pos = q_pos0 + t;
        let idx_row = &topk_indices[t * topk..(t + 1) * topk];
        for h in 0..n_heads {
            let q_base = (t * n_heads + h) * qk_dim;
            let out_base = (t * n_heads + h) * v_dim;
            acc.fill(0.0);
            let mut max_score = -1e30_f32;
            let mut sum_exp = 0.0_f32;
            let mut valid_cnt = 0usize;

            for &raw_idx in idx_row {
                let Ok(uidx) = usize::try_from(raw_idx) else {
                    continue;
                };
                if uidx >= kv_len || (causal && uidx > max_valid_pos) {
                    continue;
                }
                valid_cnt += 1;
                let kv_base = uidx * qk_dim;
                let mut dot = 0.0_f32;
                for d in 0..qk_dim {
                    dot = read_bf16_at(q, q_base + d)
                        .mul_add(read_bf16_at(kv_cache, kv_base + d), dot);
                }
                let score = dot * softmax_scale;
                let new_max = max_score.max(score);
                let need_rescale = new_max > max_score && sum_exp > 0.0;
                let alpha = if need_rescale {
                    (max_score - new_max).exp()
                } else {
                    1.0
                };
                let prob = if new_max > max_score {
                    1.0
                } else {
                    (score - new_max).exp()
                };
                sum_exp = if need_rescale {
                    sum_exp.mul_add(alpha, prob)
                } else {
                    sum_exp + prob
                };
                max_score = new_max;
                if need_rescale {
                    for a in &mut acc {
                        *a *= alpha;
                    }
                }
                for (d, a) in acc.iter_mut().enumerate() {
                    let vv = read_bf16_at(kv_cache, kv_base + d);
                    *a = prob.mul_add(vv, *a);
                }
            }

            let sink_val = read_f32_at(attn_sink, h);
            let m_final = max_score.max(sink_val);
            let scale_prev = (max_score - m_final).exp();
            let sink_exp = (sink_val - m_final).exp();
            let denom = sum_exp.mul_add(scale_prev, sink_exp);
            let inv_denom = if valid_cnt > 0 {
                scale_prev / denom
            } else {
                0.0
            };
            for (d, &a) in acc.iter().enumerate() {
                write_bf16_at(out, out_base + d, a * inv_denom);
            }
        }
    }
}

/// CPU linear dispatch covering `BF16`, `FP8-B128`, and `INT4-G128` (used by MLA & DFly2.1 CPU).
pub(super) fn cpu_linear_hy41(
    x: &[u8],
    w: &LinearWeight<Vec<u8>>,
    y: &mut [u8],
    m: usize,
) -> Result<()> {
    match w {
        LinearWeight::Bf16 {
            w: wb,
            out_dim,
            in_dim,
        } => {
            for row in 0..m {
                let x_base = row * *in_dim;
                for col in 0..*out_dim {
                    let w_base = col * *in_dim;
                    let mut acc = 0.0_f32;
                    for k in 0..*in_dim {
                        acc =
                            read_bf16_at(x, x_base + k).mul_add(read_bf16_at(wb, w_base + k), acc);
                    }
                    write_bf16_at(y, row * *out_dim + col, acc);
                }
            }
            Ok(())
        }
        LinearWeight::Fp8B128 {
            q,
            s,
            out_dim,
            in_dim,
        } => {
            gemm_fp8_b128_bf16_cpu(x, q, s, y, m, *out_dim, *in_dim);
            Ok(())
        }
        LinearWeight::Int4G128 {
            w_packed,
            scales,
            out_dim,
            in_dim,
        } => {
            gemm_int4_g128_bf16_cpu(x, w_packed, scales, y, m, *out_dim, *in_dim);
            Ok(())
        }
        other => anyhow::bail!("cpu_linear_hy41 unsupported format {:?}", other.format()),
    }
}

pub(super) fn cpu_rmsnorm_bf16(
    x: &[u8],
    w: &[u8],
    y: &mut [u8],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..rows {
        let base = r * dim;
        let mut sum_sq = 0.0_f32;
        for d in 0..dim {
            let v = read_bf16_at(x, base + d);
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv = 1.0 / (sum_sq / (dim as f32) + eps).sqrt();
        for d in 0..dim {
            let v = read_bf16_at(x, base + d) * inv * read_bf16_at(w, d);
            write_bf16_at(y, base + d, v);
        }
    }
}

fn bf16_bytes_to_f32_bytes(src: &[u8], dst: &mut [u8], n: usize) {
    for i in 0..n {
        write_f32_at(dst, i, read_bf16_at(src, i));
    }
}

/// Full absorbed Gated MLA + optional 4× compressed gated indexer execution on CPU for one slice
/// (`slot`, `pos0`, `global_base`, `rows_per_slice`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "complete absorbed Gated MLA + 4x compressed indexer reference path for one CPU slot slice"
)]
pub(super) fn run_mla_slice_cpu(
    normed_slice: &[u8],
    mla: &GenericMlaWeights<Vec<u8>>,
    mixer: &MixerSpec,
    kv_cache: &mut LayerKvCache<Vec<u8>>,
    out_slice: &mut [u8],
    slot: usize,
    pos0: usize,
    global_base: usize,
    n_toks: usize,
    hidden: usize,
    rms_eps: f32,
) -> Result<()> {
    let MixerSpec::Mla {
        n_q,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        pos_enc,
        window,
        output_gate,
        indexer,
        ..
    } = mixer
    else {
        unreachable!("validated Mla mixer");
    };
    let (
        n_q,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        window,
        output_gate,
        indexer,
    ) = (
        *n_q,
        *q_lora_rank,
        *kv_lora_rank,
        *qk_nope_head_dim,
        *qk_rope_head_dim,
        *v_head_dim,
        *window,
        *output_gate,
        *indexer,
    );
    let LayerKvCache::MlaBf16 {
        kv,
        idx_tok_k,
        idx_grp_k,
        last_topk,
        last_chunk_topk,
        last_chunk_topk_width,
    } = kv_cache
    else {
        anyhow::bail!("Mla layer requires LayerKvCache::MlaBf16");
    };

    let theta = match *pos_enc {
        siphon::PosEncSpec::Rope { theta, .. } | siphon::PosEncSpec::MRope { theta, .. } => theta,
        _ => 1_000_000.0,
    };
    let qk_dim = qk_nope_head_dim + qk_rope_head_dim;
    let latent_dim = kv_lora_rank + qk_rope_head_dim;

    // 1. Optional output sigmoid gate projection.
    let mut gate_buf = if output_gate {
        let mut g = vec![0u8; n_toks * n_q * v_head_dim * 2];
        let wg = mla
            .gate_proj
            .as_ref()
            .context("output_gate=true requires mla.gate_proj")?;
        cpu_linear_hy41(normed_slice, wg, &mut g, n_toks)?;
        Some(g)
    } else {
        None
    };

    // 2. Query projection (`q_a_proj` + `q_a_norm` + `q_b_proj` or direct `q_proj`).
    let mut q_resid_buf = Vec::new();
    let mut q_buf = vec![0u8; n_toks * n_q * qk_dim * 2];
    if let (Some(qr), Some(qa), Some(qn)) =
        (q_lora_rank, mla.q_a_proj.as_ref(), mla.q_a_norm.as_ref())
    {
        let mut q_raw = vec![0u8; n_toks * qr * 2];
        q_resid_buf.resize(n_toks * qr * 2, 0u8);
        cpu_linear_hy41(normed_slice, qa, &mut q_raw, n_toks)?;
        cpu_rmsnorm_bf16(&q_raw, qn, &mut q_resid_buf, n_toks, qr, rms_eps);
        cpu_linear_hy41(&q_resid_buf, &mla.q_b_proj, &mut q_buf, n_toks)?;
    } else {
        cpu_linear_hy41(normed_slice, &mla.q_b_proj, &mut q_buf, n_toks)?;
    }

    // 3. Compressed KV projection + latent RMSNorm + interleaved RoPE -> write into linear KV cache.
    let mut kv_a_buf = vec![0u8; n_toks * latent_dim * 2];
    cpu_linear_hy41(normed_slice, &mla.kv_a_proj_with_mqa, &mut kv_a_buf, n_toks)?;
    let mut kv_pass_raw = vec![0u8; kv_lora_rank * 2];
    let mut kv_pass_norm = vec![0u8; kv_lora_rank * 2];
    let mut k_rot_tok = vec![0u8; qk_rope_head_dim * 2];
    for t in 0..n_toks {
        let pos = pos0 + t;
        let src_off = t * latent_dim * 2;
        kv_pass_raw.copy_from_slice(&kv_a_buf[src_off..src_off + kv_lora_rank * 2]);
        cpu_rmsnorm_bf16(
            &kv_pass_raw,
            &mla.kv_a_norm,
            &mut kv_pass_norm,
            1,
            kv_lora_rank,
            rms_eps,
        );
        k_rot_tok.copy_from_slice(&kv_a_buf[src_off + kv_lora_rank * 2..src_off + latent_dim * 2]);
        apply_interleaved_rope_bf16_token(
            &mut k_rot_tok,
            1,
            qk_rope_head_dim,
            0,
            qk_rope_head_dim,
            theta,
            pos,
        );
        let dst_off = (global_base + pos) * latent_dim * 2;
        kv[dst_off..dst_off + kv_lora_rank * 2].copy_from_slice(&kv_pass_norm);
        kv[dst_off + kv_lora_rank * 2..dst_off + latent_dim * 2].copy_from_slice(&k_rot_tok);

        // Apply interleaved RoPE to Q's rotary slice `[qk_nope_head_dim .. qk_dim]`.
        let q_tok_off = t * n_q * qk_dim * 2;
        apply_interleaved_rope_bf16_token(
            &mut q_buf[q_tok_off..q_tok_off + n_q * qk_dim * 2],
            n_q,
            qk_dim,
            qk_nope_head_dim,
            qk_rope_head_dim,
            theta,
            pos,
        );
    }

    // 4. Absorb Q_nope with W_kc[h]^T -> `q_absorbed [n_toks, n_q, kv_lora + qk_rope]`.
    let mut q_absorbed = vec![0u8; n_toks * n_q * latent_dim * 2];
    let mut q_nope_h = vec![0u8; n_toks * qk_nope_head_dim * 2];
    let mut q_abs_h = vec![0u8; n_toks * kv_lora_rank * 2];
    for (h, w_kc) in mla.w_kc_t.iter().enumerate().take(n_q) {
        for t in 0..n_toks {
            let src = ((t * n_q + h) * qk_dim) * 2;
            let dst = t * qk_nope_head_dim * 2;
            q_nope_h[dst..dst + qk_nope_head_dim * 2]
                .copy_from_slice(&q_buf[src..src + qk_nope_head_dim * 2]);
        }
        cpu_linear_hy41(&q_nope_h, w_kc, &mut q_abs_h, n_toks)?;
        for t in 0..n_toks {
            let dst = ((t * n_q + h) * latent_dim) * 2;
            let src_abs = t * kv_lora_rank * 2;
            let src_rot = ((t * n_q + h) * qk_dim + qk_nope_head_dim) * 2;
            q_absorbed[dst..dst + kv_lora_rank * 2]
                .copy_from_slice(&q_abs_h[src_abs..src_abs + kv_lora_rank * 2]);
            q_absorbed[dst + kv_lora_rank * 2..dst + latent_dim * 2]
                .copy_from_slice(&q_buf[src_rot..src_rot + qk_rope_head_dim * 2]);
        }
    }

    // 5. Build per-query sparse topk_indices (either via 4x compressed gated indexer OR SWA window).
    let kv_len = pos0 + n_toks;
    let (topk_width, topk_indices) = if let (Some(idx_spec), Some(idx_w)) =
        (indexer, mla.indexer.as_ref())
    {
        let tok_k_slab = idx_tok_k
            .as_mut()
            .context("indexed MLA missing idx_tok_k cache")?;
        let grp_k_slab = idx_grp_k
            .as_mut()
            .context("indexed MLA missing idx_grp_k cache")?;
        let id = idx_spec.head_dim;
        let ih = idx_spec.n_heads;
        let kpool = idx_spec.kpool;
        let nope_idx = id.saturating_sub(qk_rope_head_dim);

        // Project & normalize token keys -> store in FP32 slab `[global_base + pos, id]`.
        let mut tk_raw = vec![0u8; n_toks * id * 2];
        let mut tk_norm = vec![0u8; n_toks * id * 2];
        cpu_linear_hy41(normed_slice, &idx_w.wk, &mut tk_raw, n_toks)?;
        cpu_rmsnorm_bf16(&tk_raw, &idx_w.k_norm_w, &mut tk_norm, n_toks, id, rms_eps);
        for t in 0..n_toks {
            let pos = pos0 + t;
            let dst = (global_base + pos) * id * 4;
            bf16_bytes_to_f32_bytes(
                &tk_norm[t * id * 2..(t + 1) * id * 2],
                &mut tok_k_slab[dst..dst + id * 4],
                id,
            );
        }

        // Pool any groups completed by `[pos0 .. pos0 + n_toks)` using `compressed_indexer_key_pool_f32`.
        let first_complete_g = pos0 / kpool;
        let total_complete_g = kv_len / kpool;
        if total_complete_g > first_complete_g {
            let n_new_g = total_complete_g - first_complete_g;
            let mut grouped = vec![0u8; n_new_g * kpool * id * 4];
            for gi in 0..n_new_g {
                let g = first_complete_g + gi;
                let src = (global_base + g * kpool) * id * 4;
                let bytes = kpool * id * 4;
                grouped[gi * bytes..(gi + 1) * bytes]
                    .copy_from_slice(&tok_k_slab[src..src + bytes]);
            }
            let mut pooled = vec![0u8; n_new_g * id * 4];
            compressed_indexer_key_pool_f32_cpu(
                &grouped,
                &idx_w.pool_v_w,
                &idx_w.pool_g_w,
                &idx_w.pool_pos_bias,
                &idx_w.pool_norm_w,
                &mut pooled,
                n_new_g,
                kpool,
                id,
                rms_eps,
            );
            for gi in 0..n_new_g {
                let g = first_complete_g + gi;
                let slice = &mut pooled[gi * id * 4..(gi + 1) * id * 4];
                // Round-trip through BF16 to match HF `self.key_compressor(keys).to(token_keys.dtype)`
                for d in 0..id {
                    let v = bf16::from_f32(read_f32_at(slice, d)).to_f32();
                    write_f32_at(slice, d, v);
                }
                apply_interleaved_rope_f32_token(
                    slice,
                    1,
                    id,
                    nope_idx,
                    qk_rope_head_dim,
                    theta,
                    g * kpool,
                );
                let dst = (global_base + g) * id * 4;
                grp_k_slab[dst..dst + id * 4].copy_from_slice(slice);
            }
        }

        // Indexer queries + head weights -> group scores -> top-K token indices.
        let mut q_idx_bf16 = vec![0u8; n_toks * ih * id * 2];
        cpu_linear_hy41(&q_resid_buf, &idx_w.wq_b, &mut q_idx_bf16, n_toks)?;
        let mut q_idx_f32 = vec![0u8; n_toks * ih * id * 4];
        bf16_bytes_to_f32_bytes(&q_idx_bf16, &mut q_idx_f32, n_toks * ih * id);
        for t in 0..n_toks {
            let off = t * ih * id * 4;
            apply_interleaved_rope_f32_token(
                &mut q_idx_f32[off..off + ih * id * 4],
                ih,
                id,
                nope_idx,
                qk_rope_head_dim,
                theta,
                pos0 + t,
            );
        }
        let mut w_bf16 = vec![0u8; n_toks * ih * 2];
        cpu_linear_hy41(normed_slice, &idx_w.weights_proj, &mut w_bf16, n_toks)?;
        let mut w_f32 = vec![0u8; n_toks * ih * 4];
        bf16_bytes_to_f32_bytes(&w_bf16, &mut w_f32, n_toks * ih);

        let n_groups = total_complete_g;
        let mut scores_bytes = vec![0u8; n_toks * n_groups.max(1) * 4];
        if n_groups > 0 {
            let grp_slice = &grp_k_slab[global_base * id * 4..(global_base + n_groups) * id * 4];
            let scale = (ih as f32).powf(-0.5) * (id as f32).powf(-0.5);
            compressed_indexer_group_score_f32_cpu(
                &q_idx_f32,
                grp_slice,
                &w_f32,
                &mut scores_bytes,
                n_toks,
                n_groups,
                ih,
                id,
                scale,
            );
        }

        let topk = idx_spec.topk;
        let mut indices = vec![-1i32; n_toks * topk];
        let mut row_scores = vec![0.0_f32; n_groups];
        for t in 0..n_toks {
            for (g, rs) in row_scores.iter_mut().enumerate() {
                *rs = read_f32_at(&scores_bytes, t * n_groups + g);
            }
            select_compressed_topk_indices(
                &row_scores,
                pos0 + t,
                kpool,
                topk,
                &mut indices[t * topk..(t + 1) * topk],
            );
        }
        if slot < last_topk.len() && n_toks > 0 {
            let last_row = &indices[(n_toks - 1) * topk..n_toks * topk];
            last_topk[slot].clear();
            last_topk[slot].extend_from_slice(last_row);
            last_chunk_topk[slot].clear();
            last_chunk_topk[slot].extend_from_slice(&indices);
            last_chunk_topk_width[slot] = topk;
        }
        (topk, indices)
    } else {
        let win = window.unwrap_or(kv_len).max(1);
        let eff_topk = win.min(kv_len).max(1);
        let mut indices = vec![-1i32; n_toks * eff_topk];
        for t in 0..n_toks {
            build_swa_topk_indices(
                pos0 + t,
                win,
                &mut indices[t * eff_topk..(t + 1) * eff_topk],
            );
        }
        if slot < last_topk.len() && n_toks > 0 {
            let last_row = &indices[(n_toks - 1) * eff_topk..n_toks * eff_topk];
            last_topk[slot].clear();
            last_topk[slot].extend_from_slice(last_row);
            last_chunk_topk[slot].clear();
            last_chunk_topk[slot].extend_from_slice(&indices);
            last_chunk_topk_width[slot] = eff_topk;
        }
        (eff_topk, indices)
    };

    // 6. Sparse absorbed MLA attention with learnable per-head sinks.
    let kv_slot_slice = &kv[global_base * latent_dim * 2..(global_base + kv_len) * latent_dim * 2];
    let mut latent_out = vec![0u8; n_toks * n_q * kv_lora_rank * 2];
    let softmax_scale = 1.0 / (qk_dim as f32).sqrt();
    mla_sparse_kv_share_attn_sink_bf16_cpu(
        &q_absorbed,
        kv_slot_slice,
        &topk_indices,
        &mla.sinks,
        &mut latent_out,
        n_toks,
        n_q,
        latent_dim,
        kv_lora_rank,
        kv_len,
        topk_width,
        pos0,
        true,
        softmax_scale,
    );

    // 7. Expand latent_out per head via W_vc[h] -> `[n_toks, n_q * v_head_dim]`.
    let mut attn_out = vec![0u8; n_toks * n_q * v_head_dim * 2];
    let mut lat_h = vec![0u8; n_toks * kv_lora_rank * 2];
    let mut val_h = vec![0u8; n_toks * v_head_dim * 2];
    for (h, w_v) in mla.w_vc.iter().enumerate().take(n_q) {
        for t in 0..n_toks {
            let src = ((t * n_q + h) * kv_lora_rank) * 2;
            let dst = t * kv_lora_rank * 2;
            lat_h[dst..dst + kv_lora_rank * 2]
                .copy_from_slice(&latent_out[src..src + kv_lora_rank * 2]);
        }
        cpu_linear_hy41(&lat_h, w_v, &mut val_h, n_toks)?;
        for t in 0..n_toks {
            let dst = ((t * n_q + h) * v_head_dim) * 2;
            let src = t * v_head_dim * 2;
            attn_out[dst..dst + v_head_dim * 2].copy_from_slice(&val_h[src..src + v_head_dim * 2]);
        }
    }

    // 8. Optional elementwise sigmoid output gate + `o_proj`.
    if let Some(ref mut g_buf) = gate_buf {
        let mut gated = vec![0u8; n_toks * n_q * v_head_dim * 2];
        attn_sigmoid_gate_bf16_cpu(&attn_out, g_buf, &mut gated, n_toks * n_q * v_head_dim);
        cpu_linear_hy41(&gated, &mla.o_proj, out_slice, n_toks)?;
    } else {
        cpu_linear_hy41(&attn_out, &mla.o_proj, out_slice, n_toks)?;
    }
    let _ = hidden;
    Ok(())
}

/// Dispatches 3D stacked experts (`Int4G128` or `Bf16`) with clipped SwiGLU + weighted combine on CPU.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "3D stacked MoE expert forward across Int4G128, Int4G128HostOffloaded, and Bf16"
)]
pub(super) fn run_stacked_swiglu_moe_cpu(
    exp_in: &[u8],
    expert_up_slab: &StackedExpertWeights<Vec<u8>>,
    expert_down_slab: &StackedExpertWeights<Vec<u8>>,
    topk_ids: &[u8],
    topk_weights: &[u8],
    exp_hidden: &mut [u8],
    exp_out: &mut [u8],
    n_toks: usize,
    top_k: usize,
    exp_in_dim: usize,
    expert_inter: usize,
    num_experts: usize,
    swiglu_limit: f32,
) -> Result<()> {
    match (expert_up_slab, expert_down_slab) {
        (
            StackedExpertWeights::Int4G128 {
                w_packed: gu_p,
                scales: gu_s,
                ..
            },
            StackedExpertWeights::Int4G128 {
                w_packed: dn_p,
                scales: dn_s,
                ..
            },
        ) => {
            moe_int4_g128_gate_up_swiglu_bf16_cpu(
                exp_in,
                gu_p,
                gu_s,
                topk_ids,
                exp_hidden,
                n_toks,
                top_k,
                exp_in_dim,
                expert_inter,
                num_experts,
                swiglu_limit,
            );
            moe_int4_g128_down_combine_bf16_cpu(
                exp_hidden,
                dn_p,
                dn_s,
                topk_ids,
                topk_weights,
                exp_out,
                n_toks,
                top_k,
                exp_in_dim,
                expert_inter,
                num_experts,
            );
            Ok(())
        }
        (
            StackedExpertWeights::Int4G128HostOffloaded {
                w_packed: gu_p,
                scales: gu_s,
                ..
            },
            StackedExpertWeights::Int4G128HostOffloaded {
                w_packed: dn_p,
                scales: dn_s,
                ..
            },
        ) => {
            moe_int4_g128_gate_up_swiglu_bf16_cpu(
                exp_in,
                gu_p.as_bytes(),
                gu_s.as_bytes(),
                topk_ids,
                exp_hidden,
                n_toks,
                top_k,
                exp_in_dim,
                expert_inter,
                num_experts,
                swiglu_limit,
            );
            moe_int4_g128_down_combine_bf16_cpu(
                exp_hidden,
                dn_p.as_bytes(),
                dn_s.as_bytes(),
                topk_ids,
                topk_weights,
                exp_out,
                n_toks,
                top_k,
                exp_in_dim,
                expert_inter,
                num_experts,
            );
            Ok(())
        }
        (
            StackedExpertWeights::Bf16 { w: gu_w, .. },
            StackedExpertWeights::Bf16 { w: dn_w, .. },
        ) => {
            moe_bf16_gate_up_clipped_swiglu_cpu(
                exp_in,
                gu_w,
                topk_ids,
                exp_hidden,
                n_toks,
                top_k,
                exp_in_dim,
                expert_inter,
                num_experts,
                swiglu_limit,
            );
            // Weighted BF16 down-combine.
            for tok in 0..n_toks {
                for col in 0..exp_in_dim {
                    let mut acc = 0.0_f32;
                    for slot in 0..top_k {
                        let slot_idx = tok * top_k + slot;
                        let eid = read_u32_at(topk_ids, slot_idx) as usize;
                        let wt = read_f32_at(topk_weights, slot_idx);
                        if eid >= num_experts {
                            continue;
                        }
                        let h_base = slot_idx * expert_inter;
                        let w_base = (eid * exp_in_dim + col) * expert_inter;
                        let mut dot = 0.0_f32;
                        for k in 0..expert_inter {
                            dot = read_bf16_at(exp_hidden, h_base + k)
                                .mul_add(read_bf16_at(dn_w, w_base + k), dot);
                        }
                        acc = wt.mul_add(dot, acc);
                    }
                    write_bf16_at(exp_out, tok * exp_in_dim + col, acc);
                }
            }
            Ok(())
        }
        _ => anyhow::bail!("mismatched or unsupported 3D stacked MoE expert weight formats"),
    }
}
