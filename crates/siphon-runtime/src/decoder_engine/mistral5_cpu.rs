//! Pure-Rust CPU reference kernels for Mistral 5 frontier operators inside [`super::CpuDecoderBackend`]:
//! - `ResidualSpec::Wide` (multi-stream residual init, write/retention, and dual RMSNorm readout)
//! - `MixerSpec::Gdp` (causal conv1d + SiLU, H-step Householder Gated DeltaProduct recurrence, Mamba-2 gated RMSNorm)
//! - `MixerSpec::SparseAttn(Dsa)` (KV append, lightning indexer LayerNorm + scores + top-k, sparse/dense MQA)
//! - `MoeActivation::ClampedRelu2` BF16 expert `W1` activation

use half::bf16;
use laminar_runtime::cpu_rust::{bf16_to_f32, f32_to_bf16};

#[inline]
fn read_bf16(buf: &[u8], idx: usize) -> f32 {
    bf16_to_f32(u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]]))
}

#[inline]
fn write_bf16(buf: &mut [u8], idx: usize, val: f32) {
    let le = f32_to_bf16(val).to_le_bytes();
    buf[idx * 2] = le[0];
    buf[idx * 2 + 1] = le[1];
}

#[inline]
fn read_f32(buf: &[u8], idx: usize) -> f32 {
    f32::from_le_bytes([
        buf[idx * 4],
        buf[idx * 4 + 1],
        buf[idx * 4 + 2],
        buf[idx * 4 + 3],
    ])
}

#[inline]
fn write_f32(buf: &mut [u8], idx: usize, val: f32) {
    let le = val.to_le_bytes();
    buf[idx * 4..idx * 4 + 4].copy_from_slice(&le);
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0_f32 {
        x
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

/// Broadcasts BF16 token embeddings `[n_toks, dim]` into all `num_streams` FP32 wide-residual streams.
pub(super) fn embed_wide_init_cpu(
    embed_bf16: &[u8],
    streams_f32: &mut [u8],
    n_toks: usize,
    dim: usize,
    num_streams: usize,
) {
    for row in 0..n_toks {
        for col in 0..dim {
            let v = read_bf16(embed_bf16, row * dim + col);
            for s in 0..num_streams {
                write_f32(streams_f32, (row * num_streams + s) * dim + col, v);
            }
        }
    }
}

/// Executes Mistral 5 `ml5_wide_residual_op` on CPU (bit-matched to `stdlib/mistral5.lam`).
///
/// `flags`:
/// - bit 0 (`1`): write `update1` into `streams`
/// - bit 1 (`2`): add `update2` to `update1` before writing
/// - bit 2 (`4`): read stream mix 1 + RMSNorm (`norm1_w`) -> `out1`
/// - bit 3 (`8`): read stream mix 2 + RMSNorm (`norm2_w`) -> `out2`
#[expect(
    clippy::too_many_arguments,
    reason = "matches ml5_wide_residual_op ABI for dual write/read residual operations"
)]
pub(super) fn wide_residual_op_cpu(
    streams_f32: &mut [u8],
    update1_bf16: &[u8],
    update2_bf16: &[u8],
    norm1_w: &[u8],
    out1_bf16: &mut [u8],
    norm2_w: &[u8],
    out2_bf16: &mut [u8],
    n_toks: usize,
    dim: usize,
    num_streams: usize,
    flags: u32,
    eps: f32,
    max_forget: f32,
    write_logit: [f32; 4],
    retention_logit: [f32; 4],
    read1_logit: [f32; 4],
    read2_logit: [f32; 4],
) {
    let do_write = (flags & 1) != 0;
    let add_u2 = (flags & 2) != 0;
    let do_read1 = (flags & 4) != 0;
    let do_read2 = (flags & 8) != 0;

    let mut mix1 = vec![0.0_f32; dim];
    let mut mix2 = vec![0.0_f32; dim];

    for row in 0..n_toks {
        if do_read1 {
            mix1.fill(0.0);
        }
        if do_read2 {
            mix2.fill(0.0);
        }
        for col in 0..dim {
            let u = if do_write {
                let u1 = read_bf16(update1_bf16, row * dim + col);
                if add_u2 {
                    u1 + read_bf16(update2_bf16, row * dim + col)
                } else {
                    u1
                }
            } else {
                0.0_f32
            };
            for s in 0..num_streams {
                let idx = (row * num_streams + s) * dim + col;
                let mut cur = read_f32(streams_f32, idx);
                if do_write {
                    let wf = 2.0_f32 * sigmoid(write_logit[s]);
                    let rf = 1.0_f32 - max_forget * sigmoid(-retention_logit[s]);
                    cur = cur * rf + u * wf;
                    write_f32(streams_f32, idx, cur);
                }
                if do_read1 {
                    mix1[col] += sigmoid(read1_logit[s]) * cur;
                }
                if do_read2 {
                    mix2[col] += sigmoid(read2_logit[s]) * cur;
                }
            }
            if do_read1 {
                mix1[col] = bf16::from_f32(mix1[col]).to_f32();
            }
            if do_read2 {
                mix2[col] = bf16::from_f32(mix2[col]).to_f32();
            }
        }
        if do_read1 {
            let ss: f32 = mix1.iter().map(|v| v * v).sum();
            let inv = (ss / dim as f32 + eps).sqrt().recip();
            for (col, &m) in mix1.iter().enumerate() {
                let w = read_bf16(norm1_w, col);
                write_bf16(out1_bf16, row * dim + col, m * inv * w);
            }
        }
        if do_read2 {
            let ss: f32 = mix2.iter().map(|v| v * v).sum();
            let inv = (ss / dim as f32 + eps).sqrt().recip();
            for (col, &m) in mix2.iter().enumerate() {
                let w = read_bf16(norm2_w, col);
                write_bf16(out2_bf16, row * dim + col, m * inv * w);
            }
        }
    }
}

/// Runs GDP causal conv1d + SiLU, H-step Householder DeltaProduct recurrence, and Mamba-2 gated
/// RMSNorm for one request slot slice (`rows` consecutive tokens).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained GDP recurrent step matching ml5_gdp_* Laminar kernels"
)]
pub(super) fn gdp_step_cpu(
    qkv_gate_bf16: &mut [u8],
    decay_beta_bf16: &[u8],
    conv_w_bf16: &[u8],
    a_log_f32: &[u8],
    dt_bias_f32: &[u8],
    o_norm_w_bf16: &[u8],
    conv_state_f32: &mut [u8],
    ssm_state_f32: &mut [u8],
    out_bf16: &mut [u8],
    rows: usize,
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel: usize,
    num_householder: usize,
    eps: f32,
) {
    let q_tot = n_qk_heads * qk_head_dim;
    let k_tot = n_qk_heads * num_householder * qk_head_dim;
    let v_tot = n_v_heads * num_householder * v_head_dim;
    let conv_dim = q_tot + k_tot + v_tot;
    let out_dim = n_v_heads * v_head_dim;
    let qkv_stride = conv_dim + out_dim;
    let db_stride = n_v_heads * (1 + num_householder);
    let state_len = conv_kernel.saturating_sub(1);

    // 1. Causal depthwise conv1d + SiLU in-place over `q||k||v` columns.
    for c in 0..conv_dim {
        for t in 0..rows {
            let x = read_bf16(qkv_gate_bf16, t * qkv_stride + c);
            let mut y = 0.0_f32;
            for k in 0..state_len {
                y += read_f32(conv_state_f32, c * state_len + k)
                    * read_bf16(conv_w_bf16, c * conv_kernel + k);
            }
            y += x * read_bf16(conv_w_bf16, c * conv_kernel + state_len);
            if state_len > 0 {
                for k in 0..state_len - 1 {
                    let next = read_f32(conv_state_f32, c * state_len + k + 1);
                    write_f32(conv_state_f32, c * state_len + k, next);
                }
                write_f32(conv_state_f32, c * state_len + state_len - 1, x);
            }
            write_bf16(qkv_gate_bf16, t * qkv_stride + c, silu(y));
        }
    }

    // 2. H-step Householder Gated DeltaProduct recurrence.
    let q_scale = (qk_head_dim as f32).sqrt().recip();
    let v_per_qk = n_v_heads / n_qk_heads;
    let mut k_vec = vec![0.0_f32; qk_head_dim];
    let mut q_vec = vec![0.0_f32; qk_head_dim];
    for h in 0..n_v_heads {
        let qk_h = h / v_per_qk;
        let a_log = read_f32(a_log_f32, h);
        let dt_b = read_f32(dt_bias_f32, h);
        let s_base = h * v_head_dim * qk_head_dim;
        for t in 0..rows {
            let decay_in = read_bf16(decay_beta_bf16, t * db_stride + h);
            let g = (-a_log.exp() * softplus(decay_in + dt_b)).exp();
            for idx in 0..(v_head_dim * qk_head_dim) {
                let sv = read_f32(ssm_state_f32, s_base + idx) * g;
                write_f32(ssm_state_f32, s_base + idx, sv);
            }
            for j in 0..num_householder {
                let k_off = t * qkv_stride + q_tot + (qk_h * num_householder + j) * qk_head_dim;
                let mut k_ss = 0.0_f32;
                for (kc, slot) in k_vec.iter_mut().enumerate() {
                    let kv = read_bf16(qkv_gate_bf16, k_off + kc);
                    *slot = kv;
                    k_ss += kv * kv;
                }
                let k_inv = (k_ss + 1e-6_f32).sqrt().recip();
                for kv in &mut k_vec {
                    *kv *= k_inv;
                }
                let v_off = t * qkv_stride + q_tot + k_tot + (h * num_householder + j) * v_head_dim;
                let beta = sigmoid(read_bf16(
                    decay_beta_bf16,
                    t * db_stride + n_v_heads + h * num_householder + j,
                ));
                for vr in 0..v_head_dim {
                    let mut dot = 0.0_f32;
                    let row_base = s_base + vr * qk_head_dim;
                    for (kc, &kv) in k_vec.iter().enumerate() {
                        dot += read_f32(ssm_state_f32, row_base + kc) * kv;
                    }
                    let v_val = read_bf16(qkv_gate_bf16, v_off + vr);
                    let delta = beta * (v_val - dot);
                    for (kc, &kv) in k_vec.iter().enumerate() {
                        let cur = read_f32(ssm_state_f32, row_base + kc);
                        write_f32(ssm_state_f32, row_base + kc, cur + delta * kv);
                    }
                }
            }
            let q_off = t * qkv_stride + qk_h * qk_head_dim;
            let mut q_ss = 0.0_f32;
            for (kc, slot) in q_vec.iter_mut().enumerate() {
                let qv = read_bf16(qkv_gate_bf16, q_off + kc);
                *slot = qv;
                q_ss += qv * qv;
            }
            let q_inv = (q_ss + 1e-6_f32).sqrt().recip() * q_scale;
            for qv in &mut q_vec {
                *qv *= q_inv;
            }
            for vr in 0..v_head_dim {
                let row_base = s_base + vr * qk_head_dim;
                let mut y = 0.0_f32;
                for (kc, &qv) in q_vec.iter().enumerate() {
                    y += read_f32(ssm_state_f32, row_base + kc) * qv;
                }
                write_bf16(out_bf16, t * out_dim + h * v_head_dim + vr, y);
            }
        }
    }

    // 3. Mamba-2 gated RMSNorm (`norm_before_gate = false`, per-head over `v_head_dim`).
    let mut gated = vec![0.0_f32; v_head_dim];
    for t in 0..rows {
        for h in 0..n_v_heads {
            let mut ss = 0.0_f32;
            for (vr, slot) in gated.iter_mut().enumerate() {
                let o = read_bf16(out_bf16, t * out_dim + h * v_head_dim + vr);
                let g = read_bf16(
                    qkv_gate_bf16,
                    t * qkv_stride + conv_dim + h * v_head_dim + vr,
                );
                let gv = o * silu(g);
                *slot = gv;
                ss += gv * gv;
            }
            let inv_rms = (ss / v_head_dim as f32 + eps).sqrt().recip();
            for (vr, &gv) in gated.iter().enumerate() {
                let w = read_bf16(o_norm_w_bf16, h * v_head_dim + vr);
                write_bf16(
                    out_bf16,
                    t * out_dim + h * v_head_dim + vr,
                    gv * inv_rms * w,
                );
            }
        }
    }
}

/// Applies standard LayerNorm over each row (`[n_toks, dim]`) in BF16.
pub(super) fn layernorm_bf16_cpu(
    x_bf16: &[u8],
    w_bf16: &[u8],
    b_bf16: &[u8],
    out_bf16: &mut [u8],
    n_toks: usize,
    dim: usize,
    eps: f32,
) {
    for row in 0..n_toks {
        let base = row * dim;
        let mut mean = 0.0_f32;
        for c in 0..dim {
            mean += read_bf16(x_bf16, base + c);
        }
        mean /= dim as f32;
        let mut var = 0.0_f32;
        for c in 0..dim {
            let d = read_bf16(x_bf16, base + c) - mean;
            var += d * d;
        }
        let inv = (var / dim as f32 + eps).sqrt().recip();
        for c in 0..dim {
            let x = read_bf16(x_bf16, base + c);
            let w = read_bf16(w_bf16, c);
            let b = read_bf16(b_bf16, c);
            write_bf16(out_bf16, base + c, (x - mean) * inv * w + b);
        }
    }
}

/// Appends K/V rows from `qkv_bf16` into `k_cache` / `v_cache` at `pos0..pos0 + rows`.
#[expect(clippy::too_many_arguments, reason = "matches ml5_dsa_kv_append ABI")]
pub(super) fn dsa_kv_append_cpu(
    qkv_bf16: &[u8],
    k_cache: &mut [u8],
    v_cache: &mut [u8],
    rows: usize,
    pos0: usize,
    kv_w: usize,
    qkv_stride: usize,
    k_offset: usize,
    v_offset: usize,
) {
    for t in 0..rows {
        let dst = (pos0 + t) * kv_w * 2;
        let k_src = (t * qkv_stride + k_offset) * 2;
        let v_src = (t * qkv_stride + v_offset) * 2;
        k_cache[dst..dst + kv_w * 2].copy_from_slice(&qkv_bf16[k_src..k_src + kv_w * 2]);
        v_cache[dst..dst + kv_w * 2].copy_from_slice(&qkv_bf16[v_src..v_src + kv_w * 2]);
    }
}

/// LayerNorms indexer keys from `idx_kw` (`[rows, idx_dim + idx_heads]`) and appends to `idx_k_cache`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches ml5_dsa_idx_k_norm_append ABI"
)]
pub(super) fn dsa_idx_k_norm_append_cpu(
    idx_kw_bf16: &[u8],
    k_norm_w: &[u8],
    k_norm_b: &[u8],
    idx_k_cache: &mut [u8],
    rows: usize,
    pos0: usize,
    idx_dim: usize,
    kw_stride: usize,
    eps: f32,
) {
    for t in 0..rows {
        let row_off = t * kw_stride;
        let mut mean = 0.0_f32;
        for d in 0..idx_dim {
            mean += read_bf16(idx_kw_bf16, row_off + d);
        }
        mean /= idx_dim as f32;
        let mut var = 0.0_f32;
        for d in 0..idx_dim {
            let diff = read_bf16(idx_kw_bf16, row_off + d) - mean;
            var += diff * diff;
        }
        let inv = (var / idx_dim as f32 + eps).sqrt().recip();
        let dst_off = (pos0 + t) * idx_dim;
        for d in 0..idx_dim {
            let x = read_bf16(idx_kw_bf16, row_off + d);
            let w = read_bf16(k_norm_w, d);
            let b = read_bf16(k_norm_b, d);
            write_bf16(idx_k_cache, dst_off + d, (x - mean) * inv * w + b);
        }
    }
}

/// Computes DSA lightning indexer scores and selects `topk` key indices per query token.
#[expect(
    clippy::too_many_arguments,
    reason = "matches ml5_dsa_indexer_scores + ml5_dsa_indexer_topk ABI"
)]
pub(super) fn dsa_indexer_topk_cpu(
    idx_q_bf16: &[u8],
    idx_kw_bf16: &[u8],
    idx_k_cache: &[u8],
    topk_out_u32: &mut [u8],
    rows: usize,
    pos0: usize,
    idx_heads: usize,
    idx_dim: usize,
    topk: usize,
) {
    let kw_stride = idx_dim + idx_heads;
    let w_scale = ((idx_dim * idx_heads) as f32).sqrt().recip();
    for t in 0..rows {
        let q_pos = pos0 + t;
        let kv_len = q_pos + 1;
        if kv_len <= topk {
            continue;
        }
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(kv_len);
        for kp in 0..kv_len {
            let sc = if kp == q_pos {
                f32::INFINITY
            } else {
                let mut sum = 0.0_f32;
                for h in 0..idx_heads {
                    let q_base = (t * idx_heads + h) * idx_dim;
                    let k_base = kp * idx_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..idx_dim {
                        dot +=
                            read_bf16(idx_q_bf16, q_base + d) * read_bf16(idx_k_cache, k_base + d);
                    }
                    let w = read_bf16(idx_kw_bf16, t * kw_stride + idx_dim + h);
                    sum += w * w_scale * dot.max(0.0_f32);
                }
                sum
            };
            scored.push((kp, sc));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (i, &(kp, _)) in scored.iter().take(topk).enumerate() {
            let off = (t * topk + i) * 4;
            topk_out_u32[off..off + 4].copy_from_slice(&(kp as u32).to_le_bytes());
        }
    }
}

/// Runs sparse/dense DSA multi-query/grouped-query attention for `rows` tokens at `pos0`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches ml5_dsa_mqa_attention ABI"
)]
pub(super) fn dsa_mqa_attention_cpu(
    qkv_bf16: &[u8],
    k_cache: &[u8],
    v_cache: &[u8],
    topk_indices_u32: &[u8],
    out_bf16: &mut [u8],
    rows: usize,
    pos0: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    qkv_stride: usize,
    topk: usize,
    use_sparse: bool,
) {
    let scale = (head_dim as f32).sqrt().recip();
    let q_per_kv = n_q / n_kv;
    let kv_w = n_kv * head_dim;
    let q_w = n_q * head_dim;
    let mut key_positions: Vec<usize> = Vec::new();
    let mut logits: Vec<f32> = Vec::new();

    for t in 0..rows {
        let q_pos = pos0 + t;
        let kv_len = q_pos + 1;
        key_positions.clear();
        if use_sparse && kv_len > topk {
            for i in 0..topk {
                let off = (t * topk + i) * 4;
                let kp = u32::from_le_bytes([
                    topk_indices_u32[off],
                    topk_indices_u32[off + 1],
                    topk_indices_u32[off + 2],
                    topk_indices_u32[off + 3],
                ]) as usize;
                key_positions.push(kp);
            }
        } else {
            key_positions.extend(0..kv_len);
        }

        for qh in 0..n_q {
            let kvh = qh / q_per_kv;
            let q_base = t * qkv_stride + qh * head_dim;
            logits.clear();
            let mut mx = f32::NEG_INFINITY;
            for &kp in &key_positions {
                let k_base = kp * kv_w + kvh * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += read_bf16(qkv_bf16, q_base + d) * read_bf16(k_cache, k_base + d);
                }
                let s = dot * scale;
                mx = mx.max(s);
                logits.push(s);
            }
            let mut lsum = 0.0_f32;
            for v in &mut logits {
                *v = (*v - mx).exp();
                lsum += *v;
            }
            let inv_sum = lsum.recip();
            let out_base = t * q_w + qh * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0_f32;
                for (i, &kp) in key_positions.iter().enumerate() {
                    let v_base = kp * kv_w + kvh * head_dim;
                    acc += (logits[i] * inv_sum) * read_bf16(v_cache, v_base + d);
                }
                write_bf16(out_bf16, out_base + d, acc);
            }
        }
    }
}

/// Computes routed BF16 expert `W1` with `ClampedRelu2` activation (`tanh_clamp * tanh(relu(x)^2 / tanh_clamp)`).
#[expect(
    clippy::too_many_arguments,
    reason = "matches stacked routed MoE W1 dispatch"
)]
pub(super) fn moe_bf16_w1_clamped_relu2_cpu(
    x_bf16: &[u8],
    topk_ids_u32: &[u8],
    w1_slab_bf16: &[u8],
    out_bf16: &mut [u8],
    n_toks: usize,
    topk: usize,
    in_dim: usize,
    expert_inter: usize,
    clamp_scale: f32,
) {
    let inv_clamp = 1.0_f32 / clamp_scale;
    for t in 0..n_toks {
        for k in 0..topk {
            let id_off = (t * topk + k) * 4;
            let eid = u32::from_le_bytes([
                topk_ids_u32[id_off],
                topk_ids_u32[id_off + 1],
                topk_ids_u32[id_off + 2],
                topk_ids_u32[id_off + 3],
            ]) as usize;
            let w_exp_base = eid * expert_inter * in_dim;
            let x_base = t * in_dim;
            let o_base = (t * topk + k) * expert_inter;
            for row in 0..expert_inter {
                let w_row = w_exp_base + row * in_dim;
                let mut acc = 0.0_f32;
                for col in 0..in_dim {
                    acc += read_bf16(x_bf16, x_base + col) * read_bf16(w1_slab_bf16, w_row + col);
                }
                let r = acc.max(0.0_f32);
                let sq = r * r;
                let act = clamp_scale * (sq * inv_clamp).tanh();
                write_bf16(out_bf16, o_base + row, act);
            }
        }
    }
}
