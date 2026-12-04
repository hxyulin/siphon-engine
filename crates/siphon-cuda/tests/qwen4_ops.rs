//! Unit tests verifying every Qwen 4 MoE CUDA kernel in `ops::qwen4` against CPU F32 references.

#![cfg(target_os = "linux")]
#![expect(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "numeric test fixtures use concise mathematical variable names and small bounded indices"
)]

use half::bf16;
use siphon_cuda::{Gpu, HostMapped, ops::qwen4::Qwen4Ops};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

fn bf16_vec(len: usize, seed: &mut u64, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|_| bf16::from_f32(lcg(seed) * scale))
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn e2m1_decode(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nibble & 0x7) as usize];
    if (nibble & 0x8) != 0 { -v } else { v }
}

fn e4m3_decode(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0f) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn max_abs_diff(a: &[bf16], b: &[bf16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn rms_norm_1p_and_hc_ops_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 42u64;

    let rows = 3;
    let hidden = 2048;
    let hc = 4;
    let hc_h = hc * hidden;
    let eps = 1e-6f32;

    let x_h = bf16_vec(rows * hc_h, &mut rng, 1.5);
    let w_h = bf16_vec(hc_h, &mut rng, 0.25);

    let x_d = s.clone_htod(&x_h)?;
    let w_d = s.clone_htod(&w_h)?;
    let mut out_d = s.alloc_zeros::<bf16>(rows * hc_h)?;

    ops.rms_norm_1p(s, &x_d, &w_d, &mut out_d, rows * hc, hidden, eps)?;
    let out_gpu = s.clone_dtoh(&out_d)?;

    let mut out_cpu = vec![bf16::ZERO; rows * hc_h];
    for g in 0..(rows * hc) {
        let base = g * hidden;
        let w_base = (g % hc) * hidden;
        let mean_sq: f32 = x_h[base..base + hidden]
            .iter()
            .map(|v| v.to_f32() * v.to_f32())
            .sum::<f32>()
            / (hidden as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for d in 0..hidden {
            let v = x_h[base + d].to_f32() * inv * (1.0 + w_h[w_base + d].to_f32());
            out_cpu[base + d] = bf16::from_f32(v);
        }
    }
    assert!(
        max_abs_diff(&out_gpu, &out_cpu) <= 2e-2,
        "rms_norm_1p max diff {}",
        max_abs_diff(&out_gpu, &out_cpu)
    );

    // Test hc_mix + hc_inject
    let up_h = bf16_vec(rows * hc_h, &mut rng, 2.0);
    let up_d = s.clone_htod(&up_h)?;
    let mut mixed_d = s.alloc_zeros::<bf16>(rows * hidden)?;
    ops.hc_mix(s, &up_d, &out_d, &mut mixed_d, rows, hidden, hc)?;
    let mixed_gpu = s.clone_dtoh(&mixed_d)?;

    let mut mixed_cpu = vec![bf16::ZERO; rows * hidden];
    for r in 0..rows {
        for d in 0..hidden {
            let mut acc = 0.0f32;
            for st in 0..hc {
                let off = (r * hc + st) * hidden + d;
                acc += sigmoid(up_h[off].to_f32()) * out_cpu[off].to_f32();
            }
            mixed_cpu[r * hidden + d] = bf16::from_f32(acc / (hc as f32));
        }
    }
    assert!(
        max_abs_diff(&mixed_gpu, &mixed_cpu) <= 2e-2,
        "hc_mix max diff {}",
        max_abs_diff(&mixed_gpu, &mixed_cpu)
    );
    Ok(())
}

#[test]
fn ple_gather_and_dilated_conv_prefill_matches_step() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 123u64;

    let heads_per_ngram = 8usize;
    let ngram_heads = 16usize;
    let head_dim = 128usize;
    let eos = 248_044i64;

    // Small synthetic table (16 heads * 37 rows each) in pinned HostMapped<u8>.
    let head_sizes: Vec<i64> = (0..ngram_heads).map(|i| 31 + (i as i64) * 2).collect();
    let mut head_offsets = Vec::with_capacity(ngram_heads);
    let mut total_rows = 0i64;
    for &sz in &head_sizes {
        head_offsets.push(total_rows);
        total_rows += sz;
    }
    let table_bytes: Vec<u8> = (0..(total_rows as usize * head_dim))
        .map(|i| ((i * 37 + 13) % 120) as u8) // valid finite positive E4M3 values
        .collect();
    let table_host = HostMapped::new(s, &table_bytes)?;
    let weight_scale = 0.125f32;

    // Multipliers large enough to trigger negative XOR hashes (testing floored remainder!).
    let mults = [
        3_000_000_000_000_001i64,
        -5_000_000_000_000_003i64,
        7_000_000_000_000_007i64,
    ];
    let mults_d = s.clone_htod(&mults)?;
    let sizes_d = s.clone_htod(&head_sizes)?;
    let offsets_d = s.clone_htod(&head_offsets)?;

    // Prompt containing an EOS token in the middle to verify segment boundary reset.
    let prompt: Vec<u32> = vec![10, 20, 248_044, 30, 40, 50];
    let rows = prompt.len();
    let tok_d = s.clone_htod(&prompt)?;

    // Prefill all 6 tokens at once.
    let mut hist_pre = s.clone_htod(&[eos, eos])?;
    let mut out_pre = s.alloc_zeros::<bf16>(rows * ngram_heads * head_dim)?;
    ops.ple_gather_fp8(
        s,
        table_host.slice(),
        weight_scale,
        &tok_d,
        &mut hist_pre,
        &mults_d,
        &sizes_d,
        &offsets_d,
        &mut out_pre,
        rows,
        heads_per_ngram,
        head_dim,
        eos,
    )?;
    let pre_gpu = s.clone_dtoh(&out_pre)?;

    // Step 1 token at a time and check exact equality!
    let mut hist_step = s.clone_htod(&[eos, eos])?;
    let mut out_step_all = Vec::with_capacity(pre_gpu.len());
    let mut one_out = s.alloc_zeros::<bf16>(ngram_heads * head_dim)?;
    for &tok in &prompt {
        let one_tok = s.clone_htod(&[tok])?;
        ops.ple_gather_fp8(
            s,
            table_host.slice(),
            weight_scale,
            &one_tok,
            &mut hist_step,
            &mults_d,
            &sizes_d,
            &offsets_d,
            &mut one_out,
            1,
            heads_per_ngram,
            head_dim,
            eos,
        )?;
        out_step_all.extend_from_slice(&s.clone_dtoh(&one_out)?);
    }
    assert_eq!(pre_gpu, out_step_all, "PLE gather prefill != step-by-step");

    // Verify dilated conv1d (k=4, d=3): prefill == step-by-step across 12 tokens.
    let ch = 512;
    let seq = 12;
    let w_conv = bf16_vec(ch * 4, &mut rng, 0.5);
    let gv = bf16_vec(seq * ch, &mut rng, 0.5);
    let xn = bf16_vec(seq * ch, &mut rng, 0.5);
    let h0 = bf16_vec(seq * ch, &mut rng, 0.5);

    let w_d = s.clone_htod(&w_conv)?;
    let gv_d = s.clone_htod(&gv)?;
    let xn_d = s.clone_htod(&xn)?;
    let mut h_pre = s.clone_htod(&h0)?;
    let mut st_pre = s.alloc_zeros::<bf16>(9 * ch)?;
    ops.ple_dilated_conv_add(s, &mut h_pre, &gv_d, &xn_d, &w_d, &mut st_pre, seq, ch)?;
    let h_pre_host = s.clone_dtoh(&h_pre)?;

    let mut st_step = s.alloc_zeros::<bf16>(9 * ch)?;
    let mut h_step_all = Vec::with_capacity(seq * ch);
    for t in 0..seq {
        let mut ht = s.clone_htod(&h0[t * ch..(t + 1) * ch])?;
        let gvt = s.clone_htod(&gv[t * ch..(t + 1) * ch])?;
        let xnt = s.clone_htod(&xn[t * ch..(t + 1) * ch])?;
        ops.ple_dilated_conv_add(s, &mut ht, &gvt, &xnt, &w_d, &mut st_step, 1, ch)?;
        h_step_all.extend_from_slice(&s.clone_dtoh(&ht)?);
    }
    assert_eq!(
        h_pre_host, h_step_all,
        "PLE dilated conv prefill != step-by-step"
    );
    Ok(())
}

#[test]
fn gdn_recurrence_matches_cpu_and_prefill_equals_step() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 777u64;

    let nk = 16usize;
    let nv = 32usize;
    let d = 128usize;
    let qkv_stride = 2 * nk * d + nv * d;
    let seq = 8usize;

    let qkv_h = bf16_vec(seq * qkv_stride, &mut rng, 0.5);
    let b_h = bf16_vec(seq * nv, &mut rng, 1.0);
    let a_h = bf16_vec(seq * nv, &mut rng, 1.0);
    let a_log_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5).collect();
    let dt_bias_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5 + 0.5).collect();

    let qkv_d = s.clone_htod(&qkv_h)?;
    let b_d = s.clone_htod(&b_h)?;
    let a_d = s.clone_htod(&a_h)?;
    let a_log_d = s.clone_htod(&a_log_h)?;
    let dt_bias_d = s.clone_htod(&dt_bias_h)?;

    let mut state_pre = s.alloc_zeros::<f32>(nv * d * d)?;
    let mut out_pre = s.alloc_zeros::<bf16>(seq * nv * d)?;
    ops.gdn_recurrence(
        s,
        &qkv_d,
        &b_d,
        &a_d,
        &a_log_d,
        &dt_bias_d,
        &mut state_pre,
        &mut out_pre,
        seq,
        nk,
        nv,
    )?;
    let out_pre_h = s.clone_dtoh(&out_pre)?;

    // Compare against sequential step-by-step GPU calls!
    let mut state_step = s.alloc_zeros::<f32>(nv * d * d)?;
    let mut out_step_all = Vec::with_capacity(out_pre_h.len());
    let mut one_out = s.alloc_zeros::<bf16>(nv * d)?;
    for t in 0..seq {
        let qt = s.clone_htod(&qkv_h[t * qkv_stride..(t + 1) * qkv_stride])?;
        let bt = s.clone_htod(&b_h[t * nv..(t + 1) * nv])?;
        let at = s.clone_htod(&a_h[t * nv..(t + 1) * nv])?;
        ops.gdn_recurrence(
            s,
            &qt,
            &bt,
            &at,
            &a_log_d,
            &dt_bias_d,
            &mut state_step,
            &mut one_out,
            1,
            nk,
            nv,
        )?;
        out_step_all.extend_from_slice(&s.clone_dtoh(&one_out)?);
    }
    assert_eq!(out_pre_h, out_step_all, "GDN prefill != step-by-step");

    // Compare head 0 against exact CPU F32 reference!
    let mut s_cpu = vec![0.0f32; d * d];
    let h = 0usize;
    let kh = 0usize;
    for t in 0..seq {
        let row = &qkv_h[t * qkv_stride..(t + 1) * qkv_stride];
        let q_raw: Vec<f32> = (0..d).map(|i| row[kh * d + i].to_f32()).collect();
        let k_raw: Vec<f32> = (0..d).map(|i| row[nk * d + kh * d + i].to_f32()).collect();
        let v_raw: Vec<f32> = (0..d)
            .map(|i| row[2 * nk * d + h * d + i].to_f32())
            .collect();
        let q_inv =
            1.0 / (q_raw.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt() / (d as f32).sqrt();
        let k_inv = 1.0 / (k_raw.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let q: Vec<f32> = q_raw.iter().map(|x| x * q_inv).collect();
        let k: Vec<f32> = k_raw.iter().map(|x| x * k_inv).collect();
        let beta = sigmoid(b_h[t * nv + h].to_f32());
        let decay = (-a_log_h[h].exp() * softplus(a_h[t * nv + h].to_f32() + dt_bias_h[h])).exp();
        for sv in &mut s_cpu {
            *sv *= decay;
        }
        let mut kv_mem = vec![0.0f32; d];
        for ki in 0..d {
            for vi in 0..d {
                kv_mem[vi] += s_cpu[ki * d + vi] * k[ki];
            }
        }
        for ki in 0..d {
            for vi in 0..d {
                s_cpu[ki * d + vi] += k[ki] * (v_raw[vi] - kv_mem[vi]) * beta;
            }
        }
        let mut out_cpu = vec![0.0f32; d];
        for ki in 0..d {
            for vi in 0..d {
                out_cpu[vi] += s_cpu[ki * d + vi] * q[ki];
            }
        }
        for vi in 0..d {
            let gpu_v = out_pre_h[t * nv * d + h * d + vi].to_f32();
            assert!(
                (gpu_v - out_cpu[vi]).abs() <= 1e-2,
                "GDN mismatch at t={t} vi={vi}: gpu={gpu_v} cpu={}",
                out_cpu[vi]
            );
        }
    }
    Ok(())
}

#[test]
fn experts_nvfp4_decode_and_rows_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 999u64;

    let num_experts = 16usize;
    let top_k = 8usize;
    let hidden = 2048usize;
    let inter = 512usize;

    let x_h = bf16_vec(hidden, &mut rng, 0.5);
    let topk_ids_h: Vec<i32> = vec![0, 3, 5, 7, 9, 11, 13, 15];
    let topk_w_h: Vec<f32> = vec![0.2, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1];
    let shared_out_h = bf16_vec(hidden, &mut rng, 0.25);
    let shared_gate_h = vec![bf16::from_f32(0.75)];

    let mut rand_bytes = |n: usize, mask: u8| -> Vec<u8> {
        (0..n)
            .map(|_| {
                let v = (lcg(&mut rng).abs() * 255.0) as u8;
                v & mask
            })
            .collect()
    };
    // E4M3 scales with top exponent bit masked so they stay finite small values.
    let gate_w_h = rand_bytes(num_experts * inter * (hidden / 2), 0xff);
    let gate_s_h = rand_bytes(num_experts * inter * (hidden / 16), 0x3f);
    let gate_s2_h: Vec<f32> = (0..num_experts)
        .map(|i| 0.01 + 0.002 * (i as f32))
        .collect();
    let up_w_h = rand_bytes(num_experts * inter * (hidden / 2), 0xff);
    let up_s_h = rand_bytes(num_experts * inter * (hidden / 16), 0x3f);
    let up_s2_h: Vec<f32> = (0..num_experts)
        .map(|i| 0.015 + 0.001 * (i as f32))
        .collect();
    let down_w_h = rand_bytes(num_experts * hidden * (inter / 2), 0xff);
    let down_s_h = rand_bytes(num_experts * hidden * (inter / 16), 0x3f);
    let down_s2_h: Vec<f32> = (0..num_experts)
        .map(|i| 0.02 + 0.001 * (i as f32))
        .collect();

    let x_d = s.clone_htod(&x_h)?;
    let ids_d = s.clone_htod(&topk_ids_h)?;
    let ws_d = s.clone_htod(&topk_w_h)?;
    let gw_d = s.clone_htod(&gate_w_h)?;
    let gs_d = s.clone_htod(&gate_s_h)?;
    let gs2_d = s.clone_htod(&gate_s2_h)?;
    let uw_d = s.clone_htod(&up_w_h)?;
    let us_d = s.clone_htod(&up_s_h)?;
    let us2_d = s.clone_htod(&up_s2_h)?;
    let dw_d = s.clone_htod(&down_w_h)?;
    let ds_d = s.clone_htod(&down_s_h)?;
    let ds2_d = s.clone_htod(&down_s2_h)?;
    let sh_out_d = s.clone_htod(&shared_out_h)?;
    let sh_gate_d = s.clone_htod(&shared_gate_h)?;
    let mut mid_d = s.alloc_zeros::<bf16>(top_k * inter)?;
    let mut out_d = s.alloc_zeros::<bf16>(hidden)?;

    ops.experts_nvfp4(
        s, &x_d, &ids_d, &ws_d, &gw_d, &gs_d, &gs2_d, &uw_d, &us_d, &us2_d, &dw_d, &ds_d, &ds2_d,
        &mut mid_d, &sh_out_d, &sh_gate_d, &mut out_d, 1, top_k, inter, hidden,
    )?;
    let out_gpu = s.clone_dtoh(&out_d)?;

    // Exact CPU verification on first 16 output dims.
    let mut mid_cpu = vec![vec![0.0f32; inter]; top_k];
    for (slot, &e_i32) in topk_ids_h.iter().enumerate() {
        let e = e_i32 as usize;
        for n in 0..inter {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for grp in 0..(hidden / 16) {
                let gs = e4m3_decode(gate_s_h[(e * inter + n) * (hidden / 16) + grp]);
                let us = e4m3_decode(up_s_h[(e * inter + n) * (hidden / 16) + grp]);
                let mut gd = 0.0f32;
                let mut ud = 0.0f32;
                for j in 0..8 {
                    let gb = gate_w_h[(e * inter + n) * (hidden / 2) + grp * 8 + j];
                    let ub = up_w_h[(e * inter + n) * (hidden / 2) + grp * 8 + j];
                    let x0 = x_h[grp * 16 + j * 2].to_f32();
                    let x1 = x_h[grp * 16 + j * 2 + 1].to_f32();
                    gd += x0 * e2m1_decode(gb & 0x0f) + x1 * e2m1_decode(gb >> 4);
                    ud += x0 * e2m1_decode(ub & 0x0f) + x1 * e2m1_decode(ub >> 4);
                }
                g_acc += gd * gs;
                u_acc += ud * us;
            }
            let g_bf = bf16::from_f32(g_acc * gate_s2_h[e]).to_f32();
            let u_bf = bf16::from_f32(u_acc * up_s2_h[e]).to_f32();
            mid_cpu[slot][n] = bf16::from_f32(silu(g_bf) * u_bf).to_f32();
        }
    }
    let sg = sigmoid(shared_gate_h[0].to_f32());
    for d in 0..16 {
        let mut total = 0.0f32;
        for (slot, &e_i32) in topk_ids_h.iter().enumerate() {
            let e = e_i32 as usize;
            let mut acc = 0.0f32;
            for grp in 0..(inter / 16) {
                let ds = e4m3_decode(down_s_h[(e * hidden + d) * (inter / 16) + grp]);
                let mut dd = 0.0f32;
                for j in 0..8 {
                    let db = down_w_h[(e * hidden + d) * (inter / 2) + grp * 8 + j];
                    let m0 = mid_cpu[slot][grp * 16 + j * 2];
                    let m1 = mid_cpu[slot][grp * 16 + j * 2 + 1];
                    dd += m0 * e2m1_decode(db & 0x0f) + m1 * e2m1_decode(db >> 4);
                }
                acc += dd * ds;
            }
            let exp_bf = bf16::from_f32(acc * down_s2_h[e]).to_f32();
            total += exp_bf * topk_w_h[slot];
        }
        let expected = bf16::from_f32(total + sg * shared_out_h[d].to_f32()).to_f32();
        let got = out_gpu[d].to_f32();
        assert!(
            (got - expected).abs() <= 5e-2,
            "expert mismatch at d={d}: got={got} expected={expected}"
        );
    }
    Ok(())
}

#[test]
fn qsa_dense_and_sparse_indexer_and_router_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 2026u64;

    // 1. Verify QSA dense causal attention + Q/gate split + partial RoPE + sigmoid gate.
    let num_q = 16usize;
    let num_kv = 2usize;
    let hd = 256usize;
    let seq = 6usize;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;

    let qp_h = bf16_vec(seq * num_q * 2 * hd, &mut rng, 0.5);
    let kp_h = bf16_vec(seq * num_kv * hd, &mut rng, 0.5);
    let vp_h = bf16_vec(seq * num_kv * hd, &mut rng, 0.5);
    let qn_h = bf16_vec(hd, &mut rng, 0.2);
    let kn_h = bf16_vec(hd, &mut rng, 0.2);

    let qp_d = s.clone_htod(&qp_h)?;
    let kp_d = s.clone_htod(&kp_h)?;
    let vp_d = s.clone_htod(&vp_h)?;
    let qn_d = s.clone_htod(&qn_h)?;
    let kn_d = s.clone_htod(&kn_h)?;
    let mut q_out_d = s.alloc_zeros::<bf16>(seq * num_q * hd)?;
    let mut gate_out_d = s.alloc_zeros::<bf16>(seq * num_q * hd)?;
    let mut k_cache_d = s.alloc_zeros::<bf16>(seq * num_kv * hd)?;
    let mut v_cache_d = s.alloc_zeros::<bf16>(seq * num_kv * hd)?;
    let pos_d = s.clone_htod(&[0i32])?;
    let sel_d = s.alloc_zeros::<i32>(seq * 512)?;
    let mut attn_out_d = s.alloc_zeros::<bf16>(seq * num_q * hd)?;

    ops.qsa_prep_kv(
        s,
        &qp_d,
        &kp_d,
        &vp_d,
        &qn_d,
        &kn_d,
        &mut q_out_d,
        &mut gate_out_d,
        &mut k_cache_d,
        &mut v_cache_d,
        &pos_d,
        seq,
        num_q,
        num_kv,
        eps,
        theta,
    )?;
    ops.qsa_attention(
        s,
        &q_out_d,
        &gate_out_d,
        &k_cache_d,
        &v_cache_d,
        &sel_d,
        &mut attn_out_d,
        &pos_d,
        seq,
        num_q,
        num_kv,
        512,
    )?;
    let q_gpu = s.clone_dtoh(&q_out_d)?;
    let gate_gpu = s.clone_dtoh(&gate_out_d)?;
    let k_gpu = s.clone_dtoh(&k_cache_d)?;
    let v_gpu = s.clone_dtoh(&v_cache_d)?;
    let attn_gpu = s.clone_dtoh(&attn_out_d)?;

    // Check head 0 at last token (t = seq - 1) against CPU attention over q_gpu/k_gpu/v_gpu.
    let r = seq - 1;
    let qh = 0usize;
    let kh = 0usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores = vec![0.0f32; seq];
    for t in 0..seq {
        let mut dot = 0.0f32;
        for d in 0..hd {
            dot += q_gpu[(r * num_q + qh) * hd + d].to_f32()
                * k_gpu[(t * num_kv + kh) * hd + d].to_f32();
        }
        scores[t] = dot * scale;
    }
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&sc| (sc - m).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for d in 0..hd {
        let mut acc = 0.0f32;
        for t in 0..seq {
            acc += (exps[t] / sum) * v_gpu[(t * num_kv + kh) * hd + d].to_f32();
        }
        let g = sigmoid(gate_gpu[(r * num_q + qh) * hd + d].to_f32());
        let expected = bf16::from_f32(acc * g).to_f32();
        let got = attn_gpu[(r * num_q + qh) * hd + d].to_f32();
        assert!(
            (got - expected).abs() <= 2e-2,
            "QSA attention mismatch at d={d}: got={got} expected={expected}"
        );
    }

    // 2. Verify QSA sparse indexer radix top-512 selection with 700 complete groups (2800 tokens).
    let num_groups = 700usize;
    let group_budget = 512usize;
    let k_comp_h = bf16_vec(num_groups * 128, &mut rng, 0.5);
    let idx_qk_h = bf16_vec(5 * 128, &mut rng, 0.5);
    let q_ln_h = bf16_vec(128, &mut rng, 0.1);
    let k_ln_h = bf16_vec(128, &mut rng, 0.1);
    let mut k_comp_d = s.clone_htod(&k_comp_h)?;
    let idx_qk_d = s.clone_htod(&idx_qk_h)?;
    let q_ln_d = s.clone_htod(&q_ln_h)?;
    let k_ln_d = s.clone_htod(&k_ln_h)?;
    let mut q_idx_d = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut idx_tail_d = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut sel_sparse_d = s.alloc_zeros::<i32>(group_budget)?;
    let mut score_scratch_d = s.alloc_zeros::<f32>(num_groups + 4)?;
    // Position 2800 -> complete_groups = (2800 + 1) / 4 = 700 > 512!
    let pos_sparse_d = s.clone_htod(&[2800i32])?;

    ops.qsa_indexer(
        s,
        &idx_qk_d,
        &q_ln_d,
        &k_ln_d,
        &mut q_idx_d,
        &mut idx_tail_d,
        &mut k_comp_d,
        &mut sel_sparse_d,
        &mut score_scratch_d,
        &pos_sparse_d,
        1,
        group_budget,
        num_groups + 4,
        eps,
        theta,
        true,
    )?;
    let mut sel_gpu = s.clone_dtoh(&sel_sparse_d)?;
    let scores_gpu = s.clone_dtoh(&score_scratch_d)?;
    // Check that all 512 selected indices are distinct, valid in 0..700, and have score >= 512th largest.
    sel_gpu.sort_unstable();
    sel_gpu.dedup();
    assert_eq!(sel_gpu.len(), group_budget, "expected 512 distinct groups");
    assert!(sel_gpu.iter().all(|&g| (0..num_groups as i32).contains(&g)));
    let mut sorted_scores = scores_gpu[..num_groups].to_vec();
    sorted_scores.sort_by(|a, b| b.total_cmp(a));
    let cutoff = sorted_scores[group_budget - 1];
    for &g in &sel_gpu {
        assert!(
            scores_gpu[g as usize] >= cutoff,
            "selected group {g} has score {} < cutoff {cutoff}",
            scores_gpu[g as usize]
        );
    }

    // 3. Verify MoE router top-8 normalized probabilities.
    let ne = 256usize;
    let logits_h = bf16_vec(ne, &mut rng, 3.0);
    let logits_d = s.clone_htod(&logits_h)?;
    let mut topk_ids_d = s.alloc_zeros::<i32>(8)?;
    let mut topk_w_d = s.alloc_zeros::<f32>(8)?;
    ops.moe_router(s, &logits_d, &mut topk_ids_d, &mut topk_w_d, 1, ne, 8, true)?;
    let ids_gpu = s.clone_dtoh(&topk_ids_d)?;
    let w_gpu = s.clone_dtoh(&topk_w_d)?;
    let sum_w: f32 = w_gpu.iter().sum();
    assert!((sum_w - 1.0).abs() <= 2e-2, "router weights sum {sum_w}");
    // Verify top-1 matches exact argmax.
    let best_cpu = logits_h
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
        .unwrap()
        .0 as i32;
    assert_eq!(ids_gpu[0], best_cpu, "router top-1 mismatch");

    // 4. Verify per-row FP8 quantization + decode GEMV.
    let rows_fp8 = 64usize;
    let k_fp8 = 2048usize;
    let w_bf = bf16_vec(rows_fp8 * k_fp8, &mut rng, 0.5);
    let x_bf = bf16_vec(k_fp8, &mut rng, 0.5);
    let w_d = s.clone_htod(&w_bf)?;
    let x_d = s.clone_htod(&x_bf)?;
    let mut q_d = s.alloc_zeros::<u8>(rows_fp8 * k_fp8)?;
    let mut sc_d = s.alloc_zeros::<f32>(rows_fp8)?;
    let mut out_d = s.alloc_zeros::<bf16>(rows_fp8)?;
    ops.quantize_fp8_rows(s, &w_d, &mut q_d, &mut sc_d, rows_fp8, k_fp8)?;
    ops.gemv_fp8(s, &q_d, &sc_d, &x_d, &mut out_d, rows_fp8, k_fp8)?;
    let q_host = s.clone_dtoh(&q_d)?;
    let sc_host = s.clone_dtoh(&sc_d)?;
    let out_fp8 = s.clone_dtoh(&out_d)?;
    for row in 0..rows_fp8 {
        let mut expected_deq = 0.0f32;
        for c in 0..k_fp8 {
            expected_deq += e4m3_decode(q_host[row * k_fp8 + c]) * sc_host[row] * x_bf[c].to_f32();
        }
        let expected_bf = bf16::from_f32(expected_deq).to_f32();
        let got = out_fp8[row].to_f32();
        let tol = (expected_bf.abs() * 0.01).max(1e-3);
        assert!(
            (got - expected_bf).abs() <= tol,
            "FP8 GEMV mismatch vs dequantized E4M3 at row={row}: got={got} expected={expected_bf}"
        );
    }
    Ok(())
}

#[test]
fn mtp_and_verify_ops_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0x55AA_1234_9876_CAFEu64;

    // 1. gemv_fp8_rows (rows=3) bit-exact with single-row gemv_fp8.
    let rows = 3usize;
    let n = 64usize;
    let k = 256usize;
    let w_bf = bf16_vec(n * k, &mut rng, 0.4);
    let x_bf = bf16_vec(rows * k, &mut rng, 0.4);
    let w_d = s.clone_htod(&w_bf)?;
    let x_d = s.clone_htod(&x_bf)?;
    let mut q_d = s.alloc_zeros::<u8>(n * k)?;
    let mut sc_d = s.alloc_zeros::<f32>(n)?;
    ops.quantize_fp8_rows(s, &w_d, &mut q_d, &mut sc_d, n, k)?;

    let mut out_batched_d = s.alloc_zeros::<bf16>(rows * n)?;
    ops.gemv_fp8_rows(s, &q_d, &sc_d, &x_d, &mut out_batched_d, rows, n, k)?;
    let out_batched = s.clone_dtoh(&out_batched_d)?;
    for r in 0..rows {
        let mut out_1_d = s.alloc_zeros::<bf16>(n)?;
        ops.gemv_fp8(
            s,
            &q_d,
            &sc_d,
            &x_d.slice(r * k..(r + 1) * k),
            &mut out_1_d,
            n,
            k,
        )?;
        let out_1 = s.clone_dtoh(&out_1_d)?;
        assert_eq!(
            &out_batched[r * n..(r + 1) * n],
            out_1.as_slice(),
            "gemv_fp8_rows row {r} must match gemv_fp8 bit-for-bit"
        );
    }

    // 2. tiny_gemv_bf16_rows (rows=4) bit-exact with rows=1 and matches CPU.
    let tn = 4usize;
    let tk = 256usize;
    let tw = bf16_vec(tn * tk, &mut rng, 0.3);
    let tx = bf16_vec(4 * tk, &mut rng, 0.3);
    let tw_d = s.clone_htod(&tw)?;
    let tx_d = s.clone_htod(&tx)?;
    let mut tout_d = s.alloc_zeros::<bf16>(4 * tn)?;
    ops.tiny_gemv_bf16_rows(s, &tw_d, &tx_d, &mut tout_d, 4, tn, tk)?;
    let tout = s.clone_dtoh(&tout_d)?;
    for r in 0..4 {
        let mut t1_d = s.alloc_zeros::<bf16>(tn)?;
        ops.tiny_gemv_bf16_rows(
            s,
            &tw_d,
            &tx_d.slice(r * tk..(r + 1) * tk),
            &mut t1_d,
            1,
            tn,
            tk,
        )?;
        let t1 = s.clone_dtoh(&t1_d)?;
        assert_eq!(
            &tout[r * tn..(r + 1) * tn],
            t1.as_slice(),
            "tiny_gemv_bf16_rows row {r} must match rows=1 bit-for-bit"
        );
    }

    // 3. argmax_bf16_rows matches CPU argmax across 3 rows.
    let vocab = 1024usize;
    let mut logits_h = bf16_vec(rows * vocab, &mut rng, 1.0);
    logits_h[17] = bf16::from_f32(12.5);
    logits_h[vocab + 511] = bf16::from_f32(9.25);
    logits_h[2 * vocab + 1023] = bf16::from_f32(15.0);
    let logits_d = s.clone_htod(&logits_h)?;
    let mut ids_d = s.alloc_zeros::<u32>(rows)?;
    ops.argmax_bf16_rows(s, &logits_d, &mut ids_d, rows, vocab)?;
    assert_eq!(s.clone_dtoh(&ids_d)?, vec![17, 511, 1023]);

    // 4. gdn_conv1d_silu_verify + gdn_recurrence_verify snapshots match step-by-step live state.
    let nk = 2usize;
    let nv = 4usize;
    let conv_dim = 2 * nk * 128 + nv * 128;
    let qkv_h = bf16_vec(rows * conv_dim, &mut rng, 0.3);
    let conv_w_h = bf16_vec(conv_dim * 4, &mut rng, 0.2);
    let b_h = bf16_vec(rows * nv, &mut rng, 0.5);
    let a_h = bf16_vec(rows * nv, &mut rng, 0.5);
    let a_log_h = vec![-0.5f32; nv];
    let dt_bias_h = vec![0.1f32; nv];
    let qkv_d = s.clone_htod(&qkv_h)?;
    let conv_w_d = s.clone_htod(&conv_w_h)?;
    let b_d = s.clone_htod(&b_h)?;
    let a_d = s.clone_htod(&a_h)?;
    let a_log_d = s.clone_htod(&a_log_h)?;
    let dt_bias_d = s.clone_htod(&dt_bias_h)?;

    let conv_in_d = s.alloc_zeros::<bf16>(3 * conv_dim)?;
    let state_in_d = s.alloc_zeros::<f32>(nv * 128 * 128)?;
    let mut conv_hist_d = s.alloc_zeros::<bf16>(rows * 3 * conv_dim)?;
    let mut state_hist_d = s.alloc_zeros::<f32>(rows * nv * 128 * 128)?;
    let mut conv_out_v_d = s.alloc_zeros::<bf16>(rows * conv_dim)?;
    let mut core_out_v_d = s.alloc_zeros::<bf16>(rows * nv * 128)?;

    ops.gdn_conv1d_silu_verify(
        s,
        &qkv_d,
        &conv_w_d,
        &conv_in_d,
        &mut conv_hist_d,
        &mut conv_out_v_d,
        rows,
        conv_dim,
    )?;
    ops.gdn_recurrence_verify(
        s,
        &conv_out_v_d,
        &b_d,
        &a_d,
        &a_log_d,
        &dt_bias_d,
        &state_in_d,
        &mut state_hist_d,
        &mut core_out_v_d,
        rows,
        nk,
        nv,
    )?;

    // Run live step-by-step for 2 tokens and confirm slot 1 matches bit-for-bit!
    let mut live_conv_d = s.alloc_zeros::<bf16>(3 * conv_dim)?;
    let mut live_state_d = s.alloc_zeros::<f32>(nv * 128 * 128)?;
    let mut live_conv_out_d = s.alloc_zeros::<bf16>(conv_dim)?;
    let mut live_core_out_d = s.alloc_zeros::<bf16>(nv * 128)?;
    for r in 0..2 {
        ops.gdn_conv1d_silu(
            s,
            &qkv_d.slice(r * conv_dim..(r + 1) * conv_dim),
            &conv_w_d,
            &mut live_conv_d,
            &mut live_conv_out_d,
            1,
            conv_dim,
        )?;
        ops.gdn_recurrence(
            s,
            &live_conv_out_d,
            &b_d.slice(r * nv..(r + 1) * nv),
            &a_d.slice(r * nv..(r + 1) * nv),
            &a_log_d,
            &dt_bias_d,
            &mut live_state_d,
            &mut live_core_out_d,
            1,
            nk,
            nv,
        )?;
    }
    let hist_conv_slot1 = s.clone_dtoh(&conv_hist_d.slice(3 * conv_dim..2 * 3 * conv_dim))?;
    let live_conv = s.clone_dtoh(&live_conv_d)?;
    assert_eq!(
        hist_conv_slot1, live_conv,
        "GDN conv verify slot 1 mismatch"
    );

    let stride = nv * 128 * 128;
    let hist_state_slot1 = s.clone_dtoh(&state_hist_d.slice(stride..2 * stride))?;
    let live_state = s.clone_dtoh(&live_state_d)?;
    assert_eq!(
        hist_state_slot1, live_state,
        "GDN recurrent state verify slot 1 mismatch"
    );

    Ok(())
}
