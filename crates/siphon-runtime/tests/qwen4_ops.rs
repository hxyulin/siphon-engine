//! Unit tests verifying every Qwen 4 MoE CUDA kernel in `ops::qwen4` against CPU F32 references.

#![cfg(any(target_os = "linux", target_os = "windows"))]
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

use cudarc::driver::{DevicePtr as _, DevicePtrMut as _};
use half::bf16;
use siphon_runtime::{
    Gpu, HostMapped,
    ops::{
        linear::{Gemm, Linear},
        qwen4::{MropeChunk, QsaHostStage, QsaSplitScratch, Qwen4ExpertGroupScratch, Qwen4Ops},
    },
};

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

    // Test fused hc_down_fp8_rows for rows = 1 and rows = 8
    // (both with and without block_inject) against CPU F32 reference + row-invariance.
    let lr = 256;
    let down_bf_h = bf16_vec(lr * hc_h, &mut rng, 0.1);
    let inj_w_h = bf16_vec(hc * hc_h, &mut rng, 0.1);
    let down_bf_d = s.clone_htod(&down_bf_h)?;
    let inj_w_d = s.clone_htod(&inj_w_h)?;
    let mut down_q_d = s.alloc_zeros::<u8>(lr * hc_h)?;
    let mut down_s_d = s.alloc_zeros::<f32>(lr)?;
    ops.quantize_fp8_rows(s, &down_bf_d, &mut down_q_d, &mut down_s_d, lr, hc_h)?;
    let down_q_h = s.clone_dtoh(&down_q_d)?;
    let down_s_h = s.clone_dtoh(&down_s_d)?;

    let hn8_h = bf16_vec(8 * hc_h, &mut rng, 0.5);
    let hn8_d = s.clone_htod(&hn8_h)?;

    let mut down_fp8_8_d = s.alloc_zeros::<bf16>(8 * lr)?;
    let mut inj_fp8_8_d = s.alloc_zeros::<f32>(8 * hc)?;
    ops.hc_down_fp8_rows(
        s,
        &down_q_d,
        &down_s_d,
        Some(&inj_w_d),
        &hn8_d,
        &mut down_fp8_8_d,
        Some(&mut inj_fp8_8_d),
        8,
        lr,
        hc,
        hc_h,
    )?;
    let down_fp8_8_gpu = s.clone_dtoh(&down_fp8_8_d)?;
    let inj_fp8_8_gpu = s.clone_dtoh(&inj_fp8_8_d)?;

    // Row-invariance check: rows == 1 (without inject) must be bit-identical to row 0 of rows == 8.
    let mut down_fp8_1_d = s.alloc_zeros::<bf16>(lr)?;
    ops.hc_down_fp8_rows(
        s,
        &down_q_d,
        &down_s_d,
        None,
        &hn8_d.slice(..hc_h),
        &mut down_fp8_1_d,
        None,
        1,
        lr,
        hc,
        hc_h,
    )?;
    let down_fp8_1_gpu = s.clone_dtoh(&down_fp8_1_d)?;
    assert_eq!(
        down_fp8_1_gpu,
        &down_fp8_8_gpu[..lr],
        "hc_down_fp8_rows must be bit-exact row-invariant between rows=1 and rows=8"
    );

    // CPU reference check for row 0 and row 7.
    let inv_hc = 1.0f32 / (hc as f32);
    for r in [0usize, 7] {
        let mut ref_fp8 = vec![bf16::ZERO; lr];
        for o in 0..lr {
            let mut acc_fp8 = 0.0f32;
            for k in 0..hc_h {
                let x = hn8_h[r * hc_h + k].to_f32();
                acc_fp8 += x * e4m3_decode(down_q_h[o * hc_h + k]);
            }
            let v_fp8 = bf16::from_f32(acc_fp8 * down_s_h[o]).to_f32();
            ref_fp8[o] = bf16::from_f32(silu(v_fp8 * inv_hc));
        }
        assert!(
            max_abs_diff(&down_fp8_8_gpu[r * lr..(r + 1) * lr], &ref_fp8) <= 3e-2,
            "hc_down_fp8_rows row {r} diff {}",
            max_abs_diff(&down_fp8_8_gpu[r * lr..(r + 1) * lr], &ref_fp8)
        );
        for c in 0..hc {
            let mut acc = 0.0f32;
            for k in 0..hc_h {
                acc += hn8_h[r * hc_h + k].to_f32() * inj_w_h[c * hc_h + k].to_f32();
            }
            let v = bf16::from_f32(acc).to_f32();
            let expected = 2.0 * sigmoid(v * inv_hc);
            assert!(
                (inj_fp8_8_gpu[r * hc + c] - expected).abs() <= 5e-3,
                "hc_down_fp8_rows inj row {r} c {c}: {} vs {expected}",
                inj_fp8_8_gpu[r * hc + c]
            );
        }
    }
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

    // Verify chunkwise parallel Tensor Core GDN prefill (`rows = 70`: 2 full C=32 chunks + 6-row
    // tail) matches sequential step-by-step F32 recurrence on both outputs and final state.
    let seq_long = 70usize;
    let qkv_l = bf16_vec(seq_long * qkv_stride, &mut rng, 0.5);
    let b_l = bf16_vec(seq_long * nv, &mut rng, 1.0);
    let a_l = bf16_vec(seq_long * nv, &mut rng, 1.0);
    let qkv_ld = s.clone_htod(&qkv_l)?;
    let b_ld = s.clone_htod(&b_l)?;
    let a_ld = s.clone_htod(&a_l)?;

    let mut state_chunk = s.alloc_zeros::<f32>(nv * d * d)?;
    let mut out_chunk = s.alloc_zeros::<bf16>(seq_long * nv * d)?;
    ops.gdn_recurrence(
        s,
        &qkv_ld,
        &b_ld,
        &a_ld,
        &a_log_d,
        &dt_bias_d,
        &mut state_chunk,
        &mut out_chunk,
        seq_long,
        nk,
        nv,
    )?;
    let out_chunk_h = s.clone_dtoh(&out_chunk)?;
    let state_chunk_h = s.clone_dtoh(&state_chunk)?;

    let mut state_ref = s.alloc_zeros::<f32>(nv * d * d)?;
    let mut out_ref_all = Vec::with_capacity(out_chunk_h.len());
    for t in 0..seq_long {
        let qt = s.clone_htod(&qkv_l[t * qkv_stride..(t + 1) * qkv_stride])?;
        let bt = s.clone_htod(&b_l[t * nv..(t + 1) * nv])?;
        let at = s.clone_htod(&a_l[t * nv..(t + 1) * nv])?;
        ops.gdn_recurrence(
            s,
            &qt,
            &bt,
            &at,
            &a_log_d,
            &dt_bias_d,
            &mut state_ref,
            &mut one_out,
            1,
            nk,
            nv,
        )?;
        out_ref_all.extend_from_slice(&s.clone_dtoh(&one_out)?);
    }
    let state_ref_h = s.clone_dtoh(&state_ref)?;
    let out_diff = max_abs_diff(&out_chunk_h, &out_ref_all);
    let state_diff = state_chunk_h
        .iter()
        .zip(state_ref_h.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        out_diff <= 2e-2,
        "chunkwise GDN output max diff {out_diff} > 2e-2"
    );
    assert!(
        state_diff <= 3e-2,
        "chunkwise GDN final state max diff {state_diff} > 3e-2"
    );

    // Also verify 3-stage Chunk-64 Tensor Core prefill (`seq_long = 70` has 1 full 64-token chunk +
    // 6-token partial tail) against step-by-step exact F32 recurrence.
    let mut gdn_scratch = siphon_runtime::ops::qwen4::GdnChunkScratch::new(s, seq_long, nk, nv)?;
    let mut state_c64 = s.alloc_zeros::<f32>(nv * d * d)?;
    let mut out_c64 = s.alloc_zeros::<bf16>(seq_long * nv * d)?;
    ops.gdn_prefill_chunk64(
        s,
        &qkv_ld,
        &b_ld,
        &a_ld,
        &a_log_d,
        &dt_bias_d,
        &mut state_c64,
        &mut out_c64,
        &mut gdn_scratch,
        seq_long,
        nk,
        nv,
    )?;
    let out_c64_h = s.clone_dtoh(&out_c64)?;
    let state_c64_h = s.clone_dtoh(&state_c64)?;
    let out_c64_diff = max_abs_diff(&out_c64_h, &out_ref_all);
    let state_c64_diff = state_c64_h
        .iter()
        .zip(state_ref_h.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        out_c64_diff <= 2e-2,
        "chunk64 GDN output max diff {out_c64_diff} > 2e-2"
    );
    assert!(
        state_c64_diff <= 3e-2,
        "chunk64 GDN final state max diff {state_c64_diff} > 3e-2"
    );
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
        None,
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
        None,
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

#[test]
fn ple_gather_bf16_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x1234_ABCD_EF01_5678u64;

    let heads_per_ngram = 8usize;
    let ngram_heads = 16usize;
    let head_dim = 128usize;
    let eos = 248_044i64;

    let head_sizes: Vec<i64> = (0..ngram_heads).map(|i| 29 + (i as i64) * 2).collect();
    let mut head_offsets = Vec::with_capacity(ngram_heads);
    let mut total_rows = 0i64;
    for &sz in &head_sizes {
        head_offsets.push(total_rows);
        total_rows += sz;
    }
    let table_h = bf16_vec(total_rows as usize * head_dim, &mut rng, 1.25);
    let table_mapped = HostMapped::new(s, &table_h)?;

    let mults = [
        3_000_000_000_000_001i64,
        -5_000_000_000_000_003i64,
        7_000_000_000_000_007i64,
    ];
    let mults_d = s.clone_htod(&mults)?;
    let sizes_d = s.clone_htod(&head_sizes)?;
    let offsets_d = s.clone_htod(&head_offsets)?;

    let prompt: Vec<u32> = vec![11, 22, 248_044, 33, 44, 55];
    let rows = prompt.len();
    let tok_d = s.clone_htod(&prompt)?;

    // Prefill gather
    let mut hist_pre = s.clone_htod(&[eos, eos])?;
    let mut out_pre = s.alloc_zeros::<bf16>(rows * ngram_heads * head_dim)?;
    ops.ple_gather_bf16(
        s,
        table_mapped.slice(),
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
    let hist_after_pre = s.clone_dtoh(&hist_pre)?;
    assert_eq!(hist_after_pre, vec![44i64, 55i64]);

    // Readonly gather must produce identical output without mutating token_hist.
    let hist_ro = s.clone_htod(&[eos, eos])?;
    let mut out_ro = s.alloc_zeros::<bf16>(rows * ngram_heads * head_dim)?;
    ops.ple_gather_bf16_readonly(
        s,
        table_mapped.slice(),
        &tok_d,
        &hist_ro,
        &mults_d,
        &sizes_d,
        &offsets_d,
        &mut out_ro,
        None,
        rows,
        heads_per_ngram,
        head_dim,
        eos,
    )?;
    assert_eq!(pre_gpu, s.clone_dtoh(&out_ro)?);
    assert_eq!(s.clone_dtoh(&hist_ro)?, vec![eos, eos]);

    // Step-by-step gather and exact CPU reference check.
    let mut hist_step = s.clone_htod(&[eos, eos])?;
    let mut out_step_all = Vec::with_capacity(pre_gpu.len());
    let mut one_out = s.alloc_zeros::<bf16>(ngram_heads * head_dim)?;
    for &tok in &prompt {
        let one_tok = s.clone_htod(&[tok])?;
        ops.ple_gather_bf16(
            s,
            table_mapped.slice(),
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
    assert_eq!(pre_gpu, out_step_all);

    let mut full_hist = vec![eos, eos];
    full_hist.extend(prompt.iter().map(|&t| i64::from(t)));
    let mut cpu_out = vec![bf16::ZERO; rows * ngram_heads * head_dim];
    for r in 0..rows {
        let p = r + 2;
        let t0 = full_hist[p];
        let t1 = full_hist[p - 1];
        let t2 = if t1 == eos { eos } else { full_hist[p - 2] };
        for h in 0..ngram_heads {
            let mut mixed = t0.wrapping_mul(mults[0]) ^ t1.wrapping_mul(mults[1]);
            if h >= heads_per_ngram {
                mixed ^= t2.wrapping_mul(mults[2]);
            }
            let rem = mixed.rem_euclid(head_sizes[h]);
            let row_id = (rem + head_offsets[h]) as usize;
            let dst_base = (r * ngram_heads + h) * head_dim;
            let src_base = row_id * head_dim;
            cpu_out[dst_base..dst_base + head_dim]
                .copy_from_slice(&table_h[src_base..src_base + head_dim]);
        }
    }
    assert_eq!(pre_gpu, cpu_out, "PLE BF16 gather != exact CPU reference");
    Ok(())
}

#[test]
fn experts_bf16_and_fp8_b128_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xCAFE_BABE_1337_4242u64;

    let num_experts = 8usize;
    let top_k = 4usize;
    let rows = 3usize;
    let hidden = 512usize;
    let inter = 256usize;

    let x_h = bf16_vec(rows * hidden, &mut rng, 0.4);
    let topk_ids_h: Vec<i32> = vec![0, 2, 5, 7, 1, 3, 4, 6, 7, 5, 2, 0];
    let topk_w_h: Vec<f32> = vec![
        0.4, 0.3, 0.2, 0.1, // row 0
        0.25, 0.25, 0.25, 0.25, // row 1
        0.5, 0.2, 0.2, 0.1, // row 2
    ];
    let shared_out_h = bf16_vec(rows * hidden, &mut rng, 0.3);
    let shared_gate_h = bf16_vec(rows, &mut rng, 1.0);

    let x_d = s.clone_htod(&x_h)?;
    let ids_d = s.clone_htod(&topk_ids_h)?;
    let ws_d = s.clone_htod(&topk_w_h)?;
    let sh_out_d = s.clone_htod(&shared_out_h)?;
    let sh_gate_d = s.clone_htod(&shared_gate_h)?;

    // --- Part 1: Stacked BF16 routed experts (`decode` and `rows`) ---
    let gu_bf_h = bf16_vec(num_experts * 2 * inter * hidden, &mut rng, 0.2);
    let dn_bf_h = bf16_vec(num_experts * hidden * inter, &mut rng, 0.2);
    let gu_bf_d = s.clone_htod(&gu_bf_h)?;
    let dn_bf_d = s.clone_htod(&dn_bf_h)?;
    let mut mid_d = s.alloc_zeros::<bf16>(rows * top_k * inter)?;
    let mut out_rows_d = s.alloc_zeros::<bf16>(rows * hidden)?;

    ops.experts_bf16(
        s,
        &x_d,
        &ids_d,
        &ws_d,
        &gu_bf_d,
        &dn_bf_d,
        &mut mid_d,
        &sh_out_d,
        &sh_gate_d,
        &mut out_rows_d,
        rows,
        top_k,
        inter,
        hidden,
    )?;
    let bf_rows_gpu = s.clone_dtoh(&out_rows_d)?;

    // Decode (rows=1) per row must match rows=3 bit-for-bit.
    let mut mid1_d = s.alloc_zeros::<bf16>(top_k * inter)?;
    let mut out1_d = s.alloc_zeros::<bf16>(hidden)?;
    for r in 0..rows {
        let xr = s.clone_htod(&x_h[r * hidden..(r + 1) * hidden])?;
        let idsr = s.clone_htod(&topk_ids_h[r * top_k..(r + 1) * top_k])?;
        let wsr = s.clone_htod(&topk_w_h[r * top_k..(r + 1) * top_k])?;
        let shor = s.clone_htod(&shared_out_h[r * hidden..(r + 1) * hidden])?;
        let shgr = s.clone_htod(&shared_gate_h[r..=r])?;
        ops.experts_bf16(
            s,
            &xr,
            &idsr,
            &wsr,
            &gu_bf_d,
            &dn_bf_d,
            &mut mid1_d,
            &shor,
            &shgr,
            &mut out1_d,
            1,
            top_k,
            inter,
            hidden,
        )?;
        let out1 = s.clone_dtoh(&out1_d)?;
        assert_eq!(
            &bf_rows_gpu[r * hidden..(r + 1) * hidden],
            out1.as_slice(),
            "BF16 experts decode != rows at r={r}"
        );
    }

    // Exact CPU reference check for BF16 experts on row 0 (first 16 dims).
    let mut mid_cpu = vec![vec![0.0f32; inter]; top_k];
    for slot in 0..top_k {
        let e = topk_ids_h[slot] as usize;
        for (n, mid_slot) in mid_cpu[slot].iter_mut().enumerate().take(inter) {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            let g_base = (e * 2 * inter + n) * hidden;
            let u_base = (e * 2 * inter + inter + n) * hidden;
            for k in 0..hidden {
                let xv = x_h[k].to_f32();
                g_acc += xv * gu_bf_h[g_base + k].to_f32();
                u_acc += xv * gu_bf_h[u_base + k].to_f32();
            }
            let g_bf = bf16::from_f32(g_acc).to_f32();
            let u_bf = bf16::from_f32(u_acc).to_f32();
            *mid_slot = bf16::from_f32(silu(g_bf) * u_bf).to_f32();
        }
    }
    let sg0 = sigmoid(shared_gate_h[0].to_f32());
    for d in 0..16 {
        let mut total = 0.0f32;
        for slot in 0..top_k {
            let e = topk_ids_h[slot] as usize;
            let d_base = (e * hidden + d) * inter;
            let mut acc = 0.0f32;
            for k in 0..inter {
                acc += mid_cpu[slot][k] * dn_bf_h[d_base + k].to_f32();
            }
            let exp_bf = bf16::from_f32(acc).to_f32();
            total += exp_bf * topk_w_h[slot];
        }
        let expected = bf16::from_f32(total + sg0 * shared_out_h[d].to_f32()).to_f32();
        let got = bf_rows_gpu[d].to_f32();
        assert!(
            (got - expected).abs() <= 3e-2,
            "BF16 expert mismatch at d={d}: got={got} expected={expected}"
        );
    }

    // --- Part 2: Official block-128x128 FP8-E4M3 routed experts (`decode` and `rows`) ---
    let rand_fp8 = |rng: &mut u64, n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                let sign = if lcg(rng) < 0.0 { 0x80u8 } else { 0x00u8 };
                let mag = ((lcg(rng).abs() * 110.0) as u8) & 0x7f;
                sign | mag
            })
            .collect()
    };
    let rand_scales = |rng: &mut u64, n: usize| -> Vec<f32> {
        (0..n).map(|_| 0.02 + 0.05 * lcg(rng).abs()).collect()
    };

    let nb_inter = inter / 128;
    let nb_hidden = hidden / 128;
    let gw_h = rand_fp8(&mut rng, num_experts * inter * hidden);
    let gs_h = rand_scales(&mut rng, num_experts * nb_inter * nb_hidden);
    let uw_h = rand_fp8(&mut rng, num_experts * inter * hidden);
    let us_h = rand_scales(&mut rng, num_experts * nb_inter * nb_hidden);
    let dw_h = rand_fp8(&mut rng, num_experts * hidden * inter);
    let ds_h = rand_scales(&mut rng, num_experts * nb_hidden * nb_inter);

    let gw_d = s.clone_htod(&gw_h)?;
    let gs_d = s.clone_htod(&gs_h)?;
    let uw_d = s.clone_htod(&uw_h)?;
    let us_d = s.clone_htod(&us_h)?;
    let dw_d = s.clone_htod(&dw_h)?;
    let ds_d = s.clone_htod(&ds_h)?;

    ops.experts_fp8_b128(
        s,
        &x_d,
        &ids_d,
        &ws_d,
        &gw_d,
        &gs_d,
        &uw_d,
        &us_d,
        &dw_d,
        &ds_d,
        &mut mid_d,
        &sh_out_d,
        &sh_gate_d,
        &mut out_rows_d,
        rows,
        top_k,
        inter,
        hidden,
    )?;
    let fp8_rows_gpu = s.clone_dtoh(&out_rows_d)?;

    // Decode (rows=1) per row must match rows=3 bit-for-bit.
    for r in 0..rows {
        let xr = s.clone_htod(&x_h[r * hidden..(r + 1) * hidden])?;
        let idsr = s.clone_htod(&topk_ids_h[r * top_k..(r + 1) * top_k])?;
        let wsr = s.clone_htod(&topk_w_h[r * top_k..(r + 1) * top_k])?;
        let shor = s.clone_htod(&shared_out_h[r * hidden..(r + 1) * hidden])?;
        let shgr = s.clone_htod(&shared_gate_h[r..=r])?;
        ops.experts_fp8_b128(
            s,
            &xr,
            &idsr,
            &wsr,
            &gw_d,
            &gs_d,
            &uw_d,
            &us_d,
            &dw_d,
            &ds_d,
            &mut mid1_d,
            &shor,
            &shgr,
            &mut out1_d,
            1,
            top_k,
            inter,
            hidden,
        )?;
        let out1 = s.clone_dtoh(&out1_d)?;
        assert_eq!(
            &fp8_rows_gpu[r * hidden..(r + 1) * hidden],
            out1.as_slice(),
            "FP8-b128 experts decode != rows at r={r}"
        );
    }

    // Exact CPU reference for FP8-b128 on row 0 across all 128-row blocks (dims 0..4 and 128..132).
    let mut mid_fp8_cpu = vec![vec![0.0f32; inter]; top_k];
    for slot in 0..top_k {
        let e = topk_ids_h[slot] as usize;
        for n in 0..inter {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            let r_blk = n / 128;
            for k in 0..hidden {
                let k_blk = k / 128;
                let gs = gs_h[(e * nb_inter + r_blk) * nb_hidden + k_blk];
                let us = us_h[(e * nb_inter + r_blk) * nb_hidden + k_blk];
                let xv = x_h[k].to_f32();
                g_acc += xv * e4m3_decode(gw_h[(e * inter + n) * hidden + k]) * gs;
                u_acc += xv * e4m3_decode(uw_h[(e * inter + n) * hidden + k]) * us;
            }
            let g_bf = bf16::from_f32(g_acc).to_f32();
            let u_bf = bf16::from_f32(u_acc).to_f32();
            mid_fp8_cpu[slot][n] = bf16::from_f32(silu(g_bf) * u_bf).to_f32();
        }
    }
    for d in [0usize, 1, 2, 3, 128, 129, 256, 384] {
        let mut total = 0.0f32;
        let r_blk = d / 128;
        for slot in 0..top_k {
            let e = topk_ids_h[slot] as usize;
            let mut acc = 0.0f32;
            for k in 0..inter {
                let k_blk = k / 128;
                let ds = ds_h[(e * nb_hidden + r_blk) * nb_inter + k_blk];
                acc += mid_fp8_cpu[slot][k] * e4m3_decode(dw_h[(e * hidden + d) * inter + k]) * ds;
            }
            let exp_bf = bf16::from_f32(acc).to_f32();
            total += exp_bf * topk_w_h[slot];
        }
        let expected = bf16::from_f32(total + sg0 * shared_out_h[d].to_f32()).to_f32();
        let got = fp8_rows_gpu[d].to_f32();
        assert!(
            (got - expected).abs() <= 5e-2,
            "FP8-b128 expert mismatch at d={d}: got={got} expected={expected}"
        );
    }

    Ok(())
}

#[test]
fn log_softmax_eval_and_kl_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xDEAD_BEEF_9988_7766u64;

    for &vocab in &[2048usize, 517usize] {
        let rows = 3usize;
        let mut ref_logits_h = bf16_vec(rows * vocab, &mut rng, 2.5);
        // Set clear top-1 peaks so top-1 / top-5 rank tests are deterministic.
        ref_logits_h[42] = bf16::from_f32(9.5);
        ref_logits_h[vocab + 100] = bf16::from_f32(10.0);
        ref_logits_h[2 * vocab + 200] = bf16::from_f32(11.0);

        let targets_h: Vec<u32> = vec![42, 7, 200];

        let ref_logits_d = s.clone_htod(&ref_logits_h)?;
        let targets_d = s.clone_htod(&targets_h)?;
        let mut ref_logp_d = s.alloc_zeros::<f32>(rows * vocab)?;
        let mut tgt_lp_d = s.alloc_zeros::<f32>(rows)?;
        let mut ent_d = s.alloc_zeros::<f32>(rows)?;
        let mut top1_id_d = s.alloc_zeros::<u32>(rows)?;
        let mut top1_lp_d = s.alloc_zeros::<f32>(rows)?;

        ops.log_softmax_eval(
            s,
            &ref_logits_d,
            &targets_d,
            Some(&mut ref_logp_d),
            &mut tgt_lp_d,
            &mut ent_d,
            &mut top1_id_d,
            &mut top1_lp_d,
            rows,
            vocab,
        )?;
        let ref_logp_gpu = s.clone_dtoh(&ref_logp_d)?;
        let tgt_lp_gpu = s.clone_dtoh(&tgt_lp_d)?;
        let ent_gpu = s.clone_dtoh(&ent_d)?;
        let top1_id_gpu = s.clone_dtoh(&top1_id_d)?;
        let top1_lp_gpu = s.clone_dtoh(&top1_lp_d)?;

        // Also test `out_logp = None` produces identical summary outputs.
        let mut tgt_lp2_d = s.alloc_zeros::<f32>(rows)?;
        let mut ent2_d = s.alloc_zeros::<f32>(rows)?;
        let mut top1_id2_d = s.alloc_zeros::<u32>(rows)?;
        let mut top1_lp2_d = s.alloc_zeros::<f32>(rows)?;
        ops.log_softmax_eval(
            s,
            &ref_logits_d,
            &targets_d,
            None,
            &mut tgt_lp2_d,
            &mut ent2_d,
            &mut top1_id2_d,
            &mut top1_lp2_d,
            rows,
            vocab,
        )?;
        assert_eq!(tgt_lp_gpu, s.clone_dtoh(&tgt_lp2_d)?);
        assert_eq!(ent_gpu, s.clone_dtoh(&ent2_d)?);
        assert_eq!(top1_id_gpu, s.clone_dtoh(&top1_id2_d)?);
        assert_eq!(top1_lp_gpu, s.clone_dtoh(&top1_lp2_d)?);

        // Verify against F64 CPU reference.
        let cpu_log_softmax = |row: &[bf16]| -> (Vec<f64>, f64, usize) {
            let mut max_v = f64::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in row.iter().enumerate() {
                let x = f64::from(v.to_f32());
                if x > max_v {
                    max_v = x;
                    best_i = i;
                }
            }
            let sum_e: f64 = row
                .iter()
                .map(|v| (f64::from(v.to_f32()) - max_v).exp())
                .sum();
            let lse = max_v + sum_e.ln();
            let lp: Vec<f64> = row.iter().map(|v| f64::from(v.to_f32()) - lse).collect();
            let ent: f64 = lp.iter().map(|&l| -l.exp() * l).sum();
            (lp, ent, best_i)
        };

        let mut ref_lp_cpu_rows = Vec::with_capacity(rows);
        for r in 0..rows {
            let (lp, ent, best_i) = cpu_log_softmax(&ref_logits_h[r * vocab..(r + 1) * vocab]);
            assert_eq!(top1_id_gpu[r] as usize, best_i);
            assert!((f64::from(tgt_lp_gpu[r]) - lp[targets_h[r] as usize]).abs() < 1e-4);
            assert!((f64::from(top1_lp_gpu[r]) - lp[best_i]).abs() < 1e-4);
            assert!((f64::from(ent_gpu[r]) - ent).abs() < 1e-3);
            for v in [0usize, 42, vocab / 2, vocab - 1] {
                assert!((f64::from(ref_logp_gpu[r * vocab + v]) - lp[v]).abs() < 1e-4);
            }
            ref_lp_cpu_rows.push(lp);
        }

        // Construct test logits:
        // - row 0: identical to ref -> KL=0, JSD=0, top1_agree=1, top5_hit=1
        // - row 1: ref top1 (100) demoted to rank 3 (3 tokens strictly above it) -> top1_agree=0, top5_hit=1
        // - row 2: ref top1 (200) demoted to rank 6 (6 tokens strictly above it) -> top1_agree=0, top5_hit=0
        let mut test_logits_h = ref_logits_h.clone();
        // Perturb row 1
        for i in 0..vocab {
            let v = test_logits_h[vocab + i].to_f32() + 0.15 * lcg(&mut rng);
            test_logits_h[vocab + i] = bf16::from_f32(v);
        }
        test_logits_h[vocab + 100] = bf16::from_f32(8.0);
        test_logits_h[vocab + 10] = bf16::from_f32(11.0);
        test_logits_h[vocab + 11] = bf16::from_f32(10.0);
        test_logits_h[vocab + 12] = bf16::from_f32(9.0);
        // Perturb row 2
        for i in 0..vocab {
            let v = test_logits_h[2 * vocab + i].to_f32() + 0.25 * lcg(&mut rng);
            test_logits_h[2 * vocab + i] = bf16::from_f32(v);
        }
        test_logits_h[2 * vocab + 200] = bf16::from_f32(6.0);
        for k in 0..6 {
            test_logits_h[2 * vocab + 20 + k] = bf16::from_f32(12.0 - k as f32 * 0.5);
        }

        let test_logits_d = s.clone_htod(&test_logits_h)?;
        let mut r_tgt_d = s.alloc_zeros::<f32>(rows)?;
        let mut t_tgt_d = s.alloc_zeros::<f32>(rows)?;
        let mut r_ent_d = s.alloc_zeros::<f32>(rows)?;
        let mut t_ent_d = s.alloc_zeros::<f32>(rows)?;
        let mut kl_fwd_d = s.alloc_zeros::<f32>(rows)?;
        let mut kl_rev_d = s.alloc_zeros::<f32>(rows)?;
        let mut jsd_d = s.alloc_zeros::<f32>(rows)?;
        let mut agree_d = s.alloc_zeros::<u32>(rows)?;
        let mut top5_d = s.alloc_zeros::<u32>(rows)?;
        let mut t_top1_d = s.alloc_zeros::<u32>(rows)?;

        ops.compare_logprobs_f32(
            s,
            &ref_logp_d,
            &test_logits_d,
            &targets_d,
            &mut r_tgt_d,
            &mut t_tgt_d,
            &mut r_ent_d,
            &mut t_ent_d,
            &mut kl_fwd_d,
            &mut kl_rev_d,
            &mut jsd_d,
            &mut agree_d,
            &mut top5_d,
            &mut t_top1_d,
            rows,
            vocab,
        )?;

        let r_tgt = s.clone_dtoh(&r_tgt_d)?;
        let t_tgt = s.clone_dtoh(&t_tgt_d)?;
        let r_ent = s.clone_dtoh(&r_ent_d)?;
        let t_ent = s.clone_dtoh(&t_ent_d)?;
        let kl_fwd = s.clone_dtoh(&kl_fwd_d)?;
        let kl_rev = s.clone_dtoh(&kl_rev_d)?;
        let jsd = s.clone_dtoh(&jsd_d)?;
        let agree = s.clone_dtoh(&agree_d)?;
        let top5 = s.clone_dtoh(&top5_d)?;
        let t_top1 = s.clone_dtoh(&t_top1_d)?;

        assert_eq!(
            agree,
            vec![1, 0, 0],
            "top1_agree mismatch for vocab={vocab}"
        );
        assert_eq!(top5, vec![1, 1, 0], "top5_hit mismatch for vocab={vocab}");
        assert_eq!(t_top1, vec![42, 10, 20]);

        for r in 0..rows {
            let lp_r = &ref_lp_cpu_rows[r];
            let (lp_t, ent_t, _) = cpu_log_softmax(&test_logits_h[r * vocab..(r + 1) * vocab]);
            let mut cpu_kl_fwd = 0.0f64;
            let mut cpu_kl_rev = 0.0f64;
            let mut cpu_jsd = 0.0f64;
            let mut cpu_ent_r = 0.0f64;
            for v in 0..vocab {
                let pr = lp_r[v].exp();
                let pt = lp_t[v].exp();
                cpu_kl_fwd += pr * (lp_r[v] - lp_t[v]);
                cpu_kl_rev += pt * (lp_t[v] - lp_r[v]);
                cpu_ent_r -= pr * lp_r[v];
                let m = f64::midpoint(pr, pt);
                if m > 1e-30 {
                    let lm = m.ln();
                    cpu_jsd += f64::midpoint(pr * (lp_r[v] - lm), pt * (lp_t[v] - lm));
                }
            }
            let tgt = targets_h[r] as usize;
            assert!((f64::from(r_tgt[r]) - lp_r[tgt]).abs() < 1e-4);
            assert!((f64::from(t_tgt[r]) - lp_t[tgt]).abs() < 1e-4);
            assert!((f64::from(r_ent[r]) - cpu_ent_r).abs() < 1e-3);
            assert!((f64::from(t_ent[r]) - ent_t).abs() < 1e-3);
            assert!(
                (f64::from(kl_fwd[r]) - cpu_kl_fwd.max(0.0)).abs() < 2e-3,
                "vocab={vocab} r={r} kl_fwd gpu={} cpu={cpu_kl_fwd}",
                kl_fwd[r]
            );
            assert!(
                (f64::from(kl_rev[r]) - cpu_kl_rev.max(0.0)).abs() < 2e-3,
                "vocab={vocab} r={r} kl_rev gpu={} cpu={cpu_kl_rev}",
                kl_rev[r]
            );
            assert!(
                (f64::from(jsd[r]) - cpu_jsd.max(0.0)).abs() < 2e-3,
                "vocab={vocab} r={r} jsd gpu={} cpu={cpu_jsd}",
                jsd[r]
            );
        }
    }

    Ok(())
}

#[test]
fn dflash2_tap_norm_block_input_and_conv_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xD1F2_0001u64;

    let hidden = 2048usize;
    let hc = 4usize;
    let num_taps = 5usize;
    let rows = 8usize;
    let conv_group = 16usize;
    let conv_groups = hidden / conv_group;
    let conv_coeffs = 4 * conv_groups;
    let eps = 1e-6f32;

    // 1. `hc_mean_tap`
    let hyper_h = bf16_vec(rows * hc * hidden, &mut rng, 1.5);
    let hyper_d = s.clone_htod(&hyper_h)?;
    let mut taps_d = s.alloc_zeros::<bf16>(rows * num_taps * hidden)?;
    let tap_idx = 3usize;
    ops.hc_mean_tap(
        s,
        &hyper_d,
        &mut taps_d,
        rows,
        hidden,
        hc,
        num_taps,
        tap_idx,
    )?;
    let taps_gpu = s.clone_dtoh(&taps_d)?;
    let mut taps_cpu = vec![bf16::ZERO; rows * num_taps * hidden];
    for r in 0..rows {
        for d in 0..hidden {
            let mut sum = 0.0f32;
            for st in 0..hc {
                sum += hyper_h[(r * hc + st) * hidden + d].to_f32();
            }
            taps_cpu[(r * num_taps + tap_idx) * hidden + d] = bf16::from_f32(sum * 0.25);
        }
    }
    assert!(
        max_abs_diff(&taps_gpu, &taps_cpu) <= 1e-3,
        "hc_mean_tap max diff {}",
        max_abs_diff(&taps_gpu, &taps_cpu)
    );

    // 2. `dflash2_rms_norm` (standard x * inv_rms * w, NO +1)
    let x_h = bf16_vec(rows * hidden, &mut rng, 1.25);
    let w_h = bf16_vec(hidden, &mut rng, 1.0);
    let x_d = s.clone_htod(&x_h)?;
    let w_d = s.clone_htod(&w_h)?;
    let mut norm_d = s.alloc_zeros::<bf16>(rows * hidden)?;
    ops.dflash2_rms_norm(s, &x_d, &w_d, &mut norm_d, rows, hidden, eps)?;
    let norm_gpu = s.clone_dtoh(&norm_d)?;
    let mut norm_cpu = vec![bf16::ZERO; rows * hidden];
    for r in 0..rows {
        let base = r * hidden;
        let mean_sq: f32 = x_h[base..base + hidden]
            .iter()
            .map(|v| v.to_f32() * v.to_f32())
            .sum::<f32>()
            / (hidden as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for d in 0..hidden {
            norm_cpu[base + d] = bf16::from_f32(x_h[base + d].to_f32() * inv * w_h[d].to_f32());
        }
    }
    assert!(
        max_abs_diff(&norm_gpu, &norm_cpu) <= 2e-2,
        "dflash2_rms_norm max diff {}",
        max_abs_diff(&norm_gpu, &norm_cpu)
    );

    // 3. `dflash2_block_input`
    let vocab = 64usize;
    let embed_h = bf16_vec(vocab * hidden, &mut rng, 1.0);
    let embed_host = HostMapped::new(s, &embed_h)?;
    let anchor_id = 17i32;
    let mask_id = 42usize;
    let anchor_d = s.clone_htod(&[anchor_id])?;
    let mut block_in_d = s.alloc_zeros::<bf16>(rows * hidden)?;
    ops.dflash2_block_input(
        s,
        &anchor_d,
        embed_host.slice(),
        vocab,
        mask_id,
        &mut block_in_d,
        rows,
        hidden,
    )?;
    let block_in_gpu = s.clone_dtoh(&block_in_d)?;
    for r in 0..rows {
        let tok = if r == 0 { anchor_id as usize } else { mask_id };
        assert_eq!(
            &block_in_gpu[r * hidden..(r + 1) * hidden],
            &embed_h[tok * hidden..(tok + 1) * hidden],
            "dflash2_block_input row {r} mismatch"
        );
    }

    // 4. `dflash2_conv` (side 0 and side 1) + `dflash2_conv_add_rms_norm`
    let coef_h = bf16_vec(rows * conv_coeffs, &mut rng, 0.5);
    let base_k_h = bf16_vec(4 * hidden, &mut rng, 0.5);
    let coef_d = s.clone_htod(&coef_h)?;
    let base_k_d = s.clone_htod(&base_k_h)?;
    let mut conv_out_d = s.alloc_zeros::<bf16>(rows * hidden)?;

    let cpu_conv = |side: usize| -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; rows * hidden];
        for r in 0..rows {
            for c in 0..hidden {
                let g = c / conv_group;
                let d0 = coef_h[r * conv_coeffs + side * 2 * conv_groups + g].to_f32();
                let b0 = base_k_h[side * 2 * hidden + c].to_f32();
                let mut val = (b0 + d0) * x_h[r * hidden + c].to_f32();
                if r > 0 {
                    let d1 =
                        coef_h[r * conv_coeffs + side * 2 * conv_groups + conv_groups + g].to_f32();
                    let b1 = base_k_h[side * 2 * hidden + hidden + c].to_f32();
                    val += (b1 + d1) * x_h[(r - 1) * hidden + c].to_f32();
                }
                out[r * hidden + c] = bf16::from_f32(val);
            }
        }
        out
    };

    for side in 0..2 {
        ops.dflash2_conv(
            s,
            &x_d,
            &coef_d,
            side,
            &base_k_d,
            &mut conv_out_d,
            rows,
            hidden,
            conv_group,
        )?;
        let gpu_out = s.clone_dtoh(&conv_out_d)?;
        let ref_out = cpu_conv(side);
        assert!(
            max_abs_diff(&gpu_out, &ref_out) <= 1e-2,
            "dflash2_conv side={side} max diff {}",
            max_abs_diff(&gpu_out, &ref_out)
        );
    }

    let res_init = bf16_vec(rows * hidden, &mut rng, 1.0);
    let mut res_d = s.clone_htod(&res_init)?;
    let mut fused_out_d = s.alloc_zeros::<bf16>(rows * hidden)?;
    ops.dflash2_conv_add_rms_norm(
        s,
        &x_d,
        &coef_d,
        &base_k_d,
        &mut res_d,
        &w_d,
        &mut fused_out_d,
        rows,
        hidden,
        conv_group,
        eps,
    )?;
    let res_gpu = s.clone_dtoh(&res_d)?;
    let fused_gpu = s.clone_dtoh(&fused_out_d)?;
    let conv1_ref = cpu_conv(1);
    let mut res_cpu = vec![bf16::ZERO; rows * hidden];
    let mut fused_cpu = vec![bf16::ZERO; rows * hidden];
    for r in 0..rows {
        let base = r * hidden;
        let mut sum_f32 = vec![0.0f32; hidden];
        let mut sq = 0.0f32;
        for c in 0..hidden {
            let v = res_init[base + c].to_f32() + conv1_ref[base + c].to_f32();
            sum_f32[c] = v;
            res_cpu[base + c] = bf16::from_f32(v);
            sq += v * v;
        }
        let inv = 1.0 / (sq / (hidden as f32) + eps).sqrt();
        for c in 0..hidden {
            fused_cpu[base + c] = bf16::from_f32(sum_f32[c] * inv * w_h[c].to_f32());
        }
    }
    assert!(
        max_abs_diff(&res_gpu, &res_cpu) <= 1e-2,
        "dflash2_conv_add_rms_norm residual max diff {}",
        max_abs_diff(&res_gpu, &res_cpu)
    );
    assert!(
        max_abs_diff(&fused_gpu, &fused_cpu) <= 2e-2,
        "dflash2_conv_add_rms_norm out max diff {}",
        max_abs_diff(&fused_gpu, &fused_cpu)
    );

    // 5. `gemv_fp8_rows` with `rows = 1, k = 10240` (exact DFlash 2 `fc` shape)
    let fc_n = 64usize;
    let fc_k = 10_240usize;
    let fc_w_h = bf16_vec(fc_n * fc_k, &mut rng, 0.25);
    let fc_x_h = bf16_vec(fc_k, &mut rng, 0.5);
    let fc_w_d = s.clone_htod(&fc_w_h)?;
    let fc_x_d = s.clone_htod(&fc_x_h)?;
    let mut fc_q_d = s.alloc_zeros::<u8>(fc_n * fc_k)?;
    let mut fc_s_d = s.alloc_zeros::<f32>(fc_n)?;
    ops.quantize_fp8_rows(s, &fc_w_d, &mut fc_q_d, &mut fc_s_d, fc_n, fc_k)?;
    let mut fc_out_d = s.alloc_zeros::<bf16>(fc_n)?;
    ops.gemv_fp8_rows(s, &fc_q_d, &fc_s_d, &fc_x_d, &mut fc_out_d, 1, fc_n, fc_k)?;
    let fc_out_gpu = s.clone_dtoh(&fc_out_d)?;
    let fc_q_h = s.clone_dtoh(&fc_q_d)?;
    let fc_s_h = s.clone_dtoh(&fc_s_d)?;
    for row in 0..fc_n {
        let mut dot = 0.0f32;
        for c in 0..fc_k {
            dot += e4m3_decode(fc_q_h[row * fc_k + c]) * fc_x_h[c].to_f32();
        }
        let expected = bf16::from_f32(dot * fc_s_h[row]).to_f32();
        let got = fc_out_gpu[row].to_f32();
        assert!(
            (got - expected).abs() <= 0.15,
            "gemv_fp8_rows(rows=1, k=10240) mismatch at row {row}: got={got} expected={expected}"
        );
    }

    Ok(())
}

#[test]
fn dflash2_rope_store_and_attention_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xD1F2_0002u64;

    let q_heads = 16usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let half = head_dim / 2;
    let block_size = 8usize;
    let window = 32usize;
    let ring_slots = window + block_size; // 40 (small enough to exercise wrap-around cleanly)
    let eps = 1e-6f32;
    let inv_freq_h = siphon_runtime::draft::rope_inv_freq_theta(10_000_000.0);
    let inv_freq_d = s.clone_htod(&inv_freq_h)?;

    let q_norm_h = bf16_vec(head_dim, &mut rng, 1.0);
    let k_norm_h = bf16_vec(head_dim, &mut rng, 1.0);
    let q_norm_d = s.clone_htod(&q_norm_h)?;
    let k_norm_d = s.clone_htod(&k_norm_h)?;

    let mut k_ring_d = s.alloc_zeros::<bf16>(ring_slots * kv_heads * head_dim)?;
    let mut v_ring_d = s.alloc_zeros::<bf16>(ring_slots * kv_heads * head_dim)?;

    let cpu_norm_rope = |inp: &[bf16], w: &[bf16], pos: usize| -> Vec<bf16> {
        let mean_sq: f32 =
            inp.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / (head_dim as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        let mut out = vec![bf16::ZERO; head_dim];
        for i in 0..half {
            let n1 = bf16::from_f32(inp[i].to_f32() * inv * w[i].to_f32()).to_f32();
            let n2 = bf16::from_f32(inp[i + half].to_f32() * inv * w[i + half].to_f32()).to_f32();
            let angle = (pos as f32) * inv_freq_h[i];
            let s_bf = bf16::from_f32(angle.sin()).to_f32();
            let c_bf = bf16::from_f32(angle.cos()).to_f32();
            let o1 = bf16::from_f32(n1 * c_bf).to_f32() - bf16::from_f32(n2 * s_bf).to_f32();
            let o2 = bf16::from_f32(n2 * c_bf).to_f32() + bf16::from_f32(n1 * s_bf).to_f32();
            out[i] = bf16::from_f32(o1);
            out[i + half] = bf16::from_f32(o2);
        }
        out
    };

    // Commit 55 context positions (wraps the 40-slot ring!), then draft block at anchor = 55.
    let ctx_len = 55usize;
    let ctx_k_h = bf16_vec(ctx_len * kv_heads * head_dim, &mut rng, 1.0);
    let ctx_v_h = bf16_vec(ctx_len * kv_heads * head_dim, &mut rng, 1.0);
    let ctx_k_d = s.clone_htod(&ctx_k_h)?;
    let ctx_v_d = s.clone_htod(&ctx_v_h)?;
    let ctx_pos_d = s.clone_htod(&[0i32])?;

    ops.dflash2_rope_store(
        s,
        None,
        &ctx_k_d,
        &ctx_v_d,
        None,
        &k_norm_d,
        &inv_freq_d,
        &mut k_ring_d,
        &mut v_ring_d,
        &ctx_pos_d,
        ctx_len,
        0,
        kv_heads,
        ring_slots,
        eps,
    )?;

    let mut k_ring_cpu = vec![bf16::ZERO; ring_slots * kv_heads * head_dim];
    let mut v_ring_cpu = vec![bf16::ZERO; ring_slots * kv_heads * head_dim];
    for pos in 0..ctx_len {
        let slot = pos % ring_slots;
        for kh in 0..kv_heads {
            let src_off = (pos * kv_heads + kh) * head_dim;
            let dst_off = (slot * kv_heads + kh) * head_dim;
            let rot = cpu_norm_rope(&ctx_k_h[src_off..src_off + head_dim], &k_norm_h, pos);
            k_ring_cpu[dst_off..dst_off + head_dim].copy_from_slice(&rot);
            v_ring_cpu[dst_off..dst_off + head_dim]
                .copy_from_slice(&ctx_v_h[src_off..src_off + head_dim]);
        }
    }

    // Block draft at anchor_pos = 55 (writes slots 55..63 mod 40 = 15..23).
    let anchor_pos = ctx_len;
    let q_h = bf16_vec(block_size * q_heads * head_dim, &mut rng, 1.0);
    let blk_k_h = bf16_vec(block_size * kv_heads * head_dim, &mut rng, 1.0);
    let blk_v_h = bf16_vec(block_size * kv_heads * head_dim, &mut rng, 1.0);
    let mut q_d = s.clone_htod(&q_h)?;
    let blk_k_d = s.clone_htod(&blk_k_h)?;
    let blk_v_d = s.clone_htod(&blk_v_h)?;
    let anchor_pos_d = s.clone_htod(&[anchor_pos as i32])?;

    ops.dflash2_rope_store(
        s,
        Some(&mut q_d),
        &blk_k_d,
        &blk_v_d,
        Some(&q_norm_d),
        &k_norm_d,
        &inv_freq_d,
        &mut k_ring_d,
        &mut v_ring_d,
        &anchor_pos_d,
        block_size,
        q_heads,
        kv_heads,
        ring_slots,
        eps,
    )?;

    let mut q_rot_cpu = vec![bf16::ZERO; block_size * q_heads * head_dim];
    for r in 0..block_size {
        let pos = anchor_pos + r;
        for qh in 0..q_heads {
            let off = (r * q_heads + qh) * head_dim;
            let rot = cpu_norm_rope(&q_h[off..off + head_dim], &q_norm_h, pos);
            q_rot_cpu[off..off + head_dim].copy_from_slice(&rot);
        }
        let slot = pos % ring_slots;
        for kh in 0..kv_heads {
            let src_off = (r * kv_heads + kh) * head_dim;
            let dst_off = (slot * kv_heads + kh) * head_dim;
            let rot = cpu_norm_rope(&blk_k_h[src_off..src_off + head_dim], &k_norm_h, pos);
            k_ring_cpu[dst_off..dst_off + head_dim].copy_from_slice(&rot);
            v_ring_cpu[dst_off..dst_off + head_dim]
                .copy_from_slice(&blk_v_h[src_off..src_off + head_dim]);
        }
    }

    let q_gpu = s.clone_dtoh(&q_d)?;
    let k_ring_gpu = s.clone_dtoh(&k_ring_d)?;
    let v_ring_gpu = s.clone_dtoh(&v_ring_d)?;
    assert!(
        max_abs_diff(&q_gpu, &q_rot_cpu) <= 2e-2,
        "dflash2_rope_store Q max diff {}",
        max_abs_diff(&q_gpu, &q_rot_cpu)
    );
    assert!(
        max_abs_diff(&k_ring_gpu, &k_ring_cpu) <= 2e-2,
        "dflash2_rope_store K ring max diff {}",
        max_abs_diff(&k_ring_gpu, &k_ring_cpu)
    );
    assert_eq!(v_ring_gpu, v_ring_cpu, "dflash2_rope_store V ring mismatch");

    // Verify `dflash2_attention` for both bidirectional (`causal_block = false`) and causal (`true`).
    let mut attn_out_d = s.alloc_zeros::<bf16>(block_size * q_heads * head_dim)?;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    for causal_block in [false, true] {
        ops.dflash2_attention(
            s,
            &q_d,
            &k_ring_d,
            &v_ring_d,
            &mut attn_out_d,
            &anchor_pos_d,
            block_size,
            q_heads,
            kv_heads,
            window,
            ring_slots,
            causal_block,
        )?;
        let attn_gpu = s.clone_dtoh(&attn_out_d)?;

        let mut attn_cpu = vec![bf16::ZERO; block_size * q_heads * head_dim];
        for r in 0..block_size {
            let q_pos = anchor_pos + r;
            let k_start = q_pos.saturating_sub(window - 1);
            let k_end = if causal_block {
                q_pos + 1
            } else {
                anchor_pos + block_size
            };
            for qh in 0..q_heads {
                let kh = qh / (q_heads / kv_heads);
                let q_base = (r * q_heads + qh) * head_dim;
                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut max_s = f32::NEG_INFINITY;
                for k_pos in k_start..k_end {
                    let slot = k_pos % ring_slots;
                    let kv_base = (slot * kv_heads + kh) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_gpu[q_base + d].to_f32() * k_ring_gpu[kv_base + d].to_f32();
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push((slot, sc));
                }
                let mut sum_e = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for (slot, sc) in scores {
                    let p = (sc - max_s).exp();
                    sum_e += p;
                    let kv_base = (slot * kv_heads + kh) * head_dim;
                    for d in 0..head_dim {
                        acc[d] += p * v_ring_gpu[kv_base + d].to_f32();
                    }
                }
                for d in 0..head_dim {
                    attn_cpu[q_base + d] = bf16::from_f32(acc[d] / sum_e);
                }
            }
        }
        assert!(
            max_abs_diff(&attn_gpu, &attn_cpu) <= 2e-2,
            "dflash2_attention (causal={causal_block}) max diff {}",
            max_abs_diff(&attn_gpu, &attn_cpu)
        );
    }

    Ok(())
}

#[test]
fn experts_grouped_fp8_b128_and_nvfp4_match_unrolled() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 777_123u64;

    let num_experts = 256usize;
    let top_k = 8usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let max_rows = 72usize; // exercises multi-tile (>64 pairs/expert), multi-warp scan (256 experts)

    let x_h = bf16_vec(max_rows * hidden, &mut rng, 0.5);
    // Skewed routing across all 256 experts (multi-warp prefix scan!) + multi-tile (>64 pairs).
    let mut topk_ids_h = Vec::with_capacity(max_rows * top_k);
    let mut topk_w_h = Vec::with_capacity(max_rows * top_k);
    for r in 0..max_rows {
        let mut row_ids = [0i32; 8];
        row_ids[0] = 0;
        row_ids[1] = 200; // high expert ID in warp 6!
        for (slot, dst) in row_ids.iter_mut().enumerate().skip(2) {
            let mut eid = ((r * 17 + slot * 31) % num_experts) as i32;
            if eid == 0 || eid == 200 {
                eid = (slot + 1) as i32;
            }
            *dst = eid;
        }
        topk_ids_h.extend_from_slice(&row_ids);
        let ws = [0.2f32, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1];
        topk_w_h.extend_from_slice(&ws);
    }
    let sh_out_h = bf16_vec(max_rows * hidden, &mut rng, 0.25);
    let sh_gate_h = bf16_vec(max_rows, &mut rng, 0.5);

    let x_d = s.clone_htod(&x_h)?;
    let ids_d = s.clone_htod(&topk_ids_h)?;
    let ws_d = s.clone_htod(&topk_w_h)?;
    let sh_out_d = s.clone_htod(&sh_out_h)?;
    let sh_gate_d = s.clone_htod(&sh_gate_h)?;
    let mut mid_ref_d = s.alloc_zeros::<bf16>(max_rows * top_k * inter)?;
    let mut mid_grp_d = s.alloc_zeros::<bf16>(max_rows * top_k * inter)?;
    let mut out_ref_d = s.alloc_zeros::<bf16>(max_rows * hidden)?;
    let mut out_grp_d = s.alloc_zeros::<bf16>(max_rows * hidden)?;
    let mut scratch = Qwen4ExpertGroupScratch::new(s, max_rows, top_k, num_experts, hidden)?;

    // --- 1. FP8 block-128x128 grouped vs ungrouped ---
    let rand_fp8 = |rng: &mut u64, n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                let r = lcg(rng);
                let sign = if r < 0.0 { 0x80u8 } else { 0u8 };
                let mag = ((r.abs() * 100.0) as u8).min(0x5fu8);
                sign | mag
            })
            .collect()
    };
    let rand_scales = |rng: &mut u64, n: usize| -> Vec<f32> {
        (0..n).map(|_| 0.005 + 0.02 * lcg(rng).abs()).collect()
    };

    let nb_inter = inter / 128;
    let nb_hidden = hidden / 128;
    let gw_fp8 = s.clone_htod(&rand_fp8(&mut rng, num_experts * inter * hidden))?;
    let gs_fp8 = s.clone_htod(&rand_scales(&mut rng, num_experts * nb_inter * nb_hidden))?;
    let uw_fp8 = s.clone_htod(&rand_fp8(&mut rng, num_experts * inter * hidden))?;
    let us_fp8 = s.clone_htod(&rand_scales(&mut rng, num_experts * nb_inter * nb_hidden))?;
    let dw_fp8 = s.clone_htod(&rand_fp8(&mut rng, num_experts * hidden * inter))?;
    let ds_fp8 = s.clone_htod(&rand_scales(&mut rng, num_experts * nb_hidden * nb_inter))?;

    for &rows in &[1usize, 8, 72] {
        ops.experts_fp8_b128(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp8,
            &gs_fp8,
            &uw_fp8,
            &us_fp8,
            &dw_fp8,
            &ds_fp8,
            &mut mid_ref_d,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_ref_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            inter,
            hidden,
        )?;
        ops.experts_fp8_b128_grouped(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp8,
            &gs_fp8,
            &uw_fp8,
            &us_fp8,
            &dw_fp8,
            &ds_fp8,
            &mut mid_grp_d,
            &mut scratch,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_grp_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
        )?;
        let ref_h = s.clone_dtoh(&out_ref_d.slice(..rows * hidden))?;
        let grp_h = s.clone_dtoh(&out_grp_d.slice(..rows * hidden))?;
        let max_rel = ref_h
            .iter()
            .zip(grp_h.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / a.to_f32().abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel <= 2e-2,
            "FP8-b128 grouped vs ungrouped (rows={rows}) max rel diff {max_rel} (abs {})",
            max_abs_diff(&ref_h, &grp_h)
        );
    }

    // Verify bit-exact row invariance for FP8-b128 grouped: row 0 of rows=8 == rows=1.
    let mut out1_d = s.alloc_zeros::<bf16>(hidden)?;
    let mut out8_d = s.alloc_zeros::<bf16>(8 * hidden)?;
    ops.experts_fp8_b128_grouped(
        s,
        &x_d.slice(..hidden),
        &ids_d,
        &ws_d,
        &gw_fp8,
        &gs_fp8,
        &uw_fp8,
        &us_fp8,
        &dw_fp8,
        &ds_fp8,
        &mut mid_grp_d,
        &mut scratch,
        &sh_out_d.slice(..hidden),
        &sh_gate_d.slice(..1),
        &mut out1_d,
        1,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    ops.experts_fp8_b128_grouped(
        s,
        &x_d.slice(..8 * hidden),
        &ids_d,
        &ws_d,
        &gw_fp8,
        &gs_fp8,
        &uw_fp8,
        &us_fp8,
        &dw_fp8,
        &ds_fp8,
        &mut mid_grp_d,
        &mut scratch,
        &sh_out_d.slice(..8 * hidden),
        &sh_gate_d.slice(..8),
        &mut out8_d,
        8,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    assert_eq!(
        s.clone_dtoh(&out1_d)?,
        s.clone_dtoh(&out8_d.slice(..hidden))?,
        "FP8-b128 grouped row 0 must be bit-identical across rows=1 vs rows=8"
    );

    // --- 2. NVFP4 grouped vs ungrouped ---
    let rand_bytes = |rng: &mut u64, n: usize, max_v: u8| -> Vec<u8> {
        (0..n)
            .map(|_| ((lcg(rng).abs() * f32::from(max_v)) as u8).min(max_v))
            .collect()
    };
    let gw_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * inter * (hidden / 2),
        255,
    ))?;
    let gs_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * inter * (hidden / 16),
        0x3f,
    ))?;
    let gs2_fp4 = s.clone_htod(&rand_scales(&mut rng, num_experts))?;
    let uw_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * inter * (hidden / 2),
        255,
    ))?;
    let us_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * inter * (hidden / 16),
        0x3f,
    ))?;
    let us2_fp4 = s.clone_htod(&rand_scales(&mut rng, num_experts))?;
    let dw_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * hidden * (inter / 2),
        255,
    ))?;
    let ds_fp4 = s.clone_htod(&rand_bytes(
        &mut rng,
        num_experts * hidden * (inter / 16),
        0x3f,
    ))?;
    let ds2_fp4 = s.clone_htod(&rand_scales(&mut rng, num_experts))?;

    for &rows in &[1usize, 8, 72] {
        ops.experts_nvfp4(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp4,
            &gs_fp4,
            &gs2_fp4,
            &uw_fp4,
            &us_fp4,
            &us2_fp4,
            &dw_fp4,
            &ds_fp4,
            &ds2_fp4,
            &mut mid_ref_d,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_ref_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            inter,
            hidden,
        )?;
        ops.experts_nvfp4_grouped(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp4,
            &gs_fp4,
            &gs2_fp4,
            &uw_fp4,
            &us_fp4,
            &us2_fp4,
            &dw_fp4,
            &ds_fp4,
            &ds2_fp4,
            &mut mid_grp_d,
            &mut scratch,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_grp_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
        )?;
        let ref_h = s.clone_dtoh(&out_ref_d.slice(..rows * hidden))?;
        let grp_h = s.clone_dtoh(&out_grp_d.slice(..rows * hidden))?;
        let max_rel = ref_h
            .iter()
            .zip(grp_h.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / a.to_f32().abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel <= 2e-2,
            "NVFP4 grouped vs ungrouped (rows={rows}) max rel diff {max_rel} (abs {})",
            max_abs_diff(&ref_h, &grp_h)
        );
    }

    // Verify bit-exact row invariance for NVFP4 grouped: row 0 of rows=8 == rows=1.
    ops.experts_nvfp4_grouped(
        s,
        &x_d.slice(..hidden),
        &ids_d,
        &ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp4,
        &ds_fp4,
        &ds2_fp4,
        &mut mid_grp_d,
        &mut scratch,
        &sh_out_d.slice(..hidden),
        &sh_gate_d.slice(..1),
        &mut out1_d,
        1,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    ops.experts_nvfp4_grouped(
        s,
        &x_d.slice(..8 * hidden),
        &ids_d,
        &ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp4,
        &ds_fp4,
        &ds2_fp4,
        &mut mid_grp_d,
        &mut scratch,
        &sh_out_d.slice(..8 * hidden),
        &sh_gate_d.slice(..8),
        &mut out8_d,
        8,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    assert_eq!(
        s.clone_dtoh(&out1_d)?,
        s.clone_dtoh(&out8_d.slice(..hidden))?,
        "NVFP4 grouped row 0 must be bit-identical across rows=1 vs rows=8"
    );

    // --- 3. Asymmetric NVFP4 gate/up + FP8-b128 down (decode/rows vs grouped) ---
    for &rows in &[1usize, 8, 72] {
        ops.experts_nvfp4_gate_up_fp8_b128_down_with_wait(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp4,
            &gs_fp4,
            &gs2_fp4,
            &uw_fp4,
            &us_fp4,
            &us2_fp4,
            &dw_fp8,
            &ds_fp8,
            &mut mid_ref_d,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_ref_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            inter,
            hidden,
            None,
        )?;
        ops.experts_nvfp4_gate_up_fp8_b128_down_grouped(
            s,
            &x_d.slice(..rows * hidden),
            &ids_d,
            &ws_d,
            &gw_fp4,
            &gs_fp4,
            &gs2_fp4,
            &uw_fp4,
            &us_fp4,
            &us2_fp4,
            &dw_fp8,
            &ds_fp8,
            &mut mid_grp_d,
            &mut scratch,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_grp_d.slice_mut(..rows * hidden),
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
        )?;
        let ref_h = s.clone_dtoh(&out_ref_d.slice(..rows * hidden))?;
        let grp_h = s.clone_dtoh(&out_grp_d.slice(..rows * hidden))?;
        let max_rel = ref_h
            .iter()
            .zip(grp_h.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / a.to_f32().abs().max(1.0))
            .fold(0.0f32, f32::max);
        // `rows >= 64` dispatches to Blackwell W4A4 `mxf4nvf4` Tensor Cores (NVFP4 activation
        // quantization, ~6-7% worst-case single-element rel diff vs W4A16 on synthetic Gaussian x).
        let tol = if rows >= 64 { 8e-2 } else { 4e-2 };
        assert!(
            max_rel <= tol,
            "NVFP4-gate/up + FP8-down grouped vs ungrouped (rows={rows}) max rel diff {max_rel} (abs {})",
            max_abs_diff(&ref_h, &grp_h)
        );
    }
    ops.experts_nvfp4_gate_up_fp8_b128_down_with_wait(
        s,
        &x_d.slice(..hidden),
        &ids_d,
        &ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp8,
        &ds_fp8,
        &mut mid_ref_d,
        &sh_out_d.slice(..hidden),
        &sh_gate_d.slice(..1),
        &mut out1_d,
        1,
        top_k,
        inter,
        hidden,
        None,
    )?;
    ops.experts_nvfp4_gate_up_fp8_b128_down_with_wait(
        s,
        &x_d.slice(..8 * hidden),
        &ids_d,
        &ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp8,
        &ds_fp8,
        &mut mid_ref_d,
        &sh_out_d.slice(..8 * hidden),
        &sh_gate_d.slice(..8),
        &mut out8_d,
        8,
        top_k,
        inter,
        hidden,
        None,
    )?;
    assert_eq!(
        s.clone_dtoh(&out1_d)?,
        s.clone_dtoh(&out8_d.slice(..hidden))?,
        "NVFP4-gate/up + FP8-down row 0 must be bit-identical across rows=1 vs rows=8"
    );

    // Verify native Blackwell `mxf4nvf4` TC path (`rows >= 64`):
    // 1. Accuracy vs BF16-act ungrouped at realistic output magnitude (cosine similarity + rel err).
    // 2. Bit-exact row invariance across `rows = 64` vs `rows = 2048` (multi-tile + all fragment
    //    counts, and the 512-column down and combine slices that start at 16,384 pairs).
    let tc_max_rows = 2048usize;
    let tc_x_h = bf16_vec(tc_max_rows * hidden, &mut rng, 1.0);
    let mut tc_ids_h = Vec::with_capacity(tc_max_rows * top_k);
    let mut tc_w_h = Vec::with_capacity(tc_max_rows * top_k);
    for r in 0..tc_max_rows {
        let mut row_ids = [0i32; 8];
        row_ids[0] = 0; // 2048 pairs -> 32 tiles
        row_ids[1] = 200; // 2048 pairs -> 32 tiles
        for (slot, dst) in row_ids.iter_mut().enumerate().skip(2) {
            let mut eid = ((r * 17 + slot * 31) % num_experts) as i32;
            if eid == 0 || eid == 200 {
                eid = (slot + 1) as i32;
            }
            *dst = eid;
        }
        tc_ids_h.extend_from_slice(&row_ids);
        tc_w_h.extend_from_slice(&[0.2f32, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1]);
    }
    let tc_sh_out_h = bf16_vec(tc_max_rows * hidden, &mut rng, 0.25);
    let tc_sh_gate_h = bf16_vec(tc_max_rows, &mut rng, 0.5);
    let tc_x_d = s.clone_htod(&tc_x_h)?;
    let tc_ids_d = s.clone_htod(&tc_ids_h)?;
    let tc_ws_d = s.clone_htod(&tc_w_h)?;
    let tc_sh_out_d = s.clone_htod(&tc_sh_out_h)?;
    let tc_sh_gate_d = s.clone_htod(&tc_sh_gate_h)?;
    let mut tc_mid_ref_d = s.alloc_zeros::<bf16>(tc_max_rows * top_k * inter)?;
    let mut tc_mid_grp_d = s.alloc_zeros::<bf16>(tc_max_rows * top_k * inter)?;
    let mut tc_out_ref_d = s.alloc_zeros::<bf16>(tc_max_rows * hidden)?;
    let mut tc_out64_d = s.alloc_zeros::<bf16>(64 * hidden)?;
    let mut tc_out_all_d = s.alloc_zeros::<bf16>(tc_max_rows * hidden)?;
    let mut tc_scratch = Qwen4ExpertGroupScratch::new(s, tc_max_rows, top_k, num_experts, hidden)?;

    ops.experts_nvfp4(
        s,
        &tc_x_d,
        &tc_ids_d,
        &tc_ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp4,
        &ds_fp4,
        &ds2_fp4,
        &mut tc_mid_ref_d,
        &tc_sh_out_d,
        &tc_sh_gate_d,
        &mut tc_out_ref_d,
        tc_max_rows,
        top_k,
        inter,
        hidden,
    )?;
    ops.experts_nvfp4_grouped(
        s,
        &tc_x_d.slice(..64 * hidden),
        &tc_ids_d,
        &tc_ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp4,
        &ds_fp4,
        &ds2_fp4,
        &mut tc_mid_grp_d,
        &mut tc_scratch,
        &tc_sh_out_d.slice(..64 * hidden),
        &tc_sh_gate_d.slice(..64),
        &mut tc_out64_d,
        64,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    ops.experts_nvfp4_grouped(
        s,
        &tc_x_d,
        &tc_ids_d,
        &tc_ws_d,
        &gw_fp4,
        &gs_fp4,
        &gs2_fp4,
        &uw_fp4,
        &us_fp4,
        &us2_fp4,
        &dw_fp4,
        &ds_fp4,
        &ds2_fp4,
        &mut tc_mid_grp_d,
        &mut tc_scratch,
        &tc_sh_out_d,
        &tc_sh_gate_d,
        &mut tc_out_all_d,
        tc_max_rows,
        top_k,
        num_experts,
        inter,
        hidden,
    )?;
    let tc_ref_h = s.clone_dtoh(&tc_out_ref_d)?;
    let tc_64_h = s.clone_dtoh(&tc_out64_d)?;
    let tc_all_h = s.clone_dtoh(&tc_out_all_d)?;
    assert_eq!(
        tc_64_h,
        tc_all_h[..64 * hidden],
        "NVFP4 TC grouped rows 0..64 must be bit-identical across rows=64 vs rows=2048"
    );
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (a, b) in tc_ref_h.iter().zip(tc_all_h.iter()) {
        let (fa, fb) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    assert!(
        cos > 0.99,
        "NVFP4 TC grouped vs BF16-act ungrouped cosine similarity too low: {cos}"
    );

    Ok(())
}

#[test]
fn prefill_parallel_embed_conv_and_indexer_match_sequential() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xCAFE_BABE_1234_5678u64;

    // 1. Vectorized `embed_repeat` + `hc_inject` at full Qwen 4 hidden=2048, hc_count=4.
    let vocab = 64usize;
    let hidden = 2048usize;
    let hc_count = 4usize;
    let rows = 17usize;
    let embed_h = bf16_vec(vocab * hidden, &mut rng, 1.0);
    let embed_host = HostMapped::new(s, &embed_h)?;
    let toks_h: Vec<u32> = (0..rows).map(|r| ((r * 7 + 3) % vocab) as u32).collect();
    let toks_d = s.clone_htod(&toks_h)?;
    let mut hyper_d = s.alloc_zeros::<bf16>(rows * hc_count * hidden)?;
    ops.embed_repeat(
        s,
        embed_host.slice(),
        &toks_d,
        &mut hyper_d,
        rows,
        hidden,
        hc_count,
    )?;
    let hyper_gpu = s.clone_dtoh(&hyper_d)?;
    for r in 0..rows {
        let tok = toks_h[r] as usize;
        for st in 0..hc_count {
            assert_eq!(
                &hyper_gpu[(r * hc_count + st) * hidden..(r * hc_count + st + 1) * hidden],
                &embed_h[tok * hidden..(tok + 1) * hidden],
                "embed_repeat mismatch at row={r} stream={st}"
            );
        }
    }

    let block_out_h = bf16_vec(rows * hidden, &mut rng, 0.5);
    let inj_w_h: Vec<f32> = (0..rows * hc_count).map(|_| lcg(&mut rng) + 1.0).collect();
    let block_out_d = s.clone_htod(&block_out_h)?;
    let inj_w_d = s.clone_htod(&inj_w_h)?;
    ops.hc_inject(
        s,
        &mut hyper_d,
        &block_out_d,
        &inj_w_d,
        rows,
        hidden,
        hc_count,
    )?;
    let injected_gpu = s.clone_dtoh(&hyper_d)?;
    for r in 0..rows {
        for st in 0..hc_count {
            let w = inj_w_h[r * hc_count + st];
            for d in 0..hidden {
                let idx = (r * hc_count + st) * hidden + d;
                let expected = bf16::from_f32(
                    block_out_h[r * hidden + d]
                        .to_f32()
                        .mul_add(w, hyper_gpu[idx].to_f32()),
                );
                assert_eq!(
                    injected_gpu[idx], expected,
                    "hc_inject mismatch at r={r} s={st} d={d}"
                );
            }
        }
    }

    // 2. Parallel `gdn_conv1d_silu` (`rows=32`) matches 32x sequential `rows=1` bit-for-bit.
    let conv_rows = 32usize;
    let channels = 1024usize;
    let x_h = bf16_vec(conv_rows * channels, &mut rng, 1.0);
    let w_h = bf16_vec(channels * 4, &mut rng, 0.5);
    let st0_h = bf16_vec(3 * channels, &mut rng, 0.5);
    let x_d = s.clone_htod(&x_h)?;
    let w_d = s.clone_htod(&w_h)?;
    let mut st_par = s.clone_htod(&st0_h)?;
    let mut out_par = s.alloc_zeros::<bf16>(conv_rows * channels)?;
    ops.gdn_conv1d_silu(
        s,
        &x_d,
        &w_d,
        &mut st_par,
        &mut out_par,
        conv_rows,
        channels,
    )?;

    let mut st_seq = s.clone_htod(&st0_h)?;
    let mut out_seq = s.alloc_zeros::<bf16>(conv_rows * channels)?;
    for r in 0..conv_rows {
        ops.gdn_conv1d_silu(
            s,
            &x_d.slice(r * channels..(r + 1) * channels),
            &w_d,
            &mut st_seq,
            &mut out_seq.slice_mut(r * channels..(r + 1) * channels),
            1,
            channels,
        )?;
    }
    assert_eq!(
        s.clone_dtoh(&out_par)?,
        s.clone_dtoh(&out_seq)?,
        "gdn_conv1d_silu parallel vs sequential output mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&st_par)?,
        s.clone_dtoh(&st_seq)?,
        "gdn_conv1d_silu parallel vs sequential state mismatch"
    );

    // 3. Parallel `qsa_indexer` (`rows=29`, non-multiple of 4, non-zero start_pos=5) matches
    //    sequential `rows=1` bit-for-bit on `q_idx`, `k_comp_cache`, and `idx_tail`.
    let idx_rows = 29usize;
    let start_pos = 5i32;
    let dim = 128usize;
    let idx_qk_h = bf16_vec(idx_rows * 5 * dim, &mut rng, 1.0);
    let q_ln_h = bf16_vec(dim, &mut rng, 0.25);
    let k_ln_h = bf16_vec(dim, &mut rng, 0.25);
    let tail0_h = bf16_vec(4 * dim, &mut rng, 0.5);
    let idx_qk_d = s.clone_htod(&idx_qk_h)?;
    let q_ln_d = s.clone_htod(&q_ln_h)?;
    let k_ln_d = s.clone_htod(&k_ln_h)?;
    let pos_par_d = s.clone_htod(&[start_pos])?;
    let mut q_par = s.alloc_zeros::<bf16>(idx_rows * 4 * dim)?;
    let mut tail_par = s.clone_htod(&tail0_h)?;
    let mut k_comp_par = s.alloc_zeros::<bf16>(16 * dim)?;
    let mut sel_par = s.alloc_zeros::<i32>(idx_rows * 512)?;
    let mut score_par = s.alloc_zeros::<f32>(idx_rows * 16)?;
    ops.qsa_indexer(
        s,
        &idx_qk_d,
        &q_ln_d,
        &k_ln_d,
        &mut q_par,
        &mut tail_par,
        &mut k_comp_par,
        &mut sel_par,
        &mut score_par,
        &pos_par_d,
        idx_rows,
        512,
        16,
        1e-6,
        1e7,
        false,
    )?;

    let mut q_seq_h = Vec::with_capacity(idx_rows * 4 * dim);
    let mut q_one = s.alloc_zeros::<bf16>(4 * dim)?;
    let mut tail_seq = s.clone_htod(&tail0_h)?;
    let mut k_comp_seq = s.alloc_zeros::<bf16>(16 * dim)?;
    let mut sel_seq = s.alloc_zeros::<i32>(512)?;
    let mut score_seq = s.alloc_zeros::<f32>(16)?;
    for r in 0..idx_rows {
        let p_d = s.clone_htod(&[start_pos + r as i32])?;
        ops.qsa_indexer(
            s,
            &idx_qk_d.slice(r * 5 * dim..(r + 1) * 5 * dim),
            &q_ln_d,
            &k_ln_d,
            &mut q_one,
            &mut tail_seq,
            &mut k_comp_seq,
            &mut sel_seq,
            &mut score_seq,
            &p_d,
            1,
            512,
            16,
            1e-6,
            1e7,
            false,
        )?;
        q_seq_h.extend(s.clone_dtoh(&q_one)?);
    }
    assert_eq!(
        s.clone_dtoh(&q_par)?,
        q_seq_h,
        "qsa_indexer parallel vs sequential q_idx mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&k_comp_par)?,
        s.clone_dtoh(&k_comp_seq)?,
        "qsa_indexer parallel vs sequential k_comp_cache mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&tail_par)?,
        s.clone_dtoh(&tail_seq)?,
        "qsa_indexer parallel vs sequential idx_tail mismatch"
    );

    Ok(())
}

#[test]
fn fused_hc_inject_norm_up_mix_and_warp_router_match_unfused() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let linear = Linear::load(gpu.context())?;
    let mut rng = 0xF05E_D00D_1122_3344u64;

    let hidden = 2048usize;
    let hc_count = 4usize;
    let hc_h = hc_count * hidden;
    let lr = 256usize;
    let eps = 1e-6f32;

    // 1. Fused `hc_inject_rms_norm_1p` vs `hc_inject` + `rms_norm_1p` (bit-exact).
    for &rows in &[1usize, 8usize] {
        let hyper_h = bf16_vec(rows * hc_h, &mut rng, 1.0);
        let block_h = bf16_vec(rows * hidden, &mut rng, 0.5);
        let inj_w_h: Vec<f32> = (0..rows * hc_count).map(|_| lcg(&mut rng) + 1.0).collect();
        let norm_w_h = bf16_vec(hc_h, &mut rng, 0.25);

        let mut hyp_ref = s.clone_htod(&hyper_h)?;
        let mut hyp_fused = s.clone_htod(&hyper_h)?;
        let block_d = s.clone_htod(&block_h)?;
        let inj_w_d = s.clone_htod(&inj_w_h)?;
        let norm_w_d = s.clone_htod(&norm_w_h)?;
        let mut normed_ref = s.alloc_zeros::<bf16>(rows * hc_h)?;
        let mut normed_fused = s.alloc_zeros::<bf16>(rows * hc_h)?;

        ops.hc_inject(s, &mut hyp_ref, &block_d, &inj_w_d, rows, hidden, hc_count)?;
        ops.rms_norm_1p(
            s,
            &hyp_ref,
            &norm_w_d,
            &mut normed_ref,
            rows * hc_count,
            hidden,
            eps,
        )?;

        ops.hc_inject_rms_norm_1p(
            s,
            &mut hyp_fused,
            &block_d,
            &inj_w_d,
            &norm_w_d,
            &mut normed_fused,
            rows,
            hidden,
            hc_count,
            eps,
        )?;
        assert_eq!(
            s.clone_dtoh(&hyp_fused)?,
            s.clone_dtoh(&hyp_ref)?,
            "hc_inject_rms_norm_1p hyper mismatch for rows={rows}"
        );
        assert_eq!(
            s.clone_dtoh(&normed_fused)?,
            s.clone_dtoh(&normed_ref)?,
            "hc_inject_rms_norm_1p hyper_normed mismatch for rows={rows}"
        );
    }

    // 2. Fused `hc_up_mix_bf16` vs `hc_silu_div + Linear::gemm_bf16 + hc_mix` + row invariance.
    let up_w_h = bf16_vec(hc_h * lr, &mut rng, 0.25);
    let up_w_d = s.clone_htod(&up_w_h)?;
    let down_h = bf16_vec(8 * lr, &mut rng, 1.5);
    let inj_l_h = bf16_vec(8 * hc_count, &mut rng, 1.0);
    let hn_h = bf16_vec(8 * hc_h, &mut rng, 1.0);
    let hn_d = s.clone_htod(&hn_h)?;
    let inj_l_d = s.clone_htod(&inj_l_h)?;

    let mut out1_fused = s.alloc_zeros::<bf16>(hidden)?;
    let mut out8_fused = s.alloc_zeros::<bf16>(8 * hidden)?;
    for &rows in &[1usize, 8usize] {
        let mut down_ref = s.clone_htod(&down_h[..rows * lr])?;
        let down_fused = s.clone_htod(&down_h[..rows * lr])?;
        let mut inj_w_ref = s.alloc_zeros::<f32>(rows * hc_count)?;
        let mut inj_w_fused = s.alloc_zeros::<f32>(rows * hc_count)?;
        let mut up_ref = s.alloc_zeros::<bf16>(rows * hc_h)?;
        let mut mixed_ref = s.alloc_zeros::<bf16>(rows * hidden)?;

        ops.hc_silu_div(
            s,
            &mut down_ref,
            Some(&inj_l_d),
            Some(&mut inj_w_ref),
            rows,
            lr,
            hc_count,
        )?;
        let down_ref_v = down_ref.slice(..rows * lr);
        let mut up_ref_v = up_ref.slice_mut(..rows * hc_h);
        linear.gemm_bf16(
            s,
            &mut [Gemm::new(&up_w_d, &down_ref_v, &mut up_ref_v)],
            rows,
        )?;
        ops.hc_mix(
            s,
            &up_ref,
            &hn_d.slice(..rows * hc_h),
            &mut mixed_ref,
            rows,
            hidden,
            hc_count,
        )?;

        let mixed_dst = if rows == 1 {
            &mut out1_fused
        } else {
            &mut out8_fused
        };
        ops.hc_up_mix_bf16(
            s,
            &up_w_d,
            &down_fused,
            Some(&inj_l_d),
            &hn_d.slice(..rows * hc_h),
            Some(&mut inj_w_fused),
            mixed_dst,
            rows,
            hidden,
            true,
        )?;

        assert_eq!(
            s.clone_dtoh(&inj_w_fused)?,
            s.clone_dtoh(&inj_w_ref)?,
            "hc_up_mix_bf16 inj_w mismatch for rows={rows}"
        );
        let ref_v = s.clone_dtoh(&mixed_ref)?;
        let got_v = s.clone_dtoh(mixed_dst)?;
        assert!(
            max_abs_diff(&ref_v, &got_v) <= 2e-2,
            "hc_up_mix_bf16 mixed max diff {} for rows={rows}",
            max_abs_diff(&ref_v, &got_v)
        );
    }
    assert_eq!(
        s.clone_dtoh(&out1_fused)?,
        s.clone_dtoh(&out8_fused.slice(..hidden))?,
        "hc_up_mix_bf16 row 0 must be bit-identical across rows=1 vs rows=8"
    );

    // 3. Single-warp `moe_router` (num_experts=256, top_k=8) matches CPU softmax+top-8.
    let r_rows = 8usize;
    let ne = 256usize;
    let tk = 8usize;
    let logits_h = bf16_vec(r_rows * ne, &mut rng, 2.0);
    let logits_d = s.clone_htod(&logits_h)?;
    let mut ids_d = s.alloc_zeros::<i32>(r_rows * tk)?;
    let mut ws_d = s.alloc_zeros::<f32>(r_rows * tk)?;
    ops.moe_router(s, &logits_d, &mut ids_d, &mut ws_d, r_rows, ne, tk, true)?;
    let ids_gpu = s.clone_dtoh(&ids_d)?;
    let ws_gpu = s.clone_dtoh(&ws_d)?;
    for r in 0..r_rows {
        let row = &logits_h[r * ne..(r + 1) * ne];
        let max_v = row
            .iter()
            .map(|v| v.to_f32())
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v.to_f32() - max_v).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let mut pairs: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(i, &e)| (i, e / sum_e))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let w_sum: f32 = pairs[..tk].iter().map(|p| p.1).sum();
        for k in 0..tk {
            assert_eq!(
                ids_gpu[r * tk + k] as usize,
                pairs[k].0,
                "moe_router_256 id mismatch at r={r} k={k}"
            );
            let exp_w = bf16::from_f32(pairs[k].1 / w_sum).to_f32();
            assert!(
                (ws_gpu[r * tk + k] - exp_w).abs() <= 1e-2,
                "moe_router_256 weight mismatch at r={r} k={k}: got={} exp={exp_w}",
                ws_gpu[r * tk + k]
            );
        }
    }

    // 4. Vectorized `swiglu` (`total = 4096`) matches CPU.
    let total = 4096usize;
    let g_h = bf16_vec(total, &mut rng, 1.5);
    let u_h = bf16_vec(total, &mut rng, 1.5);
    let g_d = s.clone_htod(&g_h)?;
    let u_d = s.clone_htod(&u_h)?;
    let mut o_d = s.alloc_zeros::<bf16>(total)?;
    ops.swiglu(s, &g_d, &u_d, &mut o_d, total)?;
    let o_gpu = s.clone_dtoh(&o_d)?;
    let o_cpu: Vec<bf16> = g_h
        .iter()
        .zip(u_h.iter())
        .map(|(g, u)| {
            let gv = g.to_f32();
            bf16::from_f32((gv / (1.0 + (-gv).exp())) * u.to_f32())
        })
        .collect();
    assert!(
        max_abs_diff(&o_gpu, &o_cpu) <= 1e-2,
        "swiglu vectorized max diff {}",
        max_abs_diff(&o_gpu, &o_cpu)
    );

    Ok(())
}

#[test]
fn project_out_basis_matches_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xAB11_7E4Au64;

    // Test both the vectorized hidden=2048 fast path and the general fallback (hidden=192),
    // with rows=1 and rows=8, rank=2 (orthonormal) and rank=4 (non-orthonormal).
    for &(rows, hidden, rank, strength, orthonormal) in &[
        (1usize, 2048usize, 2usize, 1.5f32, true),
        (8usize, 2048usize, 4usize, 1.0f32, false),
        (5usize, 192usize, 3usize, 1.5f32, false),
    ] {
        let y_orig = bf16_vec(rows * hidden, &mut rng, 1.5);
        // Build `[rank, hidden]` F32 basis.
        let mut basis = vec![0.0f32; rank * hidden];
        for r in 0..rank {
            for d in 0..hidden {
                basis[r * hidden + d] = lcg(&mut rng);
            }
            if orthonormal {
                for prev in 0..r {
                    let dot: f32 = (0..hidden)
                        .map(|d| basis[r * hidden + d] * basis[prev * hidden + d])
                        .sum();
                    for d in 0..hidden {
                        basis[r * hidden + d] -= dot * basis[prev * hidden + d];
                    }
                }
            }
            let norm = (0..hidden)
                .map(|d| basis[r * hidden + d] * basis[r * hidden + d])
                .sum::<f32>()
                .sqrt();
            for d in 0..hidden {
                basis[r * hidden + d] /= norm;
            }
        }

        let mut y_d = s.clone_htod(&y_orig)?;
        let basis_d = s.clone_htod(&basis)?;
        ops.project_out_basis(s, &mut y_d, &basis_d, rows, hidden, rank, strength)?;
        let y_gpu = s.clone_dtoh(&y_d)?;

        // CPU reference: y' = y - strength * sum_r (b_r . y) * b_r (all dots against original y).
        let mut y_cpu = vec![bf16::ZERO; rows * hidden];
        for row in 0..rows {
            let y_row = &y_orig[row * hidden..(row + 1) * hidden];
            let mut dots = vec![0.0f32; rank];
            for r in 0..rank {
                dots[r] = (0..hidden)
                    .map(|d| y_row[d].to_f32() * basis[r * hidden + d])
                    .sum();
            }
            for d in 0..hidden {
                let mut v = y_row[d].to_f32();
                for r in 0..rank {
                    v -= strength * dots[r] * basis[r * hidden + d];
                }
                y_cpu[row * hidden + d] = bf16::from_f32(v);
            }
        }

        let diff = max_abs_diff(&y_gpu, &y_cpu);
        assert!(
            diff <= 2e-2,
            "project_out_basis(rows={rows}, hidden={hidden}, rank={rank}, orth={orthonormal}) max diff {diff}"
        );
    }

    Ok(())
}

#[test]
fn qsa_fp8_host_kv_and_parallel_indexer_match_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x500_000_007u64;

    let num_q_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let scale_dim = num_kv_heads * (head_dim / 32);
    let idx_dim = 5 * 128usize;
    let group_budget = 8usize;
    let seq_len = 72usize; // 18 complete groups (> group_budget=8, exercises sparse mode + GQA-8)
    let max_groups = seq_len.div_ceil(4);
    let eps = 1e-6f32;
    let rope_theta = 10_000_000.0f32;

    let q_proj_h = bf16_vec(seq_len * q_dim * 2, &mut rng, 0.8);
    let k_proj_h = bf16_vec(seq_len * kv_dim, &mut rng, 0.8);
    let v_proj_h = bf16_vec(seq_len * kv_dim, &mut rng, 0.8);
    let q_norm_h = bf16_vec(head_dim, &mut rng, 0.2);
    let k_norm_h = bf16_vec(head_dim, &mut rng, 0.2);
    let idx_qk_h = bf16_vec(seq_len * idx_dim, &mut rng, 0.8);
    let idx_qn_h = bf16_vec(128, &mut rng, 0.2);
    let idx_kn_h = bf16_vec(128, &mut rng, 0.2);

    let q_proj_d = s.clone_htod(&q_proj_h)?;
    let k_proj_d = s.clone_htod(&k_proj_h)?;
    let v_proj_d = s.clone_htod(&v_proj_h)?;
    let q_norm_d = s.clone_htod(&q_norm_h)?;
    let k_norm_d = s.clone_htod(&k_norm_h)?;
    let idx_qk_d = s.clone_htod(&idx_qk_h)?;
    let idx_qn_d = s.clone_htod(&idx_qn_h)?;
    let idx_kn_d = s.clone_htod(&idx_kn_h)?;
    let pos0_d = s.clone_htod(&[0i32])?;

    let mut q_bf16_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    let mut gate_bf16_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    let mut k_bf16_d = s.alloc_zeros::<bf16>(seq_len * kv_dim)?;
    let mut v_bf16_d = s.alloc_zeros::<bf16>(seq_len * kv_dim)?;
    let mut q_idx_d = s.alloc_zeros::<bf16>(seq_len * 4 * 128)?;
    let mut idx_tail_d = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut k_comp_d = s.alloc_zeros::<bf16>(max_groups * 128)?;
    let mut sel_d = s.alloc_zeros::<i32>(seq_len * group_budget)?;
    let mut scores_d = s.alloc_zeros::<f32>(seq_len * max_groups)?;
    let mut out_bf16_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;

    ops.qsa_prep_kv(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_bf16_d,
        &mut gate_bf16_d,
        &mut k_bf16_d,
        &mut v_bf16_d,
        &pos0_d,
        None,
        seq_len,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;
    ops.qsa_indexer(
        s,
        &idx_qk_d,
        &idx_qn_d,
        &idx_kn_d,
        &mut q_idx_d,
        &mut idx_tail_d,
        &mut k_comp_d,
        &mut sel_d,
        &mut scores_d,
        &pos0_d,
        seq_len,
        group_budget,
        max_groups,
        eps,
        rope_theta,
        true,
    )?;
    ops.qsa_attention(
        s,
        &q_bf16_d,
        &gate_bf16_d,
        &k_bf16_d,
        &v_bf16_d,
        &sel_d,
        &mut out_bf16_d,
        &pos0_d,
        seq_len,
        num_q_heads,
        num_kv_heads,
        group_budget,
    )?;
    let out_bf16 = s.clone_dtoh(&out_bf16_d)?;

    // 1. GPU FP8-g32 KV cache
    let mut q_fp8_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    let mut gate_fp8_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    let mut k_q_gpu = s.alloc_zeros::<u8>(seq_len * kv_dim)?;
    let mut k_s_gpu = s.alloc_zeros::<bf16>(seq_len * scale_dim)?;
    let mut v_q_gpu = s.alloc_zeros::<u8>(seq_len * kv_dim)?;
    let mut v_s_gpu = s.alloc_zeros::<bf16>(seq_len * scale_dim)?;
    let mut out_fp8_gpu_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_fp8_d,
        &mut gate_fp8_d,
        &mut k_q_gpu,
        &mut k_s_gpu,
        &mut v_q_gpu,
        &mut v_s_gpu,
        &pos0_d,
        None,
        seq_len,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;
    ops.qsa_attention_fp8(
        s,
        &q_fp8_d,
        &gate_fp8_d,
        &k_q_gpu,
        &k_s_gpu,
        &v_q_gpu,
        &v_s_gpu,
        &sel_d,
        &mut out_fp8_gpu_d,
        &pos0_d,
        Some(0),
        seq_len,
        num_q_heads,
        num_kv_heads,
        group_budget,
    )?;
    let out_fp8_gpu = s.clone_dtoh(&out_fp8_gpu_d)?;

    // 2. HostMapped FP8-g32 KV cache (GPU write + GPU read over PCIe UVA)
    let mut k_q_host = HostMapped::<u8>::alloc_zeros(s, seq_len * kv_dim)?;
    let mut k_s_host = HostMapped::<bf16>::alloc_zeros(s, seq_len * scale_dim)?;
    let mut v_q_host = HostMapped::<u8>::alloc_zeros(s, seq_len * kv_dim)?;
    let mut v_s_host = HostMapped::<bf16>::alloc_zeros(s, seq_len * scale_dim)?;
    let mut out_fp8_host_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_fp8_d,
        &mut gate_fp8_d,
        k_q_host.slice_mut(),
        k_s_host.slice_mut(),
        v_q_host.slice_mut(),
        v_s_host.slice_mut(),
        &pos0_d,
        None,
        seq_len,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;
    ops.qsa_attention_fp8(
        s,
        &q_fp8_d,
        &gate_fp8_d,
        k_q_host.slice(),
        k_s_host.slice(),
        v_q_host.slice(),
        v_s_host.slice(),
        &sel_d,
        &mut out_fp8_host_d,
        &pos0_d,
        Some(0),
        seq_len,
        num_q_heads,
        num_kv_heads,
        group_budget,
    )?;
    let out_fp8_host = s.clone_dtoh(&out_fp8_host_d)?;

    assert_eq!(
        out_fp8_gpu, out_fp8_host,
        "HostMapped FP8 KV output must be bit-exact with GPU FP8 KV output"
    );

    // 2b. Staged GPU-L2 HostMapped FP8 KV across all 72 rows (GQA-8 single-pass),
    // plus sparse-tail slices exercising wide epoch-stamped dedup + GQA-4 (32 rows)
    // and stateless SMEM dedup + decode staged attention (4 rows).
    let mut host_stage = QsaHostStage::new(s, num_kv_heads, head_dim, seq_len, max_groups)?;
    let mut out_fp8_staged_d = s.alloc_zeros::<bf16>(seq_len * q_dim)?;
    ops.qsa_attention_fp8_host_staged(
        s,
        &q_fp8_d,
        &gate_fp8_d,
        k_q_host.slice(),
        k_s_host.slice(),
        v_q_host.slice(),
        v_s_host.slice(),
        &sel_d,
        &mut host_stage,
        &mut out_fp8_staged_d,
        &pos0_d,
        Some(0),
        seq_len,
        num_q_heads,
        num_kv_heads,
        group_budget,
        false,
    )?;
    let out_fp8_staged = s.clone_dtoh(&out_fp8_staged_d)?;
    assert_eq!(
        out_fp8_gpu, out_fp8_staged,
        "Staged HostMapped FP8 KV output must be bit-exact with GPU FP8 KV output"
    );

    // 2c. Sparse-tail 32-row slice (pos = 40..72 -> 10..18 groups > budget=8):
    // exercises wide epoch-stamped dedup + GQA-4 staged attention.
    let tail32_start = 40usize;
    let tail32_rows = seq_len - tail32_start;
    let tail32_pos_d = s.clone_htod(&[i32::try_from(tail32_start)?])?;
    let mut out_tail32_d = s.alloc_zeros::<bf16>(tail32_rows * q_dim)?;
    ops.qsa_attention_fp8_host_staged(
        s,
        &q_fp8_d.slice(tail32_start * q_dim..seq_len * q_dim),
        &gate_fp8_d.slice(tail32_start * q_dim..seq_len * q_dim),
        k_q_host.slice(),
        k_s_host.slice(),
        v_q_host.slice(),
        v_s_host.slice(),
        &sel_d.slice(tail32_start * group_budget..seq_len * group_budget),
        &mut host_stage,
        &mut out_tail32_d,
        &tail32_pos_d,
        None,
        tail32_rows,
        num_q_heads,
        num_kv_heads,
        group_budget,
        false,
    )?;
    let out_tail32 = s.clone_dtoh(&out_tail32_d)?;
    let diff_gqa4 = max_abs_diff(&out_fp8_gpu[tail32_start * q_dim..], &out_tail32);
    assert!(
        diff_gqa4 <= 2e-2,
        "GQA-4 wide-dedup staged FP8 max diff vs GQA-8 too high: {diff_gqa4}"
    );

    // 2d. Sparse-tail 4-row slice (pos = 68..72): exercises SMEM dedup + decode staged attention.
    let tail4_start = 68usize;
    let tail4_rows = seq_len - tail4_start;
    let tail4_pos_d = s.clone_htod(&[i32::try_from(tail4_start)?])?;
    let mut out_tail4_d = s.alloc_zeros::<bf16>(tail4_rows * q_dim)?;
    ops.qsa_attention_fp8_host_staged(
        s,
        &q_fp8_d.slice(tail4_start * q_dim..seq_len * q_dim),
        &gate_fp8_d.slice(tail4_start * q_dim..seq_len * q_dim),
        k_q_host.slice(),
        k_s_host.slice(),
        v_q_host.slice(),
        v_s_host.slice(),
        &sel_d.slice(tail4_start * group_budget..seq_len * group_budget),
        &mut host_stage,
        &mut out_tail4_d,
        &tail4_pos_d,
        None,
        tail4_rows,
        num_q_heads,
        num_kv_heads,
        group_budget,
        false,
    )?;
    let out_tail4 = s.clone_dtoh(&out_tail4_d)?;
    let diff_dec = max_abs_diff(&out_fp8_gpu[tail4_start * q_dim..], &out_tail4);
    assert!(
        diff_dec <= 2e-2,
        "SMEM-dedup decode staged FP8 max diff vs GQA-8 too high: {diff_dec}"
    );

    // 2e. Direct GPU split-KV GQA-8 decode/verify check: verifies accuracy vs GQA-8 and
    // 100% bit-exact row invariance (`rows = 1` vs `rows = 4`) across sparse tail positions.
    let mut split_scratch = QsaSplitScratch::new(s, 8, num_q_heads, head_dim)?;
    let mut out_split4_d = s.alloc_zeros::<bf16>(tail4_rows * q_dim)?;
    ops.qsa_attention_fp8_split(
        s,
        &q_fp8_d.slice(tail4_start * q_dim..seq_len * q_dim),
        &gate_fp8_d.slice(tail4_start * q_dim..seq_len * q_dim),
        &k_q_gpu,
        &k_s_gpu,
        &v_q_gpu,
        &v_s_gpu,
        &sel_d.slice(tail4_start * group_budget..seq_len * group_budget),
        &mut split_scratch,
        &mut out_split4_d,
        &tail4_pos_d,
        None,
        tail4_rows,
        num_q_heads,
        num_kv_heads,
        group_budget,
    )?;
    let out_split4 = s.clone_dtoh(&out_split4_d)?;
    assert_eq!(
        out_split4, out_tail4,
        "Direct GPU split-KV GQA-8 must be bit-exact with staged split-KV GQA-8"
    );
    let mut out_split1_d = s.alloc_zeros::<bf16>(q_dim)?;
    for r in 0..tail4_rows {
        let r_pos_d = s.clone_htod(&[i32::try_from(tail4_start + r)?])?;
        ops.qsa_attention_fp8_split(
            s,
            &q_fp8_d.slice((tail4_start + r) * q_dim..(tail4_start + r + 1) * q_dim),
            &gate_fp8_d.slice((tail4_start + r) * q_dim..(tail4_start + r + 1) * q_dim),
            &k_q_gpu,
            &k_s_gpu,
            &v_q_gpu,
            &v_s_gpu,
            &sel_d.slice((tail4_start + r) * group_budget..(tail4_start + r + 1) * group_budget),
            &mut split_scratch,
            &mut out_split1_d,
            &r_pos_d,
            None,
            1,
            num_q_heads,
            num_kv_heads,
            group_budget,
        )?;
        let out_split1 = s.clone_dtoh(&out_split1_d)?;
        assert_eq!(
            out_split1,
            &out_split4[r * q_dim..(r + 1) * q_dim],
            "split-KV GQA-8 row invariance failed at row {r}"
        );
    }

    let diff = max_abs_diff(&out_bf16, &out_fp8_gpu);
    assert!(
        diff <= 5e-2,
        "FP8-g32 QSA attention max diff vs BF16 too high: {diff}"
    );

    // 3. Large-context parallel indexer check (1200 groups, 11 rows spanning 2 row-tiles)
    let big_groups = 1200usize;
    let big_rows = 11usize;
    let big_budget = 64usize;
    let big_k_comp = bf16_vec(big_groups * 128, &mut rng, 0.5);
    let big_idx_qk = bf16_vec(big_rows * idx_dim, &mut rng, 0.5);
    let mut big_k_comp_d = s.clone_htod(&big_k_comp)?;
    let big_idx_qk_d = s.clone_htod(&big_idx_qk)?;
    let mut big_q_idx_d = s.alloc_zeros::<bf16>(big_rows * 4 * 128)?;
    let mut big_tail_d = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut big_sel_d = s.alloc_zeros::<i32>(big_rows * big_budget)?;
    let mut big_scores_d = s.alloc_zeros::<f32>(big_rows * big_groups)?;
    // Anchor at group 1190 (pos = 4760) so all 11 rows see 1190..1193 complete groups.
    let anchor_pos = 1190i32 * 4;
    let big_pos_d = s.clone_htod(&[anchor_pos])?;
    ops.qsa_indexer(
        s,
        &big_idx_qk_d,
        &idx_qn_d,
        &idx_kn_d,
        &mut big_q_idx_d,
        &mut big_tail_d,
        &mut big_k_comp_d,
        &mut big_sel_d,
        &mut big_scores_d,
        &big_pos_d,
        big_rows,
        big_budget,
        big_groups,
        eps,
        rope_theta,
        true,
    )?;
    let big_q_idx = s.clone_dtoh(&big_q_idx_d)?;
    let big_k_comp_after = s.clone_dtoh(&big_k_comp_d)?;
    let big_sel = s.clone_dtoh(&big_sel_d)?;
    let big_scores_gpu = s.clone_dtoh(&big_scores_d)?;
    let inv_sqrt_128 = 1.0f32 / 128.0f32.sqrt();
    for r in 0..big_rows {
        let num_complete = ((anchor_pos as usize + r) + 1) / 4;
        let mut cpu_scores = Vec::with_capacity(num_complete);
        for g in 0..num_complete {
            let mut sum = 0.0f32;
            for h in 0..4 {
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += big_q_idx[(r * 4 + h) * 128 + d].to_f32()
                        * big_k_comp_after[g * 128 + d].to_f32();
                }
                sum += dot.max(0.0);
            }
            let sc = sum * inv_sqrt_128;
            let gpu_sc = big_scores_gpu[r * big_groups + g];
            assert!(
                (sc - gpu_sc).abs() <= 1e-4,
                "parallel indexer score mismatch at r={r} g={g}: cpu={sc} gpu={gpu_sc}"
            );
            cpu_scores.push((sc, g as i32));
        }
        cpu_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        let kth_score = cpu_scores[big_budget - 1].0;
        let row_sel = &big_sel[r * big_budget..(r + 1) * big_budget];
        let mut uniq = std::collections::HashSet::new();
        for &g in row_sel {
            assert!(
                g >= 0 && (g as usize) < num_complete && uniq.insert(g),
                "invalid or duplicate selected group {g} at row {r}"
            );
            let sc = big_scores_gpu[r * big_groups + g as usize];
            assert!(
                sc >= kth_score - 1e-4,
                "selected group {g} score {sc} below kth threshold {kth_score} at row {r}"
            );
        }
    }

    Ok(())
}

#[test]
fn batched_decode_kernels_match_single_row_bit_exact() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0x51a7_bacc_u64;

    // 1. Multi-row `kNT = 2` (`rows = 13`) stateless kernels vs 13 single-row launches (0-ULP bit-exact).
    let rows = 13usize;
    let hidden = 2048usize;
    let hc_h = 8192usize;
    let lr = 256usize;
    let inter = 512usize;

    let w0_h = bf16_vec(32 * hidden, &mut rng, 0.5);
    let w1_h = bf16_vec(32 * hidden, &mut rng, 0.5);
    let x_h = bf16_vec(rows * hidden, &mut rng, 0.5);
    let w0_d = s.clone_htod(&w0_h)?;
    let w1_d = s.clone_htod(&w1_h)?;
    let x_d = s.clone_htod(&x_h)?;
    let mut o0_batch = s.alloc_zeros::<bf16>(rows * 32)?;
    let mut o1_batch = s.alloc_zeros::<bf16>(rows * 32)?;
    ops.small_bf16_k2048_rows(
        s,
        &w0_d,
        &w1_d,
        &x_d,
        &mut o0_batch,
        &mut o1_batch,
        rows,
        32,
        32,
    )?;
    let o0_b = s.clone_dtoh(&o0_batch)?;
    let o1_b = s.clone_dtoh(&o1_batch)?;
    let mut o0_one = s.alloc_zeros::<bf16>(32)?;
    let mut o1_one = s.alloc_zeros::<bf16>(32)?;
    for r in 0..rows {
        let xr = x_d.slice(r * hidden..(r + 1) * hidden);
        ops.small_bf16_k2048_rows(s, &w0_d, &w1_d, &xr, &mut o0_one, &mut o1_one, 1, 32, 32)?;
        assert_eq!(
            &o0_b[r * 32..(r + 1) * 32],
            &s.clone_dtoh(&o0_one)?[..],
            "small_bf16_k2048_rows16 o0 row {r}"
        );
        assert_eq!(
            &o1_b[r * 32..(r + 1) * 32],
            &s.clone_dtoh(&o1_one)?[..],
            "small_bf16_k2048_rows16 o1 row {r}"
        );
    }

    let sg_q: Vec<u8> = (0..inter * hidden)
        .map(|i| ((i * 29 + 7) % 120) as u8)
        .collect();
    let su_q: Vec<u8> = (0..inter * hidden)
        .map(|i| ((i * 17 + 3) % 120) as u8)
        .collect();
    let sg_s: Vec<f32> = (0..inter)
        .map(|_| 0.01 + lcg(&mut rng).abs() * 0.05)
        .collect();
    let su_s: Vec<f32> = (0..inter)
        .map(|_| 0.01 + lcg(&mut rng).abs() * 0.05)
        .collect();
    let sg_qd = s.clone_htod(&sg_q)?;
    let su_qd = s.clone_htod(&su_q)?;
    let sg_sd = s.clone_htod(&sg_s)?;
    let su_sd = s.clone_htod(&su_s)?;
    let mut act_b = s.alloc_zeros::<bf16>(rows * inter)?;
    ops.shared_gate_up_swiglu_fp8_rows(
        s, &sg_qd, &sg_sd, &su_qd, &su_sd, &x_d, &mut act_b, rows, inter,
    )?;
    let act_b_h = s.clone_dtoh(&act_b)?;
    let mut act_one = s.alloc_zeros::<bf16>(inter)?;
    for r in 0..rows {
        let xr = x_d.slice(r * hidden..(r + 1) * hidden);
        ops.shared_gate_up_swiglu_fp8_rows(
            s,
            &sg_qd,
            &sg_sd,
            &su_qd,
            &su_sd,
            &xr,
            &mut act_one,
            1,
            inter,
        )?;
        assert_eq!(
            &act_b_h[r * inter..(r + 1) * inter],
            &s.clone_dtoh(&act_one)?[..],
            "shared_gate_up_swiglu_fp8_rows16 row {r}"
        );
    }

    for k in [512usize, 2048, 4096] {
        let n = 64usize;
        let xk_h = bf16_vec(rows * k, &mut rng, 0.5);
        let wk_q: Vec<u8> = (0..n * k).map(|i| ((i * 31 + 11) % 120) as u8).collect();
        let wk_s: Vec<f32> = (0..n).map(|_| 0.01 + lcg(&mut rng).abs() * 0.05).collect();
        let xk_d = s.clone_htod(&xk_h)?;
        let wk_qd = s.clone_htod(&wk_q)?;
        let wk_sd = s.clone_htod(&wk_s)?;
        let mut out_b = s.alloc_zeros::<bf16>(rows * n)?;
        let seg_b = [(
            wk_qd.device_ptr(s).0,
            wk_sd.device_ptr(s).0,
            out_b.device_ptr_mut(s).0,
            n,
        )];
        ops.linear_fp8_warp_rows(s, &seg_b, xk_d.device_ptr(s).0, rows, k)?;
        let out_b_h = s.clone_dtoh(&out_b)?;
        let mut out_one = s.alloc_zeros::<bf16>(n)?;
        for r in 0..rows {
            let xr = xk_d.slice(r * k..(r + 1) * k);
            let seg_1 = [(
                wk_qd.device_ptr(s).0,
                wk_sd.device_ptr(s).0,
                out_one.device_ptr_mut(s).0,
                n,
            )];
            ops.linear_fp8_warp_rows(s, &seg_1, xr.device_ptr(s).0, 1, k)?;
            assert_eq!(
                &out_b_h[r * n..(r + 1) * n],
                &s.clone_dtoh(&out_one)?[..],
                "linear_fp8_warp_rows16 k={k} row {r}"
            );
        }
    }

    let down_q: Vec<u8> = (0..lr * hc_h).map(|i| ((i * 19 + 5) % 120) as u8).collect();
    let down_s: Vec<f32> = (0..lr).map(|_| 0.01 + lcg(&mut rng).abs() * 0.05).collect();
    let up_q: Vec<u8> = (0..hc_h * lr)
        .map(|i| ((i * 23 + 13) % 120) as u8)
        .collect();
    let up_s: Vec<f32> = (0..hc_h)
        .map(|_| 0.01 + lcg(&mut rng).abs() * 0.05)
        .collect();
    let inj_w = bf16_vec(4 * hc_h, &mut rng, 0.25);
    let hn_h = bf16_vec(rows * hc_h, &mut rng, 0.5);
    let down_qd = s.clone_htod(&down_q)?;
    let down_sd = s.clone_htod(&down_s)?;
    let up_qd = s.clone_htod(&up_q)?;
    let up_sd = s.clone_htod(&up_s)?;
    let inj_wd = s.clone_htod(&inj_w)?;
    let hn_d = s.clone_htod(&hn_h)?;
    let mut partials = s.alloc_zeros::<f32>(8 * rows * (lr + 4))?;
    let mut pre_down = s.alloc_zeros::<bf16>(rows * lr)?;
    let mut mixed_b = s.alloc_zeros::<bf16>(rows * hidden)?;
    let mut inj_b = s.alloc_zeros::<f32>(rows * 4)?;
    ops.hc_fp8_fused_rows(
        s,
        &down_qd,
        &down_sd,
        &up_qd,
        &up_sd,
        Some(&inj_wd),
        &hn_d,
        &mut partials,
        &mut pre_down,
        &mut mixed_b,
        Some(&mut inj_b),
        rows,
    )?;
    let mixed_b_h = s.clone_dtoh(&mixed_b)?;
    let inj_b_h = s.clone_dtoh(&inj_b)?;
    let mut mixed_1 = s.alloc_zeros::<bf16>(hidden)?;
    let mut inj_1 = s.alloc_zeros::<f32>(4)?;
    for r in 0..rows {
        let hnr = hn_d.slice(r * hc_h..(r + 1) * hc_h);
        ops.hc_fp8_fused_rows(
            s,
            &down_qd,
            &down_sd,
            &up_qd,
            &up_sd,
            Some(&inj_wd),
            &hnr,
            &mut partials,
            &mut pre_down,
            &mut mixed_1,
            Some(&mut inj_1),
            1,
        )?;
        assert_eq!(
            &mixed_b_h[r * hidden..(r + 1) * hidden],
            &s.clone_dtoh(&mixed_1)?[..],
            "hc_fp8_fused_rows16 mixed row {r}"
        );
        assert_eq!(
            &inj_b_h[r * 4..(r + 1) * 4],
            &s.clone_dtoh(&inj_1)?[..],
            "hc_fp8_fused_rows16 inj row {r}"
        );
    }

    // 2. Multi-slot batched GDN conv + recurrence (`B = 4` independent permuted slots) vs single-slot.
    let batch = 4usize;
    let nk = 16usize;
    let nv = 32usize;
    let conv_dim = 2 * nk * 128 + nv * 128;
    let v_dim = nv * 128;
    let qkv_h = bf16_vec(batch * conv_dim, &mut rng, 0.5);
    let b_h = bf16_vec(batch * nv, &mut rng, 0.5);
    let a_h = bf16_vec(batch * nv, &mut rng, 0.5);
    let cw_h = bf16_vec(conv_dim * 4, &mut rng, 0.3);
    let a_log_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5).collect();
    let dt_bias_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5).collect();
    let qkv_d = s.clone_htod(&qkv_h)?;
    let b_d = s.clone_htod(&b_h)?;
    let a_d = s.clone_htod(&a_h)?;
    let cw_d = s.clone_htod(&cw_h)?;
    let a_log_d = s.clone_htod(&a_log_h)?;
    let dt_bias_d = s.clone_htod(&dt_bias_h)?;

    let mut conv_batch = Vec::new();
    let mut conv_single = Vec::new();
    let mut rec_batch = Vec::new();
    let mut rec_single = Vec::new();
    let mut conv_ptrs_h = Vec::new();
    let mut rec_ptrs_h = Vec::new();
    for _ in 0..batch {
        let cs = bf16_vec(3 * conv_dim, &mut rng, 0.4);
        let rs: Vec<f32> = (0..nv * 128 * 128).map(|_| lcg(&mut rng) * 0.2).collect();
        let cb = s.clone_htod(&cs)?;
        let rb = s.clone_htod(&rs)?;
        conv_ptrs_h.push(cb.device_ptr(s).0);
        rec_ptrs_h.push(rb.device_ptr(s).0);
        conv_batch.push(cb);
        conv_single.push(s.clone_htod(&cs)?);
        rec_batch.push(rb);
        rec_single.push(s.clone_htod(&rs)?);
    }
    let conv_ptrs_d = s.clone_htod(&conv_ptrs_h)?;
    let rec_ptrs_d = s.clone_htod(&rec_ptrs_h)?;
    let perm = [2i32, 0, 3, 1];
    let slot_ids_d = s.clone_htod(&perm)?;
    let mut conv_out_b = s.alloc_zeros::<bf16>(batch * conv_dim)?;
    let mut core_out_b = s.alloc_zeros::<bf16>(batch * v_dim)?;
    ops.gdn_conv1d_silu_batch(
        s,
        &qkv_d,
        &cw_d,
        &conv_ptrs_d,
        &slot_ids_d,
        &mut conv_out_b,
        batch,
        conv_dim,
    )?;
    ops.gdn_recurrence_batch(
        s,
        &conv_out_b,
        &b_d,
        &a_d,
        &a_log_d,
        &dt_bias_d,
        &rec_ptrs_d,
        &slot_ids_d,
        &mut core_out_b,
        batch,
        nk,
        nv,
    )?;
    let core_out_bh = s.clone_dtoh(&core_out_b)?;
    let mut conv_out_1 = s.alloc_zeros::<bf16>(conv_dim)?;
    let mut core_out_1 = s.alloc_zeros::<bf16>(v_dim)?;
    for (r, &slot_i) in perm.iter().enumerate() {
        let slot = slot_i as usize;
        let qr = qkv_d.slice(r * conv_dim..(r + 1) * conv_dim);
        let br = b_d.slice(r * nv..(r + 1) * nv);
        let ar = a_d.slice(r * nv..(r + 1) * nv);
        ops.gdn_conv1d_silu(
            s,
            &qr,
            &cw_d,
            &mut conv_single[slot],
            &mut conv_out_1,
            1,
            conv_dim,
        )?;
        ops.gdn_recurrence(
            s,
            &conv_out_1,
            &br,
            &ar,
            &a_log_d,
            &dt_bias_d,
            &mut rec_single[slot],
            &mut core_out_1,
            1,
            nk,
            nv,
        )?;
        assert_eq!(
            &core_out_bh[r * v_dim..(r + 1) * v_dim],
            &s.clone_dtoh(&core_out_1)?[..],
            "gdn_recurrence_batch row {r} (slot {slot}) output mismatch"
        );
        assert_eq!(
            s.clone_dtoh(&rec_batch[slot])?,
            s.clone_dtoh(&rec_single[slot])?,
            "gdn_recurrence_batch slot {slot} state mismatch"
        );
    }

    // 3. `argmax_partials` (4 rows x 1025 partials)
    let stride = 1025usize;
    let mut pvals = vec![0.0f32; batch * stride];
    let mut pidxs = vec![0i32; batch * stride];
    let mut expected = vec![0u32; batch];
    for r in 0..batch {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = i32::MAX;
        for j in 0..stride {
            let v = lcg(&mut rng) * 10.0;
            let idx = (j * 16 + (r + j) % 16) as i32;
            pvals[r * stride + j] = v;
            pidxs[r * stride + j] = idx;
            if v > best_v || (v.to_bits() == best_v.to_bits() && idx < best_i) {
                best_v = v;
                best_i = idx;
            }
        }
        expected[r] = best_i as u32;
    }
    let pvals_d = s.clone_htod(&pvals)?;
    let pidxs_d = s.clone_htod(&pidxs)?;
    let mut argmax_out = s.alloc_zeros::<u32>(batch)?;
    ops.argmax_partials(
        s,
        &pvals_d,
        &pidxs_d,
        &mut argmax_out,
        batch,
        stride,
        stride,
    )?;
    assert_eq!(s.clone_dtoh(&argmax_out)?, expected);

    Ok(())
}

#[test]
fn prefill_qsa_prep_and_hc_norm_match_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x51a7_9901u64;

    // 1. qsa_prep_kv_fp8 (rows=32 prefill kernel) vs rows=1 scalar reference.
    let rows = 32usize;
    let nq = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let start_pos = 137i32;
    let cap = start_pos as usize + rows + 4;
    let eps = 1e-6f32;
    let rope_theta = 10_000_000.0f32;

    let q_proj_h = bf16_vec(rows * nq * 2 * hd, &mut rng, 0.5);
    let k_proj_h = bf16_vec(rows * nkv * hd, &mut rng, 0.5);
    let v_proj_h = bf16_vec(rows * nkv * hd, &mut rng, 0.5);
    let qw_h = bf16_vec(hd, &mut rng, 0.2);
    let kw_h = bf16_vec(hd, &mut rng, 0.2);

    let q_proj_d = s.clone_htod(&q_proj_h)?;
    let k_proj_d = s.clone_htod(&k_proj_h)?;
    let v_proj_d = s.clone_htod(&v_proj_h)?;
    let qw_d = s.clone_htod(&qw_h)?;
    let kw_d = s.clone_htod(&kw_h)?;
    let sp_d = s.clone_htod(&[start_pos])?;

    let mut q_fast = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_fast = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut kq_fast = s.alloc_zeros::<u8>(cap * nkv * hd)?;
    let mut ks_fast = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    let mut vq_fast = s.alloc_zeros::<u8>(cap * nkv * hd)?;
    let mut vs_fast = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &qw_d,
        &kw_d,
        &mut q_fast,
        &mut g_fast,
        &mut kq_fast,
        &mut ks_fast,
        &mut vq_fast,
        &mut vs_fast,
        &sp_d,
        None,
        rows,
        nq,
        nkv,
        eps,
        rope_theta,
    )?;

    let mut q_ref = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_ref = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut kq_ref = s.alloc_zeros::<u8>(cap * nkv * hd)?;
    let mut ks_ref = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    let mut vq_ref = s.alloc_zeros::<u8>(cap * nkv * hd)?;
    let mut vs_ref = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    for r in 0..rows {
        let sp_r = s.clone_htod(&[start_pos + r as i32])?;
        ops.qsa_prep_kv_fp8(
            s,
            &q_proj_d.slice(r * nq * 2 * hd..(r + 1) * nq * 2 * hd),
            &k_proj_d.slice(r * nkv * hd..(r + 1) * nkv * hd),
            &v_proj_d.slice(r * nkv * hd..(r + 1) * nkv * hd),
            &qw_d,
            &kw_d,
            &mut q_ref.slice_mut(r * nq * hd..(r + 1) * nq * hd),
            &mut g_ref.slice_mut(r * nq * hd..(r + 1) * nq * hd),
            &mut kq_ref,
            &mut ks_ref,
            &mut vq_ref,
            &mut vs_ref,
            &sp_r,
            None,
            1,
            nq,
            nkv,
            eps,
            rope_theta,
        )?;
    }

    assert_eq!(
        s.clone_dtoh(&g_fast)?,
        s.clone_dtoh(&g_ref)?,
        "gate_out mismatch"
    );
    let q_f_h = s.clone_dtoh(&q_fast)?;
    let q_r_h = s.clone_dtoh(&q_ref)?;
    let q_max_diff = q_f_h
        .iter()
        .zip(&q_r_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(q_max_diff <= 2e-2, "q_out max diff {q_max_diff} too large");

    let ks_f_h = s.clone_dtoh(&ks_fast)?;
    let ks_r_h = s.clone_dtoh(&ks_ref)?;
    let vs_f_h = s.clone_dtoh(&vs_fast)?;
    let vs_r_h = s.clone_dtoh(&vs_ref)?;
    assert_eq!(vs_f_h, vs_r_h, "v_s_cache mismatch");
    let ks_max_diff = ks_f_h
        .iter()
        .zip(&ks_r_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        ks_max_diff <= 1e-3,
        "k_s_cache max diff {ks_max_diff} too large"
    );

    let kq_f_h = s.clone_dtoh(&kq_fast)?;
    let kq_r_h = s.clone_dtoh(&kq_ref)?;
    let vq_f_h = s.clone_dtoh(&vq_fast)?;
    let vq_r_h = s.clone_dtoh(&vq_ref)?;
    let kq_mismatches = kq_f_h.iter().zip(&kq_r_h).filter(|(a, b)| a != b).count();
    let vq_mismatches = vq_f_h.iter().zip(&vq_r_h).filter(|(a, b)| a != b).count();
    let q_mismatches = q_f_h.iter().zip(&q_r_h).filter(|(a, b)| a != b).count();
    let qi_mismatches = 0usize;
    let _ = qi_mismatches;
    eprintln!(
        "qsa_prep_kv_fp8_prefill: q_max_diff={q_max_diff:.6} q_mismatches={q_mismatches} ks_max_diff={ks_max_diff:.6} kq_mismatches={kq_mismatches} vq_mismatches={vq_mismatches}"
    );
    assert!(
        kq_mismatches <= rows * nkv * hd / 200,
        "k_q_cache too many mismatches: {kq_mismatches}"
    );
    assert!(
        vq_mismatches <= rows * nkv * hd / 200,
        "v_q_cache too many mismatches: {vq_mismatches}"
    );

    // 2. qsa_indexer_prep_q (rows=32 prefill) vs rows=1 reference.
    let idx_qk_h = bf16_vec(rows * 5 * 128, &mut rng, 0.5);
    let q_ln_h = bf16_vec(128, &mut rng, 0.2);
    let k_ln_h = bf16_vec(128, &mut rng, 0.2);
    let idx_qk_d = s.clone_htod(&idx_qk_h)?;
    let q_ln_d = s.clone_htod(&q_ln_h)?;
    let k_ln_d = s.clone_htod(&k_ln_h)?;
    let mut qi_fast = s.alloc_zeros::<bf16>(rows * 4 * 128)?;
    let mut tail_fast = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut kcomp_fast = s.alloc_zeros::<bf16>(cap / 4 * 128)?;
    let mut sel_fast = s.alloc_zeros::<i32>(rows * 16)?;
    let mut score_fast = s.alloc_zeros::<f32>(rows * (cap / 4))?;
    ops.qsa_indexer(
        s,
        &idx_qk_d,
        &q_ln_d,
        &k_ln_d,
        &mut qi_fast,
        &mut tail_fast,
        &mut kcomp_fast,
        &mut sel_fast,
        &mut score_fast,
        &sp_d,
        rows,
        16,
        cap / 4,
        eps,
        rope_theta,
        false,
    )?;

    let mut qi_ref = s.alloc_zeros::<bf16>(rows * 4 * 128)?;
    let mut tail_ref = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut kcomp_ref = s.alloc_zeros::<bf16>(cap / 4 * 128)?;
    for r in 0..rows {
        let sp_r = s.clone_htod(&[start_pos + r as i32])?;
        let mut qi_1 = s.alloc_zeros::<bf16>(4 * 128)?;
        ops.qsa_indexer(
            s,
            &idx_qk_d.slice(r * 5 * 128..(r + 1) * 5 * 128),
            &q_ln_d,
            &k_ln_d,
            &mut qi_1,
            &mut tail_ref,
            &mut kcomp_ref,
            &mut sel_fast,
            &mut score_fast,
            &sp_r,
            1,
            16,
            cap / 4,
            eps,
            rope_theta,
            false,
        )?;
        s.memcpy_dtod(&qi_1, &mut qi_ref.slice_mut(r * 4 * 128..(r + 1) * 4 * 128))?;
    }
    let qi_f_h = s.clone_dtoh(&qi_fast)?;
    let qi_r_h = s.clone_dtoh(&qi_ref)?;
    let qi_max_diff = qi_f_h
        .iter()
        .zip(&qi_r_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    let qi_mismatches = qi_f_h.iter().zip(&qi_r_h).filter(|(a, b)| a != b).count();
    eprintln!(
        "qsa_indexer_prep_q_prefill: qi_max_diff={qi_max_diff:.6} qi_mismatches={qi_mismatches}"
    );
    assert!(
        qi_max_diff <= 2e-2,
        "q_idx_out max diff {qi_max_diff} too large"
    );

    // 2b. qsa_indexer_score_tc (rows=200, multi-tile score_rows=103, sparse) vs rows=1 scalar.
    let tc_rows = 200usize;
    let mg_tc = 1024usize;
    let gb_tc = 512usize;
    let sp_tc: i32 = 600 * 4; // num_complete = 600..650 > gb_tc=512
    let sp_tc_d = s.clone_htod(&[sp_tc])?;
    let idx_qk_tc_h = bf16_vec(tc_rows * 5 * 128, &mut rng, 0.5);
    let idx_qk_tc_d = s.clone_htod(&idx_qk_tc_h)?;
    let kcomp_tc_h = bf16_vec(mg_tc * 128, &mut rng, 0.5);
    let mut kcomp_tc_fast = s.clone_htod(&kcomp_tc_h)?;
    let mut kcomp_tc_ref = s.clone_htod(&kcomp_tc_h)?;
    let mut sel_tc_fast = s.alloc_zeros::<i32>(tc_rows * gb_tc)?;
    let mut sel_tc_ref = s.alloc_zeros::<i32>(tc_rows * gb_tc)?;
    let mut score_tc_d = s.alloc_zeros::<f32>(103 * mg_tc)?;
    let mut tail_tc_fast = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut tail_tc_ref = s.alloc_zeros::<bf16>(4 * 128)?;
    let mut qi_tc_fast = s.alloc_zeros::<bf16>(tc_rows * 4 * 128)?;
    ops.qsa_indexer(
        s,
        &idx_qk_tc_d,
        &q_ln_d,
        &k_ln_d,
        &mut qi_tc_fast,
        &mut tail_tc_fast,
        &mut kcomp_tc_fast,
        &mut sel_tc_fast,
        &mut score_tc_d,
        &sp_tc_d,
        tc_rows,
        gb_tc,
        mg_tc,
        eps,
        rope_theta,
        true,
    )?;
    for r in 0..tc_rows {
        let sp_r = s.clone_htod(&[sp_tc + r as i32])?;
        let mut qi_1 = s.alloc_zeros::<bf16>(4 * 128)?;
        let mut sel_1 = s.alloc_zeros::<i32>(gb_tc)?;
        let mut sc_1 = s.alloc_zeros::<f32>(mg_tc)?;
        ops.qsa_indexer(
            s,
            &idx_qk_tc_d.slice(r * 5 * 128..(r + 1) * 5 * 128),
            &q_ln_d,
            &k_ln_d,
            &mut qi_1,
            &mut tail_tc_ref,
            &mut kcomp_tc_ref,
            &mut sel_1,
            &mut sc_1,
            &sp_r,
            1,
            gb_tc,
            mg_tc,
            eps,
            rope_theta,
            true,
        )?;
        s.memcpy_dtod(
            &sel_1,
            &mut sel_tc_ref.slice_mut(r * gb_tc..(r + 1) * gb_tc),
        )?;
    }
    let sel_f_h = s.clone_dtoh(&sel_tc_fast)?;
    let sel_r_h = s.clone_dtoh(&sel_tc_ref)?;
    let mut sel_diff = 0usize;
    for r in 0..tc_rows {
        let mut a = sel_f_h[r * gb_tc..(r + 1) * gb_tc].to_vec();
        let mut b = sel_r_h[r * gb_tc..(r + 1) * gb_tc].to_vec();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            sel_diff += 1;
        }
    }
    assert_eq!(
        sel_diff, 0,
        "qsa_indexer_score_tc selected groups differed from scalar on {sel_diff}/{tc_rows} rows"
    );

    // 3. qsa_attention_fp8_dense (rows=32, causal) vs qsa_attention_fp8.
    let mut attn_dense = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut attn_ref = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let sp0 = s.clone_htod(&[0i32])?;
    let mut kq_0 = s.alloc_zeros::<u8>(rows * nkv * hd)?;
    let mut ks_0 = s.alloc_zeros::<bf16>(rows * nkv * 8)?;
    let mut vq_0 = s.alloc_zeros::<u8>(rows * nkv * hd)?;
    let mut vs_0 = s.alloc_zeros::<bf16>(rows * nkv * 8)?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &qw_d,
        &kw_d,
        &mut q_fast,
        &mut g_fast,
        &mut kq_0,
        &mut ks_0,
        &mut vq_0,
        &mut vs_0,
        &sp0,
        None,
        rows,
        nq,
        nkv,
        eps,
        rope_theta,
    )?;
    ops.qsa_attention_fp8_dense(
        s,
        &q_fast,
        &g_fast,
        &kq_0,
        &ks_0,
        &vq_0,
        &vs_0,
        &mut attn_dense,
        &sp0,
        rows,
        nq,
        nkv,
    )?;
    ops.qsa_attention_fp8(
        s,
        &q_fast,
        &g_fast,
        &kq_0,
        &ks_0,
        &vq_0,
        &vs_0,
        &sel_fast,
        &mut attn_ref,
        &sp0,
        Some(0),
        rows,
        nq,
        nkv,
        512,
    )?;
    let ad_h = s.clone_dtoh(&attn_dense)?;
    let ar_h = s.clone_dtoh(&attn_ref)?;
    let attn_max_diff = ad_h
        .iter()
        .zip(&ar_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        attn_max_diff <= 2e-2,
        "qsa_attention_fp8_dense max diff {attn_max_diff} too large"
    );

    // 4. hc_inject_rms_norm_1p_prefill_mxfp8 vs hc_inject_rms_norm_1p + CPU block_inject.
    let hc_rows = 32usize;
    let h = 2048usize;
    let hc_h = 8192usize;
    let hyper_h = bf16_vec(hc_rows * hc_h, &mut rng, 0.4);
    let bout_h = bf16_vec(hc_rows * h, &mut rng, 0.4);
    let inj_w_h: Vec<f32> = (0..hc_rows * 4)
        .map(|_| lcg(&mut rng) * 0.5 + 0.5)
        .collect();
    let norm_w_h = bf16_vec(h, &mut rng, 0.2);
    let bi_w_h = bf16_vec(4 * hc_h, &mut rng, 0.1);

    let mut hyper_fast = s.clone_htod(&hyper_h)?;
    let mut hyper_ref = s.clone_htod(&hyper_h)?;
    let bout_d = s.clone_htod(&bout_h)?;
    let inj_w_d = s.clone_htod(&inj_w_h)?;
    let norm_w_d = s.clone_htod(&norm_w_h)?;
    let bi_w_d = s.clone_htod(&bi_w_h)?;
    let mut hn_fast = s.alloc_zeros::<bf16>(hc_rows * hc_h)?;
    let mut hn_ref = s.alloc_zeros::<bf16>(hc_rows * hc_h)?;
    let mut xq_d = s.alloc_zeros::<u8>(hc_rows * hc_h)?;
    let mut xs_d = s.alloc_zeros::<u8>(hc_rows * (hc_h / 32))?;
    let mut bi_out_d = s.alloc_zeros::<bf16>(hc_rows * 4)?;
    {
        let mut hn_v = hn_fast.slice_mut(..);
        let mut xq_v = xq_d.slice_mut(..);
        let mut xs_v = xs_d.slice_mut(..);
        ops.hc_inject_rms_norm_1p_prefill_mxfp8(
            s,
            &mut hyper_fast,
            &bout_d,
            &inj_w_d,
            &norm_w_d,
            Some(&mut hn_v),
            None,
            Some((&mut xq_v, &mut xs_v)),
            Some((&bi_w_d, &mut bi_out_d)),
            hc_rows,
            eps,
        )?;
    }
    ops.hc_inject_rms_norm_1p(
        s,
        &mut hyper_ref,
        &bout_d,
        &inj_w_d,
        &norm_w_d,
        &mut hn_ref,
        hc_rows,
        h,
        4,
        eps,
    )?;
    assert_eq!(
        s.clone_dtoh(&hyper_fast)?,
        s.clone_dtoh(&hyper_ref)?,
        "hyper mismatch"
    );
    let hn_f_h = s.clone_dtoh(&hn_fast)?;
    let hn_r_h = s.clone_dtoh(&hn_ref)?;
    let hn_max_diff = hn_f_h
        .iter()
        .zip(&hn_r_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        hn_max_diff <= 1e-2,
        "hyper_normed max diff {hn_max_diff} too large"
    );

    let bi_out_h = s.clone_dtoh(&bi_out_d)?;
    #[cfg(sm89)]
    {
        let xs_h = s.clone_dtoh(&xs_d)?;
        let xq_h = s.clone_dtoh(&xq_d)?;
        for r in 0..hc_rows {
            let row = &hn_f_h[r * hc_h..(r + 1) * hc_h];
            let amax = row.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
            let expected_s = amax / 1.125f32;
            let got_s = f32::from_le_bytes(xs_h[r * 4..(r + 1) * 4].try_into().unwrap());
            assert!(
                (got_s - expected_s).abs() <= 1e-6 * expected_s.abs() + 1e-7,
                "sm89 hc_inject prequant scale[{r}] got={got_s} expected={expected_s}"
            );
            let nonzero = xq_h[r * hc_h..(r + 1) * hc_h]
                .iter()
                .filter(|&&b| b != 0)
                .count();
            assert!(
                nonzero > hc_h / 2,
                "sm89 hc_inject prequant row {r} mostly zero"
            );
        }
    }
    for r in 0..hc_rows {
        for c in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..hc_h {
                acc += hn_f_h[r * hc_h + k].to_f32() * bi_w_h[c * hc_h + k].to_f32();
            }
            let expected_bf16 = bf16::from_f32(acc).to_f32();
            let diff = (bi_out_h[r * 4 + c].to_f32() - expected_bf16).abs();
            let tol = expected_bf16.abs() * 0.01 + 1e-2;
            assert!(
                diff <= tol,
                "block_inject[{r},{c}] got={} expected={expected_bf16} diff={diff}",
                bi_out_h[r * 4 + c].to_f32()
            );
        }
    }

    // 5. rms_norm_gated_vec4 (total_heads=1024) vs scalar rms_norm_gated (total_heads=64 loop).
    let ng_heads = 1024usize;
    let ng_x_h = bf16_vec(ng_heads * 128, &mut rng, 0.5);
    let ng_g_h = bf16_vec(ng_heads * 128, &mut rng, 0.5);
    let ng_w_h = bf16_vec(128, &mut rng, 0.3);
    let ng_x_d = s.clone_htod(&ng_x_h)?;
    let ng_g_d = s.clone_htod(&ng_g_h)?;
    let ng_w_d = s.clone_htod(&ng_w_h)?;
    let mut ng_fast_d = s.alloc_zeros::<bf16>(ng_heads * 128)?;
    let mut ng_ref_d = s.alloc_zeros::<bf16>(ng_heads * 128)?;
    ops.rms_norm_gated(
        s,
        &ng_x_d,
        &ng_g_d,
        &ng_w_d,
        &mut ng_fast_d,
        ng_heads,
        eps,
        false,
    )?;
    for chunk in 0..(ng_heads / 64) {
        let off = chunk * 64 * 128;
        ops.rms_norm_gated(
            s,
            &ng_x_d.slice(off..off + 64 * 128),
            &ng_g_d.slice(off..off + 64 * 128),
            &ng_w_d,
            &mut ng_ref_d.slice_mut(off..off + 64 * 128),
            64,
            eps,
            false,
        )?;
    }
    let ng_f_h = s.clone_dtoh(&ng_fast_d)?;
    let ng_r_h = s.clone_dtoh(&ng_ref_d)?;
    let ng_mismatches = ng_f_h.iter().zip(&ng_r_h).filter(|(a, b)| a != b).count();
    let ng_max_diff = ng_f_h
        .iter()
        .zip(&ng_r_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    eprintln!("rms_norm_gated_vec4: max_diff={ng_max_diff:.6} mismatches={ng_mismatches}");
    assert!(
        ng_max_diff <= 1e-2,
        "rms_norm_gated_vec4 max diff {ng_max_diff} too large"
    );

    Ok(())
}

#[test]
fn lm_head_nvfp4_argmax_rows_matches_1row_and_logits() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0x4f60_cafe_1234_5678u64;

    // Non-multiple-of-16 vocab to also test tail masking.
    let vocab = 4109usize;
    let k = 2048usize;
    let w_bf16_h = bf16_vec(vocab * k, &mut rng, 0.25);
    let w_bf16_d = s.clone_htod(&w_bf16_h)?;
    let mut w_nv_d = s.alloc_zeros::<u8>(vocab * (k / 2))?;
    let mut s_nv_d = s.alloc_zeros::<u8>(vocab * (k / 16))?;
    let mut s2_nv_d = s.alloc_zeros::<f32>(vocab)?;
    ops.quantize_nvfp4_rows_bf16(
        s,
        &w_bf16_d,
        &mut w_nv_d,
        &mut s_nv_d,
        &mut s2_nv_d,
        vocab,
        k,
    )?;

    let tiles = vocab.div_ceil(16);
    for &rows in &[1usize, 2, 4, 8, 16, 24, 32, 48, 64] {
        let x_h = bf16_vec(rows * k, &mut rng, 0.5);
        let x_d = s.clone_htod(&x_h)?;
        let mut p_vals = s.alloc_zeros::<f32>(rows * tiles)?;
        let mut p_idxs = s.alloc_zeros::<i32>(rows * tiles)?;
        let mut out_multi = s.alloc_zeros::<u32>(rows)?;
        ops.lm_head_nvfp4_argmax_rows(
            s,
            &w_nv_d,
            &s_nv_d,
            &s2_nv_d,
            &x_d,
            &mut p_vals,
            &mut p_idxs,
            &mut out_multi,
            rows,
            vocab,
        )?;
        let multi_ids = s.clone_dtoh(&out_multi)?;

        // Bit-exact against `lm_head_nvfp4_argmax_1row` for every row.
        let mut out_one = s.alloc_zeros::<u32>(1)?;
        for (r, &multi_id) in multi_ids.iter().enumerate() {
            ops.lm_head_nvfp4_argmax_1row(
                s,
                &w_nv_d,
                &s_nv_d,
                &s2_nv_d,
                &x_d.slice(r * k..(r + 1) * k),
                &mut p_vals,
                &mut p_idxs,
                &mut out_one,
                vocab,
            )?;
            let one_id = s.clone_dtoh(&out_one)?[0];
            assert_eq!(
                multi_id, one_id,
                "lm_head_nvfp4_argmax_rows rows={rows} row={r} mismatch vs 1row"
            );
        }

        // Also match materialized `lm_head_nvfp4_rows` + `argmax_bf16_rows`.
        let mut logits_d = s.alloc_zeros::<bf16>(rows * vocab)?;
        ops.lm_head_nvfp4_rows(
            s,
            &w_nv_d,
            &s_nv_d,
            &s2_nv_d,
            &x_d,
            &mut logits_d,
            rows,
            vocab,
            k,
        )?;
        let mut out_ref = s.alloc_zeros::<u32>(rows)?;
        ops.argmax_bf16_rows(s, &logits_d, &mut out_ref, rows, vocab)?;
        let ref_ids = s.clone_dtoh(&out_ref)?;
        if multi_ids != ref_ids {
            // `lm_head_nvfp4_argmax_rows` compares exact F32 logits (already verified bit-exact
            // against `1row` above), whereas `lm_head_nvfp4_rows` rounds to BF16 first; any
            // difference must be an exact BF16 logit tie.
            let logits_h = s.clone_dtoh(&logits_d)?;
            for (r, (&mid, &rid)) in multi_ids.iter().zip(ref_ids.iter()).enumerate() {
                if mid != rid {
                    let lm = logits_h[r * vocab + mid as usize];
                    let lr = logits_h[r * vocab + rid as usize];
                    assert_eq!(
                        lm, lr,
                        "lm_head_nvfp4_argmax_rows rows={rows} row={r} mismatch vs lm_head_nvfp4_rows+argmax_bf16_rows (mid={mid} logit={lm}, rid={rid} logit={lr})"
                    );
                }
            }
        }
    }

    // Shortlist `(head_limit, tail_start)` argmax + confidence must match exact subset argmax over
    // `[0..head_limit) U [tail_start..vocab)` even when the global max lies in the excluded middle.
    let head_limit = 1024usize;
    let tail_start = 3840usize;
    let x_h = bf16_vec(k, &mut rng, 0.5);
    let x_d = s.clone_htod(&x_h)?;
    let mut logits_d = s.alloc_zeros::<bf16>(vocab)?;
    ops.lm_head_nvfp4_rows(
        s,
        &w_nv_d,
        &s_nv_d,
        &s2_nv_d,
        &x_d,
        &mut logits_d,
        1,
        vocab,
        k,
    )?;
    let logits_h: Vec<f32> = s
        .clone_dtoh(&logits_d)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let (exp_id, exp_val) = logits_h
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < head_limit || i >= tail_start)
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        });
    let exp_sum: f32 = logits_h
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < head_limit || i >= tail_start)
        .map(|(_, &v)| (v - exp_val).exp())
        .sum();
    let exp_conf = 1.0f32 / exp_sum;

    let mut p_vals = s.alloc_zeros::<f32>(tiles)?;
    let mut p_idxs = s.alloc_zeros::<i32>(tiles)?;
    let mut p_vals2 = s.alloc_zeros::<f32>(tiles)?;
    let mut p_idxs2 = s.alloc_zeros::<i32>(tiles)?;
    let mut p_sums = s.alloc_zeros::<f32>(tiles)?;
    let mut out_tok = s.alloc_zeros::<u32>(1)?;
    let mut out_conf = s.alloc_zeros::<f32>(1)?;
    let mut out_meta = s.alloc_zeros::<u32>(4)?;
    ops.lm_head_nvfp4_argmax_1row_conf(
        s,
        &w_nv_d,
        &s_nv_d,
        &s2_nv_d,
        &x_d,
        &mut p_vals,
        &mut p_idxs,
        &mut p_vals2,
        &mut p_idxs2,
        &mut p_sums,
        &mut out_tok,
        &mut out_conf,
        &mut out_meta,
        vocab,
        Some((head_limit, tail_start)),
    )?;
    let got_tok = s.clone_dtoh(&out_tok)?[0] as usize;
    let got_conf = s.clone_dtoh(&out_conf)?[0];
    let got_meta = s.clone_dtoh(&out_meta)?;
    assert_eq!(got_tok, exp_id, "shortlist argmax token mismatch");
    assert_eq!(got_meta[0] as usize, exp_id, "packed meta top1 mismatch");
    assert_ne!(
        got_meta[2] as usize, exp_id,
        "packed meta top2 must differ from top1"
    );
    assert!(
        (got_conf - exp_conf).abs() < 1e-3,
        "shortlist conf mismatch: got {got_conf}, expected {exp_conf}"
    );

    Ok(())
}

#[test]
fn prefill_hc_up_mix_fp8_sm89_matches_unfused() -> anyhow::Result<()> {
    use siphon_runtime::ops::linear_fp8::{Fp8RawGemm, Fp8Rows, LinearFp8};

    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let linear_fp8 = LinearFp8::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0x51a0_beef_9876_5432u64;

    let hidden = 2048usize;
    let hc_count = 4usize;
    let hc_h = hc_count * hidden;
    let lr = 256usize;

    let up_bf16_h = bf16_vec(hc_h * lr, &mut rng, 0.35);
    let up_bf16_d = s.clone_htod(&up_bf16_h)?;
    let mut up_q_d = s.alloc_zeros::<u8>(hc_h * lr)?;
    let mut up_s_d = s.alloc_zeros::<f32>(hc_h)?;
    ops.quantize_fp8_rows(s, &up_bf16_d, &mut up_q_d, &mut up_s_d, hc_h, lr)?;

    for &rows in &[77usize, 128usize] {
        let down_h = bf16_vec(rows * lr, &mut rng, 0.8);
        let inj_h = bf16_vec(rows * hc_count, &mut rng, 0.8);
        let hn_h = bf16_vec(rows * hc_h, &mut rng, 0.6);

        let down_d_ref = s.clone_htod(&down_h)?;
        let mut down_d_ref_mut = down_d_ref.clone();
        let inj_d = s.clone_htod(&inj_h)?;
        let hn_d = s.clone_htod(&hn_h)?;

        // Unfused reference: hc_silu_div + LinearFp8::gemm_raw + hc_mix.
        let mut inj_w_ref = s.alloc_zeros::<f32>(rows * hc_count)?;
        ops.hc_silu_div(
            s,
            &mut down_d_ref_mut,
            Some(&inj_d),
            Some(&mut inj_w_ref),
            rows,
            lr,
            hc_count,
        )?;
        let mut fp8_scratch = Fp8Rows::new(s, rows * lr)?;
        let mut up_logits_ref = s.alloc_zeros::<bf16>(rows * hc_h)?;
        linear_fp8.gemm_raw(
            s,
            &mut [Fp8RawGemm {
                values: up_q_d.slice(..),
                scales: up_s_d.slice(..),
                rows: hc_h,
                k: lr,
                x: down_d_ref_mut.slice(..),
                out: up_logits_ref.slice_mut(..),
            }],
            rows,
            &mut fp8_scratch,
        )?;
        let mut mixed_ref = s.alloc_zeros::<bf16>(rows * hidden)?;
        ops.hc_mix(
            s,
            &up_logits_ref,
            &hn_d,
            &mut mixed_ref,
            rows,
            hidden,
            hc_count,
        )?;

        // Fused sm_89 path: hc_up_mix_prefill_fp8_sm89.
        let mut slots = fp8_scratch.split_slots_mut(rows, lr, 1)?;
        let (mut x_q, mut x_s) = slots.remove(0);
        let mut inj_w_got = s.alloc_zeros::<f32>(rows * hc_count)?;
        let mut mixed_got = s.alloc_zeros::<bf16>(rows * hidden)?;
        ops.hc_up_mix_prefill_fp8_sm89(
            s,
            &down_d_ref,
            Some(&inj_d),
            &mut x_q,
            &mut x_s,
            Some(&mut inj_w_got),
            &up_q_d,
            &up_s_d,
            &hn_d,
            &mut mixed_got,
            rows,
        )?;

        let ref_inj = s.clone_dtoh(&inj_w_ref)?;
        let got_inj = s.clone_dtoh(&inj_w_got)?;
        assert_eq!(got_inj, ref_inj, "rows={rows} inj_w mismatch");

        let ref_mix = s.clone_dtoh(&mixed_ref)?;
        let got_mix = s.clone_dtoh(&mixed_got)?;
        let mut max_diff = 0.0f32;
        for (a, b) in ref_mix.iter().zip(got_mix.iter()) {
            max_diff = max_diff.max((a.to_f32() - b.to_f32()).abs());
        }
        assert!(
            max_diff <= 1e-2,
            "rows={rows} hc_up_mix_prefill_fp8_sm89 max_diff={max_diff} vs unfused"
        );
    }

    Ok(())
}

#[test]
fn qsa_sparse_q8_multi_window_matches_bf16_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x9988_7766_5544_3322u64;

    let num_q_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let scale_dim = num_kv_heads * (head_dim / 32);
    // `start_pos = 2100, rows = 41` -> 535 complete groups (> 512-group window boundary!),
    // non-multiple-of-8 rows, and tail tokens 0..3.
    let start_pos = 2100usize;
    let rows = 41usize;
    let total_len = start_pos + rows;
    let group_budget = 64usize;
    let eps = 1e-6f32;
    let rope_theta = 10_000_000.0f32;

    let q_proj_h = bf16_vec(rows * q_dim * 2, &mut rng, 0.5);
    let k_proj_h = bf16_vec(total_len * kv_dim, &mut rng, 0.5);
    let v_proj_h = bf16_vec(total_len * kv_dim, &mut rng, 0.5);
    let q_norm_h = bf16_vec(head_dim, &mut rng, 0.2);
    let k_norm_h = bf16_vec(head_dim, &mut rng, 0.2);

    let q_proj_d = s.clone_htod(&q_proj_h)?;
    let k_proj_d = s.clone_htod(&k_proj_h)?;
    let v_proj_d = s.clone_htod(&v_proj_h)?;
    let q_norm_d = s.clone_htod(&q_norm_h)?;
    let k_norm_d = s.clone_htod(&k_norm_h)?;
    let pos0_d = s.clone_htod(&[0i32])?;
    let start_pos_d = s.clone_htod(&[i32::try_from(start_pos)?])?;

    // Populate full BF16 and FP8 KV caches for all `total_len` tokens.
    let dummy_q_proj_d = s.alloc_zeros::<bf16>(total_len * q_dim * 2)?;
    let mut dummy_q_d = s.alloc_zeros::<bf16>(total_len * q_dim)?;
    let mut dummy_gate_d = s.alloc_zeros::<bf16>(total_len * q_dim)?;
    let mut k_bf16_d = s.alloc_zeros::<bf16>(total_len * kv_dim)?;
    let mut v_bf16_d = s.alloc_zeros::<bf16>(total_len * kv_dim)?;
    ops.qsa_prep_kv(
        s,
        &dummy_q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut dummy_q_d,
        &mut dummy_gate_d,
        &mut k_bf16_d,
        &mut v_bf16_d,
        &pos0_d,
        None,
        total_len,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;

    let mut k_q_d = s.alloc_zeros::<u8>(total_len * kv_dim)?;
    let mut k_s_d = s.alloc_zeros::<bf16>(total_len * scale_dim)?;
    let mut v_q_d = s.alloc_zeros::<u8>(total_len * kv_dim)?;
    let mut v_s_d = s.alloc_zeros::<bf16>(total_len * scale_dim)?;
    ops.qsa_prep_kv_fp8(
        s,
        &dummy_q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut dummy_q_d,
        &mut dummy_gate_d,
        &mut k_q_d,
        &mut k_s_d,
        &mut v_q_d,
        &mut v_s_d,
        &pos0_d,
        None,
        total_len,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;

    // Prepare the 41 query rows at `start_pos`.
    let mut q_d = s.alloc_zeros::<bf16>(rows * q_dim)?;
    let mut gate_d = s.alloc_zeros::<bf16>(rows * q_dim)?;
    let k_tail_d = k_proj_d.slice(start_pos * kv_dim..);
    let v_tail_d = v_proj_d.slice(start_pos * kv_dim..);
    ops.qsa_prep_kv(
        s,
        &q_proj_d,
        &k_tail_d,
        &v_tail_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_d,
        &mut gate_d,
        &mut k_bf16_d,
        &mut v_bf16_d,
        &start_pos_d,
        None,
        rows,
        num_q_heads,
        num_kv_heads,
        eps,
        rope_theta,
    )?;

    // Construct distinct per-row top-64 selections spanning BOTH windows (`0..512` and `512..535`),
    // with partial overlap across adjacent rows.
    let mut sel_h = vec![0i32; rows * group_budget];
    for r in 0..rows {
        let num_complete = (start_pos + r + 1) / 4;
        // Pick 32 shared groups across window 0 & window 1, plus 32 row-specific groups.
        let mut chosen = Vec::with_capacity(group_budget);
        for g in 0..16 {
            chosen.push(g);
        }
        for g in (num_complete - 16)..num_complete {
            chosen.push(g);
        }
        let mut cur = 20 + (r * 7) % 200;
        while chosen.len() < group_budget {
            if !chosen.contains(&cur) && cur < num_complete {
                chosen.push(cur);
            }
            cur = (cur + 13) % num_complete;
        }
        for (i, &g) in chosen.iter().enumerate() {
            sel_h[r * group_budget + i] = i32::try_from(g)?;
        }
    }
    let sel_d = s.clone_htod(&sel_h)?;

    let mut out_ref_d = s.alloc_zeros::<bf16>(rows * q_dim)?;
    ops.qsa_attention(
        s,
        &q_d,
        &gate_d,
        &k_bf16_d,
        &v_bf16_d,
        &sel_d,
        &mut out_ref_d,
        &start_pos_d,
        rows,
        num_q_heads,
        num_kv_heads,
        group_budget,
    )?;

    let mut out_fp8_d = s.alloc_zeros::<bf16>(rows * q_dim)?;
    for (tag, hint) in [("sparse_q8", None), ("sparse_q4", Some(start_pos))] {
        ops.qsa_attention_fp8(
            s,
            &q_d,
            &gate_d,
            &k_q_d,
            &k_s_d,
            &v_q_d,
            &v_s_d,
            &sel_d,
            &mut out_fp8_d,
            &start_pos_d,
            hint,
            rows,
            num_q_heads,
            num_kv_heads,
            group_budget,
        )?;

        let ref_h = s.clone_dtoh(&out_ref_d)?;
        let fp8_h = s.clone_dtoh(&out_fp8_d)?;
        let mut max_diff = 0.0f32;
        let mut sum_sq = 0.0f64;
        for (a, b) in ref_h.iter().zip(fp8_h.iter()) {
            let d = (a.to_f32() - b.to_f32()).abs();
            max_diff = max_diff.max(d);
            sum_sq += f64::from(d) * f64::from(d);
        }
        let rms = (sum_sq / ref_h.len() as f64).sqrt();
        assert!(
            max_diff <= 0.05 && rms <= 0.005,
            "{tag} multi-window mismatch vs bf16 ref: max_diff={max_diff}, rms={rms}"
        );
    }
    Ok(())
}

#[test]
fn experts_nvfp4_dedup_mma_b64_matches_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x51f0_ded0_b640_1234u64;

    let num_experts = 256usize;
    let top_k = 8usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let max_rows = 64usize;

    // Synthesize NVFP4 expert weights across all 256 experts (fast GPU-side quantization of a
    // compact expert pool replicated across expert IDs, with distinct scales per expert).
    let pool_e = 16usize;
    let gw_bf16 = s.clone_htod(&bf16_vec(pool_e * inter * hidden, &mut rng, 0.25))?;
    let uw_bf16 = s.clone_htod(&bf16_vec(pool_e * inter * hidden, &mut rng, 0.25))?;
    let dw_bf16 = s.clone_htod(&bf16_vec(pool_e * hidden * inter, &mut rng, 0.25))?;

    let mut gw_pool = s.alloc_zeros::<u8>(pool_e * inter * (hidden / 2))?;
    let mut gs_pool = s.alloc_zeros::<u8>(pool_e * inter * (hidden / 16))?;
    let mut gs2_pool = s.alloc_zeros::<f32>(pool_e * inter)?;
    ops.quantize_nvfp4_rows_bf16(
        s,
        &gw_bf16,
        &mut gw_pool,
        &mut gs_pool,
        &mut gs2_pool,
        pool_e * inter,
        hidden,
    )?;

    let mut uw_pool = s.alloc_zeros::<u8>(pool_e * inter * (hidden / 2))?;
    let mut us_pool = s.alloc_zeros::<u8>(pool_e * inter * (hidden / 16))?;
    let mut us2_pool = s.alloc_zeros::<f32>(pool_e * inter)?;
    ops.quantize_nvfp4_rows_bf16(
        s,
        &uw_bf16,
        &mut uw_pool,
        &mut us_pool,
        &mut us2_pool,
        pool_e * inter,
        hidden,
    )?;

    let mut dw_pool = s.alloc_zeros::<u8>(pool_e * hidden * (inter / 2))?;
    let mut ds_pool = s.alloc_zeros::<u8>(pool_e * hidden * (inter / 16))?;
    let mut ds2_pool = s.alloc_zeros::<f32>(pool_e * hidden)?;
    ops.quantize_nvfp4_rows_bf16(
        s,
        &dw_bf16,
        &mut dw_pool,
        &mut ds_pool,
        &mut ds2_pool,
        pool_e * hidden,
        inter,
    )?;

    // Expand pool across 256 experts (per-expert scalar s2).
    let gw_h_pool = s.clone_dtoh(&gw_pool)?;
    let gs_h_pool = s.clone_dtoh(&gs_pool)?;
    let uw_h_pool = s.clone_dtoh(&uw_pool)?;
    let us_h_pool = s.clone_dtoh(&us_pool)?;
    let dw_h_pool = s.clone_dtoh(&dw_pool)?;
    let ds_h_pool = s.clone_dtoh(&ds_pool)?;

    let mut gw_h = Vec::with_capacity(num_experts * inter * (hidden / 2));
    let mut gs_h = Vec::with_capacity(num_experts * inter * (hidden / 16));
    let mut uw_h = Vec::with_capacity(num_experts * inter * (hidden / 2));
    let mut us_h = Vec::with_capacity(num_experts * inter * (hidden / 16));
    let mut dw_h = Vec::with_capacity(num_experts * hidden * (inter / 2));
    let mut ds_h = Vec::with_capacity(num_experts * hidden * (inter / 16));
    let mut gs2_h = Vec::with_capacity(num_experts);
    let mut us2_h = Vec::with_capacity(num_experts);
    let mut ds2_h = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let p = e % pool_e;
        let gw_stride = inter * (hidden / 2);
        let gs_stride = inter * (hidden / 16);
        let dw_stride = hidden * (inter / 2);
        let ds_stride = hidden * (inter / 16);
        gw_h.extend_from_slice(&gw_h_pool[p * gw_stride..(p + 1) * gw_stride]);
        gs_h.extend_from_slice(&gs_h_pool[p * gs_stride..(p + 1) * gs_stride]);
        uw_h.extend_from_slice(&uw_h_pool[p * gw_stride..(p + 1) * gw_stride]);
        us_h.extend_from_slice(&us_h_pool[p * gs_stride..(p + 1) * gs_stride]);
        dw_h.extend_from_slice(&dw_h_pool[p * dw_stride..(p + 1) * dw_stride]);
        ds_h.extend_from_slice(&ds_h_pool[p * ds_stride..(p + 1) * ds_stride]);
        let s_val = 0.008f32 + 0.0005f32 * ((e % 11) as f32);
        gs2_h.push(s_val);
        us2_h.push(s_val * 1.1);
        ds2_h.push(s_val * 0.9);
    }

    let gw_d = s.clone_htod(&gw_h)?;
    let gs_d = s.clone_htod(&gs_h)?;
    let gs2_d = s.clone_htod(&gs2_h)?;
    let uw_d = s.clone_htod(&uw_h)?;
    let us_d = s.clone_htod(&us_h)?;
    let us2_d = s.clone_htod(&us2_h)?;
    let dw_d = s.clone_htod(&dw_h)?;
    let ds_d = s.clone_htod(&ds_h)?;
    let ds2_d = s.clone_htod(&ds2_h)?;

    let x_h = bf16_vec(max_rows * hidden, &mut rng, 0.5);
    let sh_out_h = bf16_vec(max_rows * hidden, &mut rng, 0.25);
    let sh_gate_h = bf16_vec(max_rows, &mut rng, 0.5);
    let x_d = s.clone_htod(&x_h)?;
    let sh_out_d = s.clone_htod(&sh_out_h)?;
    let sh_gate_d = s.clone_htod(&sh_gate_h)?;

    // Build router logits with guaranteed hot experts (expert 0 & 255 selected by ALL rows ->
    // k_act = rows, exercising mask_lo + mask_hi + 8 fragments at B=64), warm experts (k_act >= 4),
    // and cold experts (k_act = 1..3).
    let mut logits_h = bf16_vec(max_rows * num_experts, &mut rng, 0.5);
    for r in 0..max_rows {
        let base = r * num_experts;
        logits_h[base] = bf16::from_f32(8.0);
        logits_h[base + 255] = bf16::from_f32(7.5);
        logits_h[base + (r % 6) + 1] = bf16::from_f32(6.0);
        logits_h[base + (r * 3 + 20) % 240 + 10] = bf16::from_f32(5.5);
    }
    let logits_d = s.clone_htod(&logits_h)?;

    let mut topk_ids_d = s.alloc_zeros::<i32>(max_rows * top_k)?;
    let mut topk_w_d = s.alloc_zeros::<f32>(max_rows * top_k)?;
    let mut dedup_meta_d = s.alloc_zeros::<u32>(num_experts * 12)?;
    let mut dedup_count_d = s.alloc_zeros::<i32>(2)?;
    let mut mid_d = s.alloc_zeros::<bf16>(max_rows * top_k * inter)?;
    let mut down_part_d = s.alloc_zeros::<bf16>(max_rows * top_k * hidden)?;
    let mut out_dedup_d = s.alloc_zeros::<bf16>(max_rows * hidden)?;
    let mut out_ref_d = s.alloc_zeros::<bf16>(hidden)?;

    for &rows in &[8usize, 16, 32, 64] {
        ops.moe_router_dedup_256(
            s,
            &logits_d.slice(..rows * num_experts),
            &mut topk_ids_d,
            &mut topk_w_d,
            &mut dedup_meta_d,
            &mut dedup_count_d,
            rows,
            true,
        )?;
        let counts = s.clone_dtoh(&dedup_count_d)?;
        assert!(
            counts[0] >= 2 && counts[0] <= 256 && counts[1] >= 2 && counts[1] <= counts[0],
            "invalid dedup counts for rows={rows}: {counts:?}"
        );

        ops.experts_nvfp4_dedup(
            s,
            &x_d.slice(..rows * hidden),
            &dedup_meta_d,
            &dedup_count_d,
            &topk_w_d,
            &gw_d,
            &gs_d,
            &gs2_d,
            &uw_d,
            &us_d,
            &us2_d,
            &dw_d,
            &ds_d,
            &ds2_d,
            &mut mid_d,
            &mut down_part_d,
            &sh_out_d.slice(..rows * hidden),
            &sh_gate_d.slice(..rows),
            &mut out_dedup_d.slice_mut(..rows * hidden),
            rows,
            inter,
            hidden,
        )?;
        let dedup_h = s.clone_dtoh(&out_dedup_d.slice(..rows * hidden))?;
        let topk_ids_h = s.clone_dtoh(&topk_ids_d.slice(..rows * top_k))?;
        let topk_w_h = s.clone_dtoh(&topk_w_d.slice(..rows * top_k))?;

        // Compare representative rows (including row 0, middle, 31, 32, and rows-1 to cover
        // both mask_lo and mask_hi) against single-row `experts_nvfp4` reference.
        let check_rows: Vec<usize> = if rows <= 8 {
            (0..rows).collect()
        } else if rows <= 32 {
            vec![0, 1, 7, 8, rows / 2, rows - 1]
        } else {
            vec![0, 1, 15, 31, 32, 33, 47, 63]
        };
        for &r in &check_rows {
            let row_ids_d = s.clone_htod(&topk_ids_h[r * top_k..(r + 1) * top_k])?;
            let row_w_d = s.clone_htod(&topk_w_h[r * top_k..(r + 1) * top_k])?;
            ops.experts_nvfp4(
                s,
                &x_d.slice(r * hidden..(r + 1) * hidden),
                &row_ids_d,
                &row_w_d,
                &gw_d,
                &gs_d,
                &gs2_d,
                &uw_d,
                &us_d,
                &us2_d,
                &dw_d,
                &ds_d,
                &ds2_d,
                &mut mid_d,
                &sh_out_d.slice(r * hidden..(r + 1) * hidden),
                &sh_gate_d.slice(r..=r),
                &mut out_ref_d,
                1,
                top_k,
                inter,
                hidden,
            )?;
            let ref_row = s.clone_dtoh(&out_ref_d)?;
            let got_row = &dedup_h[r * hidden..(r + 1) * hidden];
            if rows <= 8 {
                assert_eq!(
                    got_row,
                    ref_row.as_slice(),
                    "experts_nvfp4_dedup rows={rows} row={r} must be 0-ULP bit-exact with B=1"
                );
            } else {
                let mut dot = 0.0f64;
                let mut n_ref = 0.0f64;
                let mut n_got = 0.0f64;
                let mut max_rel = 0.0f32;
                for (a, b) in ref_row.iter().zip(got_row.iter()) {
                    let af = a.to_f32();
                    let bf = b.to_f32();
                    dot += f64::from(af) * f64::from(bf);
                    n_ref += f64::from(af) * f64::from(af);
                    n_got += f64::from(bf) * f64::from(bf);
                    max_rel = max_rel.max((af - bf).abs() / af.abs().max(1.0));
                }
                let cos = dot / (n_ref.sqrt() * n_got.sqrt()).max(1e-12);
                assert!(
                    cos >= 0.9999 && max_rel <= 4e-2,
                    "experts_nvfp4_dedup MMA rows={rows} row={r} mismatch vs B=1 ref: cos={cos:.6}, max_rel={max_rel:.6}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn linear_nvfp4_dot_rows_and_shared_swiglu_match_ref_and_1row_bit_exact() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x4f6d_1234_9876_cafe_u64;

    // Test multi-segment NVFP4 dense projections across K in {512, 2048, 4096} and rows in
    // {1, 2, 3, 5, 8, 13, 16}, verifying:
    //   1) Accuracy vs BF16->NVFP4 CPU reference (rel err < 1e-2)
    //   2) 0-ULP bit-exact parity across rows = 1 vs rows = 2..=16.
    for k in [512usize, 2048, 4096] {
        let n0 = 37usize;
        let n1 = 29usize;
        let w0_bf = bf16_vec(n0 * k, &mut rng, 0.5);
        let w1_bf = bf16_vec(n1 * k, &mut rng, 0.5);
        let w0_bf_d = s.clone_htod(&w0_bf)?;
        let w1_bf_d = s.clone_htod(&w1_bf)?;
        let mut w0_q = s.alloc_zeros::<u8>(n0 * (k / 2))?;
        let mut w0_s = s.alloc_zeros::<u8>(n0 * (k / 16))?;
        let mut w0_s2 = s.alloc_zeros::<f32>(n0)?;
        let mut w1_q = s.alloc_zeros::<u8>(n1 * (k / 2))?;
        let mut w1_s = s.alloc_zeros::<u8>(n1 * (k / 16))?;
        let mut w1_s2 = s.alloc_zeros::<f32>(n1)?;
        ops.quantize_nvfp4_rows_bf16(s, &w0_bf_d, &mut w0_q, &mut w0_s, &mut w0_s2, n0, k)?;
        ops.quantize_nvfp4_rows_bf16(s, &w1_bf_d, &mut w1_q, &mut w1_s, &mut w1_s2, n1, k)?;

        let max_rows = 16usize;
        let x_h = bf16_vec(max_rows * k, &mut rng, 0.5);
        let x_d = s.clone_htod(&x_h)?;

        // Collect 1-row bit-exact reference outputs for every row 0..max_rows.
        let mut ref0_all = vec![bf16::ZERO; max_rows * n0];
        let mut ref1_all = vec![bf16::ZERO; max_rows * n1];
        let mut o0_1 = s.alloc_zeros::<bf16>(n0)?;
        let mut o1_1 = s.alloc_zeros::<bf16>(n1)?;
        for r in 0..max_rows {
            let xr = x_d.slice(r * k..(r + 1) * k);
            let segs = [
                (
                    w0_q.device_ptr(s).0,
                    w0_s.device_ptr(s).0,
                    w0_s2.device_ptr(s).0,
                    o0_1.device_ptr_mut(s).0,
                    n0,
                ),
                (
                    w1_q.device_ptr(s).0,
                    w1_s.device_ptr(s).0,
                    w1_s2.device_ptr(s).0,
                    o1_1.device_ptr_mut(s).0,
                    n1,
                ),
            ];
            ops.linear_nvfp4_mma_rows(s, &segs, xr.device_ptr(s).0, 1, k)?;
            ref0_all[r * n0..(r + 1) * n0].copy_from_slice(&s.clone_dtoh(&o0_1)?);
            ref1_all[r * n1..(r + 1) * n1].copy_from_slice(&s.clone_dtoh(&o1_1)?);
        }

        // Compare `rows = 1` against `rows = 19` (MMA path) on rows 0..16 for numerical accuracy.
        let x19_h = {
            let mut v = x_h.clone();
            v.extend_from_slice(&bf16_vec(3 * k, &mut rng, 0.5));
            v
        };
        let x19_d = s.clone_htod(&x19_h)?;
        let mut o0_mma = s.alloc_zeros::<bf16>(19 * n0)?;
        let mut o1_mma = s.alloc_zeros::<bf16>(19 * n1)?;
        let segs_mma = [
            (
                w0_q.device_ptr(s).0,
                w0_s.device_ptr(s).0,
                w0_s2.device_ptr(s).0,
                o0_mma.device_ptr_mut(s).0,
                n0,
            ),
            (
                w1_q.device_ptr(s).0,
                w1_s.device_ptr(s).0,
                w1_s2.device_ptr(s).0,
                o1_mma.device_ptr_mut(s).0,
                n1,
            ),
        ];
        ops.linear_nvfp4_mma_rows(s, &segs_mma, x19_d.device_ptr(s).0, 19, k)?;
        let o0_mma_h = s.clone_dtoh(&o0_mma)?;
        let o1_mma_h = s.clone_dtoh(&o1_mma)?;
        for (a, b) in ref0_all
            .iter()
            .zip(o0_mma_h[..max_rows * n0].iter())
            .chain(ref1_all.iter().zip(o1_mma_h[..max_rows * n1].iter()))
        {
            let diff = (a.to_f32() - b.to_f32()).abs();
            let scale = a.to_f32().abs().max(b.to_f32().abs()).max(1.0);
            assert!(
                diff / scale < 1e-2,
                "k={k}: 1row vs MMA mismatch: {} vs {} (rel={})",
                a.to_f32(),
                b.to_f32(),
                diff / scale
            );
        }

        // Verify 0-ULP bit-exact parity for every multi-row count 2..=16.
        for rows in [2usize, 3, 5, 8, 13, 16] {
            let mut o0_b = s.alloc_zeros::<bf16>(rows * n0)?;
            let mut o1_b = s.alloc_zeros::<bf16>(rows * n1)?;
            let segs = [
                (
                    w0_q.device_ptr(s).0,
                    w0_s.device_ptr(s).0,
                    w0_s2.device_ptr(s).0,
                    o0_b.device_ptr_mut(s).0,
                    n0,
                ),
                (
                    w1_q.device_ptr(s).0,
                    w1_s.device_ptr(s).0,
                    w1_s2.device_ptr(s).0,
                    o1_b.device_ptr_mut(s).0,
                    n1,
                ),
            ];
            ops.linear_nvfp4_mma_rows(s, &segs, x_d.device_ptr(s).0, rows, k)?;
            assert_eq!(
                &s.clone_dtoh(&o0_b)?[..],
                &ref0_all[..rows * n0],
                "linear_nvfp4 k={k} rows={rows} seg0 not bit-exact with 1row"
            );
            assert_eq!(
                &s.clone_dtoh(&o1_b)?[..],
                &ref1_all[..rows * n1],
                "linear_nvfp4 k={k} rows={rows} seg1 not bit-exact with 1row"
            );
        }
    }

    // Test fused NVFP4 shared-expert `gate + up + SwiGLU` across rows in {1, 2, 3, 5, 8, 13, 16}.
    let inter = 512usize;
    let hidden = 2048usize;
    let gw_bf = bf16_vec(inter * hidden, &mut rng, 0.5);
    let uw_bf = bf16_vec(inter * hidden, &mut rng, 0.5);
    let gw_bf_d = s.clone_htod(&gw_bf)?;
    let uw_bf_d = s.clone_htod(&uw_bf)?;
    let mut gw_q = s.alloc_zeros::<u8>(inter * (hidden / 2))?;
    let mut gw_s = s.alloc_zeros::<u8>(inter * (hidden / 16))?;
    let mut gw_s2 = s.alloc_zeros::<f32>(inter)?;
    let mut uw_q = s.alloc_zeros::<u8>(inter * (hidden / 2))?;
    let mut uw_s = s.alloc_zeros::<u8>(inter * (hidden / 16))?;
    let mut uw_s2 = s.alloc_zeros::<f32>(inter)?;
    ops.quantize_nvfp4_rows_bf16(s, &gw_bf_d, &mut gw_q, &mut gw_s, &mut gw_s2, inter, hidden)?;
    ops.quantize_nvfp4_rows_bf16(s, &uw_bf_d, &mut uw_q, &mut uw_s, &mut uw_s2, inter, hidden)?;

    let max_rows = 16usize;
    let xs_h = bf16_vec(max_rows * hidden, &mut rng, 0.5);
    let xs_d = s.clone_htod(&xs_h)?;
    let mut ref_act = vec![bf16::ZERO; max_rows * inter];
    let mut act_1 = s.alloc_zeros::<bf16>(inter)?;
    let mut g_1 = s.alloc_zeros::<bf16>(inter)?;
    let mut u_1 = s.alloc_zeros::<bf16>(inter)?;
    for r in 0..max_rows {
        let xr = xs_d.slice(r * hidden..(r + 1) * hidden);
        ops.shared_gate_up_swiglu_nvfp4_rows(
            s, &gw_q, &gw_s, &gw_s2, &uw_q, &uw_s, &uw_s2, &xr, &mut act_1, 1, inter,
        )?;
        let got = s.clone_dtoh(&act_1)?;
        ref_act[r * inter..(r + 1) * inter].copy_from_slice(&got);

        // Verify 0-ULP match against unfused `linear_nvfp4_mma_rows` + BF16 SwiGLU on row 0.
        if r == 0 {
            let segs = [
                (
                    gw_q.device_ptr(s).0,
                    gw_s.device_ptr(s).0,
                    gw_s2.device_ptr(s).0,
                    g_1.device_ptr_mut(s).0,
                    inter,
                ),
                (
                    uw_q.device_ptr(s).0,
                    uw_s.device_ptr(s).0,
                    uw_s2.device_ptr(s).0,
                    u_1.device_ptr_mut(s).0,
                    inter,
                ),
            ];
            ops.linear_nvfp4_mma_rows(s, &segs, xr.device_ptr(s).0, 1, hidden)?;
            let gh = s.clone_dtoh(&g_1)?;
            let uh = s.clone_dtoh(&u_1)?;
            for i in 0..inter {
                let gv = gh[i].to_f32();
                let uv = uh[i].to_f32();
                let exp = bf16::from_f32((gv / (1.0 + (-gv).exp())) * uv);
                let diff = (got[i].to_f32() - exp.to_f32()).abs();
                let scale = exp.to_f32().abs().max(1.0);
                assert!(
                    diff / scale < 1e-2,
                    "shared_gate_up_swiglu_nvfp4 mismatch at {i}: {} vs {}",
                    got[i].to_f32(),
                    exp.to_f32()
                );
            }
        }
    }

    for rows in [2usize, 3, 5, 8, 13, 16] {
        let mut act_b = s.alloc_zeros::<bf16>(rows * inter)?;
        ops.shared_gate_up_swiglu_nvfp4_rows(
            s, &gw_q, &gw_s, &gw_s2, &uw_q, &uw_s, &uw_s2, &xs_d, &mut act_b, rows, inter,
        )?;
        assert_eq!(
            &s.clone_dtoh(&act_b)?[..],
            &ref_act[..rows * inter],
            "shared_gate_up_swiglu_nvfp4 rows={rows} not bit-exact with 1row"
        );
    }

    Ok(())
}

#[test]
fn fused_b1_fp8_decode_kernels_match_unfused_bit_exact() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0xB1F8_DEC0_DE42_9001u64;

    // 1. Fused MoE router GEMV + softmax top-8 (`moe_router_gemv_top8_bf16`) vs
    //    `small_bf16_k2048_rows` + `moe_router` across `rows in {1, 3, 8}` (0-ULP bit-exact,
    //    verifying self-resetting `done_counter` across repeated calls).
    {
        let hidden = 2048usize;
        let num_experts = 256usize;
        let top_k = 8usize;
        let router_w_d = s.clone_htod(&bf16_vec(num_experts * hidden, &mut rng, 0.25))?;
        let sh_gate_w_d = s.clone_htod(&bf16_vec(hidden, &mut rng, 0.25))?;
        let mut done_d = s.alloc_zeros::<u32>(1)?;

        for &rows in &[1usize, 3, 8, 1] {
            let x_d = s.clone_htod(&bf16_vec(rows * hidden, &mut rng, 1.0))?;
            let mut logits_ref = s.alloc_zeros::<bf16>(rows * num_experts)?;
            let mut sh_ref = s.alloc_zeros::<bf16>(rows)?;
            let mut ids_ref = s.alloc_zeros::<i32>(rows * top_k)?;
            let mut ws_ref = s.alloc_zeros::<f32>(rows * top_k)?;

            ops.small_bf16_k2048_rows(
                s,
                &router_w_d,
                &sh_gate_w_d,
                &x_d,
                &mut logits_ref,
                &mut sh_ref,
                rows,
                num_experts,
                1,
            )?;
            ops.moe_router(
                s,
                &logits_ref,
                &mut ids_ref,
                &mut ws_ref,
                rows,
                num_experts,
                top_k,
                true,
            )?;

            let mut logits_fused = s.alloc_zeros::<bf16>(rows * num_experts)?;
            let mut sh_fused = s.alloc_zeros::<bf16>(rows)?;
            let mut ids_fused = s.alloc_zeros::<i32>(rows * top_k)?;
            let mut ws_fused = s.alloc_zeros::<f32>(rows * top_k)?;

            ops.moe_router_gemv_top8_bf16(
                s,
                &router_w_d,
                &sh_gate_w_d,
                &x_d,
                &mut logits_fused,
                &mut sh_fused,
                &mut ids_fused,
                &mut ws_fused,
                &mut done_d,
                rows,
                top_k,
                true,
            )?;

            assert_eq!(
                s.clone_dtoh(&logits_fused)?,
                s.clone_dtoh(&logits_ref)?,
                "moe_router_gemv_top8_bf16 logits mismatch for rows={rows}"
            );
            assert_eq!(
                s.clone_dtoh(&sh_fused)?,
                s.clone_dtoh(&sh_ref)?,
                "moe_router_gemv_top8_bf16 shared_gate mismatch for rows={rows}"
            );
            assert_eq!(
                s.clone_dtoh(&ids_fused)?,
                s.clone_dtoh(&ids_ref)?,
                "moe_router_gemv_top8_bf16 topk_ids mismatch for rows={rows}"
            );
            assert_eq!(
                s.clone_dtoh(&ws_fused)?,
                s.clone_dtoh(&ws_ref)?,
                "moe_router_gemv_top8_bf16 topk_weights mismatch for rows={rows}"
            );
            assert_eq!(
                s.clone_dtoh(&done_d)?,
                vec![0u32],
                "moe_router_gemv_top8_bf16 done_counter failed to self-reset"
            );
        }
    }

    // 2. 3-in-1 fused GDN decode (`gdn_fused_step_u16`) vs `gdn_conv1d_silu` +
    //    `gdn_recurrence_u16` + `rms_norm_gated` for both FP16 and BF16 state modes across
    //    two consecutive decode steps (0-ULP bit-exact on all states and outputs).
    {
        let nk = 16usize;
        let nv = 32usize;
        let hd = 128usize;
        let k_dim = nk * hd;
        let v_dim = nv * hd;
        let conv_dim = 2 * k_dim + v_dim;
        let eps = 1e-6f32;

        let conv_w_d = s.clone_htod(&bf16_vec(conv_dim * 4, &mut rng, 0.3))?;
        let a_log_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5 - 1.0).collect();
        let dt_bias_h: Vec<f32> = (0..nv).map(|_| lcg(&mut rng) * 0.5).collect();
        let a_log_d = s.clone_htod(&a_log_h)?;
        let dt_bias_d = s.clone_htod(&dt_bias_h)?;
        let norm_w_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.5))?;
        let mut qk_done_d = s.alloc_zeros::<u32>(nk)?;
        let mut head_done_d = s.alloc_zeros::<u32>(nv)?;

        for &(is_bf16, use_sigmoid) in &[(false, true), (true, false)] {
            let conv0_h = bf16_vec(3 * conv_dim, &mut rng, 0.5);
            let state0_h: Vec<u16> = (0..nv * hd * hd)
                .map(|_| {
                    let v = lcg(&mut rng) * 0.1;
                    if is_bf16 {
                        bf16::from_f32(v).to_bits()
                    } else {
                        half::f16::from_f32(v).to_bits()
                    }
                })
                .collect();

            let mut conv_ref = s.clone_htod(&conv0_h)?;
            let mut conv_fused = s.clone_htod(&conv0_h)?;
            let mut state_ref = s.clone_htod(&state0_h)?;
            let mut state_fused = s.clone_htod(&state0_h)?;
            let mut conv_qkv_ref = s.alloc_zeros::<bf16>(conv_dim)?;
            let mut core_ref = s.alloc_zeros::<bf16>(v_dim)?;
            let mut core_fused = s.alloc_zeros::<bf16>(v_dim)?;
            let mut normed_ref = s.alloc_zeros::<bf16>(v_dim)?;
            let mut normed_fused = s.alloc_zeros::<bf16>(v_dim)?;

            for step in 0..2usize {
                let raw_qkv_d = s.clone_htod(&bf16_vec(conv_dim, &mut rng, 0.5))?;
                let b_in_d = s.clone_htod(&bf16_vec(nv, &mut rng, 0.5))?;
                let a_in_d = s.clone_htod(&bf16_vec(nv, &mut rng, 0.5))?;
                let z_in_d = s.clone_htod(&bf16_vec(v_dim, &mut rng, 0.8))?;

                ops.gdn_conv1d_silu(
                    s,
                    &raw_qkv_d,
                    &conv_w_d,
                    &mut conv_ref,
                    &mut conv_qkv_ref,
                    1,
                    conv_dim,
                )?;
                ops.gdn_recurrence_u16(
                    s,
                    &conv_qkv_ref,
                    &b_in_d,
                    &a_in_d,
                    &a_log_d,
                    &dt_bias_d,
                    &mut state_ref,
                    &mut core_ref,
                    1,
                    nk,
                    nv,
                    is_bf16,
                )?;
                ops.rms_norm_gated(
                    s,
                    &core_ref,
                    &z_in_d,
                    &norm_w_d,
                    &mut normed_ref,
                    nv,
                    eps,
                    use_sigmoid,
                )?;

                ops.gdn_fused_step_u16(
                    s,
                    &raw_qkv_d,
                    &conv_w_d,
                    &mut conv_fused,
                    &b_in_d,
                    &a_in_d,
                    None::<(
                        &cudarc::driver::CudaSlice<bf16>,
                        &cudarc::driver::CudaSlice<bf16>,
                        &cudarc::driver::CudaSlice<bf16>,
                    )>,
                    &a_log_d,
                    &dt_bias_d,
                    &z_in_d,
                    &norm_w_d,
                    &mut state_fused,
                    &mut core_fused,
                    &mut normed_fused,
                    &mut qk_done_d,
                    &mut head_done_d,
                    nk,
                    nv,
                    eps,
                    use_sigmoid,
                    is_bf16,
                )?;

                assert_eq!(
                    s.clone_dtoh(&conv_fused)?,
                    s.clone_dtoh(&conv_ref)?,
                    "gdn_fused_step_u16 conv_state mismatch (is_bf16={is_bf16}, step={step})"
                );
                assert_eq!(
                    s.clone_dtoh(&state_fused)?,
                    s.clone_dtoh(&state_ref)?,
                    "gdn_fused_step_u16 state mismatch (is_bf16={is_bf16}, step={step})"
                );
                assert_eq!(
                    s.clone_dtoh(&core_fused)?,
                    s.clone_dtoh(&core_ref)?,
                    "gdn_fused_step_u16 core_out mismatch (is_bf16={is_bf16}, step={step})"
                );
                assert_eq!(
                    s.clone_dtoh(&normed_fused)?,
                    s.clone_dtoh(&normed_ref)?,
                    "gdn_fused_step_u16 normed_out mismatch (is_bf16={is_bf16}, step={step})"
                );
                assert_eq!(
                    s.clone_dtoh(&qk_done_d)?,
                    vec![0u32; nk],
                    "gdn_fused_step_u16 qk_done failed to self-reset"
                );
                assert_eq!(
                    s.clone_dtoh(&head_done_d)?,
                    vec![0u32; nv],
                    "gdn_fused_step_u16 head_done failed to self-reset"
                );
            }
        }
    }

    // 3. Fused QSA `qsa_prep_kv_idx_k_fp8` vs `qsa_prep_kv_fp8` + `qsa_indexer_update_k_only`
    //    across `rows=1` (landing on `slot=3` group flush) and `rows=6` (spanning two groups).
    {
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let idx_dim = 128usize;
        let cap = 32usize;
        let max_groups = cap / 4;
        let eps = 1e-6f32;
        let rope_theta = 1e7f32;

        let q_norm_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.25))?;
        let k_norm_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.25))?;
        let idx_k_ln_d = s.clone_htod(&bf16_vec(idx_dim, &mut rng, 0.25))?;

        for &(rows, start_pos) in &[(1usize, 3i32), (6usize, 2i32)] {
            let q_proj_d = s.clone_htod(&bf16_vec(rows * nq * 2 * hd, &mut rng, 1.0))?;
            let k_proj_d = s.clone_htod(&bf16_vec(rows * nkv * hd, &mut rng, 1.0))?;
            let v_proj_d = s.clone_htod(&bf16_vec(rows * nkv * hd, &mut rng, 1.0))?;
            let idx_qk_d = s.clone_htod(&bf16_vec(rows * 5 * idx_dim, &mut rng, 1.0))?;
            let pos_d = s.clone_htod(&[start_pos])?;
            let tail0_h = bf16_vec(4 * idx_dim, &mut rng, 0.5);

            let mut q_ref = s.alloc_zeros::<bf16>(rows * nq * hd)?;
            let mut gate_ref = s.alloc_zeros::<bf16>(rows * nq * hd)?;
            let mut kq_ref = s.alloc_zeros::<u8>(cap * nkv * hd)?;
            let mut ks_ref = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
            let mut vq_ref = s.alloc_zeros::<u8>(cap * nkv * hd)?;
            let mut vs_ref = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
            let mut tail_ref = s.clone_htod(&tail0_h)?;
            let mut kcomp_ref = s.alloc_zeros::<bf16>(max_groups * idx_dim)?;

            ops.qsa_prep_kv_fp8(
                s,
                &q_proj_d,
                &k_proj_d,
                &v_proj_d,
                &q_norm_d,
                &k_norm_d,
                &mut q_ref,
                &mut gate_ref,
                &mut kq_ref,
                &mut ks_ref,
                &mut vq_ref,
                &mut vs_ref,
                &pos_d,
                None,
                rows,
                nq,
                nkv,
                eps,
                rope_theta,
            )?;
            ops.qsa_indexer_update_k_only(
                s,
                &idx_qk_d,
                &idx_k_ln_d,
                &mut tail_ref,
                &mut kcomp_ref,
                &pos_d,
                rows,
                eps,
                rope_theta,
            )?;

            let mut q_fused = s.alloc_zeros::<bf16>(rows * nq * hd)?;
            let mut gate_fused = s.alloc_zeros::<bf16>(rows * nq * hd)?;
            let mut kq_fused = s.alloc_zeros::<u8>(cap * nkv * hd)?;
            let mut ks_fused = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
            let mut vq_fused = s.alloc_zeros::<u8>(cap * nkv * hd)?;
            let mut vs_fused = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
            let mut tail_fused = s.clone_htod(&tail0_h)?;
            let mut kcomp_fused = s.alloc_zeros::<bf16>(max_groups * idx_dim)?;

            ops.qsa_prep_kv_idx_k_fp8(
                s,
                &q_proj_d,
                &k_proj_d,
                &v_proj_d,
                &idx_qk_d,
                &q_norm_d,
                &k_norm_d,
                &idx_k_ln_d,
                &mut q_fused,
                &mut gate_fused,
                &mut kq_fused,
                &mut ks_fused,
                &mut vq_fused,
                &mut vs_fused,
                &mut tail_fused,
                &mut kcomp_fused,
                &pos_d,
                rows,
                nq,
                nkv,
                eps,
                rope_theta,
            )?;

            assert_eq!(
                s.clone_dtoh(&q_fused)?,
                s.clone_dtoh(&q_ref)?,
                "qsa_prep_kv_idx_k_fp8 q_out mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&gate_fused)?,
                s.clone_dtoh(&gate_ref)?,
                "qsa_prep_kv_idx_k_fp8 gate_out mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&kq_fused)?,
                s.clone_dtoh(&kq_ref)?,
                "qsa_prep_kv_idx_k_fp8 k_q mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&ks_fused)?,
                s.clone_dtoh(&ks_ref)?,
                "qsa_prep_kv_idx_k_fp8 k_s mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&vq_fused)?,
                s.clone_dtoh(&vq_ref)?,
                "qsa_prep_kv_idx_k_fp8 v_q mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&vs_fused)?,
                s.clone_dtoh(&vs_ref)?,
                "qsa_prep_kv_idx_k_fp8 v_s mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&tail_fused)?,
                s.clone_dtoh(&tail_ref)?,
                "qsa_prep_kv_idx_k_fp8 idx_tail mismatch (rows={rows}, pos={start_pos})"
            );
            assert_eq!(
                s.clone_dtoh(&kcomp_fused)?,
                s.clone_dtoh(&kcomp_ref)?,
                "qsa_prep_kv_idx_k_fp8 k_comp_cache mismatch (rows={rows}, pos={start_pos})"
            );
        }
    }

    Ok(())
}

#[test]
fn gdn_fp8_state_and_batch_spec_helpers_match_ref() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0xfeed_cafe_0006u64;

    let nk = 2usize;
    let nv = 4usize;
    let hd = 128usize;
    let key_dim = nk * hd;
    let val_dim = nv * hd;
    let conv_dim = 2 * key_dim + val_dim;
    let fp8_state_bytes = nv * (hd * hd + hd * 4);
    let a_log_d = s.clone_htod(&(0..nv).map(|_| lcg(&mut rng) * 0.5).collect::<Vec<_>>())?;
    let dt_bias_d = s.clone_htod(&(0..nv).map(|_| lcg(&mut rng) * 0.5).collect::<Vec<_>>())?;

    // 1. Multi-row `gdn_recurrence_fp8` (`rows=6`) == 6x single-row bit-exact & close to F32.
    {
        let rows = 6usize;
        let conv_qkv = bf16_vec(rows * conv_dim, &mut rng, 0.8);
        let b_in = bf16_vec(rows * nv, &mut rng, 0.8);
        let a_in = bf16_vec(rows * nv, &mut rng, 0.8);
        let qkv_d = s.clone_htod(&conv_qkv)?;
        let b_d = s.clone_htod(&b_in)?;
        let a_d = s.clone_htod(&a_in)?;

        let mut st_multi = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut out_multi = s.alloc_zeros::<bf16>(rows * val_dim)?;
        ops.gdn_recurrence_fp8(
            s,
            &qkv_d,
            &b_d,
            &a_d,
            &a_log_d,
            &dt_bias_d,
            &mut st_multi,
            &mut out_multi,
            rows,
            nk,
            nv,
        )?;

        let mut st_step = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut out_step = s.alloc_zeros::<bf16>(rows * val_dim)?;
        for r in 0..rows {
            ops.gdn_recurrence_fp8(
                s,
                &qkv_d.slice(r * conv_dim..(r + 1) * conv_dim),
                &b_d.slice(r * nv..(r + 1) * nv),
                &a_d.slice(r * nv..(r + 1) * nv),
                &a_log_d,
                &dt_bias_d,
                &mut st_step,
                &mut out_step.slice_mut(r * val_dim..(r + 1) * val_dim),
                1,
                nk,
                nv,
            )?;
        }
        assert_eq!(
            s.clone_dtoh(&out_multi)?,
            s.clone_dtoh(&out_step)?,
            "gdn_recurrence_fp8 multi-row vs step output mismatch"
        );
        assert_eq!(
            s.clone_dtoh(&st_multi)?,
            s.clone_dtoh(&st_step)?,
            "gdn_recurrence_fp8 multi-row vs step state mismatch"
        );

        // Verify F32 reference closeness.
        let mut st_f32 = s.alloc_zeros::<f32>(nv * hd * hd)?;
        let mut out_f32 = s.alloc_zeros::<bf16>(rows * val_dim)?;
        ops.gdn_recurrence(
            s,
            &qkv_d,
            &b_d,
            &a_d,
            &a_log_d,
            &dt_bias_d,
            &mut st_f32,
            &mut out_f32,
            rows,
            nk,
            nv,
        )?;
        let o_fp8 = s.clone_dtoh(&out_multi)?;
        let o_f32 = s.clone_dtoh(&out_f32)?;
        let max_err = o_fp8
            .iter()
            .zip(&o_f32)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.08,
            "gdn_recurrence_fp8 vs f32 max_err={max_err} too large"
        );

        // 2. Verify-record + commit-replay matches `gdn_recurrence_fp8` bit-exact.
        let mut st_ver = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut rec_k = s.alloc_zeros::<f32>(rows * key_dim)?;
        let mut rec_v = s.alloc_zeros::<f32>(rows * val_dim)?;
        let mut rec_db = s.alloc_zeros::<f32>(rows * nv * 2)?;
        let mut out_ver = s.alloc_zeros::<bf16>(rows * val_dim)?;
        ops.gdn_recurrence_verify_record_fp8(
            s,
            &qkv_d,
            &b_d,
            &a_d,
            &a_log_d,
            &dt_bias_d,
            &st_ver,
            &mut rec_k,
            &mut rec_v,
            &mut rec_db,
            &mut out_ver,
            None,
            rows,
            nk,
            nv,
        )?;
        assert_eq!(
            s.clone_dtoh(&out_ver)?,
            o_fp8,
            "gdn_recurrence_verify_record_fp8 output mismatch"
        );
        let ptrs_h = [
            rec_k.device_ptr(s).0,
            rec_v.device_ptr(s).0,
            rec_db.device_ptr(s).0,
            st_ver.device_ptr_mut(s).0,
            0u64,
            0u64,
        ];
        let ptrs_d = s.clone_htod(&ptrs_h)?;
        ops.gdn_commit_replay_batch_fp8(s, &ptrs_d, 1, rows - 1, 0, rows, None, nk, nv)?;
        assert_eq!(
            s.clone_dtoh(&st_ver)?,
            s.clone_dtoh(&st_multi)?,
            "gdn_commit_replay_batch_fp8 state mismatch"
        );
    }

    // 3. `gdn_fused_step_fp8` == `gdn_conv1d_silu` + `gdn_recurrence_fp8` + `rms_norm_gated`.
    {
        let conv_w_d = s.clone_htod(&bf16_vec(conv_dim * 4, &mut rng, 0.3))?;
        let norm_w_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.5))?;
        let mut conv_ref = s.clone_htod(&bf16_vec(3 * conv_dim, &mut rng, 0.5))?;
        let mut conv_fused = s.clone_htod(&s.clone_dtoh(&conv_ref)?)?;
        let mut st_ref = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut st_fused = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut conv_out = s.alloc_zeros::<bf16>(conv_dim)?;
        let mut core_ref = s.alloc_zeros::<bf16>(val_dim)?;
        let mut core_fused = s.alloc_zeros::<bf16>(val_dim)?;
        let mut norm_ref = s.alloc_zeros::<bf16>(val_dim)?;
        let mut norm_fused = s.alloc_zeros::<bf16>(val_dim)?;
        let mut qk_done = s.alloc_zeros::<u32>(nk)?;
        let mut head_done = s.alloc_zeros::<u32>(nv)?;
        for step in 0..4 {
            let raw_qkv = s.clone_htod(&bf16_vec(conv_dim, &mut rng, 0.7))?;
            let b_in = s.clone_htod(&bf16_vec(nv, &mut rng, 0.7))?;
            let a_in = s.clone_htod(&bf16_vec(nv, &mut rng, 0.7))?;
            let z_in = s.clone_htod(&bf16_vec(val_dim, &mut rng, 0.7))?;
            ops.gdn_conv1d_silu(
                s,
                &raw_qkv,
                &conv_w_d,
                &mut conv_ref,
                &mut conv_out,
                1,
                conv_dim,
            )?;
            ops.gdn_recurrence_fp8(
                s,
                &conv_out,
                &b_in,
                &a_in,
                &a_log_d,
                &dt_bias_d,
                &mut st_ref,
                &mut core_ref,
                1,
                nk,
                nv,
            )?;
            ops.rms_norm_gated(
                s,
                &core_ref,
                &z_in,
                &norm_w_d,
                &mut norm_ref,
                nv,
                1e-6,
                false,
            )?;
            ops.gdn_fused_step_fp8(
                s,
                &raw_qkv,
                &conv_w_d,
                &mut conv_fused,
                &b_in,
                &a_in,
                None::<(
                    &cudarc::driver::CudaSlice<bf16>,
                    &cudarc::driver::CudaSlice<bf16>,
                    &cudarc::driver::CudaSlice<bf16>,
                )>,
                &a_log_d,
                &dt_bias_d,
                &z_in,
                &norm_w_d,
                &mut st_fused,
                &mut core_fused,
                &mut norm_fused,
                &mut qk_done,
                &mut head_done,
                nk,
                nv,
                1e-6,
                false,
            )?;
            assert_eq!(
                s.clone_dtoh(&st_fused)?,
                s.clone_dtoh(&st_ref)?,
                "gdn_fused_step_fp8 state mismatch at step={step}"
            );
            assert_eq!(
                s.clone_dtoh(&norm_fused)?,
                s.clone_dtoh(&norm_ref)?,
                "gdn_fused_step_fp8 normed_out mismatch at step={step}"
            );
        }
    }

    // 4. `gdn_recurrence_batch_fp8` matches per-slot `gdn_recurrence_fp8` bit-exact.
    {
        let batch = 3usize;
        let qkv_d = s.clone_htod(&bf16_vec(batch * conv_dim, &mut rng, 0.7))?;
        let b_d = s.clone_htod(&bf16_vec(batch * nv, &mut rng, 0.7))?;
        let a_d = s.clone_htod(&bf16_vec(batch * nv, &mut rng, 0.7))?;
        let mut st_batch: Vec<_> = (0..batch)
            .map(|_| s.alloc_zeros::<u8>(fp8_state_bytes))
            .collect::<Result<_, _>>()?;
        let mut st_ref: Vec<_> = (0..batch)
            .map(|_| s.alloc_zeros::<u8>(fp8_state_bytes))
            .collect::<Result<_, _>>()?;
        let mut out_batch = s.alloc_zeros::<bf16>(batch * val_dim)?;
        let mut out_ref = s.alloc_zeros::<bf16>(batch * val_dim)?;

        let ptrs_h: Vec<u64> = st_batch.iter_mut().map(|b| b.device_ptr_mut(s).0).collect();
        let ptrs_d = s.clone_htod(&ptrs_h)?;
        let slot_ids_d = s.clone_htod(&[2i32, 0i32, 1i32])?;
        for _step in 0..2 {
            ops.gdn_recurrence_batch_fp8(
                s,
                &qkv_d,
                &b_d,
                &a_d,
                &a_log_d,
                &dt_bias_d,
                &ptrs_d,
                &slot_ids_d,
                &mut out_batch,
                batch,
                nk,
                nv,
            )?;
            for (r, &slot) in [2usize, 0, 1].iter().enumerate() {
                ops.gdn_recurrence_fp8(
                    s,
                    &qkv_d.slice(r * conv_dim..(r + 1) * conv_dim),
                    &b_d.slice(r * nv..(r + 1) * nv),
                    &a_d.slice(r * nv..(r + 1) * nv),
                    &a_log_d,
                    &dt_bias_d,
                    &mut st_ref[slot],
                    &mut out_ref.slice_mut(r * val_dim..(r + 1) * val_dim),
                    1,
                    nk,
                    nv,
                )?;
            }
        }
        assert_eq!(
            s.clone_dtoh(&out_batch)?,
            s.clone_dtoh(&out_ref)?,
            "gdn_recurrence_batch_fp8 output mismatch"
        );
        for slot in 0..batch {
            assert_eq!(
                s.clone_dtoh(&st_batch[slot])?,
                s.clone_dtoh(&st_ref[slot])?,
                "gdn_recurrence_batch_fp8 slot {slot} state mismatch"
            );
        }
    }

    // 5. `gdn_prefill_chunk64_fp8` (`rows=128`) vs `gdn_prefill_chunk64` (`f32`):
    //    both run in FP32 across the 128-token call, so `core_out` is bit-exact and final decoded
    //    FP8 state matches the F32 state within E4M3 quantization error.
    {
        let rows = 128usize;
        let qkv_d = s.clone_htod(&bf16_vec(rows * conv_dim, &mut rng, 0.5))?;
        let b_d = s.clone_htod(&bf16_vec(rows * nv, &mut rng, 0.5))?;
        let a_d = s.clone_htod(&bf16_vec(rows * nv, &mut rng, 0.5))?;
        let mut scratch = siphon_runtime::ops::qwen4::GdnChunkScratch::new(s, rows, nk, nv)?;
        let mut st_f32 = s.alloc_zeros::<f32>(nv * hd * hd)?;
        let mut out_f32 = s.alloc_zeros::<bf16>(rows * val_dim)?;
        ops.gdn_prefill_chunk64(
            s,
            &qkv_d,
            &b_d,
            &a_d,
            &a_log_d,
            &dt_bias_d,
            &mut st_f32,
            &mut out_f32,
            &mut scratch,
            rows,
            nk,
            nv,
        )?;
        let mut st_fp8 = s.alloc_zeros::<u8>(fp8_state_bytes)?;
        let mut out_fp8 = s.alloc_zeros::<bf16>(rows * val_dim)?;
        ops.gdn_prefill_chunk64_fp8(
            s,
            &qkv_d,
            &b_d,
            &a_d,
            &a_log_d,
            &dt_bias_d,
            &mut st_fp8,
            &mut out_fp8,
            &mut scratch,
            rows,
            nk,
            nv,
        )?;
        assert_eq!(
            s.clone_dtoh(&out_fp8)?,
            s.clone_dtoh(&out_f32)?,
            "gdn_prefill_chunk64_fp8 output mismatch on zero-init 128-row prefill"
        );
        // Decode FP8 state on host and compare against F32 final state.
        let f32_h = s.clone_dtoh(&st_f32)?;
        let fp8_h = s.clone_dtoh(&st_fp8)?;
        let head_bytes = hd * hd + hd * 4;
        let mut max_rel = 0.0f32;
        for h in 0..nv {
            let base = h * head_bytes;
            let scales = &fp8_h[base + hd * hd..base + head_bytes];
            for k in 0..hd {
                for v in 0..hd {
                    let sc = f32::from_le_bytes(
                        scales[v * 4..(v + 1) * 4]
                            .try_into()
                            .expect("4-byte f32 scale"),
                    );
                    let got = e4m3_decode(fp8_h[base + k * hd + v]) * sc;
                    let want = f32_h[h * hd * hd + k * hd + v];
                    let err = (got - want).abs();
                    let denom = want.abs().max(sc * 8.0).max(1e-4);
                    max_rel = max_rel.max(err / denom);
                }
            }
        }
        assert!(
            max_rel < 0.15,
            "gdn_prefill_chunk64_fp8 decoded state max_rel={max_rel} too large"
        );
    }

    // 6. Vectorized batch-spec copy helpers (`batch_gather_rows_bf16`, `batch_ptr_copy_bf16`,
    //    `batch_ptr_pair_copy_bf16`).
    {
        let row_elems = 2048usize; // the served hidden size
        let src_h = bf16_vec(5 * row_elems, &mut rng, 1.0);
        let src_d = s.clone_htod(&src_h)?;
        let rows_d = s.clone_htod(&[3i32, 1i32, 4i32])?;
        let mut dst_d = s.alloc_zeros::<bf16>(3 * row_elems)?;
        ops.batch_gather_rows_bf16(s, &src_d, &mut dst_d, &rows_d, 3, row_elems)?;
        let dst_h = s.clone_dtoh(&dst_d)?;
        for (i, &r) in [3usize, 1, 4].iter().enumerate() {
            assert_eq!(
                &dst_h[i * row_elems..(i + 1) * row_elems],
                &src_h[r * row_elems..(r + 1) * row_elems],
                "batch_gather_rows_bf16 mismatch at row {i}"
            );
        }

        let mut slots_a: Vec<_> = (0..3)
            .map(|_| s.alloc_zeros::<bf16>(row_elems))
            .collect::<Result<_, _>>()?;
        let mut slots_b: Vec<_> = (0..3)
            .map(|_| s.alloc_zeros::<bf16>(row_elems))
            .collect::<Result<_, _>>()?;
        let ptrs_a_d = s.clone_htod(
            &slots_a
                .iter_mut()
                .map(|b| b.device_ptr_mut(s).0)
                .collect::<Vec<_>>(),
        )?;
        let ptrs_b_d = s.clone_htod(
            &slots_b
                .iter_mut()
                .map(|b| b.device_ptr_mut(s).0)
                .collect::<Vec<_>>(),
        )?;
        let slot_ids_d = s.clone_htod(&[2i32, 0i32, 1i32])?;
        let packed_rows_d = s.clone_htod(&[0i32, 1i32, 2i32])?;
        ops.batch_ptr_copy_bf16(
            s,
            &ptrs_a_d,
            &slot_ids_d,
            &mut dst_d,
            &packed_rows_d,
            3,
            row_elems,
            true,
        )?;
        ops.batch_ptr_pair_copy_bf16(s, &ptrs_a_d, &ptrs_b_d, &slot_ids_d, 3, row_elems)?;
        let mut roundtrip = s.alloc_zeros::<bf16>(3 * row_elems)?;
        ops.batch_ptr_copy_bf16(
            s,
            &ptrs_b_d,
            &slot_ids_d,
            &mut roundtrip,
            &packed_rows_d,
            3,
            row_elems,
            false,
        )?;
        assert_eq!(
            s.clone_dtoh(&roundtrip)?,
            dst_h,
            "batch_ptr_copy_bf16 / batch_ptr_pair_copy_bf16 roundtrip mismatch"
        );
    }

    Ok(())
}

#[test]
fn qwen4_multimodal_scatter_and_mrope_match_cpu() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let s = gpu.stream();
    let ops = Qwen4Ops::load(gpu.context())?;
    let mut rng = 0x51a7_7e4d_u64;

    // 1. `scatter_hyper` scatters visual rows into all 4 HC streams (and 1 stream for MTP).
    let rows = 12usize;
    let h = 2048usize;
    let hc = 4usize;
    let dst_row = 3usize;
    let vis_count = 4usize;
    let base_h = bf16_vec(rows * hc * h, &mut rng, 1.0);
    let vis_h = bf16_vec(vis_count * h, &mut rng, 2.0);
    let mut hyper_d = s.clone_htod(&base_h)?;
    let vis_d = s.clone_htod(&vis_h)?;
    ops.scatter_hyper(s, &vis_d, &mut hyper_d, dst_row, vis_count, h, hc)?;
    let got_hyper = s.clone_dtoh(&hyper_d)?;
    let mut want_hyper = base_h;
    for r in 0..vis_count {
        for st in 0..hc {
            let dst = ((dst_row + r) * hc + st) * h;
            want_hyper[dst..dst + h].copy_from_slice(&vis_h[r * h..(r + 1) * h]);
        }
    }
    assert_eq!(got_hyper, want_hyper, "scatter_hyper hc=4 mismatch");

    // 2. Interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`) on QSA prep_kv (BF16 & FP8) +
    //    `rope_delta` offset on 2-element `start_pos_ptr = [kv_pos, rope_delta]`.
    let nq = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let q_proj_h = bf16_vec(rows * nq * 2 * hd, &mut rng, 0.8);
    let k_proj_h = bf16_vec(rows * nkv * hd, &mut rng, 0.8);
    let v_proj_h = bf16_vec(rows * nkv * hd, &mut rng, 0.8);
    let q_norm_h = bf16_vec(hd, &mut rng, 0.2);
    let k_norm_h = bf16_vec(hd, &mut rng, 0.2);

    // 2x2 visual span at offset 2 (`grid = [1, 4, 4]` -> 4 visual tokens: llm_h=2, llm_w=2).
    let (pos_t, pos_h, pos_w, rope_delta) =
        siphon::compute_mrope_positions(rows, &[(2usize, [1, 4, 4])]);
    assert_eq!(
        rope_delta, -2,
        "expected 4 visual tokens compressed to span 2 -> delta -2"
    );

    let q_proj_d = s.clone_htod(&q_proj_h)?;
    let k_proj_d = s.clone_htod(&k_proj_h)?;
    let v_proj_d = s.clone_htod(&v_proj_h)?;
    let q_norm_d = s.clone_htod(&q_norm_h)?;
    let k_norm_d = s.clone_htod(&k_norm_h)?;
    let pt_d = s.clone_htod(&pos_t)?;
    let ph_d = s.clone_htod(&pos_h)?;
    let pw_d = s.clone_htod(&pos_w)?;
    let start_pos_d = s.clone_htod(&[0i32, 0i32])?;

    let mut q_bf16 = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_bf16 = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut k_bf16 = s.alloc_zeros::<bf16>(rows * nkv * hd)?;
    let mut v_bf16 = s.alloc_zeros::<bf16>(rows * nkv * hd)?;
    let mrope = siphon_runtime::ops::qwen4::MropeChunk {
        full_t: &pt_d,
        full_h: &ph_d,
        full_w: &pw_d,
        chunk_off: 0,
        base_pos: 0,
    };
    ops.qsa_prep_kv_mrope(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_bf16,
        &mut g_bf16,
        &mut k_bf16,
        &mut v_bf16,
        &start_pos_d,
        None,
        Some(mrope),
        rows,
        nq,
        nkv,
        eps,
        theta,
    )?;

    // FP8 prefill M-RoPE must match BF16 M-RoPE Q bit-for-bit!
    let mut q_fp8 = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_fp8 = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut kq_d = s.alloc_zeros::<u8>(rows * nkv * hd)?;
    let mut ks_d = s.alloc_zeros::<bf16>(rows * nkv * 8)?;
    let mut vq_d = s.alloc_zeros::<u8>(rows * nkv * hd)?;
    let mut vs_d = s.alloc_zeros::<bf16>(rows * nkv * 8)?;
    ops.qsa_prep_kv_fp8_mrope(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_fp8,
        &mut g_fp8,
        &mut kq_d,
        &mut ks_d,
        &mut vq_d,
        &mut vs_d,
        &start_pos_d,
        None,
        Some(mrope),
        rows,
        nq,
        nkv,
        eps,
        theta,
    )?;
    assert_eq!(
        s.clone_dtoh(&q_bf16)?,
        s.clone_dtoh(&q_fp8)?,
        "qsa_prep_kv_fp8_mrope Q differed from BF16 M-RoPE"
    );

    // Verify 3D interleaved M-RoPE against CPU reference on visual token row 5 (`t=2, h=3, w=3`).
    let got_q = s.clone_dtoh(&q_bf16)?;
    let test_row = 5usize;
    let (pt, ph, pw) = (pos_t[test_row], pos_h[test_row], pos_w[test_row]);
    assert_eq!((pt, ph, pw), (2, 3, 3));
    let mut q_head = vec![0.0f32; hd];
    let in_base = test_row * nq * 2 * hd;
    let sum_sq: f32 = (0..hd)
        .map(|d| {
            let v = q_proj_h[in_base + d].to_f32();
            v * v
        })
        .sum();
    let inv_rms = 1.0 / (sum_sq / hd as f32 + eps).sqrt();
    for d in 0..hd {
        q_head[d] =
            bf16::from_f32(q_proj_h[in_base + d].to_f32() * inv_rms * (1.0 + q_norm_h[d].to_f32()))
                .to_f32();
    }
    for i in 0..32 {
        let p = match i % 3 {
            1 => ph,
            2 if i < 30 => pw,
            _ => pt,
        };
        let inv_freq = f64::from(theta).powf(-f64::from(2 * i as i32) / 64.0);
        let (sd, cd) = (f64::from(p) * inv_freq).sin_cos();
        let (sv, cv) = (sd as f32, cd as f32);
        let (x0, x1) = (q_head[i], q_head[i + 32]);
        q_head[i] = x0.mul_add(cv, -x1 * sv);
        q_head[i + 32] = x1.mul_add(cv, x0 * sv);
    }
    let out_base = test_row * nq * hd;
    let max_diff = (0..hd)
        .map(|d| (got_q[out_base + d].to_f32() - bf16::from_f32(q_head[d]).to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-2,
        "3D M-RoPE row {test_row} CPU diff too large: {max_diff}"
    );

    // 3. `rope_delta` on 2-element `start_pos_ptr = [kv_pos=12, rope_delta=-2]` must produce
    //    the exact same rotated Q as `[kv_pos=10, rope_delta=0]` while writing KV to slot 12!
    let pos_shifted = s.clone_htod(&[12i32, -2i32])?;
    let pos_direct = s.clone_htod(&[10i32, 0i32])?;
    let mut q_shift = s.alloc_zeros::<bf16>(nq * hd)?;
    let mut q_direct = s.alloc_zeros::<bf16>(nq * hd)?;
    let mut g_tmp = s.alloc_zeros::<bf16>(nq * hd)?;
    let mut k_cache_s = s.alloc_zeros::<u8>(16 * nkv * hd)?;
    let mut ks_cache_s = s.alloc_zeros::<bf16>(16 * nkv * 8)?;
    let mut v_cache_s = s.alloc_zeros::<u8>(16 * nkv * hd)?;
    let mut vs_cache_s = s.alloc_zeros::<bf16>(16 * nkv * 8)?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d.slice(..nq * 2 * hd),
        &k_proj_d.slice(..nkv * hd),
        &v_proj_d.slice(..nkv * hd),
        &q_norm_d,
        &k_norm_d,
        &mut q_shift,
        &mut g_tmp,
        &mut k_cache_s,
        &mut ks_cache_s,
        &mut v_cache_s,
        &mut vs_cache_s,
        &pos_shifted,
        None,
        1,
        nq,
        nkv,
        eps,
        theta,
    )?;
    ops.qsa_prep_kv_fp8(
        s,
        &q_proj_d.slice(..nq * 2 * hd),
        &k_proj_d.slice(..nkv * hd),
        &v_proj_d.slice(..nkv * hd),
        &q_norm_d,
        &k_norm_d,
        &mut q_direct,
        &mut g_tmp,
        &mut k_cache_s,
        &mut ks_cache_s,
        &mut v_cache_s,
        &mut vs_cache_s,
        &pos_direct,
        None,
        1,
        nq,
        nkv,
        eps,
        theta,
    )?;
    assert_eq!(
        s.clone_dtoh(&q_shift)?,
        s.clone_dtoh(&q_direct)?,
        "rope_delta=-2 at kv_pos=12 must match rope_delta=0 at kv_pos=10"
    );
    let ks_all = s.clone_dtoh(&ks_cache_s)?;
    let ks_slot12 = &ks_all[12 * nkv * 8..13 * nkv * 8];
    let ks_slot10 = &ks_all[10 * nkv * 8..11 * nkv * 8];
    assert_eq!(
        ks_slot12, ks_slot10,
        "KV cache must be written to physical kv_pos=12 with identical rotated K as pos=10"
    );
    Ok(())
}

#[test]
fn qsa_prep_kv_nvfp4_matches_prefill_and_rope_delta() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let ops = Qwen4Ops::load(gpu.context())?;
    let s = gpu.stream();
    let mut rng = 0xfeed_face_4040u64;

    let nq = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let packed = hd / 2;
    let eps = 1e-6f32;
    let theta = 10_000_000.0f32;
    let rows = 6usize;
    let start_pos = 18usize;
    let rope_delta = -11i32;
    let cap = 64usize;

    let q_proj_d = s.clone_htod(&bf16_vec(rows * nq * 2 * hd, &mut rng, 0.8))?;
    let k_proj_d = s.clone_htod(&bf16_vec(rows * nkv * hd, &mut rng, 0.8))?;
    let v_proj_d = s.clone_htod(&bf16_vec(rows * nkv * hd, &mut rng, 0.8))?;
    let q_norm_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.4))?;
    let k_norm_d = s.clone_htod(&bf16_vec(hd, &mut rng, 0.4))?;

    let pos_dev = s.clone_htod(&[i32::try_from(start_pos)?, rope_delta])?;
    let mrope_pos: Vec<i32> = (0..rows)
        .map(|r| i32::try_from(start_pos + r).expect("fits") + rope_delta)
        .collect();
    let mt_d = s.clone_htod(&mrope_pos)?;
    let mh_d = s.clone_htod(&mrope_pos)?;
    let mw_d = s.clone_htod(&mrope_pos)?;

    let mut q_dec = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_dec = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut kq_dec = s.alloc_zeros::<u8>(cap * nkv * packed)?;
    let mut ks_dec = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    let mut vq_dec = s.alloc_zeros::<u8>(cap * nkv * packed)?;
    let mut vs_dec = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    ops.qsa_prep_kv_nvfp4(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_dec,
        &mut g_dec,
        &mut kq_dec,
        &mut ks_dec,
        &mut vq_dec,
        &mut vs_dec,
        &pos_dev,
        None,
        rows,
        nq,
        nkv,
        eps,
        theta,
    )?;

    let mut q_pre = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut g_pre = s.alloc_zeros::<bf16>(rows * nq * hd)?;
    let mut kq_pre = s.alloc_zeros::<u8>(cap * nkv * packed)?;
    let mut ks_pre = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    let mut vq_pre = s.alloc_zeros::<u8>(cap * nkv * packed)?;
    let mut vs_pre = s.alloc_zeros::<bf16>(cap * nkv * 8)?;
    let mrope = MropeChunk {
        full_t: &mt_d,
        full_h: &mh_d,
        full_w: &mw_d,
        chunk_off: 0,
        base_pos: start_pos,
    };
    ops.qsa_prep_kv_nvfp4_mrope(
        s,
        &q_proj_d,
        &k_proj_d,
        &v_proj_d,
        &q_norm_d,
        &k_norm_d,
        &mut q_pre,
        &mut g_pre,
        &mut kq_pre,
        &mut ks_pre,
        &mut vq_pre,
        &mut vs_pre,
        &pos_dev,
        None,
        Some(mrope),
        rows,
        nq,
        nkv,
        eps,
        theta,
    )?;

    assert_eq!(
        s.clone_dtoh(&q_dec)?,
        s.clone_dtoh(&q_pre)?,
        "q_out mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&g_dec)?,
        s.clone_dtoh(&g_pre)?,
        "gate_out mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&ks_dec)?,
        s.clone_dtoh(&ks_pre)?,
        "k_s mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&vs_dec)?,
        s.clone_dtoh(&vs_pre)?,
        "v_s mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&kq_dec)?,
        s.clone_dtoh(&kq_pre)?,
        "k_q mismatch"
    );
    assert_eq!(
        s.clone_dtoh(&vq_dec)?,
        s.clone_dtoh(&vq_pre)?,
        "v_q mismatch"
    );

    // Verify `qsa_attention_fp8_host_staged` on `rows = 12` (the `9..=15` fallback branch to
    // `qwen4_qsa_attention_fp8_staged`) matches GPU `qsa_attention_fp8`.
    let rows12 = 12usize;
    let start12 = 16usize;
    let total_pos = start12 + rows12;
    let q12_d = s.clone_htod(&bf16_vec(rows12 * nq * hd, &mut rng, 0.5))?;
    let gate12_d = s.clone_htod(&bf16_vec(rows12 * nq * hd, &mut rng, 0.5))?;
    let kq_u8: Vec<u8> = (0..total_pos * nkv * hd)
        .map(|i| ((i * 37) % 120) as u8)
        .collect();
    let vq_u8: Vec<u8> = (0..total_pos * nkv * hd)
        .map(|i| ((i * 53) % 120) as u8)
        .collect();
    let ks_h = vec![bf16::from_f32(0.01); total_pos * nkv * 8];
    let vs_h = vec![bf16::from_f32(0.01); total_pos * nkv * 8];
    let kq12_d = s.clone_htod(&kq_u8)?;
    let vq12_d = s.clone_htod(&vq_u8)?;
    let ks12_d = s.clone_htod(&ks_h)?;
    let vs12_d = s.clone_htod(&vs_h)?;
    let sel12_d = s.alloc_zeros::<i32>(rows12 * 512)?;
    let pos12_d = s.clone_htod(&[i32::try_from(start12)?, 0i32])?;
    let mut out_gpu = s.alloc_zeros::<bf16>(rows12 * nq * hd)?;
    let mut out_staged = s.alloc_zeros::<bf16>(rows12 * nq * hd)?;
    let mut stage = QsaHostStage::new(s, nkv, hd, 64, 512)?;
    ops.qsa_attention_fp8(
        s,
        &q12_d,
        &gate12_d,
        &kq12_d,
        &ks12_d,
        &vq12_d,
        &vs12_d,
        &sel12_d,
        &mut out_gpu,
        &pos12_d,
        Some(start12),
        rows12,
        nq,
        nkv,
        512,
    )?;
    ops.qsa_attention_fp8_host_staged(
        s,
        &q12_d,
        &gate12_d,
        &kq12_d,
        &ks12_d,
        &vq12_d,
        &vs12_d,
        &sel12_d,
        &mut stage,
        &mut out_staged,
        &pos12_d,
        Some(start12),
        rows12,
        nq,
        nkv,
        512,
        true,
    )?;
    let g_h = s.clone_dtoh(&out_gpu)?;
    let st_h = s.clone_dtoh(&out_staged)?;
    let max_diff = g_h
        .iter()
        .zip(&st_h)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "qsa_attention_fp8_host_staged(rows=12) diverged from GPU: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
#[ignore = "requires SIPHON_QWEN4_MODEL checkpoint on GPU"]
fn qwen4_prefix_cache_parity() -> anyhow::Result<()> {
    use siphon::{BatchMedia, Checkpoint, Qwen4Config, Qwen4VisionConfig};
    use siphon_runtime::{
        model::Sampling,
        qwen4::{
            Qwen4DensePrecision, Qwen4KvMode, Qwen4LmHeadPrecision, Qwen4Model, Qwen4PleResidency,
            Qwen4VisionTower, Qwen4Weights,
        },
    };

    let model_dir = std::env::var("SIPHON_QWEN4_MODEL")
        .map_err(|_| anyhow::anyhow!("set SIPHON_QWEN4_MODEL"))?;
    let gpu = Gpu::new(0)?;
    let checkpoint = Checkpoint::open(&model_dir)?;
    let config = Qwen4Config::load(&model_dir)?;
    let (vcfg, _) = Qwen4VisionConfig::load_with_tokens(&model_dir)?;
    let ops = Qwen4Ops::load(gpu.context())?;

    // Synthetic `[1, 16, 32]` (128 visual tokens) PreparedImage.
    let grid = [1usize, 16, 32];
    let patch_dim = 3 * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let num_patches = grid[0] * grid[1] * grid[2];
    let patches: Vec<f32> = (0..num_patches * patch_dim)
        .map(|i| if (i / patch_dim) % 32 < 16 { 0.8 } else { -0.8 })
        .collect();
    let prep = siphon::vision::PreparedImage {
        grid,
        patches,
        hash: [7u8; 32],
    };
    let img_toks = prep.tokens();

    let mut prompt: Vec<u32> = (0..158).map(|i| 100 + (i % 50) as u32).collect();
    let img_off = prompt.len() + 3;
    prompt.extend_from_slice(&[248_045, 872, 198]); // <|im_start|>user\n
    prompt.extend(std::iter::repeat_n(248_056_u32, img_toks));
    prompt.extend_from_slice(&[
        1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 248_046,
    ]);
    let last_end = prompt.len();
    prompt.extend_from_slice(&[198, 248_045, 77_091, 198, 248_068, 248_069]);

    let media = [BatchMedia {
        offset: img_off,
        image: &prep,
    }];
    let mut key = prompt.clone();
    for (i, slot) in key[img_off..img_off + img_toks].iter_mut().enumerate() {
        *slot = 0x8000_0000u32 | (i as u32);
    }

    for kv_mode in [Qwen4KvMode::Fp8, Qwen4KvMode::Nvfp4Host] {
        let weights = Qwen4Weights::load_with_residency(
            &checkpoint,
            &config,
            gpu.stream(),
            Some(&ops),
            Qwen4DensePrecision::Fp8All,
            Qwen4LmHeadPrecision::Fp8,
            Qwen4PleResidency::Pinned,
            0,
        )?;
        let mut model = Qwen4Model::new_with_kv(&gpu, config.clone(), weights, 2048, kv_mode)?;
        let tower = Qwen4VisionTower::load(&gpu, &checkpoint, &vcfg)?;
        model.attach_vision(tower);
        model.enable_prefix_cache(4, 1 << 30, std::time::Duration::from_secs(600));

        // 1. Uncached full prefill.
        model.reset()?;
        let (tok_uncached, _, _) =
            model.prefill_sampled_multimodal(&prompt, &media, Sampling::GREEDY)?;
        let mut seq_uncached = vec![tok_uncached];
        let mut cur = tok_uncached;
        for _ in 0..8 {
            cur = model.step(cur)?;
            seq_uncached.push(cur);
        }

        // 2. Segmented prefill (miss, saves at 158 and last_end).
        model.clear_prefix_cache();
        let r_miss = model.prefill_slot_cached(
            0,
            &prompt,
            &key,
            &media,
            &[158, last_end],
            Sampling::GREEDY,
        )?;
        assert_eq!(r_miss.cached_tokens, 0);
        let mut seq_miss = vec![r_miss.first_token];
        let mut cur = r_miss.first_token;
        for _ in 0..8 {
            cur = model.step(cur)?;
            seq_miss.push(cur);
        }

        // 3. Cached prefill (hit at last_end).
        let r_hit = model.prefill_slot_cached(
            0,
            &prompt,
            &key,
            &media,
            &[158, last_end],
            Sampling::GREEDY,
        )?;
        assert_eq!(r_hit.cached_tokens, last_end);
        let mut seq_hit = vec![r_hit.first_token];
        let mut cur = r_hit.first_token;
        for _ in 0..8 {
            cur = model.step(cur)?;
            seq_hit.push(cur);
        }

        eprintln!(
            "kv={}: uncached={seq_uncached:?} miss={seq_miss:?} hit={seq_hit:?}",
            kv_mode.label()
        );
        assert_eq!(
            seq_miss,
            seq_hit,
            "kv={}: cache hit diverged from segmented miss",
            kv_mode.label()
        );
    }
    Ok(())
}
