//! Pure CPU-only end-to-end Q4 decode benchmark (`B=1`) across ARM64 NEON and x86_64 AVX-512/AVX2.
//!
//! Measures:
//! 1. Cold rotating multi-core `gemv_q4_f32` DRAM bandwidth (`> 256 MiB` rotating buffer > L3/SLC)
//!    plus L3-warm single-matrix comparison.
//! 2. Full synthetic layer-by-layer Q4 decode forward steps (all linear projections + RMSNorm +
//!    SwiGLU + residual adds + MoE top-8 routing + LM head) with full-size cold layer weights:
//!    - **Qwen3-4B Q4** (`36` layers, `H=2560, I=9728, Q=4096, KV=1024, V=151936`)
//!    - **Llama-3-8B Q4** (`32` layers, `H=4096, I=14336, Q=4096, KV=1024, V=128256`)
//!    - **Qwen4-35B-A3B Q4** active decode (`40` layers: `30 GDN + 10 FullAttn`,
//!      `H=2048, I=512, E=256, K=8` + shared expert `I=512` + `lm_head V=248320`)

use std::{hint::black_box, time::Instant};

use half::f16;
use rayon::prelude::*;
use siphon_cpu::{
    CpuIsa, Q4_BLOCK_BYTES, Q4_BLOCK_SIZE, Q4Block, fused_gate_up_silu_q4_f32, gemv_q4_f32,
    simd::{
        add_f32, fused_gate_up_silu_q4_f32_single_thread, gemv_q4_f32_single_thread, rmsnorm_f32,
    },
};

/// Fast deterministic packed Q4 matrix generator (`out_features x in_features`).
///
/// Populates realistic small scales and split-half nibbles directly in parallel so gigabyte-scale
/// full-model weight footprints allocate in a fraction of a second with zero L3 cache aliasing.
fn make_q4_matrix(out_features: usize, in_features: usize, seed: u64) -> Vec<Q4Block> {
    assert!(in_features.is_multiple_of(Q4_BLOCK_SIZE));
    let total_blocks = out_features * (in_features / Q4_BLOCK_SIZE);
    let scale_bits = f16::from_f32(0.015).to_bits();
    let mut blocks = vec![
        Q4Block {
            scale_bits,
            qs: [0x88; 16],
        };
        total_blocks
    ];
    blocks
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut s = seed.wrapping_add((ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for blk in chunk {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let b0 = s.to_le_bytes();
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let b1 = s.to_le_bytes();
                blk.qs[..8].copy_from_slice(&b0);
                blk.qs[8..].copy_from_slice(&b1);
            }
        });
    blocks
}

fn q4_matrix_bytes(out_features: usize, in_features: usize) -> usize {
    out_features * (in_features / Q4_BLOCK_SIZE) * Q4_BLOCK_BYTES
}

struct DenseLayerQ4 {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: Vec<Q4Block>,
    out_proj: Vec<Q4Block>,
    gate: Vec<Q4Block>,
    up: Vec<Q4Block>,
    down: Vec<Q4Block>,
}

struct DenseModelSpec {
    name: &'static str,
    num_layers: usize,
    hidden: usize,
    inter: usize,
    q_dim: usize,
    kv_dim: usize,
    vocab: usize,
}

fn bench_dense_model(spec: &DenseModelSpec, warmup: usize, steps: usize) {
    let qkv_dim = spec.q_dim + 2 * spec.kv_dim;
    let t_alloc = Instant::now();
    let layers: Vec<DenseLayerQ4> = (0..spec.num_layers)
        .map(|l| {
            let base = (l as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
            DenseLayerQ4 {
                norm1: vec![1.0_f32; spec.hidden],
                norm2: vec![1.0_f32; spec.hidden],
                qkv: make_q4_matrix(qkv_dim, spec.hidden, base ^ 0x1),
                out_proj: make_q4_matrix(spec.hidden, spec.q_dim, base ^ 0x2),
                gate: make_q4_matrix(spec.inter, spec.hidden, base ^ 0x3),
                up: make_q4_matrix(spec.inter, spec.hidden, base ^ 0x4),
                down: make_q4_matrix(spec.hidden, spec.inter, base ^ 0x5),
            }
        })
        .collect();
    let final_norm_w = vec![1.0_f32; spec.hidden];
    let lm_head_w = make_q4_matrix(spec.vocab, spec.hidden, 0xCAFE_BABE_1234_5678);
    let alloc_s = t_alloc.elapsed().as_secs_f64();

    let per_layer_bytes = q4_matrix_bytes(qkv_dim, spec.hidden)
        + q4_matrix_bytes(spec.hidden, spec.q_dim)
        + q4_matrix_bytes(spec.inter, spec.hidden) * 2
        + q4_matrix_bytes(spec.hidden, spec.inter);
    let lm_head_bytes = q4_matrix_bytes(spec.vocab, spec.hidden);
    let active_bytes = spec.num_layers * per_layer_bytes + lm_head_bytes;
    let active_gb = active_bytes as f64 / 1e9;

    let mut hidden_state: Vec<f32> = (0..spec.hidden)
        .map(|i| ((i as f32) * 0.017).sin() * 0.25)
        .collect();
    let mut norm_buf = vec![0.0_f32; spec.hidden];
    let mut qkv_buf = vec![0.0_f32; qkv_dim];
    let mut attn_out = vec![0.0_f32; spec.hidden];
    let mut ffn_mid = vec![0.0_f32; spec.inter];
    let mut ffn_out = vec![0.0_f32; spec.hidden];
    let mut next_hidden = vec![0.0_f32; spec.hidden];
    let mut logits = vec![0.0_f32; spec.vocab];

    let mut run_step = || {
        for layer in &layers {
            rmsnorm_f32(&hidden_state, &layer.norm1, &mut norm_buf, 1, 1e-6, false);
            gemv_q4_f32(&norm_buf, &layer.qkv, &mut qkv_buf, spec.hidden, qkv_dim);
            // B=1 decode attention output projection (using Q slice as post-SDPA proxy).
            gemv_q4_f32(
                &qkv_buf[..spec.q_dim],
                &layer.out_proj,
                &mut attn_out,
                spec.q_dim,
                spec.hidden,
            );
            add_f32(&hidden_state, &attn_out, &mut next_hidden);

            rmsnorm_f32(&next_hidden, &layer.norm2, &mut norm_buf, 1, 1e-6, false);
            fused_gate_up_silu_q4_f32(
                &norm_buf,
                &layer.gate,
                &layer.up,
                &mut ffn_mid,
                spec.hidden,
                spec.inter,
            );
            gemv_q4_f32(&ffn_mid, &layer.down, &mut ffn_out, spec.inter, spec.hidden);
            add_f32(&next_hidden, &ffn_out, &mut hidden_state);
        }
        rmsnorm_f32(&hidden_state, &final_norm_w, &mut norm_buf, 1, 1e-6, false);
        gemv_q4_f32(&norm_buf, &lm_head_w, &mut logits, spec.hidden, spec.vocab);
        // Keep activations bounded across timed steps.
        let inv_n = 1.0 / (spec.hidden as f32).sqrt();
        for (i, h) in hidden_state.iter_mut().enumerate() {
            *h = (*h * inv_n).clamp(-1.0, 1.0) + (i as f32) * 1e-6;
        }
        black_box(logits[0]);
    };

    for _ in 0..warmup {
        run_step();
    }

    let t0 = Instant::now();
    for _ in 0..steps {
        run_step();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let ms_per_tok = (elapsed / steps as f64) * 1e3;
    let tok_per_s = steps as f64 / elapsed;
    let eff_gbs = active_gb / (elapsed / steps as f64);

    println!(
        "{:<22} | {:>6.2} tok/s | {:>7.2} ms/tok | {:>5.2} GB/tok | {:>6.1} GB/s  (alloc {:.2}s, {}L)",
        spec.name, tok_per_s, ms_per_tok, active_gb, eff_gbs, alloc_s, spec.num_layers
    );
}

enum Qwen4AttnQ4 {
    /// GDN linear attention: `in_proj_qkv` (2048 -> 8192), `in_proj_z` (2048 -> 4096),
    /// `out_proj` (4096 -> 2048).
    Gdn {
        in_proj_qkv: Vec<Q4Block>,
        in_proj_z: Vec<Q4Block>,
        out_proj: Vec<Q4Block>,
    },
    /// Full attention (QSA): `q_proj` (2048 -> 8192 Q+gate), `kv_proj` (2048 -> 1024),
    /// `o_proj` (4096 -> 2048).
    Full {
        q_proj: Vec<Q4Block>,
        kv_proj: Vec<Q4Block>,
        o_proj: Vec<Q4Block>,
    },
}

struct Qwen4ExpertQ4 {
    gate: Vec<Q4Block>,
    up: Vec<Q4Block>,
    down: Vec<Q4Block>,
}

struct Qwen4LayerQ4 {
    norm1_w: Vec<f32>,
    norm2_w: Vec<f32>,
    attn: Qwen4AttnQ4,
    router_w: Vec<Q4Block>,
    /// Bank of `expert_bank` distinct Q4 experts per layer (rotated by top-8 routing so every
    /// step reads cold DRAM expert weights without needing 18 GB just for unused synthetic experts).
    experts: Vec<Qwen4ExpertQ4>,
    shared: Qwen4ExpertQ4,
}

#[expect(
    clippy::too_many_lines,
    reason = "complete synthetic Qwen4-35B-A3B 40-layer active-expert Q4 decode benchmark"
)]
fn bench_qwen4_35b_a3b(warmup: usize, steps: usize) {
    const NUM_LAYERS: usize = 40;
    const HIDDEN: usize = 2048;
    const INTER: usize = 512;
    const NUM_EXPERTS: usize = 256;
    const TOP_K: usize = 8;
    const VOCAB: usize = 248_320;
    const GDN_QKV_DIM: usize = 8192;
    const GDN_Z_DIM: usize = 4096;
    const GDN_V_DIM: usize = 4096;
    const FULL_Q_DIM: usize = 8192; // Q (4096) + sigmoid output gate (4096)
    const FULL_KV_DIM: usize = 1024; // 2 KV heads * 256 head_dim * 2
    const FULL_O_IN: usize = 4096; // 16 heads * 256 head_dim
    // 16 distinct experts per layer x 40 layers = 640 experts (~1.13 GB of expert weights alone,
    // plus ~0.72 GB dense attn + ~0.29 GB lm_head = ~2.14 GB total footprint >> L3/SLC).
    const EXPERT_BANK: usize = 16;

    let t_alloc = Instant::now();
    let layers: Vec<Qwen4LayerQ4> = (0..NUM_LAYERS)
        .map(|l| {
            let base = (l as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
            let is_full = (l + 1).is_multiple_of(4);
            let attn = if is_full {
                Qwen4AttnQ4::Full {
                    q_proj: make_q4_matrix(FULL_Q_DIM, HIDDEN, base ^ 1),
                    kv_proj: make_q4_matrix(FULL_KV_DIM, HIDDEN, base ^ 2),
                    o_proj: make_q4_matrix(HIDDEN, FULL_O_IN, base ^ 3),
                }
            } else {
                Qwen4AttnQ4::Gdn {
                    in_proj_qkv: make_q4_matrix(GDN_QKV_DIM, HIDDEN, base ^ 1),
                    in_proj_z: make_q4_matrix(GDN_Z_DIM, HIDDEN, base ^ 2),
                    out_proj: make_q4_matrix(HIDDEN, GDN_V_DIM, base ^ 3),
                }
            };
            let experts = (0..EXPERT_BANK)
                .map(|e| {
                    let es = base ^ ((e as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    Qwen4ExpertQ4 {
                        gate: make_q4_matrix(INTER, HIDDEN, es ^ 0x0B),
                        up: make_q4_matrix(INTER, HIDDEN, es ^ 0x0C),
                        down: make_q4_matrix(HIDDEN, INTER, es ^ 0x0D),
                    }
                })
                .collect();
            let shared = Qwen4ExpertQ4 {
                gate: make_q4_matrix(INTER, HIDDEN, base ^ 0x15),
                up: make_q4_matrix(INTER, HIDDEN, base ^ 0x16),
                down: make_q4_matrix(HIDDEN, INTER, base ^ 0x17),
            };
            Qwen4LayerQ4 {
                norm1_w: vec![1.0_f32; HIDDEN],
                norm2_w: vec![1.0_f32; HIDDEN],
                attn,
                router_w: make_q4_matrix(NUM_EXPERTS, HIDDEN, base ^ 4),
                experts,
                shared,
            }
        })
        .collect();
    let final_norm_w = vec![1.0_f32; HIDDEN];
    let lm_head_w = make_q4_matrix(VOCAB, HIDDEN, 0xFACE_B00C_9876_5432);
    let alloc_s = t_alloc.elapsed().as_secs_f64();

    let gdn_attn_bytes = q4_matrix_bytes(GDN_QKV_DIM, HIDDEN)
        + q4_matrix_bytes(GDN_Z_DIM, HIDDEN)
        + q4_matrix_bytes(HIDDEN, GDN_V_DIM);
    let full_attn_bytes = q4_matrix_bytes(FULL_Q_DIM, HIDDEN)
        + q4_matrix_bytes(FULL_KV_DIM, HIDDEN)
        + q4_matrix_bytes(HIDDEN, FULL_O_IN);
    let single_expert_bytes = q4_matrix_bytes(INTER, HIDDEN) * 2 + q4_matrix_bytes(HIDDEN, INTER);
    let router_bytes = q4_matrix_bytes(NUM_EXPERTS, HIDDEN);
    let moe_active_layer_bytes = router_bytes + (TOP_K + 1) * single_expert_bytes;
    let lm_head_bytes = q4_matrix_bytes(VOCAB, HIDDEN);

    let active_bytes = 30 * gdn_attn_bytes
        + 10 * full_attn_bytes
        + NUM_LAYERS * moe_active_layer_bytes
        + lm_head_bytes;
    let active_gb = active_bytes as f64 / 1e9;

    let mut hidden_state: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i as f32) * 0.019).sin() * 0.25)
        .collect();
    let mut norm_buf = vec![0.0_f32; HIDDEN];
    let mut qkv_buf = vec![0.0_f32; GDN_QKV_DIM];
    let mut z_buf = vec![0.0_f32; GDN_Z_DIM];
    let mut kv_buf = vec![0.0_f32; FULL_KV_DIM];
    let mut attn_out = vec![0.0_f32; HIDDEN];
    let mut next_hidden = vec![0.0_f32; HIDDEN];
    let mut router_logits = vec![0.0_f32; NUM_EXPERTS];
    // 1 shared + TOP_K routed experts executed in 2 fused parallel passes per layer (matching
    // `cpu_moe_avx512.cpp`'s 2-barrier architecture: Gate+Up+SwiGLU then Down+WeightedCombine).
    let mut active_mids = vec![0.0_f32; (TOP_K + 1) * INTER];
    let mut moe_acc = vec![0.0_f32; HIDDEN];
    let mut logits = vec![0.0_f32; VOCAB];
    let mut step_idx = 0usize;

    let mut run_step = || {
        let bank_rot = (step_idx * TOP_K) % EXPERT_BANK;
        step_idx += 1;

        for layer in &layers {
            rmsnorm_f32(&hidden_state, &layer.norm1_w, &mut norm_buf, 1, 1e-6, false);
            match &layer.attn {
                Qwen4AttnQ4::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                } => {
                    gemv_q4_f32(&norm_buf, in_proj_qkv, &mut qkv_buf, HIDDEN, GDN_QKV_DIM);
                    gemv_q4_f32(&norm_buf, in_proj_z, &mut z_buf, HIDDEN, GDN_Z_DIM);
                    // Elementwise sigmoid gate on GDN value output before `out_proj`.
                    for (z, &v) in z_buf.iter_mut().zip(&qkv_buf[4096..8192]) {
                        *z = v / (1.0 + (-*z).exp());
                    }
                    gemv_q4_f32(&z_buf, out_proj, &mut attn_out, GDN_V_DIM, HIDDEN);
                }
                Qwen4AttnQ4::Full {
                    q_proj,
                    kv_proj,
                    o_proj,
                } => {
                    gemv_q4_f32(&norm_buf, q_proj, &mut qkv_buf, HIDDEN, FULL_Q_DIM);
                    gemv_q4_f32(&norm_buf, kv_proj, &mut kv_buf, HIDDEN, FULL_KV_DIM);
                    for (z, (&q, &g)) in z_buf
                        .iter_mut()
                        .zip(qkv_buf[..4096].iter().zip(&qkv_buf[4096..8192]))
                    {
                        *z = q / (1.0 + (-g).exp());
                    }
                    gemv_q4_f32(&z_buf, o_proj, &mut attn_out, FULL_O_IN, HIDDEN);
                }
            }
            add_f32(&hidden_state, &attn_out, &mut next_hidden);

            // MoE routing (256 experts -> softmax + top-8)
            rmsnorm_f32(&next_hidden, &layer.norm2_w, &mut norm_buf, 1, 1e-6, false);
            gemv_q4_f32(
                &norm_buf,
                &layer.router_w,
                &mut router_logits,
                HIDDEN,
                NUM_EXPERTS,
            );
            let max_l = router_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0_f32;
            let mut scored: [(usize, f32); NUM_EXPERTS] = [(0, 0.0); NUM_EXPERTS];
            for (idx, &v) in router_logits.iter().enumerate() {
                let e = (v - max_l).exp();
                sum_exp += e;
                scored[idx] = (idx, e);
            }
            scored.select_nth_unstable_by(TOP_K - 1, |a, b| b.1.total_cmp(&a.1));
            let top_sum: f32 = scored[..TOP_K]
                .iter()
                .map(|(_, p)| *p / sum_exp)
                .sum::<f32>()
                .max(1e-12);

            // Gather active expert slices (slot 0 = shared, slots 1..=TOP_K = routed).
            let mut active_experts: [(&Qwen4ExpertQ4, f32); TOP_K + 1] =
                [(&layer.shared, 1.0); TOP_K + 1];
            for (slot, &(eid, prob)) in scored[..TOP_K].iter().enumerate() {
                let rw = (prob / sum_exp) / top_sum;
                let expert = &layer.experts[(eid + bank_rot + slot) % EXPERT_BANK];
                active_experts[slot + 1] = (expert, rw);
            }

            // Phase 1: Parallel Gate + Up + SwiGLU across all 9 active experts (single rayon barrier).
            let gu_chunk = 128usize; // 4 chunks per expert * 9 experts = 36 tasks
            let gu_blocks_per_row = HIDDEN / Q4_BLOCK_SIZE;
            active_mids
                .par_chunks_mut(gu_chunk)
                .enumerate()
                .for_each(|(chunk_idx, dst)| {
                    let elem_start = chunk_idx * gu_chunk;
                    let slot = elem_start / INTER;
                    let r_start = elem_start % INTER;
                    let r_len = dst.len();
                    let (expert, _) = active_experts[slot];
                    let b_start = r_start * gu_blocks_per_row;
                    let b_end = (r_start + r_len) * gu_blocks_per_row;
                    fused_gate_up_silu_q4_f32_single_thread(
                        &norm_buf,
                        &expert.gate[b_start..b_end],
                        &expert.up[b_start..b_end],
                        dst,
                        HIDDEN,
                        r_len,
                    );
                });

            // Phase 2: Parallel Down + router-weighted combine across `HIDDEN` (single rayon barrier).
            let dn_chunk = 64usize; // 32 tasks across H=2048
            let dn_blocks_per_row = INTER / Q4_BLOCK_SIZE;
            moe_acc
                .par_chunks_mut(dn_chunk)
                .enumerate()
                .for_each(|(chunk_idx, acc_slice)| {
                    let h_start = chunk_idx * dn_chunk;
                    let h_len = acc_slice.len();
                    let b_start = h_start * dn_blocks_per_row;
                    let b_end = (h_start + h_len) * dn_blocks_per_row;
                    acc_slice.fill(0.0);
                    let mut tmp = [0.0_f32; 64];
                    for (slot, &(expert, rw)) in active_experts.iter().enumerate() {
                        let mid = &active_mids[slot * INTER..(slot + 1) * INTER];
                        gemv_q4_f32_single_thread(
                            mid,
                            &expert.down[b_start..b_end],
                            &mut tmp[..h_len],
                            INTER,
                            h_len,
                        );
                        for (a, &v) in acc_slice.iter_mut().zip(&tmp[..h_len]) {
                            *a += rw * v;
                        }
                    }
                });
            add_f32(&next_hidden, &moe_acc, &mut hidden_state);
        }

        rmsnorm_f32(&hidden_state, &final_norm_w, &mut norm_buf, 1, 1e-6, false);
        gemv_q4_f32(&norm_buf, &lm_head_w, &mut logits, HIDDEN, VOCAB);
        let inv_n = 1.0 / (HIDDEN as f32).sqrt();
        for (i, h) in hidden_state.iter_mut().enumerate() {
            *h = (*h * inv_n).clamp(-1.0, 1.0) + (i as f32) * 1e-6;
        }
        black_box(logits[0]);
    };

    for _ in 0..warmup {
        run_step();
    }

    let t0 = Instant::now();
    for _ in 0..steps {
        run_step();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let ms_per_tok = (elapsed / steps as f64) * 1e3;
    let tok_per_s = steps as f64 / elapsed;
    let eff_gbs = active_gb / (elapsed / steps as f64);

    println!(
        "{:<22} | {:>6.2} tok/s | {:>7.2} ms/tok | {:>5.2} GB/tok | {:>6.1} GB/s  (alloc {:.2}s, 40L: 30 GDN + 10 Full, K=8+shared)",
        "Qwen4-35B-A3B Q4", tok_per_s, ms_per_tok, active_gb, eff_gbs, alloc_s
    );
}

fn bench_raw_q4_bandwidth() {
    let k = 4096usize;
    let n = 4096usize;
    let mat_bytes = q4_matrix_bytes(n, k);
    // 32 rotating 4096x4096 Q4 matrices = 302 MB >> L3/3D V-Cache/SLC (cold DRAM roofline).
    let num_mats = 32usize;
    let total_mb = (num_mats * mat_bytes) as f64 / 1e6;

    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin()).collect();
    let ring: Vec<Vec<Q4Block>> = (0..num_mats)
        .map(|i| make_q4_matrix(n, k, (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    let mut out = vec![0.0_f32; n];

    // Warmup one full pass through the ring
    for w in &ring {
        gemv_q4_f32(&x, w, &mut out, k, n);
    }

    // 1) Cold DRAM rotating bandwidth (2 full passes = 64 GEMVs = 604 MB streamed)
    let passes = 2usize;
    let total_iters = passes * num_mats;
    let t_cold = Instant::now();
    for _ in 0..passes {
        for w in &ring {
            gemv_q4_f32(black_box(&x), black_box(w), black_box(&mut out), k, n);
        }
    }
    let cold_elapsed_s = t_cold.elapsed().as_secs_f64();
    let per_gemv_bytes = mat_bytes + (k + n) * 4;
    let cold_gbs = (total_iters * per_gemv_bytes) as f64 / 1e9 / cold_elapsed_s;
    let cold_ms = (cold_elapsed_s / total_iters as f64) * 1e3;

    // 2) L3-warm single-matrix bandwidth
    let warm_iters = 64usize;
    let t_warm = Instant::now();
    for _ in 0..warm_iters {
        gemv_q4_f32(
            black_box(&x),
            black_box(&ring[0]),
            black_box(&mut out),
            k,
            n,
        );
    }
    let warm_elapsed_s = t_warm.elapsed().as_secs_f64();
    let warm_gbs = (warm_iters * per_gemv_bytes) as f64 / 1e9 / warm_elapsed_s;
    let warm_ms = (warm_elapsed_s / warm_iters as f64) * 1e3;

    println!(
        "Raw gemv_q4_f32 4096x4096 (cold {total_mb:.0} MB ring): {cold_ms:>6.3} ms | {cold_gbs:>6.1} GB/s"
    );
    println!(
        "Raw gemv_q4_f32 4096x4096 (warm {:.1} MB L3)  : {warm_ms:>6.3} ms | {warm_gbs:>6.1} GB/s",
        mat_bytes as f64 / 1e6,
    );
}

fn main() {
    let isa = CpuIsa::detect();
    let threads = rayon::current_num_threads();
    println!("=== Siphon Pure CPU-Only E2E Q4 Decode Benchmark ===");
    println!("ISA     : {isa}");
    println!("Threads : {threads}");
    println!();

    bench_raw_q4_bandwidth();
    println!();
    println!(
        "{:<22} | {:>12} | {:>14} | {:>12} | {:>11}",
        "Model", "Throughput", "Latency", "Active Mem", "Eff. BW"
    );
    println!("{}", "-".repeat(82));

    bench_dense_model(
        &DenseModelSpec {
            name: "Qwen3-4B Q4",
            num_layers: 36,
            hidden: 2560,
            inter: 9728,
            q_dim: 4096,
            kv_dim: 1024,
            vocab: 151_936,
        },
        2,
        6,
    );

    bench_dense_model(
        &DenseModelSpec {
            name: "Llama-3-8B Q4",
            num_layers: 32,
            hidden: 4096,
            inter: 14_336,
            q_dim: 4096,
            kv_dim: 1024,
            vocab: 128_256,
        },
        1,
        4,
    );

    bench_qwen4_35b_a3b(2, 6);
}
