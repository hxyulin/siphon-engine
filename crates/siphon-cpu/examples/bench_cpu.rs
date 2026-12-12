//! Live CPU SIMD benchmark comparing `CpuSimdBackend` (multi-core NEON / AVX2 / AVX-512 + rayon)
//! against `ReferenceCpuBackend` (single-thread scalar) on FP32/Q4 GEMV and an 8-layer Transformer.

use std::{collections::HashMap, hint::black_box, time::Instant};

use siphon::{
    TransformerConfig,
    graph::{
        BackendCaps, BufferKind, DEFAULT_BUFFER_ALIGN, GraphBackend as _, GraphBuildOptions,
        GraphInputs, ModelGraph, ReferenceCpuBackend, TensorData, build_transformer_graph,
        optimize_graph, plan_memory,
    },
};
use siphon_cpu::{
    CpuIsa, CpuSimdBackend, Q4_BLOCK_BYTES, Q4_BLOCK_SIZE, gemv_f32, gemv_q4_f32,
    quantize_q4_matrix,
};

fn deterministic_weights(graph: &ModelGraph) -> HashMap<String, Vec<f32>> {
    let mut weights = HashMap::new();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f32 = || -> f32 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (bits - 0.5) * 0.25
    };

    for desc in &graph.tensors {
        if desc.kind != BufferKind::Weight {
            continue;
        }
        let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
        let numel = desc.shape.numel(1, 1);
        let is_norm = desc.name.contains("norm");
        let data: Vec<f32> = (0..numel)
            .map(|_| {
                if is_norm {
                    1.0 + next_f32() * 0.1
                } else {
                    next_f32()
                }
            })
            .collect();
        weights.insert(key, data);
    }
    weights
}

fn scalar_gemv_f32(x: &[f32], w: &[f32], out: &mut [f32], k: usize, n: usize) {
    for (o, dst) in out.iter_mut().enumerate().take(n) {
        let row = &w[o * k..(o + 1) * k];
        let mut acc = 0.0_f32;
        for i in 0..k {
            acc += x[i] * row[i];
        }
        *dst = acc;
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "self-contained CPU SIMD GEMV and 8-layer Transformer benchmark runner"
)]
fn main() -> anyhow::Result<()> {
    let isa = CpuIsa::detect();
    let threads = rayon::current_num_threads();
    println!("=== Siphon CPU SIMD Benchmark ===");
    println!("ISA     : {isa}");
    println!("Threads : {threads}");
    println!();

    // 1. GEMV 4096 x 4096 FP32
    let k = 4096usize;
    let n = 4096usize;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin()).collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i % 8191) as f32) * 0.0017 - 0.5) * 0.2)
        .collect();
    let mut out_simd = vec![0.0_f32; n];
    let mut out_scalar = vec![0.0_f32; n];

    // Warmup
    gemv_f32(&x, &w, None, &mut out_simd, k, n);
    scalar_gemv_f32(&x, &w, &mut out_scalar, k, n);

    let iters_f32 = 30usize;
    let t0 = Instant::now();
    for _ in 0..iters_f32 {
        gemv_f32(
            black_box(&x),
            black_box(&w),
            None,
            black_box(&mut out_simd),
            k,
            n,
        );
    }
    let simd_f32_s = t0.elapsed().as_secs_f64() / iters_f32 as f64;

    let iters_scalar = 5usize;
    let t1 = Instant::now();
    for _ in 0..iters_scalar {
        scalar_gemv_f32(
            black_box(&x),
            black_box(&w),
            black_box(&mut out_scalar),
            k,
            n,
        );
    }
    let scalar_f32_s = t1.elapsed().as_secs_f64() / iters_scalar as f64;

    let f32_bytes = (n * k + k + n) * 4;
    let simd_f32_gbs = (f32_bytes as f64 / 1e9) / simd_f32_s;
    let scalar_f32_gbs = (f32_bytes as f64 / 1e9) / scalar_f32_s;
    println!(
        "GEMV 4096x4096 FP32 ({:.1} MB): SIMD {:.3} ms ({:.1} GB/s) vs Scalar {:.3} ms ({:.1} GB/s) => {:.1}x speedup",
        f32_bytes as f64 / 1e6,
        simd_f32_s * 1e3,
        simd_f32_gbs,
        scalar_f32_s * 1e3,
        scalar_f32_gbs,
        scalar_f32_s / simd_f32_s
    );

    // 2. GEMV 4096 x 4096 Q4 (4.5 bits/elem)
    let w_q4 = quantize_q4_matrix(&w, n, k);
    let mut out_q4 = vec![0.0_f32; n];
    gemv_q4_f32(&x, &w_q4, &mut out_q4, k, n);

    let iters_q4 = 60usize;
    let t2 = Instant::now();
    for _ in 0..iters_q4 {
        gemv_q4_f32(
            black_box(&x),
            black_box(&w_q4),
            black_box(&mut out_q4),
            k,
            n,
        );
    }
    let simd_q4_s = t2.elapsed().as_secs_f64() / iters_q4 as f64;
    let q4_bytes = n * (k / Q4_BLOCK_SIZE) * Q4_BLOCK_BYTES + (k + n) * 4;
    let simd_q4_gbs = (q4_bytes as f64 / 1e9) / simd_q4_s;
    println!(
        "GEMV 4096x4096 Q4   ({:.1} MB): SIMD {:.3} ms ({:.1} GB/s)",
        q4_bytes as f64 / 1e6,
        simd_q4_s * 1e3,
        simd_q4_gbs,
    );
    println!();

    // 3. Full 8-layer Transformer ModelGraph (hidden=2048, ffn=6144, vocab=4096, batch=1, seq=1)
    let cfg = TransformerConfig {
        model_type: "llama".to_owned(),
        hidden_size: 2048,
        num_hidden_layers: 8,
        vocab_size: 4096,
        num_attention_heads: 16,
        num_key_value_heads: Some(4),
        head_dim: Some(128),
        intermediate_size: Some(6144),
        moe_intermediate_size: None,
        num_experts: None,
        num_experts_per_tok: None,
        max_position_embeddings: 4096,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        tie_word_embeddings: false,
    };

    let opts = GraphBuildOptions::f32_reference();
    let unfused = build_transformer_graph(&cfg, &opts)?;
    let fused_rep = optimize_graph(&unfused, &BackendCaps::metal());
    let fused = &fused_rep.graph;

    let plan_unfused = plan_memory(&unfused, 1, 1, DEFAULT_BUFFER_ALIGN)?;
    let plan_fused = plan_memory(fused, 1, 1, DEFAULT_BUFFER_ALIGN)?;
    let weights = deterministic_weights(&unfused);
    let weight_gb = plan_fused.weight_bytes as f64 / 1e9;

    let mut inputs_unfused = GraphInputs {
        batch: 1,
        seq_len: 1,
        tensors: HashMap::new(),
        weights: weights.clone(),
    };
    inputs_unfused
        .tensors
        .insert(unfused.inputs[0], TensorData::U32(vec![42]));

    let mut inputs_fused = GraphInputs {
        batch: 1,
        seq_len: 1,
        tensors: HashMap::new(),
        weights,
    };
    inputs_fused
        .tensors
        .insert(fused.inputs[0], TensorData::U32(vec![42]));

    let mut ref_backend = ReferenceCpuBackend::new();
    let mut simd_backend = CpuSimdBackend::new();

    // Parity check + Reference timing (1 run)
    let t_ref = Instant::now();
    let ref_out = ref_backend.execute(&unfused, &plan_unfused, &inputs_unfused)?;
    let ref_s = t_ref.elapsed().as_secs_f64();

    // Warmup SIMD
    let simd_out_unfused = simd_backend.execute(&unfused, &plan_unfused, &inputs_unfused)?;
    let simd_out_fused = simd_backend.execute(fused, &plan_fused, &inputs_fused)?;

    let ref_logits = ref_out.tensors[&unfused.outputs[0]].as_f32()?;
    let simd_logits_u = simd_out_unfused.tensors[&unfused.outputs[0]].as_f32()?;
    let simd_logits_f = simd_out_fused.tensors[&fused.outputs[0]].as_f32()?;
    let diff_u = ref_logits
        .iter()
        .zip(simd_logits_u)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let diff_f = ref_logits
        .iter()
        .zip(simd_logits_f)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    let iters_model = 5usize;
    let t_unfused = Instant::now();
    for _ in 0..iters_model {
        black_box(simd_backend.execute(&unfused, &plan_unfused, &inputs_unfused)?);
    }
    let unfused_secs = t_unfused.elapsed().as_secs_f64() / iters_model as f64;

    let t_fused = Instant::now();
    for _ in 0..iters_model {
        black_box(simd_backend.execute(fused, &plan_fused, &inputs_fused)?);
    }
    let fused_secs = t_fused.elapsed().as_secs_f64() / iters_model as f64;

    println!(
        "8-Layer Transformer (hidden=2048, ffn=6144, vocab=4096, weights={:.2} GB, nodes {} -> {}):",
        weight_gb,
        unfused.nodes.len(),
        fused.nodes.len()
    );
    println!(
        "  ReferenceCpuBackend (scalar) : {:>7.2} ms/tok ({:>5.1} GB/s)",
        ref_s * 1e3,
        weight_gb / ref_s
    );
    println!(
        "  CpuSimdBackend (unfused)     : {:>7.2} ms/tok ({:>5.1} GB/s, {:.1}x speedup, max_diff={:.2e})",
        unfused_secs * 1e3,
        weight_gb / unfused_secs,
        ref_s / unfused_secs,
        diff_u
    );
    println!(
        "  CpuSimdBackend (fused)       : {:>7.2} ms/tok ({:>5.1} GB/s, {:.1}x speedup, max_diff={:.2e})",
        fused_secs * 1e3,
        weight_gb / fused_secs,
        ref_s / fused_secs,
        diff_f
    );

    Ok(())
}
