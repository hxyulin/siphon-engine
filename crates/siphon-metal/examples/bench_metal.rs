//! Live Apple Silicon Metal benchmark measuring:
//! 1. `siphon_linear_f32` (`4096x4096` and `4096x14336`) achieved GB/s
//! 2. `siphon_linear_q4_f32` (`4096x4096` and `4096x14336`, 4.5 bits/elem) achieved GB/s
//! 3. Full 8-layer Transformer `ModelGraph` (`hidden=2048, ffn=6144`) unfused vs fused latency
//!    (`ms/tok`, effective GB/s) on `MetalGraphBackend`.

use std::{collections::HashMap, hint::black_box, time::Instant};

use siphon::{
    TransformerConfig,
    graph::{
        BackendCaps, BufferKind, DEFAULT_BUFFER_ALIGN, GraphBackend as _, GraphBuildOptions,
        GraphInputs, ModelGraph, TensorData, build_transformer_graph, optimize_graph, plan_memory,
    },
};
use siphon_metal::MetalGraphBackend;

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

#[expect(
    clippy::too_many_lines,
    reason = "self-contained Metal GEMV and 8-layer Transformer benchmark runner"
)]
fn main() -> anyhow::Result<()> {
    let mut metal = MetalGraphBackend::new()?;
    let info = metal.device_info().clone();
    println!("=== Siphon Native Metal Benchmark ===");
    println!(
        "Device      : {} (unified={}, working_set={:.1} GiB, max_buf={:.1} GiB, max_tg={})",
        info.name,
        info.has_unified_memory,
        info.recommended_max_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0),
        info.max_buffer_length as f64 / (1024.0 * 1024.0 * 1024.0),
        info.max_threads_per_threadgroup,
    );
    println!();

    // 1. FP32 GEMV benchmarks
    for (k, n) in [(4096usize, 4096usize), (4096, 14_336)] {
        let stats = metal.benchmark_linear_f32(k, n, 5, 40)?;
        println!(
            "linear_f32    ({k:>4} x {n:<5}, {:>6.1} MB): {:>7.3} ms  |  {:>6.1} GB/s",
            stats.bytes_moved as f64 / 1e6,
            stats.mean_secs * 1e3,
            stats.gb_per_sec
        );
    }

    // 2. Q4 (4.5 bits/elem) GEMV benchmarks
    for (k, n) in [(4096usize, 4096usize), (4096, 14_336)] {
        let stats = metal.benchmark_linear_q4_f32(k, n, 5, 60)?;
        println!(
            "linear_q4_f32 ({k:>4} x {n:<5}, {:>6.1} MB): {:>7.3} ms  |  {:>6.1} GB/s",
            stats.bytes_moved as f64 / 1e6,
            stats.mean_secs * 1e3,
            stats.gb_per_sec
        );
    }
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

    // Warmup + weight upload caching + parity check
    let out_u = metal.execute(&unfused, &plan_unfused, &inputs_unfused)?;
    let out_f = metal.execute(fused, &plan_fused, &inputs_fused)?;
    let lu = out_u.tensors[&unfused.outputs[0]].as_f32()?;
    let lf = out_f.tensors[&fused.outputs[0]].as_f32()?;
    let max_diff = lu
        .iter()
        .zip(lf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    for _ in 0..3 {
        let _ = metal.execute(&unfused, &plan_unfused, &inputs_unfused)?;
        let _ = metal.execute(fused, &plan_fused, &inputs_fused)?;
    }

    let iters = 20usize;
    let mut unfused_gpu_total = 0.0_f64;
    let t_unfused = Instant::now();
    for _ in 0..iters {
        black_box(metal.execute(&unfused, &plan_unfused, &inputs_unfused)?);
        unfused_gpu_total += metal.last_gpu_time_secs();
    }
    let unfused_wall_secs = t_unfused.elapsed().as_secs_f64() / iters as f64;
    let unfused_gpu_secs = unfused_gpu_total / iters as f64;

    let mut fused_gpu_total = 0.0_f64;
    let t_fused = Instant::now();
    for _ in 0..iters {
        black_box(metal.execute(fused, &plan_fused, &inputs_fused)?);
        fused_gpu_total += metal.last_gpu_time_secs();
    }
    let fused_wall_secs = t_fused.elapsed().as_secs_f64() / iters as f64;
    let fused_gpu_secs = fused_gpu_total / iters as f64;

    println!(
        "8-Layer Transformer (hidden=2048, ffn=6144, vocab=4096, weights={:.2} GB, nodes {} -> {}, unfused_vs_fused max_diff={:.2e}):",
        weight_gb,
        unfused.nodes.len(),
        fused.nodes.len(),
        max_diff
    );
    println!(
        "  Metal unfused : GPU {:>6.3} ms/tok ({:>5.1} GB/s)  |  wall {:>6.3} ms/tok ({:>5.1} GB/s)",
        unfused_gpu_secs * 1e3,
        weight_gb / unfused_gpu_secs,
        unfused_wall_secs * 1e3,
        weight_gb / unfused_wall_secs,
    );
    println!(
        "  Metal fused   : GPU {:>6.3} ms/tok ({:>5.1} GB/s)  |  wall {:>6.3} ms/tok ({:>5.1} GB/s)  ({:.2}x GPU speedup)",
        fused_gpu_secs * 1e3,
        weight_gb / fused_gpu_secs,
        fused_wall_secs * 1e3,
        weight_gb / fused_wall_secs,
        unfused_gpu_secs / fused_gpu_secs,
    );

    Ok(())
}
