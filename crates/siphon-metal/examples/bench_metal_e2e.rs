//! Live Apple Silicon M5 Max end-to-end Transformer prefill & decode benchmark using
//! [`siphon_metal::MetalTransformerModel`] (tiled `simdgroup_matrix` prefill, 2-stage
//! FlashDecoding Split-KV long-context decode, and vectorized multi-row `FP16` / `Q4` / `Q4G64`
//! unified-memory weights + `F16` KV cache).
//!
//! Benchmarks real-world architectures:
//! 1. Qwen3-4B (28L, hidden=2560, ffn=9728, 32q/8kv x 128, vocab=151936, QK-norm) in `FP16`, `Q4`, `Q4G64`
//! 2. Llama-3-8B (32L, hidden=4096, ffn=14336, 32q/8kv x 128, vocab=128256, untied) in `Q4`, `Q4G64`
//!
//! Reports:
//! - Batched tiled prefill (`prompt_len = 128, 512`) vs sequential token-by-token prefill reference
//! - Autoregressive `B=1` decode at `ctx = 0, 2048, 8192` (`tok/s`, `ms/tok`, `GB/s`, `% peak/empirical`)

#[cfg(not(target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("bench_metal_e2e requires Apple Silicon macOS");
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained Apple Silicon M5 Max E2E Transformer benchmark runner"
)]
fn main() -> anyhow::Result<()> {
    use std::{hint::black_box, time::Instant};

    use siphon::{BatchModel as _, SamplingParams, TransformerConfig};
    use siphon_metal::{
        MetalGraphBackend, MetalLoadOptions, MetalTransformerModel, MetalWeightFormat,
    };

    /// Apple M5 Max 128 GiB theoretical unified memory bandwidth (decimal GB/s).
    const M5_MAX_PEAK_GBS: f64 = 614.0;
    const CAPACITY: usize = 8704;
    const WARMUP_STEPS: usize = 3;
    const BENCH_STEPS: usize = 20;

    // Measure empirical single-kernel streaming ceiling on this GPU for reference.
    let mut probe = MetalGraphBackend::new()?;
    let dev = probe.device_info().clone();
    let fp32_ceiling = probe.benchmark_linear_f32(4096, 14_336, 5, 40)?;
    drop(probe);

    println!("=== Siphon Native Metal E2E Transformer Benchmark ===");
    println!(
        "Device            : {} (unified={}, working_set={:.1} GiB, max_buf={:.1} GiB)",
        dev.name,
        dev.has_unified_memory,
        dev.recommended_max_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.max_buffer_length as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!(
        "Reference Ceiling : {:.1} GB/s empirical GEMV | {:.1} GB/s M5 Max theoretical peak",
        fp32_ceiling.gb_per_sec, M5_MAX_PEAK_GBS
    );
    println!();

    let qwen3_4b = TransformerConfig {
        model_type: "qwen3".to_owned(),
        hidden_size: 2560,
        num_hidden_layers: 28,
        vocab_size: 151_936,
        num_attention_heads: 32,
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        intermediate_size: Some(9728),
        moe_intermediate_size: None,
        num_experts: None,
        num_experts_per_tok: None,
        max_position_embeddings: 40_960,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        tie_word_embeddings: true,
    };

    let llama3_8b = TransformerConfig {
        model_type: "llama".to_owned(),
        hidden_size: 4096,
        num_hidden_layers: 32,
        vocab_size: 128_256,
        num_attention_heads: 32,
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        intermediate_size: Some(14_336),
        moe_intermediate_size: None,
        num_experts: None,
        num_experts_per_tok: None,
        max_position_embeddings: 131_072,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        tie_word_embeddings: false,
    };

    let cases: [(&str, TransformerConfig, MetalWeightFormat); 5] = [
        (
            "Qwen3-4B   (FP16) ",
            qwen3_4b.clone(),
            MetalWeightFormat::Fp16,
        ),
        (
            "Qwen3-4B   (Q4)   ",
            qwen3_4b.clone(),
            MetalWeightFormat::Q4,
        ),
        ("Qwen3-4B   (Q4G64)", qwen3_4b, MetalWeightFormat::Q4G64),
        (
            "Llama-3-8B (Q4)   ",
            llama3_8b.clone(),
            MetalWeightFormat::Q4,
        ),
        ("Llama-3-8B (Q4G64)", llama3_8b, MetalWeightFormat::Q4G64),
    ];

    for (label, cfg, fmt) in cases {
        let t_alloc = Instant::now();
        let mut model = MetalTransformerModel::new_synthetic(
            cfg.clone(),
            MetalLoadOptions {
                max_batch: 1,
                capacity: CAPACITY,
                weight_format: fmt,
            },
        )?;
        let alloc_s = t_alloc.elapsed().as_secs_f64();
        let sum = model.load_summary().clone();
        let active_w_bytes = model.active_decode_weight_bytes();
        let kv_bytes_per_tok = cfg.kv_bytes_per_pos(2);

        println!(
            "Model: {label} | {}L hidden={} ffn={} ({}q/{}kv x {}) vocab={} | weights={:.2} GB (active/tok={:.2} GB) | kv_alloc={:.2} GB | init={:.2}s",
            sum.num_layers,
            cfg.hidden_size,
            cfg.intermediate_size.unwrap_or(0),
            cfg.num_attention_heads,
            cfg.kv_heads(),
            cfg.head_dim(),
            cfg.vocab_size,
            sum.weight_bytes as f64 / 1e9,
            active_w_bytes as f64 / 1e9,
            model.kv_cache_bytes() as f64 / 1e9,
            alloc_s,
        );

        let greedy = model.make_sampling(SamplingParams::GREEDY)?;

        // Prefill benchmark: prompt_len = 128 and 512
        for prompt_len in [128usize, 512usize] {
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|i| ((i * 37 + 11) % 4096) as u32)
                .collect();
            // Warmup
            let _ = black_box(model.prefill_slot(0, &prompt, greedy)?);
            // Timed batched prefill
            let t0 = Instant::now();
            let _ = black_box(model.prefill_slot(0, &prompt, greedy)?);
            let wall_s = t0.elapsed().as_secs_f64();
            let gpu_s = model.last_gpu_time_secs();
            println!(
                "  Prefill S={prompt_len:<3} | GPU {:>7.2} ms ({:>7.1} tok/s) | wall {:>7.2} ms ({:>7.1} tok/s)",
                gpu_s * 1e3,
                prompt_len as f64 / gpu_s,
                wall_s * 1e3,
                prompt_len as f64 / wall_s,
            );
        }

        // Sequential token-by-token prefill reference (32 tokens extrapolated / measured)
        {
            let seq_n = 32usize;
            let prompt: Vec<u32> = (0..seq_n).map(|i| ((i * 37 + 11) % 4096) as u32).collect();
            model.release_slot(0);
            let t0 = Instant::now();
            let mut gpu_total = 0.0_f64;
            for &tk in &prompt {
                let _ = black_box(model.step_batch(&[0], &[tk], &[greedy])?);
                gpu_total += model.last_gpu_time_secs();
            }
            let wall_s = t0.elapsed().as_secs_f64();
            println!(
                "  SeqRef  S={seq_n:<3} | GPU {:>7.2} ms ({:>7.1} tok/s) | wall {:>7.2} ms ({:>7.1} tok/s)",
                gpu_total * 1e3,
                seq_n as f64 / gpu_total,
                wall_s * 1e3,
                seq_n as f64 / wall_s,
            );
        }

        for start_ctx in [0usize, 2048usize, 8192usize] {
            // Prime KV cache up to `start_ctx` (run a quick prompt of 1 token at pos 0, then
            // advance logical position to `start_ctx` so attention scans the full `start_ctx + 1`
            // F16 KV history across all layers).
            model.release_slot(0);
            let mut tok = model.prefill_slot(0, &[42], greedy)?;
            if start_ctx > 0 {
                model.set_slot_position_for_bench(0, start_ctx)?;
            } else {
                model.set_slot_position_for_bench(0, 0)?;
            }

            // Warmup iterations
            for _ in 0..WARMUP_STEPS {
                model.set_slot_position_for_bench(0, start_ctx)?;
                tok = model.step_batch(&[0], &[tok], &[greedy])?[0];
            }

            // Timed steady-state autoregressive decode
            model.set_slot_position_for_bench(0, start_ctx)?;
            let mut gpu_total = 0.0_f64;
            let t0 = Instant::now();
            for _ in 0..BENCH_STEPS {
                tok = black_box(model.step_batch(&[0], &[tok], &[greedy])?[0]);
                gpu_total += model.last_gpu_time_secs();
            }
            let wall_secs = t0.elapsed().as_secs_f64() / BENCH_STEPS as f64;
            let gpu_secs = gpu_total / BENCH_STEPS as f64;

            let avg_ctx = start_ctx + BENCH_STEPS / 2 + 1;
            let total_bytes_per_tok = active_w_bytes + avg_ctx * kv_bytes_per_tok;
            let gb_per_tok = total_bytes_per_tok as f64 / 1e9;
            let gpu_gbs = gb_per_tok / gpu_secs;
            let wall_gbs = gb_per_tok / wall_secs;
            let pct_peak = (gpu_gbs / M5_MAX_PEAK_GBS) * 100.0;
            let pct_emp = (gpu_gbs / fp32_ceiling.gb_per_sec) * 100.0;

            println!(
                "  B=1 ctx={start_ctx:<4} | GPU {:>6.2} ms/tok ({:>6.1} tok/s, {:>5.1} GB/s = {:>4.1}% M5 Max peak / {:>4.1}% empirical) | wall {:>6.2} ms/tok ({:>6.1} tok/s, {:>5.1} GB/s)",
                gpu_secs * 1e3,
                1.0 / gpu_secs,
                gpu_gbs,
                pct_peak,
                pct_emp,
                wall_secs * 1e3,
                1.0 / wall_secs,
                wall_gbs,
            );
        }
        println!();
    }

    Ok(())
}
