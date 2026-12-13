//! Live Apple Silicon M5 Max end-to-end benchmark for **Qwen 4 35B-A3B** (40 layers: 30 GDN
//! linear attention + 10 QSA full attention, `hidden=2048`, 256 experts `top-8`, `inter=512`,
//! shared expert `512`, `vocab=248320`) in `Q4G64` (`4.5 bpw`) on unified memory.
//!
//! Reports:
//! - Unified memory footprint (GiB) vs M5 Max Metal working set
//! - Steady-state `B=1` autoregressive decode at `ctx = 0, 2048, 8192`
//!   (`tok/s`, `ms/tok`, active bytes/tok, effective `GB/s`, `% of 532 GB/s empirical M5 Max ceiling`)
//! - Per-stage GPU timing breakdown (GDN layers vs FullAttn layers vs MoE Router vs Routed MoE
//!   vs Shared Expert vs Embed+Norms vs LM Head)

#[cfg(not(target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("bench_qwen4_metal requires Apple Silicon macOS");
}

#[cfg(target_os = "macos")]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained Apple Silicon M5 Max Qwen 4 35B-A3B benchmark and stage profiler"
)]
fn main() -> anyhow::Result<()> {
    use std::{hint::black_box, time::Instant};

    use siphon_metal::{
        MetalGraphBackend, MetalQwen4Model, MetalWeightFormat, Qwen4MetalLoadOptions,
        qwen4_35b_a3b_config,
    };

    const EMPIRICAL_M5_MAX_CEILING_GBS: f64 = 532.0;
    const M5_MAX_THEORETICAL_GBS: f64 = 614.0;
    const CAPACITY: usize = 8704;
    const WARMUP_STEPS: usize = 5;
    const BENCH_STEPS: usize = 25;
    const STAGE_REPEATS: usize = 5;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    // Quick empirical single-kernel streaming bandwidth reference on this GPU.
    let mut probe = MetalGraphBackend::new()?;
    let live_ceiling = probe.benchmark_linear_f32(4096, 14_336, 5, 30)?;
    drop(probe);

    let cfg = qwen4_35b_a3b_config();
    let t_init = Instant::now();
    let mut model = MetalQwen4Model::new_synthetic(
        cfg.clone(),
        Qwen4MetalLoadOptions {
            capacity: CAPACITY,
            weight_format: MetalWeightFormat::Q4G64,
        },
    )?;
    let init_secs = t_init.elapsed().as_secs_f64();

    let dev = model.device_info().clone();
    let sum = model.summary().clone();

    println!("=== Siphon Native Metal Qwen 4 35B-A3B (Q4G64) Benchmark ===");
    println!(
        "Device            : {} (unified={}, working_set={:.1} GiB, max_buf={:.1} GiB)",
        dev.name,
        dev.has_unified_memory,
        dev.recommended_max_working_set_size as f64 / GIB,
        dev.max_buffer_length as f64 / GIB,
    );
    println!(
        "Ceiling Reference : {:.1} GB/s empirical M5 Max target | {:.1} GB/s live FP32 GEMV | {:.1} GB/s theoretical peak",
        EMPIRICAL_M5_MAX_CEILING_GBS, live_ceiling.gb_per_sec, M5_MAX_THEORETICAL_GBS,
    );
    println!(
        "Architecture      : {}L ({} GDN + {} FullAttn) | hidden={} | {}E top-{} (inter={}) + shared({}) | vocab={}",
        sum.num_layers,
        sum.num_gdn_layers,
        sum.num_full_layers,
        cfg.hidden_size,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
        cfg.vocab_size,
    );
    println!(
        "Unified Memory    : {:.2} GiB total ({:.2} GiB weights + {:.3} GiB KV[cap={}] + {:.3} GiB GDN state) | init={:.2}s",
        sum.total_gpu_bytes as f64 / GIB,
        sum.weight_bytes as f64 / GIB,
        sum.kv_cache_bytes as f64 / GIB,
        CAPACITY,
        sum.gdn_state_bytes as f64 / GIB,
        init_secs,
    );
    println!(
        "Base Active/Tok   : {:.3} GB weights + {:.3} GB GDN state R/W = {:.3} GB (KV/ctx_tok = {:.1} KB)",
        sum.active_weight_bytes_per_tok as f64 / 1e9,
        sum.gdn_state_rw_bytes_per_tok as f64 / 1e9,
        (sum.active_weight_bytes_per_tok + sum.gdn_state_rw_bytes_per_tok) as f64 / 1e9,
        sum.kv_bytes_per_ctx_tok as f64 / 1e3,
    );
    println!();

    println!("--- End-to-End B=1 Decode (Single MTLCommandBuffer) ---");
    for start_ctx in [0usize, 2048usize, 8192usize] {
        model.reset();
        model.set_position_for_bench(start_ctx)?;
        let mut tok = 42u32;

        // Warmup
        for _ in 0..WARMUP_STEPS {
            model.set_position_for_bench(start_ctx)?;
            tok = model.step_greedy(tok)?;
        }

        // Timed steady-state decode
        model.set_position_for_bench(start_ctx)?;
        let mut gpu_total = 0.0_f64;
        let t0 = Instant::now();
        for _ in 0..BENCH_STEPS {
            tok = black_box(model.step_greedy(tok)?);
            gpu_total += model.last_gpu_time_secs();
        }
        let wall_secs = t0.elapsed().as_secs_f64() / BENCH_STEPS as f64;
        let gpu_secs = gpu_total / BENCH_STEPS as f64;

        let avg_ctx = start_ctx + BENCH_STEPS / 2 + 1;
        let active_bytes = sum.active_weight_bytes_per_tok
            + sum.gdn_state_rw_bytes_per_tok
            + avg_ctx * sum.kv_bytes_per_ctx_tok;
        let active_gb = active_bytes as f64 / 1e9;
        let gpu_gbs = active_gb / gpu_secs;
        let wall_gbs = active_gb / wall_secs;
        let pct_532 = (gpu_gbs / EMPIRICAL_M5_MAX_CEILING_GBS) * 100.0;
        let pct_peak = (gpu_gbs / M5_MAX_THEORETICAL_GBS) * 100.0;

        println!(
            "  ctx={start_ctx:<4} | active={active_gb:.3} GB/tok | GPU {:>6.2} ms/tok ({:>6.1} tok/s, {:>5.1} GB/s = {:>4.1}% of 532 GB/s / {:>4.1}% peak) | wall {:>6.2} ms/tok ({:>6.1} tok/s, {:>5.1} GB/s)",
            gpu_secs * 1e3,
            1.0 / gpu_secs,
            gpu_gbs,
            pct_532,
            pct_peak,
            wall_secs * 1e3,
            1.0 / wall_secs,
            wall_gbs,
        );
    }

    println!();
    for profile_ctx in [0usize, 8192usize] {
        model.reset();
        model.set_position_for_bench(profile_ctx)?;
        let timings = model.profile_decode_stages(42, STAGE_REPEATS)?;
        let sum_ms = timings.stage_sum_secs() * 1e3;
        println!(
            "--- Per-Stage GPU Breakdown (ctx={profile_ctx}, avg of {STAGE_REPEATS} runs) ---"
        );
        let rows: [(&str, f64); 7] = [
            ("GDN Layers (30L)      ", timings.gdn_secs * 1e3),
            ("FullAttn Layers (10L) ", timings.full_attn_secs * 1e3),
            ("MoE Router (40L)      ", timings.router_secs * 1e3),
            ("Routed MoE (40L top-8)", timings.routed_moe_secs * 1e3),
            ("Shared Expert (40L)   ", timings.shared_expert_secs * 1e3),
            ("Embed + Norms (81x)   ", timings.embed_and_norm_secs * 1e3),
            ("LM Head + Argmax      ", timings.lm_head_secs * 1e3),
        ];
        for (name, ms) in rows {
            let pct = if sum_ms > 0.0 {
                (ms / sum_ms) * 100.0
            } else {
                0.0
            };
            println!("  {name} : {ms:>6.3} ms ({pct:>5.1}%)");
        }
        println!(
            "  Stage Sum              : {:>6.3} ms | Single-CB E2E: {:>6.3} ms ({:.1} tok/s)",
            sum_ms,
            timings.e2e_single_cb_secs * 1e3,
            1.0 / timings.e2e_single_cb_secs,
        );
        println!();
    }

    Ok(())
}
