//! Integration tests and `#[ignore]` live GPU / real-checkpoint benchmarks for
//! FuseSpec (`arXiv:2612.37709`) online micro-validator, adaptive verify-width controller,
//! and unified verify+provisional-draft scheduling (`siphon_runtime::fusespec`).

use std::{path::Path, time::Instant};

use anyhow::{Context as _, Result};
use siphon_runtime::{
    decoder_engine::{
        DecoderBackend, DecoderKvAddressing, DecoderLoadOptions, GenericDecoderEngine,
    },
    fusespec::{
        DraftTokenFeatures, FuseSpecSchedule, MicroValidator, ProvisionalDraft, RoundObservation,
        UnifiedCostModel, VerifyCostModel, compare_fusespec_vs_separate, expected_unique_experts,
    },
};

/// Deterministic SplitMix64 PRNG for reproducible tests.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn adaptive_verify_width_beats_static_k_on_moe() {
    let validator = MicroValidator::default();
    let moe_cost = VerifyCostModel::Moe {
        t_fixed_ms: 2.0,
        t_per_unique_expert_ms: 0.40,
        num_experts: 128,
        top_k_experts: 8,
        per_tok_attn_ms: 0.04,
    };

    // Confidence drops sharply after position 3 -> verifying all 8 tokens wastes MoE expert reads!
    let probs = [0.95, 0.92, 0.88, 0.15, 0.10, 0.08, 0.05, 0.04];
    let k_opt = validator.optimal_verify_width(&probs, &moe_cost);
    assert!(
        (2..=4).contains(&k_opt),
        "expected adaptive width in 2..=4, got {k_opt}"
    );
    let r_opt = validator.verify_renewal_reward(&probs, k_opt, &moe_cost);
    let r_static = validator.verify_renewal_reward(&probs, 8, &moe_cost);
    assert!(
        r_opt > r_static * 1.25,
        "adaptive width k={k_opt} ({r_opt:.4} tok/ms) should beat static K=8 ({r_static:.4} tok/ms) by >25%"
    );
}

fn synth_draft(
    rng: &mut Rng,
    oracle_stream: &[u32],
    start_cursor: usize,
    width: usize,
    easy_regime: bool,
) -> (Vec<u32>, Vec<DraftTokenFeatures>) {
    let mut toks = Vec::with_capacity(width);
    let mut feats = Vec::with_capacity(width);
    for d in 0..width {
        let p_match = if easy_regime {
            (0.95 - 0.02 * d as f64).max(0.5)
        } else {
            (0.45 - 0.08 * d as f64).max(0.1)
        };
        let gt = oracle_stream[start_cursor + d];
        let matched = rng.next_unit() < p_match;
        toks.push(if matched { gt } else { gt.wrapping_add(17) });
        feats.push(DraftTokenFeatures {
            top1_prob: p_match as f32,
            top1_top2_margin: (p_match * 0.85) as f32,
            entropy: ((1.0 - p_match) * 3.0) as f32,
            depth: d,
        });
    }
    (toks, feats)
}

#[test]
fn fusespec_schedule_lossless_oracle_equivalence_500_rounds() {
    let mut rng = Rng::new(0xF05E_50EC);
    let oracle_stream: Vec<u32> = (0..4_000usize)
        .map(|i| ((rng.next_u64() % 1024) as u32) ^ ((i as u32) & 0xF))
        .collect();

    let dense_cost = UnifiedCostModel {
        verify_cost: VerifyCostModel::Dense {
            t_base_ms: 14.0,
            per_tok_ms: 0.12,
            compute_knee: 16,
            knee_slope_ms: 0.75,
        },
        separate_draft_ms: 4.5,
        lora_overhead_per_tok_ms: 0.04,
        provisional_width: 4,
    };

    let mut validator = MicroValidator::with_hyperparams(0.10, 0.99);
    let mut sched = FuseSpecSchedule::new();
    let mut emitted_all: Vec<u32> = Vec::new();
    let mut cursor = 0usize;

    for round in 0..500usize {
        if cursor + 16 >= oracle_stream.len() {
            break;
        }
        let easy_regime = (round / 25) % 3 != 2;
        let (draft_toks, draft_feats, reused_prov) =
            if let Some(prov) = sched.take_pending_provisional() {
                (prov.draft_tokens, prov.features, true)
            } else {
                let (t, f) = synth_draft(&mut rng, &oracle_stream, cursor, 4, easy_regime);
                (t, f, false)
            };

        let plan = sched.plan_round(&draft_feats, &validator, &dense_cost);
        let k = plan.verify_draft_len().min(draft_toks.len());
        let target_preds = &oracle_stream[cursor..=cursor + k];

        let prov_out = if plan.is_unified() {
            let bonus_guess = if rng.next_unit() < 0.90 {
                oracle_stream[cursor + k]
            } else {
                oracle_stream[cursor + k].wrapping_add(31)
            };
            let (ptoks, pfeats) = synth_draft(
                &mut rng,
                &oracle_stream,
                cursor + k + 1,
                dense_cost.provisional_width,
                easy_regime,
            );
            Some(ProvisionalDraft {
                anchor_draft_len: k,
                assumed_bonus_tok: Some(bonus_guess),
                draft_tokens: ptoks,
                features: pfeats,
            })
        } else {
            None
        };

        let commit = sched.commit_round(
            RoundObservation {
                plan: &plan,
                draft_tokens: &draft_toks,
                draft_features: &draft_feats,
                target_preds,
                reused_provisional_input: reused_prov,
                provisional_out: prov_out,
            },
            &mut validator,
        );
        emitted_all.extend_from_slice(&commit.emitted_tokens);
        cursor += commit.emitted_tokens.len();
    }

    assert_eq!(sched.stats().rounds, 500);
    assert_eq!(
        emitted_all.as_slice(),
        &oracle_stream[..emitted_all.len()],
        "FuseSpec emitted stream must match greedy oracle with ZERO token mismatches"
    );
    assert!(sched.stats().provisional_hits > 50);
    assert!(sched.stats().provisional_misses > 10);
    assert!(sched.stats().draft_passes_saved >= sched.stats().provisional_hits - 1);
}

#[test]
fn fusespec_dense_kv_bound_vs_moe_regime_crossover() {
    let probs = [0.95, 0.93, 0.91, 0.89, 0.86, 0.83];

    // Dense model at 16K context: T(2K) << T(K) + T_draft -> FuseSpec wins clearly.
    let dense_16k = UnifiedCostModel {
        verify_cost: VerifyCostModel::dense_at_context(
            8.0, 262_144, 1_500.0, 16_384, 16, 0.12, 0.85,
        ),
        separate_draft_ms: 6.0,
        lora_overhead_per_tok_ms: 0.04,
        provisional_width: 4,
    };
    let cmp_dense = compare_fusespec_vs_separate(&probs, &dense_16k, 6);
    assert!(cmp_dense.unified_wins, "dense 16K should win: {cmp_dense}");
    assert!(
        cmp_dense.speedup_vs_static > 1.10,
        "expected >1.10x vs static on dense 16K: {cmp_dense}"
    );

    // Sparse MoE (N_exp = 256, top_k = 8): U(10) / U(6) is large -> unified pass loses.
    assert!(
        expected_unique_experts(256, 8, 10) / expected_unique_experts(256, 8, 6) > 1.5,
        "MoE unique expert ratio should exceed 1.5x"
    );
    let moe_256 = UnifiedCostModel {
        verify_cost: VerifyCostModel::Moe {
            t_fixed_ms: 2.5,
            t_per_unique_expert_ms: 0.30,
            num_experts: 256,
            top_k_experts: 8,
            per_tok_attn_ms: 0.04,
        },
        separate_draft_ms: 2.5,
        lora_overhead_per_tok_ms: 0.04,
        provisional_width: 4,
    };
    let cmp_moe = compare_fusespec_vs_separate(&probs, &moe_256, 6);
    assert!(!cmp_moe.unified_wins, "MoE 256x8 should not win: {cmp_moe}");
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        samples[n / 2]
    } else {
        f64::midpoint(samples[n / 2 - 1], samples[n / 2])
    }
}

fn measure_ctx_widths<B: DecoderBackend>(
    engine: &mut GenericDecoderEngine<B>,
    ctx_len: usize,
    vocab: usize,
    widths: &[usize],
    iters: usize,
) -> Result<(Vec<(usize, f64)>, f64)> {
    engine.reset();
    let prompt: Vec<u32> = (0..ctx_len)
        .map(|i| ((i % (vocab - 2)) + 1) as u32)
        .collect();
    let _ = engine.prefill(&prompt)?;
    engine.backend_mut().wait_idle()?;

    let mut measured = Vec::with_capacity(widths.len());
    let cap = engine.capacity();
    for &w in widths {
        let chunk: Vec<u32> = (0..w).map(|i| ((i + 7) % (vocab - 2) + 1) as u32).collect();
        let addr = DecoderKvAddressing::SingleSlot {
            slot: 0,
            pos0: ctx_len,
            global_base: 0,
            global_limit: cap,
        };
        engine
            .backend_mut()
            .forward_chunk(&chunk, addr, true, true, true)?;
        engine.backend_mut().wait_idle()?;

        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            engine
                .backend_mut()
                .forward_chunk(&chunk, addr, true, true, true)?;
            engine.backend_mut().wait_idle()?;
            times.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        measured.push((w, median_ms(&mut times)));
    }

    let draft_ms = if engine.has_dflash() {
        let mut rng = 0xD00D_F1A5_u64;
        let _ = engine
            .backend_mut()
            .draft_dflash_block(0, 1, 0.0, &mut rng)?;
        engine.backend_mut().wait_idle()?;
        let mut d_times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine
                .backend_mut()
                .draft_dflash_block(0, 1, 0.0, &mut rng)?;
            engine.backend_mut().wait_idle()?;
            d_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        median_ms(&mut d_times)
    } else {
        measured[0].1 * 0.25
    };
    Ok((measured, draft_ms))
}

#[test]
#[ignore = "live GPU benchmark: set SIPHON_MODEL (optional SIPHON_DFLASH, SIPHON_CTX_LENS, SIPHON_ITERS)"]
fn bench_fusespec_unified_pass_vs_separate() -> Result<()> {
    let model_path = std::env::var("SIPHON_MODEL").context(
        "set SIPHON_MODEL=/path/to/model to run bench_fusespec_unified_pass_vs_separate",
    )?;
    let dflash_path = std::env::var("SIPHON_DFLASH").ok();
    let ctx_lens: Vec<usize> = std::env::var("SIPHON_CTX_LENS")
        .unwrap_or_else(|_| "512,4096,16384".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    let iters: usize = std::env::var("SIPHON_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10)
        .max(3);

    let max_ctx = ctx_lens.iter().copied().max().unwrap_or(512);
    let opts = DecoderLoadOptions::bf16(max_ctx + 64, 1)
        .with_dflash(dflash_path.as_deref().map(Path::new));

    #[cfg(target_os = "macos")]
    let mut engine = siphon_runtime::decoder_engine::GenericMetalDecoderModel::load_with_options(
        Path::new(&model_path),
        opts,
    )?;
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let mut engine = siphon_runtime::decoder_engine::GenericCudaDecoderModel::load_with_options(
        Path::new(&model_path),
        opts,
    )?;
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let mut engine = siphon_runtime::decoder_engine::GenericCpuDecoderModel::load_with_options(
        Path::new(&model_path),
        opts,
    )?;

    let vocab = engine.arch_spec().vocab.max(16);
    println!(
        "=== FuseSpec Live Forward-Width Scaling Benchmark ===\nModel: {model_path}\nDevice: {} ({:.2} GiB weights, dflash={})",
        engine.device_name(),
        engine.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        engine.has_dflash()
    );
    println!(
        "{:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>10}",
        "CtxLen",
        "W=1(ms)",
        "W=4(ms)",
        "W=8(ms)",
        "W=16(ms)",
        "W8/W4",
        "W16/W8",
        "Draft(ms)",
        "FuseSpeed"
    );

    let widths = [1usize, 4, 8, 16];
    let assumed_probs = [0.92, 0.90, 0.88, 0.85, 0.82, 0.78, 0.75];

    for &ctx_len in &ctx_lens {
        let (measured_points, draft_ms) =
            measure_ctx_widths(&mut engine, ctx_len, vocab, &widths, iters)?;
        let cost = UnifiedCostModel {
            verify_cost: VerifyCostModel::empirical(measured_points.clone()),
            separate_draft_ms: draft_ms,
            lora_overhead_per_tok_ms: 0.03,
            provisional_width: 4,
        };
        let cmp = compare_fusespec_vs_separate(&assumed_probs, &cost, 7);
        let (t1, t4, t8, t16) = (
            measured_points[0].1,
            measured_points[1].1,
            measured_points[2].1,
            measured_points[3].1,
        );
        println!(
            "{:>7} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.2}x {:>7.2}x {:>9.2} {:>9.2}x",
            ctx_len,
            t1,
            t4,
            t8,
            t16,
            t8 / t4.max(1e-6),
            t16 / t8.max(1e-6),
            draft_ms,
            cmp.speedup_vs_adaptive
        );
    }

    Ok(())
}
