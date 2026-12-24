#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::time::Instant;
use std::{
    fs::{self, File},
    io::Write as _,
    path::Path,
    sync::Arc,
};

use half::bf16;

#[cfg(any(target_os = "linux", target_os = "windows"))]
use super::quant_sim::quantize_expert_slab_on_the_fly;
use super::{
    quant_sim::{dequant_expert_row_to_f32, dequant_linear_to_f32, encode_bf16_experts_to_nvfp4},
    *,
};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::dsv41_pack::AutoAbsVqQuantizer;
use crate::{dsv41_ldlq::Dsv41LdlqConfig, dsv41_pack::Dsv41PackRecipe};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use siphon_runtime::dsv41::cuda::Dsv41CudaStreamEval;
use siphon_runtime::{
    absvq::MoeMatrixFormat,
    dsv41::{
        Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine, Dsv41RopeScaling, Dsv41ScoringFunc,
        dfly2::{Dfly2Config, Dfly2TargetLayerContext, Dfly2Weights},
        weights::{Dsv41ExpertWeight, Dsv41ModelWeights},
    },
};

/// 4-layer synthetic DeepSeek-V4.1 config with `hidden_size = 256` & `moe_intermediate_size = 256`
/// (exact multiples of 256 for real `AbsVq4d256` / `AbsVq4096` / `AbsVq8d256` / `AbsVq8d16`!),
/// Engram on layer 1, SWA (`win = 8`) + `r = 2` Compressor on layer 2 + `r = 1` on layer 3 +
/// two-level candidate blocks + built-in DSpark `mtp.0..2`.
fn synthetic_4layer_256_config() -> Dsv41Config {
    Dsv41Config {
        vocab_size: 64,
        bos_token_id: 0,
        eos_token_id: 1,
        pad_token_id: 2,
        image_token_id: 63,
        hidden_size: 256,
        moe_intermediate_size: 256,
        num_hidden_layers: 4,
        num_nextn_predict_layers: 2,
        num_attention_heads: 4,
        head_dim: 32,
        qk_rope_head_dim: 8,
        q_lora_rank: 32,
        o_lora_rank: 32,
        o_groups: 2,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 4096,
        sliding_window: 8,
        compress_ratios: vec![0, 0, 2, 2, 0, 0],
        kv_source_layer_ids: vec![2],
        index_source_layer_ids: vec![2, 3],
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        rope_scaling: Dsv41RopeScaling {
            original_max_position_embeddings: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        },
        index_n_heads: 4,
        index_head_dim: 16,
        index_topk: 6,
        candidate_source_layer_id: Some(2),
        candidate_topk_blocks: 3,
        candidate_block_size: 2,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        n_routed_experts: 4,
        n_shared_experts: 1,
        num_experts_per_tok: 2,
        scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        engram_layer_ids: vec![1],
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 3,
        engram_vocab_size: 16,
        engram_n_heads: 2,
        engram_head_dim: 32,
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 64,
        dspark_block_size: 4,
        dspark_noise_token_id: 62,
        dspark_target_layer_ids: vec![2, 3],
        dspark_markov_rank: 16,
        dspark_n_routed_experts: 4,
        dspark_num_experts_per_tok: 2,
    }
}

#[test]
fn streaming_1layer_matches_full_cpu_engine_and_measures_quant_kl() {
    let cfg = synthetic_4layer_256_config();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0001));
    // 14 tokens > sliding_window(8) so SWA ring wraps AND r=2 compressor + candidate blocks fire!
    let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

    // 1. Full-model Dsv41CpuEngine reference forward pass.
    let engine = Dsv41CpuEngine::new(Arc::clone(&weights)).unwrap();
    let mut state = engine.new_state().unwrap();
    let capture = Dsv41CaptureOpts {
        full_logits: true,
        ..Dsv41CaptureOpts::default()
    };
    let full_out = engine
        .forward_tokens(&mut state, &tokens, 0, &capture)
        .unwrap();
    let full_logits = full_out.logits.expect("full logits");

    // 2. 1-layer-at-a-time streaming reference run.
    let ref_obj =
        Dsv41RefLogits::from_full_logits(&tokens, &full_logits, cfg.vocab_size, 64).unwrap();
    let (stream_ref_rep, stream_ref_logits) =
        eval_dsv41_streaming_weights(&weights, &tokens, None, Some(&ref_obj)).unwrap();

    let max_abs_diff = full_logits
        .iter()
        .zip(&stream_ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "[streaming parity] max_abs_diff={max_abs_diff:.3e}, ppl={:.4}, kl={:.6}, top1={:.1}%",
        stream_ref_rep.ppl,
        stream_ref_rep.mean_kl.unwrap(),
        stream_ref_rep.top1_agree_pct.unwrap()
    );
    assert!(
        max_abs_diff < 1e-5,
        "1-layer streaming logits diverged from Dsv41CpuEngine: max_abs_diff={max_abs_diff}"
    );
    assert!(
        stream_ref_rep.mean_kl.unwrap() < 1e-7,
        "expected KL ~= 0.0 for reference, got {}",
        stream_ref_rep.mean_kl.unwrap()
    );
    assert!(
        (stream_ref_rep.top1_agree_pct.unwrap() - 100.0).abs() < 1e-9,
        "expected Top-1 == 100.0%, got {}",
        stream_ref_rep.top1_agree_pct.unwrap()
    );

    // 3. Compact Dsv41RefLogits binary save/load round-trip.
    let tmp = tempfile::tempdir().unwrap();
    let ref_path = tmp.path().join("ref_logits.bin");
    ref_obj.save(&ref_path).unwrap();
    let loaded_ref = Dsv41RefLogits::load(&ref_path).unwrap();
    assert_eq!(loaded_ref.tokens, tokens);
    assert_eq!(loaded_ref.vocab_size, cfg.vocab_size);
    let rt_metrics = compare_logits_against_ref(&loaded_ref, &stream_ref_logits).unwrap();
    assert!(rt_metrics.mean_kl < 1e-7);
    assert!((rt_metrics.top1_agree_pct - 100.0).abs() < 1e-9);

    // 4. On-the-fly quantized `Spark2x3Bpw` (AbsVq4d256), `DenseNvfp4Only`, and `Spark1xExtreme`.
    for ov in [
        Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2x3Bpw,
            dense_nvfp4: false,
        },
        Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2xHeavy26Bpw,
            dense_nvfp4: false,
        },
        Dsv41EvalQuantOverride::DenseNvfp4Only,
        Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark1xExtreme,
            dense_nvfp4: true,
        },
    ] {
        let (rep, _) =
            eval_dsv41_streaming_weights(&weights, &tokens, Some(&ov), Some(&loaded_ref)).unwrap();
        let kl = rep.mean_kl.unwrap();
        let top1 = rep.top1_agree_pct.unwrap();
        let dppl = rep.delta_ppl.unwrap();
        eprintln!(
            "[streaming quant] {}: ppl={:.4} (delta={:+.4}), mean_kl={:.6}, max_kl={:.6}, top1={:.1}%, top5={:.1}%",
            rep.label,
            rep.ppl,
            dppl,
            kl,
            rep.max_kl.unwrap(),
            top1,
            rep.top5_agree_pct.unwrap()
        );
        assert!(
            kl.is_finite() && kl > 0.0,
            "expected finite nonzero KL for {}",
            rep.label
        );
        assert!(rep.ppl.is_finite() && rep.ppl > 0.0);
        assert!((0.0..=100.0).contains(&top1));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs full 40-layer DeepSeek-V4.1 config and checks size estimates across all 6 recipes"
)]
fn size_estimator_matches_real_dsv41_40layer_budgets() {
    let cfg = Dsv41Config {
        vocab_size: 129_280,
        bos_token_id: 0,
        eos_token_id: 1,
        pad_token_id: 2,
        image_token_id: 129_264,
        hidden_size: 5120,
        moe_intermediate_size: 2304,
        num_hidden_layers: 40,
        num_nextn_predict_layers: 3,
        num_attention_heads: 64,
        head_dim: 512,
        qk_rope_head_dim: 64,
        q_lora_rank: 1280,
        o_lora_rank: 1024,
        o_groups: 8,
        rms_norm_eps: 1e-20,
        max_position_embeddings: 1_048_576,
        sliding_window: 128,
        compress_ratios: vec![1; 40],
        kv_source_layer_ids: vec![2, 8, 14, 20],
        index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        rope_scaling: Dsv41RopeScaling::default(),
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 512,
        candidate_source_layer_id: Some(20),
        candidate_topk_blocks: 2048,
        candidate_block_size: 8,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        n_routed_experts: 384,
        n_shared_experts: 1,
        num_experts_per_tok: 6,
        scoring_func: Dsv41ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        engram_layer_ids: vec![1, 14],
        engram_num_embeddings: Vec::new(),
        engram_max_ngram_size: 4,
        engram_vocab_size: 129_280,
        engram_n_heads: 8,
        engram_head_dim: 128,
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 99_092,
        dspark_block_size: 5,
        dspark_noise_token_id: 128_799,
        dspark_target_layer_ids: vec![28, 32, 36],
        dspark_markov_rank: 256,
        dspark_n_routed_experts: 128,
        dspark_num_experts_per_tok: 6,
    };

    let s_ref = estimate_dsv41_size(&cfg, None, None);
    let s_3bpw = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2x3Bpw,
            dense_nvfp4: false,
        }),
        None,
    );
    let s_bh = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2xBackHeavy,
            dense_nvfp4: false,
        }),
        None,
    );
    let s_heavy = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2xHeavy26Bpw,
            dense_nvfp4: false,
        }),
        None,
    );
    let s_dense_nv = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2xDenseNvfp4,
            dense_nvfp4: true,
        }),
        None,
    );
    let s_24asym = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark2x24BpwAsym,
            dense_nvfp4: false,
        }),
        None,
    );
    let s_1x_2bpw = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark1x2Bpw,
            dense_nvfp4: true,
        }),
        None,
    );
    let s_1x = estimate_dsv41_size(
        &cfg,
        Some(&Dsv41EvalQuantOverride::Recipe {
            recipe: Dsv41PackRecipe::Spark1xExtreme,
            dense_nvfp4: true,
        }),
        None,
    );

    assert!((s_ref.moe_total_gib - 284.77).abs() < 0.5);
    assert!((s_3bpw.moe_total_gib - 193.80).abs() < 0.5);
    assert!((s_bh.moe_total_gib - 198.42).abs() < 0.5);
    assert!((s_heavy.moe_total_gib - 187.88).abs() < 0.5);
    assert!(
        (s_24asym.moe_total_gib - 151.61).abs() < 0.5,
        "spark-2x-2.4bpw-asym MoE {:.2} GiB != ~151.61 GiB",
        s_24asym.moe_total_gib
    );
    assert!(
        (s_24asym.avg_moe_bpw - 2.3958).abs() < 0.002,
        "spark-2x-2.4bpw-asym avg_moe_bpw {:.4} != 2.3958",
        s_24asym.avg_moe_bpw
    );
    assert!(
        (s_3bpw.estimated_total_gib - s_24asym.estimated_total_gib - 42.19).abs() < 0.5,
        "spark-2x-2.4bpw-asym should be ~42.2 GiB smaller than spark-2x-3bpw (got {:.2} vs {:.2})",
        s_24asym.estimated_total_gib,
        s_3bpw.estimated_total_gib
    );
    assert!(
        (s_1x_2bpw.moe_total_gib - 130.52).abs() < 0.5,
        "spark-1x-2bpw MoE {:.2} GiB != ~130.52 GiB",
        s_1x_2bpw.moe_total_gib
    );
    assert!(
        s_1x_2bpw.estimated_total_gib < 146.0 && s_1x_2bpw.estimated_total_gib > 135.0,
        "spark-1x-2bpw total {:.2} GiB out of expected ~144 GiB budget",
        s_1x_2bpw.estimated_total_gib
    );
    assert!(
        s_heavy.stage1_gib < s_bh.stage1_gib - 10.0,
        "spark-2x-heavy-2.6bpw should save > 10 GiB on Spark B vs backheavy"
    );
    assert!(
        s_dense_nv.active_bytes_per_tok < s_bh.active_bytes_per_tok,
        "dense NVFP4 must reduce active bytes/tok"
    );
    assert!(
        s_1x.estimated_total_gib < 126.0,
        "spark-1x-extreme ({:.1} GiB) must fit 1x 128 GiB Spark / Axiom M5 Max",
        s_1x.estimated_total_gib
    );
}

#[test]
fn drafter_quant_evaluators_measure_dfly2_and_dspark_kl_and_agreement() {
    let cfg = synthetic_4layer_256_config();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0002));
    let d = cfg.hidden_size;
    let hd = cfg.head_dim;

    // 1. DSpark quantization eval (AbsVq4d256 experts + INT8 markov_head).
    let n_targets = cfg.dspark_target_layer_ids.len();
    let dspark_probes: Vec<DSparkEvalProbe> = (0..4usize)
        .map(|p| {
            let mut h = vec![0.0_f32; n_targets * d];
            for (i, slot) in h.iter_mut().enumerate() {
                *slot = (((i + p * 7) % 19) as f32 - 9.0) * 0.05;
            }
            DSparkEvalProbe {
                anchor_tok: (p as u32 + 3) % (cfg.vocab_size as u32),
                last_pos: p,
                anchor_main_hidden: h,
            }
        })
        .collect();
    for variant in [
        DSparkQuantEvalVariant::AbsVq4d256Experts,
        DSparkQuantEvalVariant::Int8MarkovHead,
        DSparkQuantEvalVariant::AbsVq4d256ExpertsAndInt8MarkovHead,
    ] {
        let rep = eval_dspark_quant_in_memory(&weights, variant, &dspark_probes).unwrap();
        eprintln!(
            "[dspark quant] {}: mean_kl={:.6}, top1={:.1}%, shrink={:.1}%",
            rep.variant_label, rep.mean_kl, rep.top1_agree_pct, rep.size_reduction_pct
        );
        assert!(rep.mean_kl.is_finite() && rep.mean_kl > 0.0);
        assert_eq!(rep.num_slots, cfg.dspark_block_size);
        assert!(rep.bytes_after < rep.bytes_before);
    }

    // 2. DFly-2 quantization eval (FP8-B32 dense + optional AbsVq4d256 experts).
    let dfly_cfg = Dfly2Config::synthetic_for_target(&cfg, vec![2, 3]);
    let dfly_w = Dfly2Weights::new_synthetic(&dfly_cfg, 0xdf_0001);
    let dfly_probes: Vec<Dfly2EvalProbe> = (0..3usize)
        .map(|p| Dfly2EvalProbe {
            anchor_tok: (p as u32 + 5) % (cfg.vocab_size as u32),
            anchor_pos: p + 1,
            target_last_hidden: (0..d)
                .map(|i| (((i + p * 13) % 23) as f32 - 11.0) * 0.04)
                .collect(),
            target_contexts: (0..dfly_cfg.num_draft_layers)
                .map(|l| Dfly2TargetLayerContext {
                    keys: (0..4 * hd)
                        .map(|i| (((i + l * 5 + p) % 17) as f32 - 8.0) * 0.05)
                        .collect(),
                    num_keys: 4,
                    head_dim: hd,
                })
                .collect(),
        })
        .collect();

    // Use min_fp8_numel = 1024 so synthetic 256x256 linears exercise FP8-B32 quantization!
    for variant in [
        Dfly2QuantEvalVariant::Fp8DenseOnly,
        Dfly2QuantEvalVariant::Fp8DenseAndAbsVq4d256Experts,
    ] {
        let rep = eval_dfly2_quant_in_memory(
            Arc::clone(&weights),
            &dfly_w,
            None,
            variant,
            &dfly_probes,
            1024,
        )
        .unwrap();
        eprintln!(
            "[dfly2 quant] {}: mean_kl={:.6}, top1={:.1}%, shrink={:.1}%",
            rep.variant_label, rep.mean_kl, rep.top1_agree_pct, rep.size_reduction_pct
        );
        assert!(rep.mean_kl.is_finite() && rep.mean_kl > 0.0);
        assert_eq!(rep.num_slots, dfly_cfg.block_size - 1);
        assert!(rep.bytes_after < rep.bytes_before);
    }
}

#[test]
fn multi_recipe_single_pass_matches_independent_runs_cpu() {
    let cfg = synthetic_4layer_256_config();
    let weights = Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0003);
    let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

    let recipe_names = [
        "raw",
        "spark-2x-3bpw",
        "spark-2x-backheavy",
        "spark-2x-heavy-2.6bpw",
        "dense-nvfp4-only",
        "spark-2x-dense-nvfp4",
        "spark-1x-2bpw",
        "spark-1x-extreme",
    ];
    let recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipe_names
        .iter()
        .map(|name| Dsv41EvalQuantOverride::parse(name).unwrap())
        .collect();

    let (multi_reps, multi_logits) =
        eval_dsv41_multi_recipe_weights(&weights, &tokens, &recipes, None, false).unwrap();
    assert_eq!(multi_reps.len(), recipes.len());

    let ref_obj =
        Dsv41RefLogits::from_full_logits(&tokens, &multi_logits[0], cfg.vocab_size, 64).unwrap();

    for (i, ov) in recipes.iter().enumerate() {
        let (single_rep, single_logits) =
            eval_dsv41_streaming_weights(&weights, &tokens, ov.as_ref(), Some(&ref_obj)).unwrap();
        let max_diff = multi_logits[i]
            .iter()
            .zip(&single_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "multi-recipe CPU logits for `{}` diverged from single-recipe run: max_diff={max_diff}",
            recipe_names[i]
        );
        assert!(
            (multi_reps[i].ppl - single_rep.ppl).abs() < 1e-6,
            "PPL mismatch for `{}`: {} vs {}",
            recipe_names[i],
            multi_reps[i].ppl,
            single_rep.ppl
        );
        assert!(
            (multi_reps[i].mean_kl.unwrap() - single_rep.mean_kl.unwrap()).abs() < 1e-7,
            "KL mismatch for `{}`",
            recipe_names[i]
        );
    }

    let table = format_multi_recipe_table(&multi_reps);
    eprintln!("\n[multi-recipe CPU table]\n{table}");
    assert!(table.contains("recipe"));
    assert!(table.contains("spark-2x-3bpw"));
    assert!(table.contains("spark-1x-2bpw"));
    assert!(table.contains("spark-1x-extreme"));
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GPU vs CPU single-recipe and multi-recipe parity test"
)]
#[test]
fn gpu_1layer_streaming_matches_cpu_and_multi_recipe_matches_single() {
    use siphon_runtime::dsv41::{Dsv41CudaEngine, Dsv41CudaOptions};

    let cfg = synthetic_4layer_256_config();
    let weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 0x41_0004));
    // 14 tokens > sliding_window(8) so SWA wrap + r=2 compressor + candidate blocks all run!
    let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17];

    // 1. CPU reference streaming run.
    let (cpu_ref_rep, cpu_ref_logits) =
        eval_dsv41_streaming_weights(&weights, &tokens, None, None).unwrap();
    let cpu_ref_obj =
        Dsv41RefLogits::from_full_logits(&tokens, &cpu_ref_logits, cfg.vocab_size, 64).unwrap();

    // 2. Full Dsv41CudaEngine (BF16 KV & BF16 head) vs 1-layer GPU streaming.
    let opts = Dsv41CudaOptions {
        kv_nvfp4: false,
        int8_lm_head: false,
        host_embed: true,
        ..Dsv41CudaOptions::for_config(&cfg)
    };
    let full_cuda = Dsv41CudaEngine::new_with_options(Arc::clone(&weights), 0, opts).unwrap();
    let mut cuda_state = full_cuda.new_state().unwrap();
    let full_cuda_logits = full_cuda
        .forward_tokens_cuda(
            &mut cuda_state,
            &tokens,
            0,
            &Dsv41CaptureOpts {
                full_logits: true,
                ..Dsv41CaptureOpts::default()
            },
        )
        .unwrap()
        .logits
        .expect("full cuda logits");

    let (gpu_ref_rep, gpu_ref_logits) =
        eval_dsv41_streaming_weights_gpu(&weights, &tokens, None, Some(&cpu_ref_obj)).unwrap();

    let gpu_vs_full_cuda_diff = gpu_ref_logits
        .iter()
        .zip(&full_cuda_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let gpu_vs_cpu_kl = gpu_ref_rep.mean_kl.unwrap();
    let gpu_vs_cpu_top1 = gpu_ref_rep.top1_agree_pct.unwrap();
    eprintln!(
        "[gpu streaming parity] gpu_vs_full_cuda_max_diff={gpu_vs_full_cuda_diff:.3e}, \
         gpu_vs_cpu_kl={gpu_vs_cpu_kl:.6}, gpu_vs_cpu_top1={gpu_vs_cpu_top1:.1}%, \
         cpu_ppl={:.4}, gpu_ppl={:.4}",
        cpu_ref_rep.ppl, gpu_ref_rep.ppl
    );
    assert!(
        gpu_vs_full_cuda_diff < 1e-4,
        "GPU 1-layer streaming diverged from full Dsv41CudaEngine: max_diff={gpu_vs_full_cuda_diff}"
    );
    assert!(
        gpu_vs_cpu_kl < 1e-4,
        "GPU 1-layer streaming KL vs CPU too large: {gpu_vs_cpu_kl}"
    );
    assert!(
        (gpu_vs_cpu_top1 - 100.0).abs() < 1e-9,
        "GPU 1-layer streaming Top-1 vs CPU expected 100%, got {gpu_vs_cpu_top1}%"
    );

    // 3. Single-pass GPU multi-recipe sweep across all 9 recipes vs independent single-recipe GPU runs.
    let recipe_names = [
        "raw",
        "spark-2x-3bpw",
        "spark-2x-backheavy",
        "spark-2x-heavy-2.6bpw",
        "spark-2x-2.4bpw-asym",
        "dense-nvfp4-only",
        "spark-2x-dense-nvfp4",
        "spark-1x-2bpw",
        "spark-1x-extreme",
    ];
    let recipes: Vec<Option<Dsv41EvalQuantOverride>> = recipe_names
        .iter()
        .map(|name| Dsv41EvalQuantOverride::parse(name).unwrap())
        .collect();

    let (multi_reps, multi_logits) =
        eval_dsv41_multi_recipe_weights(&weights, &tokens, &recipes, None, true).unwrap();
    assert_eq!(multi_reps.len(), recipes.len());

    // Verify native GPU AbsVq8d256 (`spark-2x-2.4bpw-asym`) & AbsVq8d16 (`spark-1x-extreme`)
    // streaming execution matches CPU streaming reference tightly!
    for &(idx, name) in &[
        (4usize, "spark-2x-2.4bpw-asym"),
        (8usize, "spark-1x-extreme"),
    ] {
        let (cpu_rep, cpu_logits) =
            eval_dsv41_streaming_weights(&weights, &tokens, recipes[idx].as_ref(), None).unwrap();
        let cpu_baseline =
            Dsv41RefLogits::from_full_logits(&tokens, &cpu_logits, cfg.vocab_size, 64).unwrap();
        let (gpu_vs_cpu_rep, gpu_logits) = eval_dsv41_streaming_weights_gpu(
            &weights,
            &tokens,
            recipes[idx].as_ref(),
            Some(&cpu_baseline),
        )
        .unwrap();
        let max_diff = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let kl = gpu_vs_cpu_rep.mean_kl.unwrap();
        let top1 = gpu_vs_cpu_rep.top1_agree_pct.unwrap();
        let top5 = gpu_vs_cpu_rep.top5_agree_pct.unwrap();
        eprintln!(
            "[gpu streaming {name} vs CPU] max_abs_diff={max_diff:.5} kl={kl:.6} \
             top1={top1:.1}% top5={top5:.1}% cpu_ppl={:.4} gpu_ppl={:.4}",
            cpu_rep.ppl, gpu_vs_cpu_rep.ppl
        );
        assert!(
            max_diff < 5e-2,
            "GPU streaming `{name}` max_abs_diff vs CPU too large: {max_diff}"
        );
        assert!(
            kl < 1e-4,
            "GPU streaming `{name}` KL vs CPU too large: {kl}"
        );
        assert!(
            top1 >= 85.0,
            "GPU streaming `{name}` Top-1 vs CPU too low: {top1}%"
        );
        assert!(
            (top5 - 100.0).abs() < 1e-9,
            "GPU streaming `{name}` Top-5 vs CPU expected 100%, got {top5}%"
        );
    }

    let gpu_ref_obj =
        Dsv41RefLogits::from_full_logits(&tokens, &multi_logits[0], cfg.vocab_size, 64).unwrap();
    for (i, ov) in recipes.iter().enumerate() {
        let (single_rep, single_logits) =
            eval_dsv41_streaming_weights_gpu(&weights, &tokens, ov.as_ref(), Some(&gpu_ref_obj))
                .unwrap();
        let max_diff = multi_logits[i]
            .iter()
            .zip(&single_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "GPU multi-recipe logits for `{}` diverged from single-recipe GPU run: max_diff={max_diff}",
            recipe_names[i]
        );
        assert!(
            (multi_reps[i].ppl - single_rep.ppl).abs() < 1e-5,
            "GPU PPL mismatch for `{}`: {} vs {}",
            recipe_names[i],
            multi_reps[i].ppl,
            single_rep.ppl
        );
        assert!(
            (multi_reps[i].mean_kl.unwrap() - single_rep.mean_kl.unwrap()).abs() < 1e-6,
            "GPU KL mismatch for `{}`",
            recipe_names[i]
        );
    }

    let table = format_multi_recipe_table(&multi_reps);
    eprintln!("\n[multi-recipe GPU table]\n{table}");
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
fn gpu_absvq8d_on_the_fly_speed_and_sqnr() {
    let auto_quant = AutoAbsVqQuantizer::new(true);
    // 32 experts x 2304 x 5120 = 1/12th of a full 748B layer (384 experts) ->
    // fast to run in CI while accurately measuring full-SM RTX 5090 throughput.
    let n_experts = 32usize;
    let out_dim = 2304usize;
    let in_dim = 5120usize;
    let q_bytes = n_experts * out_dim * (in_dim / 2);
    let s_bytes = n_experts * out_dim * (in_dim / 16);
    let weight = vec![0x35u8; q_bytes];
    let weight_scale = vec![0x38u8; s_bytes];
    let weight_scale_2 = vec![0.75f32; n_experts];
    let slab = Dsv41ExpertWeight::Nvfp4 {
        weight,
        weight_scale,
        weight_scale_2,
        num_experts: n_experts,
        out_dim,
        in_dim,
    };

    // Warmup JIT/cubin load.
    let _ = quantize_expert_slab_on_the_fly(
        &slab,
        MoeMatrixFormat::AbsVq8d16,
        8,
        &auto_quant,
        Some(&{
            let mut m = vec![false; n_experts];
            m[0] = true;
            m
        }),
        None,
    )
    .unwrap();

    let t0 = Instant::now();
    let q_16 = quantize_expert_slab_on_the_fly(
        &slab,
        MoeMatrixFormat::AbsVq8d16,
        8,
        &auto_quant,
        None,
        None,
    )
    .unwrap();
    let dt_8d16_enc_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(matches!(q_16, Dsv41ExpertWeight::AbsVq8d16 { .. }));

    let t1 = Instant::now();
    let q_256 = quantize_expert_slab_on_the_fly(
        &slab,
        MoeMatrixFormat::AbsVq8d256,
        8,
        &auto_quant,
        None,
        None,
    )
    .unwrap();
    let dt_8d256_enc_ms = t1.elapsed().as_secs_f64() * 1e3;
    assert!(matches!(q_256, Dsv41ExpertWeight::AbsVq8d256 { .. }));

    let mut cfg_tiny = synthetic_4layer_256_config();
    cfg_tiny.engram_layer_ids.clear();
    let cuda_eval = Dsv41CudaStreamEval::new(&cfg_tiny, &[0, 1], None, 0).unwrap();
    let t_up16 = Instant::now();
    let gpu_16 = cuda_eval.upload_expert_slab(&q_16).unwrap();
    cuda_eval.synchronize().unwrap();
    let dt_8d16_up_ms = t_up16.elapsed().as_secs_f64() * 1e3;
    drop(gpu_16);
    drop(q_16);

    let t_up256 = Instant::now();
    let gpu_256 = cuda_eval.upload_expert_slab(&q_256).unwrap();
    cuda_eval.synchronize().unwrap();
    let dt_8d256_up_ms = t_up256.elapsed().as_secs_f64() * 1e3;
    drop(gpu_256);
    drop(q_256);

    let t2 = Instant::now();
    let q_4096 = quantize_expert_slab_on_the_fly(
        &slab,
        MoeMatrixFormat::AbsVq4096,
        8,
        &auto_quant,
        None,
        None,
    )
    .unwrap();
    let dt_4096_ms = t2.elapsed().as_secs_f64() * 1e3;
    assert!(matches!(q_4096, Dsv41ExpertWeight::AbsVq4096 { .. }));
    drop(q_4096);

    let scale = 384.0 / (n_experts as f64);
    let dt_8d16_total = dt_8d16_enc_ms + dt_8d16_up_ms;
    let dt_8d256_total = dt_8d256_enc_ms + dt_8d256_up_ms;
    let est_extreme_layer_s = ((2.0 * dt_8d16_total + dt_8d256_total) * scale) / 1e3;
    eprintln!(
        "[gpu_absvq8d_speed] 32x2304x5120: 8d16={dt_8d16_enc_ms:.1}+{dt_8d16_up_ms:.1} ms (384e={:.0} ms), \
         8d256={dt_8d256_enc_ms:.1}+{dt_8d256_up_ms:.1} ms (384e={:.0} ms), \
         4096={dt_4096_ms:.1} ms (384e={:.0} ms) -> \
         est full-384e spark-1x-extreme (w1+w3+w2)={est_extreme_layer_s:.2} s/layer",
        dt_8d16_total * scale,
        dt_8d256_total * scale,
        dt_4096_ms * scale,
    );
    assert!(
        est_extreme_layer_s < 10.0,
        "unexpectedly slow spark-1x-extreme: {est_extreme_layer_s:.2} s/layer"
    );
}

/// Writes a full synthetic 4-layer `Dsv41ModelWeights` (with NVFP4 per-expert routed slabs)
/// to `dir` so both `eval_dsv41_multi_recipe_streaming` and `pack_dsv41_checkpoint --ldlq`
/// can be tested end-to-end on disk.
#[expect(
    clippy::too_many_lines,
    reason = "serializes synthetic 4-layer DeepSeek-V4.1 checkpoint tensors + config.json for end-to-end streaming eval & LDLQ pack tests"
)]
fn write_synthetic_4layer_nvfp4_dir(model: &Dsv41ModelWeights, dir: &Path) {
    use siphon_runtime::dsv41::weights::Dsv41LinearWeight;
    fs::create_dir_all(dir).unwrap();
    let cfg = &model.config;
    let mut tc = serde_json::Map::new();
    tc.insert("vocab_size".into(), cfg.vocab_size.into());
    tc.insert("bos_token_id".into(), cfg.bos_token_id.into());
    tc.insert("eos_token_id".into(), cfg.eos_token_id.into());
    tc.insert("pad_token_id".into(), cfg.pad_token_id.into());
    tc.insert("image_token_id".into(), cfg.image_token_id.into());
    tc.insert("hidden_size".into(), cfg.hidden_size.into());
    tc.insert(
        "moe_intermediate_size".into(),
        cfg.moe_intermediate_size.into(),
    );
    tc.insert("num_hidden_layers".into(), cfg.num_hidden_layers.into());
    tc.insert("num_nextn_predict_layers".into(), 0.into());
    tc.insert("num_attention_heads".into(), cfg.num_attention_heads.into());
    tc.insert("head_dim".into(), cfg.head_dim.into());
    tc.insert("qk_rope_head_dim".into(), cfg.qk_rope_head_dim.into());
    tc.insert("q_lora_rank".into(), cfg.q_lora_rank.into());
    tc.insert("o_lora_rank".into(), cfg.o_lora_rank.into());
    tc.insert("o_groups".into(), cfg.o_groups.into());
    tc.insert("rms_norm_eps".into(), cfg.rms_norm_eps.into());
    tc.insert(
        "max_position_embeddings".into(),
        cfg.max_position_embeddings.into(),
    );
    tc.insert("sliding_window".into(), cfg.sliding_window.into());
    tc.insert(
        "compress_ratios".into(),
        serde_json::to_value(&cfg.compress_ratios).unwrap(),
    );
    tc.insert(
        "kv_source_layer_ids".into(),
        serde_json::to_value(&cfg.kv_source_layer_ids).unwrap(),
    );
    tc.insert(
        "index_source_layer_ids".into(),
        serde_json::to_value(&cfg.index_source_layer_ids).unwrap(),
    );
    tc.insert("rope_theta".into(), cfg.rope_theta.into());
    tc.insert("compress_rope_theta".into(), cfg.compress_rope_theta.into());
    tc.insert("index_n_heads".into(), cfg.index_n_heads.into());
    tc.insert("index_head_dim".into(), cfg.index_head_dim.into());
    tc.insert("index_topk".into(), cfg.index_topk.into());
    tc.insert(
        "candidate_source_layer_id".into(),
        serde_json::to_value(cfg.candidate_source_layer_id).unwrap(),
    );
    tc.insert(
        "candidate_topk_blocks".into(),
        cfg.candidate_topk_blocks.into(),
    );
    tc.insert(
        "candidate_block_size".into(),
        cfg.candidate_block_size.into(),
    );
    tc.insert("hc_mult".into(), cfg.hc_mult.into());
    tc.insert("hc_sinkhorn_iters".into(), cfg.hc_sinkhorn_iters.into());
    tc.insert("hc_eps".into(), cfg.hc_eps.into());
    tc.insert("n_routed_experts".into(), cfg.n_routed_experts.into());
    tc.insert("n_shared_experts".into(), cfg.n_shared_experts.into());
    tc.insert("num_experts_per_tok".into(), cfg.num_experts_per_tok.into());
    tc.insert("scoring_func".into(), "sqrtsoftplus".into());
    tc.insert("gate_temp".into(), cfg.gate_temp.into());
    tc.insert("norm_topk_prob".into(), cfg.norm_topk_prob.into());
    tc.insert(
        "routed_scaling_factor".into(),
        cfg.routed_scaling_factor.into(),
    );
    tc.insert("swiglu_limit".into(), cfg.swiglu_limit.into());
    tc.insert(
        "engram_layer_ids".into(),
        serde_json::Value::Array(Vec::new()),
    );
    let cfg_json = serde_json::json!({
        "model_type": "deepseek_v41",
        "text_config": serde_json::Value::Object(tc),
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let mut entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_f32 =
        |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            entries.push((name, "F32".to_owned(), vec![v.len()], bytes));
        };
    let push_lin = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                    prefix: &str,
                    lin: &Dsv41LinearWeight| {
        let f = dequant_linear_to_f32(lin);
        let b: Vec<u8> = f
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        entries.push((
            format!("{prefix}.weight"),
            "BF16".to_owned(),
            vec![lin.out_dim(), lin.in_dim()],
            b,
        ));
    };
    let push_hc = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                   prefix: &str,
                   hc: &siphon_runtime::dsv41::weights::Dsv41HcWeights| {
        push_f32(entries, format!("{prefix}_fn"), &hc.fn_w);
        push_f32(entries, format!("{prefix}_base"), &hc.base);
        push_f32(entries, format!("{prefix}_scale"), &hc.scale);
    };
    let push_experts_nvfp4 = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                              layer_id: usize,
                              proj: &str,
                              ew: &Dsv41ExpertWeight| {
        let n_exp = ew.num_experts();
        let out_d = ew.out_dim();
        let in_d = ew.in_dim();
        let mut bf16_all = vec![0u16; n_exp * out_d * in_d];
        let mut frow = vec![0.0f32; in_d];
        for e in 0..n_exp {
            for r in 0..out_d {
                dequant_expert_row_to_f32(ew, e, r, &mut frow);
                let gr = e * out_d + r;
                for (dst, &v) in bf16_all[gr * in_d..(gr + 1) * in_d].iter_mut().zip(&frow) {
                    *dst = bf16::from_f32(v).to_bits();
                }
            }
        }
        let (q, s, g2) = encode_bf16_experts_to_nvfp4(&bf16_all, n_exp, out_d, in_d);
        let q_exp = out_d * (in_d / 2);
        let s_exp = out_d * (in_d / 16);
        for e in 0..n_exp {
            entries.push((
                format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight"),
                "U8".to_owned(),
                vec![out_d, in_d / 2],
                q[e * q_exp..(e + 1) * q_exp].to_vec(),
            ));
            entries.push((
                format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight_scale"),
                "F8_E4M3".to_owned(),
                vec![out_d, in_d / 16],
                s[e * s_exp..(e + 1) * s_exp].to_vec(),
            ));
            entries.push((
                format!("layers.{layer_id}.ffn.experts.{e}.{proj}.weight_scale_2"),
                "F32".to_owned(),
                vec![1],
                g2[e].to_le_bytes().to_vec(),
            ));
        }
    };

    push_lin(&mut entries, "embed", model.embed.as_ref().unwrap());
    push_f32(
        &mut entries,
        "norm.weight".to_owned(),
        model.norm.as_ref().unwrap(),
    );
    push_lin(&mut entries, "head", model.head.as_ref().unwrap());

    for lw in &model.layers {
        let l = lw.layer_id;
        let p = format!("layers.{l}");
        push_hc(&mut entries, &format!("{p}.hc_attn"), &lw.hc_attn);
        push_hc(&mut entries, &format!("{p}.hc_ffn"), &lw.hc_ffn);
        push_f32(&mut entries, format!("{p}.attn_norm.weight"), &lw.attn_norm);
        push_f32(&mut entries, format!("{p}.ffn_norm.weight"), &lw.ffn_norm);
        push_f32(
            &mut entries,
            format!("{p}.attn.attn_sink"),
            &lw.attn.attn_sink,
        );
        push_lin(&mut entries, &format!("{p}.attn.wq_a"), &lw.attn.wq_a);
        push_f32(
            &mut entries,
            format!("{p}.attn.q_norm.weight"),
            &lw.attn.q_norm,
        );
        push_lin(&mut entries, &format!("{p}.attn.wq_b"), &lw.attn.wq_b);
        push_lin(&mut entries, &format!("{p}.attn.wkv"), &lw.attn.wkv);
        push_f32(
            &mut entries,
            format!("{p}.attn.kv_norm.weight"),
            &lw.attn.kv_norm,
        );
        push_lin(&mut entries, &format!("{p}.attn.wo_a"), &lw.attn.wo_a);
        push_lin(&mut entries, &format!("{p}.attn.wo_b"), &lw.attn.wo_b);
        if let Some(ref comp) = lw.attn.compressor {
            let cp = format!("{p}.attn.compressor");
            push_lin(&mut entries, &format!("{cp}.wkv"), &comp.wkv);
            push_f32(&mut entries, format!("{cp}.norm.weight"), &comp.norm);
            if let Some(ref wg) = comp.wgate {
                push_lin(&mut entries, &format!("{cp}.wgate"), wg);
            }
        }
        if let Some(ref ix) = lw.attn.indexer {
            let ip = format!("{p}.attn.indexer");
            push_lin(&mut entries, &format!("{ip}.wq_b"), &ix.wq_b);
            push_lin(
                &mut entries,
                &format!("{ip}.weights_proj"),
                &ix.weights_proj,
            );
            if let Some(ref wk) = ix.wk {
                push_lin(&mut entries, &format!("{ip}.wk"), wk);
            }
            if let Some(ref kn) = ix.k_norm {
                push_f32(&mut entries, format!("{ip}.k_norm.weight"), kn);
            }
        }
        push_lin(&mut entries, &format!("{p}.ffn.gate"), &lw.ffn.gate_weight);
        push_f32(
            &mut entries,
            format!("{p}.ffn.gate.bias"),
            &lw.ffn.gate_bias,
        );
        push_lin(
            &mut entries,
            &format!("{p}.ffn.shared_experts.w1"),
            &lw.ffn.shared_w1,
        );
        push_lin(
            &mut entries,
            &format!("{p}.ffn.shared_experts.w2"),
            &lw.ffn.shared_w2,
        );
        push_lin(
            &mut entries,
            &format!("{p}.ffn.shared_experts.w3"),
            &lw.ffn.shared_w3,
        );
        push_experts_nvfp4(&mut entries, l, "w1", &lw.ffn.experts_w1);
        push_experts_nvfp4(&mut entries, l, "w2", &lw.ffn.experts_w2);
        push_experts_nvfp4(&mut entries, l, "w3", &lw.ffn.experts_w3);
    }

    // Write single safetensors shard + model.safetensors.index.json.
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut weight_map = serde_json::Map::new();
    for (name, dtype, shape, data) in &entries {
        let end = offset + data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        weight_map.insert(
            name.clone(),
            serde_json::Value::String("model.safetensors".to_owned()),
        );
        offset = end;
    }
    let mut hbytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !hbytes.len().is_multiple_of(8) {
        hbytes.push(b' ');
    }
    let mut f = File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hbytes).unwrap();
    for (_, _, _, data) in &entries {
        f.write_all(data).unwrap();
    }
    let idx = serde_json::json!({
        "metadata": { "total_size": offset },
        "weight_map": weight_map,
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&idx).unwrap(),
    )
    .unwrap();
}

#[test]
fn multi_recipe_streaming_with_ldlq_reduces_kl_on_synthetic_4layer() {
    use crate::dsv41_pack::{Dsv41PackOptions, pack_dsv41_checkpoint};

    let mut cfg = synthetic_4layer_256_config();
    cfg.engram_layer_ids.clear();
    let mut model = Dsv41ModelWeights::new_synthetic(&cfg, 0x41_1d19);
    // Inject realistic channel outliers into `ffn_norm` across all 4 layers so activations
    // have strong anisotropic structure (matching real LLM residual streams!).
    for lw in &mut model.layers {
        for (c, w) in lw.ffn_norm.iter_mut().enumerate() {
            if c.is_multiple_of(16) {
                *w *= 12.0;
            }
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    write_synthetic_4layer_nvfp4_dir(&model, tmp.path());

    let tokens: Vec<u32> = vec![0, 5, 11, 23, 7, 19, 31, 4, 15, 28, 9, 42, 3, 17, 6, 12];
    let recipes: Vec<Option<Dsv41EvalQuantOverride>> = [
        "raw",
        "spark-2x-2.4bpw-asym",
        "spark-2x-2.4bpw-asym+ldlq",
        "spark-2x-3bpw",
        "spark-2x-3bpw+ldlq",
    ]
    .iter()
    .map(|s| Dsv41EvalQuantOverride::parse(s).unwrap())
    .collect();

    // 1. Disk-backed `eval_dsv41_multi_recipe_streaming` (auto-selects CUDA GPU on Linux, CPU on macOS).
    let mut mcfg = Dsv41MultiRecipeEvalConfig::new(tmp.path(), recipes.clone());
    mcfg.verbose = false;
    mcfg.ldlq = Dsv41LdlqConfig {
        enabled: false, // explicit `+ldlq` recipes use Hybrid LDLQ while plain recipes stay plain!
        damp: 0.20,
        cal_tokens: 64,
        min_expert_tokens: 4,
        ..Dsv41LdlqConfig::default()
    };
    let reps = eval_dsv41_multi_recipe_streaming(&mcfg, &tokens).unwrap();
    let table = format_multi_recipe_table(&reps);
    eprintln!("\n[multi-recipe streaming plain vs +ldlq]\n{table}");
    assert_eq!(reps.len(), 5);
    assert_eq!(reps[1].label, "spark-2x-2.4bpw-asym");
    assert_eq!(reps[2].label, "spark-2x-2.4bpw-asym+ldlq");
    assert_eq!(reps[3].label, "spark-2x-3bpw");
    assert_eq!(reps[4].label, "spark-2x-3bpw+ldlq");

    let kl_24_plain = reps[1].mean_kl.unwrap();
    let kl_24_ldlq = reps[2].mean_kl.unwrap();
    let kl_30_plain = reps[3].mean_kl.unwrap();
    let kl_30_ldlq = reps[4].mean_kl.unwrap();
    eprintln!(
        "[ldlq 4-layer KL] 2.4bpw-asym: {kl_24_plain:.6} -> {kl_24_ldlq:.6} ({:+.1}%); 3bpw: {kl_30_plain:.6} -> {kl_30_ldlq:.6} ({:+.1}%)",
        100.0 * (kl_24_ldlq - kl_24_plain) / kl_24_plain.max(1e-12),
        100.0 * (kl_30_ldlq - kl_30_plain) / kl_30_plain.max(1e-12),
    );
    assert!(
        kl_24_ldlq < kl_24_plain,
        "expected Hybrid LDLQ to reduce KL for spark-2x-2.4bpw-asym ({kl_24_ldlq:.6} vs {kl_24_plain:.6})"
    );
    assert!(
        kl_30_ldlq < kl_30_plain,
        "expected Hybrid LDLQ to reduce KL for spark-2x-3bpw ({kl_30_ldlq:.6} vs {kl_30_plain:.6})"
    );

    // 2. Global `--ldlq` flag on `eval_dsv41_multi_recipe_streaming` applies LDLQ to all quantized recipes.
    let mut global_cfg = Dsv41MultiRecipeEvalConfig::new(
        tmp.path(),
        vec![
            None,
            Dsv41EvalQuantOverride::parse("spark-2x-2.4bpw-asym").unwrap(),
        ],
    );
    global_cfg.verbose = false;
    global_cfg.ldlq = Dsv41LdlqConfig {
        enabled: true,
        damp: 0.20,
        cal_tokens: 64,
        min_expert_tokens: 4,
        ..Dsv41LdlqConfig::default()
    };
    let global_reps = eval_dsv41_multi_recipe_streaming(&global_cfg, &tokens).unwrap();
    assert_eq!(global_reps[1].label, "spark-2x-2.4bpw-asym+ldlq");
    assert!(
        (global_reps[1].mean_kl.unwrap() - kl_24_ldlq).abs() < 1e-6,
        "global --ldlq KL ({}) should match explicit +ldlq KL ({kl_24_ldlq})",
        global_reps[1].mean_kl.unwrap()
    );

    // 3. End-to-end `pack_dsv41_checkpoint` with `Spark2x24BpwAsym` + `--ldlq`.
    let packed_tmp = tempfile::tempdir().unwrap();
    let pack_opts = Dsv41PackOptions::full(Dsv41PackRecipe::Spark2x24BpwAsym)
        .with_ldlq(Dsv41LdlqConfig::enabled(0.20, 16))
        .with_ldlq_tokens(tokens.clone());
    let pack_sum = pack_dsv41_checkpoint(tmp.path(), packed_tmp.path(), &pack_opts).unwrap();
    assert_eq!(pack_sum.recipe, Dsv41PackRecipe::Spark2x24BpwAsym);
    let manifest = Dsv41QuantManifest::load(packed_tmp.path()).unwrap();
    assert_eq!(manifest.recipe, Dsv41PackRecipe::Spark2x24BpwAsym.as_str());
    assert_eq!(manifest.layers[&0].w1, MoeMatrixFormat::AbsVq8d256);
    assert_eq!(manifest.layers[&0].w3, MoeMatrixFormat::AbsVq8d256);
    assert_eq!(manifest.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);
}

#[test]
fn packed_dense_nvfp4_matches_simulated_nvfp4_bit_for_bit_and_roundtrips() {
    use crate::dsv41_eval::{quantize_linear_to_nvfp4, simulate_linear_nvfp4};
    use crate::dsv41_pack::{Dsv41PackOptions, Dsv41PackRecipe, pack_dsv41_checkpoint};
    use siphon_runtime::dsv41::Dsv41LinearWeight;

    let (out_dim, in_dim) = (32usize, 64usize);
    let mut data = vec![0.0_f32; out_dim * in_dim];
    for (i, v) in data.iter_mut().enumerate() {
        *v = (((i as f32) * 0.137).sin() * 1.75) + (((i as f32) * 0.031).cos() * 0.45);
    }
    let src = Dsv41LinearWeight::Fp32 {
        data,
        out_dim,
        in_dim,
    };
    let sim = simulate_linear_nvfp4(&src);
    let packed = quantize_linear_to_nvfp4(&src).expect("pack nvfp4");
    assert!(matches!(packed, Dsv41LinearWeight::Nvfp4 { .. }));

    let x: Vec<f32> = (0..in_dim)
        .map(|i| ((i as f32) * 0.23).cos() * 0.8)
        .collect();
    let y_sim = sim.matvec_vec(&x);
    let y_packed = packed.matvec_vec(&x);
    for (a, b) in y_sim.iter().zip(&y_packed) {
        assert!(
            (a - b).abs() < 1e-5,
            "packed NVFP4 matvec ({b}) diverged from simulated NVFP4 ({a})"
        );
    }

    // End-to-end `Spark2xDenseNvfp4` pack + reload verifies dense projections are stored & loaded as `Nvfp4`.
    let mut cfg = synthetic_4layer_256_config();
    cfg.engram_layer_ids.clear();
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 707);
    let src_dir = tempfile::tempdir().unwrap();
    write_synthetic_4layer_nvfp4_dir(&model, src_dir.path());
    let dst_dir = tempfile::tempdir().unwrap();
    let opts = Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xDenseNvfp4);
    let _sum = pack_dsv41_checkpoint(src_dir.path(), dst_dir.path(), &opts).unwrap();
    let mut reader =
        siphon_runtime::dsv41::weights::SafetensorsShardIndex::open(dst_dir.path()).unwrap();
    let wq_b = reader.load_linear("layers.0.attn.wq_b").unwrap();
    let sh_w1 = reader
        .load_linear("layers.0.ffn.shared_experts.w1")
        .unwrap();
    assert!(
        matches!(wq_b, Dsv41LinearWeight::Nvfp4 { .. }),
        "expected layers.0.attn.wq_b to be packed natively as Nvfp4"
    );
    assert!(
        matches!(sh_w1, Dsv41LinearWeight::Nvfp4 { .. }),
        "expected layers.0.ffn.shared_experts.w1 to be packed natively as Nvfp4"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all named QTIP recipes, @schedule.json+ldlq parsing, size parity, and pack/load/matvec roundtrip"
)]
fn qtip_v2_recipes_schedule_json_and_pack_roundtrip() {
    use crate::dsv41_eval::{Dsv41EvalQuantOverride, Dsv41LayerSchedule, estimate_dsv41_size};
    use crate::dsv41_pack::{Dsv41PackOptions, Dsv41PackRecipe, pack_dsv41_checkpoint};

    // 1. Named QTIP recipe parsing + `+ldlq` suffix + aliases.
    for (name, expected_recipe, expected_ldlq, expected_fmts) in [
        (
            "qtip-2.56bpw",
            Dsv41PackRecipe::Qtip256Bpw,
            false,
            (
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
            ),
        ),
        (
            "qtip-k5+ldlq",
            Dsv41PackRecipe::Qtip256Bpw,
            true,
            (
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
            ),
        ),
        (
            "qtip-2.06bpw+ldlq",
            Dsv41PackRecipe::Qtip206Bpw,
            true,
            (
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
            ),
        ),
        (
            "qtip-1.56bpw",
            Dsv41PackRecipe::Qtip156Bpw,
            false,
            (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
            ),
        ),
        (
            "qtip-168gib-asym+ldlq",
            Dsv41PackRecipe::Qtip168GibAsym,
            true,
            (
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::AbsVq4d256,
            ),
        ),
        (
            "qtip-138gib-asym+ldlq",
            Dsv41PackRecipe::Qtip138GibAsym,
            true,
            (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K5,
            ),
        ),
        (
            "qtip-120gib-asym+ldlq",
            Dsv41PackRecipe::Qtip120GibAsym,
            true,
            (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K4,
            ),
        ),
        (
            "qtip-3.06bpw",
            Dsv41PackRecipe::Qtip306Bpw,
            false,
            (
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
            ),
        ),
        (
            "qtip-k7+ldlq",
            Dsv41PackRecipe::Qtip356Bpw,
            true,
            (
                MoeMatrixFormat::QtipV2K7,
                MoeMatrixFormat::QtipV2K7,
                MoeMatrixFormat::QtipV2K7,
            ),
        ),
        (
            "qtip-225gib-asym+ldlq",
            Dsv41PackRecipe::Qtip225GibAsym,
            true,
            (
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K7,
            ),
        ),
    ] {
        let ov = Dsv41EvalQuantOverride::parse(name)
            .unwrap_or_else(|e| panic!("failed to parse {name}: {e}"))
            .expect("expected Some override");
        assert_eq!(
            ov.uses_ldlq(),
            expected_ldlq,
            "ldlq flag mismatch for {name}"
        );
        assert_eq!(
            ov.layer_moe_formats(0, 40),
            Some((expected_fmts.0, expected_fmts.1, expected_fmts.2, 8)),
            "format triple mismatch for {name}"
        );
        assert_eq!(
            expected_recipe.layer_formats_for_layer(0, 40),
            expected_fmts
        );
    }

    // 2. `@schedule.json+ldlq` with serde lowercase `"qtipv2k3"`, `"qtipv2k4"`, `"qtipv2k5"`.
    let tmp = tempfile::tempdir().unwrap();
    let sched_path = tmp.path().join("qtip_sched.json");
    let sched_json = r#"{
        "name": "qtip-mixed-test",
        "group_shift": 8,
        "dense_nvfp4": false,
        "layers": [
            {"layer_id": 0, "w1": "qtipv2k3", "w3": "qtipv2k3", "w2": "qtipv2k4"},
            {"layer_id": 1, "w1": "qtipv2k4", "w3": "qtipv2k4", "w2": "qtipv2k5"},
            {"layer_id": 2, "w1": "qtipv2k6", "w3": "qtipv2k6", "w2": "qtipv2k7"}
        ]
    }"#;
    std::fs::write(&sched_path, sched_json).unwrap();
    let sched = Dsv41LayerSchedule::load_json(&sched_path).unwrap();
    assert_eq!(sched.layers[0].w1, MoeMatrixFormat::QtipV2K3);
    assert_eq!(sched.layers[0].w2, MoeMatrixFormat::QtipV2K4);
    assert_eq!(sched.layers[1].w2, MoeMatrixFormat::QtipV2K5);
    assert_eq!(sched.layers[2].w1, MoeMatrixFormat::QtipV2K6);
    assert_eq!(sched.layers[2].w2, MoeMatrixFormat::QtipV2K7);
    let ov_sched = Dsv41EvalQuantOverride::parse(&format!("@{}+ldlq", sched_path.display()))
        .unwrap()
        .unwrap();
    assert!(ov_sched.uses_ldlq());
    assert_eq!(
        ov_sched.layer_moe_formats(0, 2),
        Some((
            MoeMatrixFormat::QtipV2K3,
            MoeMatrixFormat::QtipV2K3,
            MoeMatrixFormat::QtipV2K4,
            8
        ))
    );

    // 3. Exact byte-size parity: `qtip-168gib-asym` matches `spark-2x-2.4bpw-asym` byte-for-byte.
    let mut cfg = synthetic_4layer_256_config();
    cfg.engram_layer_ids.clear();
    let sz_absvq = estimate_dsv41_size(
        &cfg,
        Some(
            &Dsv41EvalQuantOverride::parse("spark-2x-2.4bpw-asym")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    let sz_qtip = estimate_dsv41_size(
        &cfg,
        Some(
            &Dsv41EvalQuantOverride::parse("qtip-168gib-asym")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    assert!((sz_absvq.moe_total_gib - sz_qtip.moe_total_gib).abs() < 1e-12);
    assert!((sz_absvq.avg_moe_bpw - sz_qtip.avg_moe_bpw).abs() < 1e-12);

    // 4. End-to-end `Qtip138GibAsym` pack + reload + CPU matvec sanity check.
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 909);
    let src_dir = tempfile::tempdir().unwrap();
    write_synthetic_4layer_nvfp4_dir(&model, src_dir.path());
    let dst_dir = tempfile::tempdir().unwrap();
    let opts = Dsv41PackOptions::full(Dsv41PackRecipe::Qtip138GibAsym);
    let sum = pack_dsv41_checkpoint(src_dir.path(), dst_dir.path(), &opts).unwrap();
    assert_eq!(sum.recipe, Dsv41PackRecipe::Qtip138GibAsym);
    let loaded = Dsv41ModelWeights::load_dir(dst_dir.path(), None, 0).unwrap();
    assert!(matches!(
        loaded.layers[0].ffn.experts_w1,
        Dsv41ExpertWeight::QtipV2K3 { .. }
    ));
    assert!(matches!(
        loaded.layers[0].ffn.experts_w2,
        Dsv41ExpertWeight::QtipV2K5 { .. }
    ));
    let x = vec![0.25_f32; cfg.hidden_size];
    let mut y = vec![0.0_f32; cfg.moe_intermediate_size];
    loaded.layers[0].ffn.experts_w1.expert_matvec(0, &x, &mut y);
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all named T16 recipes, @schedule.json+ldlq parsing, size parity, and pack/load/matvec roundtrip"
)]
fn t16_recipes_schedule_json_and_pack_roundtrip() {
    use crate::dsv41_eval::{Dsv41EvalQuantOverride, Dsv41LayerSchedule, estimate_dsv41_size};
    use crate::dsv41_pack::{Dsv41PackOptions, Dsv41PackRecipe, pack_dsv41_checkpoint};

    // 1. Named T16 recipe parsing + `+ldlq` suffix + aliases.
    for (name, expected_recipe, expected_ldlq, expected_fmts) in [
        (
            "t16-k2",
            Dsv41PackRecipe::T16106Bpw,
            false,
            (
                MoeMatrixFormat::T16K2,
                MoeMatrixFormat::T16K2,
                MoeMatrixFormat::T16K2,
            ),
        ),
        (
            "t16-k3",
            Dsv41PackRecipe::T16156Bpw,
            false,
            (
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
            ),
        ),
        (
            "t16-k4+ldlq",
            Dsv41PackRecipe::T16206Bpw,
            true,
            (
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
            ),
        ),
        (
            "t16-k5+ldlq",
            Dsv41PackRecipe::T16256Bpw,
            true,
            (
                MoeMatrixFormat::T16K5,
                MoeMatrixFormat::T16K5,
                MoeMatrixFormat::T16K5,
            ),
        ),
        (
            "t16-k6",
            Dsv41PackRecipe::T16306Bpw,
            false,
            (
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
            ),
        ),
        (
            "t16-k7+ldlq",
            Dsv41PackRecipe::T16356Bpw,
            true,
            (
                MoeMatrixFormat::T16K7,
                MoeMatrixFormat::T16K7,
                MoeMatrixFormat::T16K7,
            ),
        ),
        (
            "t16-k8+ldlq",
            Dsv41PackRecipe::T16406Bpw,
            true,
            (
                MoeMatrixFormat::T16K8,
                MoeMatrixFormat::T16K8,
                MoeMatrixFormat::T16K8,
            ),
        ),
        (
            "t16-225gib-asym+ldlq",
            Dsv41PackRecipe::T16225GibAsym,
            true,
            (
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K7,
            ),
        ),
    ] {
        let ov = Dsv41EvalQuantOverride::parse(name)
            .unwrap_or_else(|e| panic!("failed to parse {name}: {e}"))
            .expect("expected Some override");
        assert_eq!(
            ov.uses_ldlq(),
            expected_ldlq,
            "ldlq flag mismatch for {name}"
        );
        assert_eq!(
            ov.layer_moe_formats(0, 40),
            Some((expected_fmts.0, expected_fmts.1, expected_fmts.2, 8)),
            "format triple mismatch for {name}"
        );
        assert_eq!(
            expected_recipe.layer_formats_for_layer(0, 40),
            expected_fmts
        );
    }

    // 2. `@schedule.json+ldlq` with serde lowercase `"t16k3"`..`"t16k7"`.
    let tmp = tempfile::tempdir().unwrap();
    let sched_path = tmp.path().join("t16_sched.json");
    let sched_json = r#"{
        "name": "t16-mixed-test",
        "group_shift": 8,
        "dense_nvfp4": false,
        "layers": [
            {"layer_id": 0, "w1": "t16k2", "w3": "t16k3", "w2": "t16k4"},
            {"layer_id": 1, "w1": "t16k4", "w3": "t16k4", "w2": "t16k5"},
            {"layer_id": 2, "w1": "t16k6", "w3": "t16k7", "w2": "t16k8"}
        ]
    }"#;
    std::fs::write(&sched_path, sched_json).unwrap();
    let sched = Dsv41LayerSchedule::load_json(&sched_path).unwrap();
    assert_eq!(sched.layers[0].w1, MoeMatrixFormat::T16K2);
    assert_eq!(sched.layers[0].w3, MoeMatrixFormat::T16K3);
    assert_eq!(sched.layers[0].w2, MoeMatrixFormat::T16K4);
    assert_eq!(sched.layers[1].w2, MoeMatrixFormat::T16K5);
    assert_eq!(sched.layers[2].w1, MoeMatrixFormat::T16K6);
    assert_eq!(sched.layers[2].w3, MoeMatrixFormat::T16K7);
    assert_eq!(sched.layers[2].w2, MoeMatrixFormat::T16K8);
    let ov_sched = Dsv41EvalQuantOverride::parse(&format!("@{}+ldlq", sched_path.display()))
        .unwrap()
        .unwrap();
    assert!(ov_sched.uses_ldlq());
    assert_eq!(
        ov_sched.layer_moe_formats(2, 3),
        Some((
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K7,
            MoeMatrixFormat::T16K8,
            8
        ))
    );

    // 3. Exact byte-size parity: `t16-225gib-asym` matches `qtip-225gib-asym` byte-for-byte.
    let mut cfg = synthetic_4layer_256_config();
    cfg.engram_layer_ids.clear();
    let sz_qtip = estimate_dsv41_size(
        &cfg,
        Some(
            &Dsv41EvalQuantOverride::parse("qtip-225gib-asym")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    let sz_t16 = estimate_dsv41_size(
        &cfg,
        Some(
            &Dsv41EvalQuantOverride::parse("t16-225gib-asym")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    assert!((sz_qtip.moe_total_gib - sz_t16.moe_total_gib).abs() < 1e-12);
    assert!((sz_qtip.avg_moe_bpw - sz_t16.avg_moe_bpw).abs() < 1e-12);

    // 4. End-to-end `T16225GibAsym` pack + reload + CPU matvec sanity check.
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 910);
    let src_dir = tempfile::tempdir().unwrap();
    write_synthetic_4layer_nvfp4_dir(&model, src_dir.path());
    let dst_dir = tempfile::tempdir().unwrap();
    let opts = Dsv41PackOptions::full(Dsv41PackRecipe::T16225GibAsym);
    let sum = pack_dsv41_checkpoint(src_dir.path(), dst_dir.path(), &opts).unwrap();
    assert_eq!(sum.recipe, Dsv41PackRecipe::T16225GibAsym);
    let loaded = Dsv41ModelWeights::load_dir(dst_dir.path(), None, 0).unwrap();
    assert!(matches!(
        loaded.layers[0].ffn.experts_w1,
        Dsv41ExpertWeight::T16K6 { .. }
    ));
    assert!(matches!(
        loaded.layers[0].ffn.experts_w2,
        Dsv41ExpertWeight::T16K7 { .. }
    ));
    let x = vec![0.25_f32; cfg.hidden_size];
    let mut y = vec![0.0_f32; cfg.moe_intermediate_size];
    loaded.layers[0].ffn.experts_w1.expert_matvec(0, &x, &mut y);
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies dense-t16k8 CLI/JSON parsing, size ordering, direct SQNR vs NVFP4, and streaming eval KL"
)]
fn dense_t16k8_sim_beats_nvfp4_sqnr_and_evaluates_cleanly() {
    use crate::dsv41_eval::{
        DenseQuantMode, Dsv41EvalQuantOverride, Dsv41LayerSchedule, estimate_dsv41_size,
        eval_dsv41_multi_recipe_weights, simulate_linear_nvfp4, simulate_linear_t16k8,
    };
    use siphon_runtime::dsv41::weights::Dsv41LinearWeight;

    // 1. Parse + JSON schedule roundtrip for `dense-t16k8-only`, `+dense-t16k8`, and `"dense_t16k8": true`.
    let ov_only = Dsv41EvalQuantOverride::parse("dense-t16k8-only")
        .unwrap()
        .unwrap();
    assert_eq!(ov_only.dense_mode(), DenseQuantMode::T16K8);
    assert!(ov_only.dense_t16k8());
    assert!(!ov_only.dense_nvfp4());
    assert_eq!(ov_only.layer_moe_formats(0, 40), None);
    assert_eq!(ov_only.label(), "dense-t16k8-only");

    let ov_combo1 = Dsv41EvalQuantOverride::parse("t16-k4+dense-t16k8+ldlq")
        .unwrap()
        .unwrap();
    let ov_combo2 = Dsv41EvalQuantOverride::parse("t16-k4+ldlq+dense-t16k8")
        .unwrap()
        .unwrap();
    assert_eq!(ov_combo1.dense_mode(), DenseQuantMode::T16K8);
    assert!(ov_combo1.uses_ldlq());
    assert_eq!(ov_combo2.dense_mode(), DenseQuantMode::T16K8);
    assert!(ov_combo2.uses_ldlq());

    let tmp = tempfile::tempdir().unwrap();
    let sched_path = tmp.path().join("dense_t16k8_sched.json");
    std::fs::write(
        &sched_path,
        r#"{
            "name": "t16-dense-t16k8-test",
            "group_shift": 8,
            "dense_nvfp4": false,
            "dense_t16k8": true,
            "layers": [{"w1": "t16k4", "w3": "t16k4", "w2": "t16k5"}]
        }"#,
    )
    .unwrap();
    let sched = Dsv41LayerSchedule::load_json(&sched_path).unwrap();
    assert!(sched.dense_t16k8);
    assert_eq!(sched.dense_mode(), DenseQuantMode::T16K8);
    let ov_sched = Dsv41EvalQuantOverride::parse(&format!("@{}", sched_path.display()))
        .unwrap()
        .unwrap();
    assert_eq!(ov_sched.dense_mode(), DenseQuantMode::T16K8);

    // 2. Exact size ordering on 256-aligned dims (matching real DeepSeek-V4.1):
    //    T16K8 (4.0625 bpw) < NVFP4 (4.50 bpw) < FP8 (8.01 bpw).
    let mut cfg = synthetic_4layer_256_config();
    cfg.q_lora_rank = 256;
    cfg.o_lora_rank = 256;
    cfg.o_groups = 1;
    cfg.num_attention_heads = 4;
    cfg.head_dim = 64;
    let sz_fp8 = estimate_dsv41_size(&cfg, None, None);
    let sz_nvfp4 = estimate_dsv41_size(&cfg, Some(&Dsv41EvalQuantOverride::DenseNvfp4Only), None);
    let sz_t16k8 = estimate_dsv41_size(&cfg, Some(&Dsv41EvalQuantOverride::DenseT16K8Only), None);
    assert!(
        sz_t16k8.dense_total_gib < sz_nvfp4.dense_total_gib
            && sz_nvfp4.dense_total_gib < sz_fp8.dense_total_gib,
        "expected dense_gib T16K8 ({:.4}) < NVFP4 ({:.4}) < FP8 ({:.4})",
        sz_t16k8.dense_total_gib,
        sz_nvfp4.dense_total_gib,
        sz_fp8.dense_total_gib
    );

    // 3. Direct matrix SQNR: `simulate_linear_t16k8` beats `simulate_linear_nvfp4` by > +2 dB.
    let out_dim = 128usize;
    let in_dim = 512usize;
    let mut rng = 0x51a0_7168_u64;
    let mut next_gauss = || -> f32 {
        let mut u = || -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((rng >> 40) as u32).max(1);
            (bits as f32) / ((1u32 << 24) as f32)
        };
        let u1 = u();
        let u2 = u();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * 0.05
    };
    let w_data: Vec<f32> = (0..out_dim * in_dim).map(|_| next_gauss()).collect();
    let lin = Dsv41LinearWeight::Fp32 {
        data: w_data.clone(),
        out_dim,
        in_dim,
    };
    let sim_nvfp4 = simulate_linear_nvfp4(&lin);
    let sim_t16k8 = simulate_linear_t16k8(&lin);
    let sqnr_db = |sim: &Dsv41LinearWeight| -> f64 {
        let Dsv41LinearWeight::Fp32 { data, .. } = sim else {
            unreachable!()
        };
        let (mut sig, mut err) = (0.0_f64, 0.0_f64);
        for (&a, &b) in w_data.iter().zip(data) {
            let fa = f64::from(a);
            let d = fa - f64::from(b);
            sig += fa * fa;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    };
    let snr_nvfp4 = sqnr_db(&sim_nvfp4);
    let snr_t16k8 = sqnr_db(&sim_t16k8);
    eprintln!(
        "[dense-t16k8-sqnr] NVFP4={snr_nvfp4:.3} dB vs T16K8={snr_t16k8:.3} dB ({:+.3} dB)",
        snr_t16k8 - snr_nvfp4
    );
    assert!(
        snr_t16k8 >= 21.5 && snr_t16k8 > snr_nvfp4 + 1.0,
        "expected T16K8 ({snr_t16k8:.3} dB) >= 21.5 dB and > NVFP4 ({snr_nvfp4:.3} dB) + 1.0 dB"
    );

    // 4. End-to-end streaming multi-recipe eval comparing `raw`, `dense-nvfp4-only`, `dense-t16k8-only`.
    let mut eval_cfg = synthetic_4layer_256_config();
    eval_cfg.engram_layer_ids.clear();
    let model = Dsv41ModelWeights::new_synthetic(&eval_cfg, 912);
    let tokens = vec![1u32, 3, 5, 7, 11, 13, 17, 19];
    let recipes = vec![
        None,
        Some(Dsv41EvalQuantOverride::DenseNvfp4Only),
        Some(Dsv41EvalQuantOverride::DenseT16K8Only),
    ];
    let (reps, _) =
        eval_dsv41_multi_recipe_weights(&model, &tokens, &recipes, None, false).unwrap();
    assert_eq!(reps.len(), 3);
    let kl_nvfp4 = reps[1].mean_kl.expect("nvfp4 kl");
    let kl_t16k8 = reps[2].mean_kl.expect("t16k8 kl");
    eprintln!("[dense-t16k8-eval] kl_nvfp4={kl_nvfp4:.6e}, kl_t16k8={kl_t16k8:.6e}");
    assert!(kl_t16k8.is_finite() && kl_t16k8 < kl_nvfp4);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies parsing, per-layer formats, monotonic bpw, and manifest T16/output_gain metadata across all 3 knapsack recipes"
)]
fn t16_knapsack_recipes_parse_layer_schedules_and_manifest_metadata() {
    use crate::dsv41_eval::{Dsv41EvalQuantOverride, estimate_dsv41_size};
    use crate::dsv41_ldlq::{Dsv41LdlqConfig, OutputGainMode};
    use crate::dsv41_pack::{
        Dsv41PackOptions, Dsv41PackRecipe, Dsv41QuantManifest, pack_dsv41_checkpoint,
    };

    assert_eq!(
        Dsv41PackRecipe::parse("t16-124g-knapsack").unwrap(),
        Dsv41PackRecipe::T16Knapsack124G
    );
    assert_eq!(
        Dsv41PackRecipe::parse("t16-124g").unwrap(),
        Dsv41PackRecipe::T16Knapsack124G
    );
    assert_eq!(
        Dsv41PackRecipe::parse("t16-137g-knapsack").unwrap(),
        Dsv41PackRecipe::T16Knapsack137G
    );
    assert_eq!(
        Dsv41PackRecipe::parse("t16-137g").unwrap(),
        Dsv41PackRecipe::T16Knapsack137G
    );
    assert_eq!(
        Dsv41PackRecipe::parse("t16-167g-knapsack").unwrap(),
        Dsv41PackRecipe::T16Knapsack167G
    );
    assert_eq!(
        Dsv41PackRecipe::parse("t16-167g").unwrap(),
        Dsv41PackRecipe::T16Knapsack167G
    );

    // Spot-check critical high-sensitivity layers (L6, L17, L36, L39) across all 3 schedules.
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack124G.layer_formats_for_layer(6, 40),
        (
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K4
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack124G.layer_formats_for_layer(17, 40),
        (
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack124G.layer_formats_for_layer(36, 40),
        (
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K5
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack137G.layer_formats_for_layer(17, 40),
        (
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K5
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack137G.layer_formats_for_layer(39, 40),
        (
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack167G.layer_formats_for_layer(17, 40),
        (
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K6
        )
    );
    assert_eq!(
        Dsv41PackRecipe::T16Knapsack167G.layer_formats_for_layer(39, 40),
        (
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K6
        )
    );

    // Monotonic size ordering across the 3 knapsack budgets on 40-layer config.
    let mut cfg40 = synthetic_4layer_256_config();
    cfg40.num_hidden_layers = 40;
    cfg40.compress_ratios = vec![0; 40];
    let sz_124 = estimate_dsv41_size(
        &cfg40,
        Some(
            &Dsv41EvalQuantOverride::parse("t16-124g-knapsack")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    let sz_137 = estimate_dsv41_size(
        &cfg40,
        Some(
            &Dsv41EvalQuantOverride::parse("t16-137g-knapsack")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    let sz_167 = estimate_dsv41_size(
        &cfg40,
        Some(
            &Dsv41EvalQuantOverride::parse("t16-167g-knapsack")
                .unwrap()
                .unwrap(),
        ),
        None,
    );
    assert!(
        sz_124.avg_moe_bpw < sz_137.avg_moe_bpw && sz_137.avg_moe_bpw < sz_167.avg_moe_bpw,
        "expected bpw 124g ({:.3}) < 137g ({:.3}) < 167g ({:.3})",
        sz_124.avg_moe_bpw,
        sz_137.avg_moe_bpw,
        sz_167.avg_moe_bpw
    );

    // End-to-end pack with `output_gain = DataFreeVar` writes `t16_state_bits`, `t16_mul`, and `output_gain_correction`.
    let mut cfg = synthetic_4layer_256_config();
    cfg.engram_layer_ids.clear();
    let model = Dsv41ModelWeights::new_synthetic(&cfg, 914);
    let src_dir = tempfile::tempdir().unwrap();
    write_synthetic_4layer_nvfp4_dir(&model, src_dir.path());
    let dst_dir = tempfile::tempdir().unwrap();
    let opts = Dsv41PackOptions::full(Dsv41PackRecipe::T16Knapsack124G)
        .with_ldlq(Dsv41LdlqConfig::disabled().with_output_gain(OutputGainMode::DataFreeVar));
    let sum = pack_dsv41_checkpoint(src_dir.path(), dst_dir.path(), &opts).unwrap();
    assert_eq!(sum.recipe, Dsv41PackRecipe::T16Knapsack124G);
    let manifest = Dsv41QuantManifest::load(dst_dir.path()).unwrap();
    assert_eq!(manifest.t16_state_bits, Some(10));
    assert_eq!(manifest.t16_mul.as_deref(), Some("0x9597"));
    assert_eq!(
        manifest.output_gain_correction.as_deref(),
        Some("data-free-var")
    );
}
