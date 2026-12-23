//! `siphon pack` (DeepSeek-V4.1 full/stage/delta + DFly-2 + Mistral 5) and
//! `siphon eval-dsv41` / `siphon eval-dsv41-ppl` (zero-bandwidth 1-layer-at-a-time streaming
//! PPL & KL-Divergence quantization lab + DFly-2 / DSpark drafter quant evaluator).

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use siphon_runtime::{
    dsv41_eval::{
        DEFAULT_OOD_EVAL_CORPUS, DSparkQuantEvalVariant, Dfly2QuantEvalVariant,
        Dsv41EvalQuantOverride, Dsv41MultiRecipeEvalConfig, Dsv41SensitivityProfile,
        Dsv41StreamingEvalConfig, eval_dfly2_quant_dirs, eval_dspark_quant_from_dir,
        eval_dsv41_multi_recipe_streaming, eval_dsv41_streaming,
        expert_freq::{ExpertFreqOptions, profile_dsv41_expert_freq_gpu_with_options},
        format_multi_recipe_table, profile_dsv41_layer_sensitivity, solve_dsv41_layer_knapsack,
    },
    dsv41_ldlq::{
        DEFAULT_LDLQ_CALIBRATION_CORPUS, DEFAULT_LDLQ_COMP_ALPHA, DEFAULT_LDLQ_COMP_DAMP,
        DEFAULT_LDLQ_HW2_SHRINKAGE, Dsv41LdlqConfig, OutputGainMode,
    },
    dsv41_pack::{
        Dsv41PackOptions, Dsv41PackRecipe, T16Codebook, pack_dfly2_dir, pack_dsv41_checkpoint,
    },
    dsv41_scale_distill::ScaleDistillMode,
};

use crate::worker;

const DSV41_PACK_RECIPES: &[&str] = &[
    "spark-2x-3bpw",
    "spark-2x-2.9bpw",
    "spark-2x-2.7bpw",
    "spark-2x-w2-nvfp4",
    "spark-2x-backheavy",
    "spark-2x-heavy-2.6bpw",
    "spark-2x-dense-nvfp4",
    "spark-2x-2.4bpw-asym",
    "spark-1x-2bpw",
    "spark-1x-extreme",
    "qtip-3.56bpw",
    "qtip-3.06bpw",
    "qtip-2.56bpw",
    "qtip-2.06bpw",
    "qtip-1.56bpw",
    "qtip-k3",
    "qtip-k4",
    "qtip-k5",
    "qtip-k6",
    "qtip-k7",
    "qtip-225gib-asym",
    "qtip-168gib-asym",
    "qtip-138gib-asym",
    "qtip-120gib-asym",
    "t16-4.06bpw",
    "t16-3.56bpw",
    "t16-3.06bpw",
    "t16-2.56bpw",
    "t16-2.06bpw",
    "t16-1.56bpw",
    "t16-1.06bpw",
    "t16-k2",
    "t16-k3",
    "t16-k4",
    "t16-k5",
    "t16-k6",
    "t16-k7",
    "t16-k8",
    "t16-225gib-asym",
    "t16-92g-pro-s12",
    "t16-92g-s12",
    "t16-92g-pro",
    "t16-92g",
    "t16-102g-mac",
    "t16-102g-mac-v2",
    "t16-102g-mac-v3",
    "t16-102g-mac-s12-v2",
    "t16-102g-v4",
    "t16-102g",
    "t16-120g-s12",
    "t16-124g-knapsack",
    "t16-124g",
    "t16-137g-knapsack",
    "t16-137g",
    "t16-167g-knapsack",
    "t16-167g",
    "nvfp4",
];

#[expect(
    clippy::too_many_lines,
    reason = "declarative clap subcommand definition for pack (DeepSeek-V4.1, DFly-2, Mistral 5, and Hybrid LDLQ flags)"
)]
pub(crate) fn pack_command() -> Command {
    Command::new("pack")
        .visible_alias("pack-dsv41")
        .about("Pack a DeepSeek-V4.1, DFly-2 drafter, or Mistral 5 checkpoint into a ready-to-serve quantized Hugging Face directory")
        .arg(
            Arg::new("src_dir")
                .value_name("SRC_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Source checkpoint directory")
                .required(true),
        )
        .arg(
            Arg::new("dst_dir")
                .value_name("DST_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Destination directory for sharded safetensors + quantization manifest")
                .required(true),
        )
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("RECIPE")
                .value_parser([
                    "5090-maxq",
                    "5090-1m",
                    "24g",
                    "nvfp4",
                    "spark-2x-3bpw",
                    "spark-2x-2.9bpw",
                    "spark-2x-2.7bpw",
                    "spark-2x-w2-nvfp4",
                    "spark-2x-backheavy",
                    "spark-2x-heavy-2.6bpw",
                    "spark-2x-dense-nvfp4",
                    "spark-2x-2.4bpw-asym",
                    "spark-1x-2bpw",
                    "spark-1x-extreme",
                    "qtip-3.56bpw",
                    "qtip-3.06bpw",
                    "qtip-2.56bpw",
                    "qtip-2.06bpw",
                    "qtip-1.56bpw",
                    "qtip-k3",
                    "qtip-k4",
                    "qtip-k5",
                    "qtip-k6",
                    "qtip-k7",
                    "qtip-225gib-asym",
                    "qtip-168gib-asym",
                    "qtip-138gib-asym",
                    "qtip-120gib-asym",
                    "t16-4.06bpw",
                    "t16-3.56bpw",
                    "t16-3.06bpw",
                    "t16-2.56bpw",
                    "t16-2.06bpw",
                    "t16-1.56bpw",
                    "t16-1.06bpw",
                    "t16-k2",
                    "t16-k3",
                    "t16-k4",
                    "t16-k5",
                    "t16-k6",
                    "t16-k7",
                    "t16-k8",
                    "t16-225gib-asym",
                    "t16-92g-pro-s12",
    "t16-92g-s12",
    "t16-92g-pro",
                    "t16-92g",
                    "t16-102g-mac",
                    "t16-102g-mac-v2",
                    "t16-102g-mac-v3",
                    "t16-102g-mac-s12-v2",
                    "t16-102g-v4",
                    "t16-102g",
                    "t16-120g-s12",
                    "t16-124g-knapsack",
                    "t16-124g",
                    "t16-137g-knapsack",
                    "t16-137g",
                    "t16-167g-knapsack",
                    "t16-167g",
                ])
                .help("Quantization recipe (DeepSeek-V4.1: spark-2x-*, spark-1x-*, qtip-k3..k7, qtip-225gib-asym, t16-k2..k8, t16-225gib-asym, t16-{124g,137g,167g}-knapsack, nvfp4; Mistral 5: 5090-maxq, 5090-1m, 24g, nvfp4)"),
        )
        .arg(
            Arg::new("stage")
                .long("stage")
                .value_name("START..END")
                .help("Optional pipeline-parallel stage half-open layer range for DeepSeek-V4.1 (e.g. 0..20 or 20..40)"),
        )
        .arg(
            Arg::new("delta_from")
                .long("delta-from")
                .value_name("BASE_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Upgrade an existing packed DeepSeek-V4.1 stage/checkpoint directory by writing ONLY changed delta shards (siphon-delta-{proj}-layer-{l}.safetensors) and hardlinking unchanged shards"),
        )
        .arg(
            Arg::new("only_matrix")
                .long("only-matrix")
                .value_name("PROJ")
                .value_parser(["w1", "w2", "w3"])
                .help("With --delta-from, restrict delta re-packing to a single routed-expert projection (w1, w2, or w3)"),
        )
        .arg(
            Arg::new("mtp_t16")
                .long("mtp-t16")
                .value_name("K")
                .value_parser(value_parser!(u32).range(2..=8))
                .help("Quantize built-in DSpark MTP routed experts (mtp.{m}.ffn.experts.*) to T16 K=2..=8 (g256 + data-free-var gain)"),
        )
        .arg(
            Arg::new("repack_mtp_only")
                .long("repack-mtp-only")
                .action(ArgAction::SetTrue)
                .help("Fast ~15-20s repack of an already-packed DeepSeek-V4.1 checkpoint: hardlink unchanged backbone shards and rewrite ONLY mtp.* shards with --mtp-t16"),
        )
        .arg(
            Arg::new("t16_codebook")
                .long("t16-codebook")
                .value_name("CB")
                .value_parser(["bates-s10", "gauss-s10", "gauss-s12"])
                .help("T16 trellis codebook variant: bates-s10 (default), gauss-s10 (+0.20 dB), or gauss-s12 (+0.32 dB, 4096-state)"),
        )
        .arg(
            Arg::new("t16_ue4m4_scales")
                .long("t16-ue4m4-scales")
                .action(ArgAction::SetTrue)
                .help("Store T16 chunk scales as 1-byte UE4M4 (U8) instead of F16 (-1.98 GiB, -0.003 dB; enabled by default for t16-102g-mac-v3)"),
        )
        .arg(
            Arg::new("int8_embed")
                .long("int8-embed")
                .action(ArgAction::SetTrue)
                .help("Quantize BF16 embed.weight to rowwise symmetric INT8 (-0.61 GiB; enabled by default for t16-102g-mac-v3)"),
        )
        .arg(
            Arg::new("dfly2")
                .long("dfly2")
                .action(ArgAction::SetTrue)
                .help("Pack a DFly-2 drafter directory (quantizes large 2D BF16 dense linears to FP8-E4M3 block-32x32 UE8M0)"),
        )
        .arg(
            Arg::new("absvq_experts")
                .long("absvq-experts")
                .action(ArgAction::SetTrue)
                .help("With --dfly2, also convert DFly-2 MXFP4 routed experts into contiguous AbsVq4d256 slabs"),
        )
        .arg(
            Arg::new("calib_lat")
                .long("calib-lat")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional shared Sigma_lat calibration file (lat_cov.bin) enabling Mistral 5 V3 Full-768 W1 + GH^0.5 W2 LDLQ"),
        )
        .arg(
            Arg::new("ldlq")
                .long("ldlq")
                .action(ArgAction::SetTrue)
                .help("Enable Hybrid Hessian LDLQ (Full-Dim W1/W3 + Block-256 W2, 0.00 bpw extra) during DeepSeek-V4.1 packing"),
        )
        .arg(
            Arg::new("ldlq_damp")
                .long("ldlq-damp")
                .value_name("LAMBDA")
                .default_value("0.20")
                .value_parser(value_parser!(f64))
                .help("Relative diagonal Hessian damping lambda for Hybrid LDLQ W1/W3 (and W2 unless --ldlq-w2-damp is set; default 0.20)"),
        )
        .arg(
            Arg::new("ldlq_w2_damp")
                .long("ldlq-w2-damp")
                .value_name("LAMBDA")
                .value_parser(value_parser!(f64))
                .help("Optional separate relative diagonal Hessian damping lambda for W2 Block-256 LDLQ (defaults to --ldlq-damp)"),
        )
        .arg(
            Arg::new("ldlq_hw2_shrinkage")
                .long("ldlq-hw2-shrinkage")
                .value_name("ALPHA")
                .default_value("16.0")
                .value_parser(value_parser!(f64))
                .help("Smooth Empirical-Bayes H_w2 shrinkage alpha: H_eff[e] = (H_sum[e] + alpha * H_shared) / (count[e] + alpha) (default 16.0; <=0 for legacy hard <8 cliff)"),
        )
        .arg(
            Arg::new("output_gain_correction")
                .long("output-gain-correction")
                .value_name("MODE")
                .default_value("off")
                .value_parser(["off", "data-free", "data-free-var", "hessian", "hessian-var"])
                .help("MSE-shrinkage output-gain correction folded into f16 scales (0.00 bpw, 0 decode overhead): off | data-free | hessian (default off)"),
        )
        .arg(
            Arg::new("ldlq_joint_scale_refit")
                .long("ldlq-joint-scale-refit")
                .action(ArgAction::SetTrue)
                .help("Jointly refit all n_chunks f16 scales per row via H-optimal SPD solve after LDLQ quantization (0.00 bpw)"),
        )
        .arg(
            Arg::new("ldlq_scale_distill")
                .long("ldlq-scale-distill")
                .value_name("MODE")
                .default_value("off")
                .value_parser(["off", "w2-row", "block-adam"])
                .help("Block-wise post-SwiGLU scale distillation folded into f16 scales (0.00 bpw, 0 decode overhead): off | w2-row | block-adam (default off)"),
        )
        .arg(
            Arg::new("ldlq_cal_tokens")
                .long("ldlq-cal-tokens")
                .value_name("N")
                .default_value("512")
                .value_parser(value_parser!(usize))
                .help("Number of calibration tokens streamed per layer for Hybrid LDLQ (default 512)"),
        )
        .arg(
            Arg::new("ldlq_corpus")
                .long("ldlq-corpus")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional calibration corpus (.txt tokenized via src_dir/tokenizer.json, or .json array of u32 token IDs) for --ldlq packing"),
        )
}

#[expect(
    clippy::too_many_lines,
    reason = "declarative clap subcommand definition for single/multi-recipe streaming eval and drafter quant lab"
)]
pub(crate) fn eval_dsv41_command() -> Command {
    Command::new("eval-dsv41")
        .visible_alias("eval-dsv41-ppl")
        .about("Zero-bandwidth 1-layer-at-a-time streaming PPL & KL-Divergence quantization lab for DeepSeek-V4.1 and its DFly-2/DSpark drafters")
        .arg(
            Arg::new("model_dir")
                .value_name("MODEL_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Raw NVFP4 or pre-packed DeepSeek-V4.1 checkpoint directory")
                .required(true),
        )
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("RECIPE")
                .value_parser([
                    "raw",
                    "ref",
                    "none",
                    "dense-nvfp4-only",
                    "dense-t16k8-only",
                    "nvfp4",
                    "spark-2x-3bpw",
                    "spark-2x-2.9bpw",
                    "spark-2x-2.7bpw",
                    "spark-2x-w2-nvfp4",
                    "spark-2x-backheavy",
                    "spark-2x-heavy-2.6bpw",
                    "spark-2x-dense-nvfp4",
                    "spark-2x-2.4bpw-asym",
                    "spark-1x-2bpw",
                    "spark-1x-extreme",
                    "t16-k2",
                    "t16-k3",
                    "t16-k4",
                    "t16-k5",
                    "t16-k6",
                    "t16-k7",
                    "t16-k8",
                    "t16-225gib-asym",
                    "t16-92g-pro-s12",
    "t16-92g-s12",
    "t16-92g-pro",
                    "t16-92g",
                    "t16-102g-mac",
                    "t16-102g-mac-v2",
                    "t16-102g-mac-v3",
                    "t16-102g-mac-s12-v2",
                    "t16-102g-v4",
                    "t16-102g",
                    "t16-120g-s12",
                    "t16-124g-knapsack",
                    "t16-124g",
                    "t16-137g-knapsack",
                    "t16-137g",
                    "t16-167g-knapsack",
                    "t16-167g",
                ])
                .conflicts_with("recipes")
                .help("Single on-the-fly quantization recipe to simulate (omit or `raw`/`ref` for untouched reference)"),
        )
        .arg(
            Arg::new("recipes")
                .long("recipes")
                .value_name("LIST")
                .value_delimiter(',')
                .num_args(1..)
                .help("Comma-separated list of recipes to evaluate in ONE single NVMe pass (e.g. raw,spark-2x-3bpw,spark-2x-backheavy,spark-2x-heavy-2.6bpw,dense-nvfp4-only,spark-2x-dense-nvfp4,spark-1x-2bpw,spark-1x-extreme)"),
        )
        .arg(
            Arg::new("dense_nvfp4")
                .long("dense-nvfp4")
                .conflicts_with("dense_t16k8")
                .action(ArgAction::SetTrue)
                .help("Also simulate ModelOpt NVFP4 (4.5 bpw) on dense FP8-B32 matrices (wq_b, wo_a, wo_b, shared_experts)"),
        )
        .arg(
            Arg::new("dense_t16k8")
                .long("dense-t16k8")
                .conflicts_with("dense_nvfp4")
                .action(ArgAction::SetTrue)
                .help("Also simulate T16K8 (4.0625 bpw, ~22.5 dB) on dense FP8-B32 matrices (wq_b, wo_a, wo_b, shared_experts)"),
        )
        .arg(
            Arg::new("ref_logits")
                .long("ref-logits")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Reference top-256 logits file (~1 MB): written on reference run, loaded for KL/ΔPPL/Top-1/Top-5 on quantized runs"),
        )
        .arg(
            Arg::new("corpus_file")
                .long("corpus-file")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional calibration corpus (.txt tokenized via model_dir/tokenizer.json, or .json array of u32 token IDs)"),
        )
        .arg(
            Arg::new("max_tokens")
                .long("max-tokens")
                .value_name("N")
                .default_value("256")
                .value_parser(value_parser!(usize))
                .help("Maximum number of calibration tokens to evaluate"),
        )
        .arg(
            Arg::new("cpu")
                .long("cpu")
                .action(ArgAction::SetTrue)
                .help("Force CPU 1-layer streaming forward instead of auto-selected CUDA GPU streaming on Linux/Windows"),
        )
        .arg(
            Arg::new("no_gpu_quant")
                .long("no-gpu-quant")
                .action(ArgAction::SetTrue)
                .help("Disable CUDA GPU AbsVQ quantizer acceleration even on Linux/Windows"),
        )
        .arg(
            Arg::new("ldlq")
                .long("ldlq")
                .action(ArgAction::SetTrue)
                .help("Enable Hybrid Hessian LDLQ (Full-Dim W1/W3 + Block-256 W2, 0.00 bpw extra) on quantized AbsVQ recipes"),
        )
        .arg(
            Arg::new("ldlq_damp")
                .long("ldlq-damp")
                .value_name("LAMBDA")
                .default_value("0.20")
                .value_parser(value_parser!(f64))
                .help("Relative diagonal Hessian damping lambda for Hybrid LDLQ W1/W3 (and W2 unless --ldlq-w2-damp is set; default 0.20)"),
        )
        .arg(
            Arg::new("ldlq_w2_damp")
                .long("ldlq-w2-damp")
                .value_name("LAMBDA")
                .value_parser(value_parser!(f64))
                .help("Optional separate relative diagonal Hessian damping lambda for W2 Block-256 LDLQ (defaults to --ldlq-damp)"),
        )
        .arg(
            Arg::new("ldlq_hw2_shrinkage")
                .long("ldlq-hw2-shrinkage")
                .value_name("ALPHA")
                .default_value("16.0")
                .value_parser(value_parser!(f64))
                .help("Smooth Empirical-Bayes H_w2 shrinkage alpha: H_eff[e] = (H_sum[e] + alpha * H_shared) / (count[e] + alpha) (default 16.0; <=0 for legacy hard <8 cliff)"),
        )
        .arg(
            Arg::new("output_gain_correction")
                .long("output-gain-correction")
                .value_name("MODE")
                .default_value("off")
                .value_parser(["off", "data-free", "data-free-var", "hessian", "hessian-var"])
                .help("MSE-shrinkage output-gain correction folded into f16 scales (0.00 bpw, 0 decode overhead): off | data-free | hessian (default off)"),
        )
        .arg(
            Arg::new("ldlq_joint_scale_refit")
                .long("ldlq-joint-scale-refit")
                .action(ArgAction::SetTrue)
                .help("Jointly refit all n_chunks f16 scales per row via H-optimal SPD solve after LDLQ quantization (0.00 bpw)"),
        )
        .arg(
            Arg::new("ldlq_scale_distill")
                .long("ldlq-scale-distill")
                .value_name("MODE")
                .default_value("off")
                .value_parser(["off", "w2-row", "block-adam"])
                .help("Block-wise post-SwiGLU scale distillation folded into f16 scales (0.00 bpw, 0 decode overhead): off | w2-row | block-adam (default off)"),
        )
        .arg(
            Arg::new("ldlq_cal_tokens")
                .long("ldlq-cal-tokens")
                .value_name("N")
                .default_value("512")
                .value_parser(value_parser!(usize))
                .help("Maximum disjoint calibration tokens used per layer to build Hybrid LDLQ Hessians (default 512)"),
        )
        .arg(
            Arg::new("ldlq_compensated")
                .long("ldlq-compensated")
                .action(ArgAction::SetTrue)
                .help("Enable cross-layer & intra-layer shrinkage-safe ridge drift compensation during Hybrid LDLQ (0.00 bpw extra)"),
        )
        .arg(
            Arg::new("ldlq_comp_alpha")
                .long("ldlq-comp-alpha")
                .value_name("ALPHA")
                .default_value("0.75")
                .value_parser(value_parser!(f32))
                .help("Blending strength alpha in [0, 1] for --ldlq-compensated (default 0.75)"),
        )
        .arg(
            Arg::new("ldlq_comp_damp")
                .long("ldlq-comp-damp")
                .value_name("LAMBDA")
                .default_value("1.0")
                .value_parser(value_parser!(f32))
                .help("Relative ridge damping on Delta W for --ldlq-compensated (default 1.0)"),
        )
        .arg(
            Arg::new("cal_corpus_file")
                .long("cal-corpus-file")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional separate calibration corpus for Hybrid LDLQ (defaults to built-in multi-domain calibration corpus disjoint from OOD eval)"),
        )
        .arg(
            Arg::new("profile_expert_freq")
                .long("profile-expert-freq")
                .value_name("OUT_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Run 1-pass 40-layer raw GPU expert frequency & LRU cache-hit profiler (multi-chunk <=4096) and write JSON report to OUT_JSON"),
        )
        .arg(
            Arg::new("prefetch_probe")
                .long("prefetch-probe")
                .action(ArgAction::SetTrue)
                .help("Enable 3-rung lookahead prefetch probe (Rung 0 Direct, Rung 1 Dual Ridge, Rung 2 MLP) during --profile-expert-freq"),
        )
        .arg(
            Arg::new("profile_sensitivity")
                .long("profile-sensitivity")
                .value_name("OUT_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Run 1-pass 40-layer OOD sensitivity profiler (disjoint cal/eval) and write JSON profile to OUT_JSON"),
        )
        .arg(
            Arg::new("solve_knapsack")
                .long("solve-knapsack")
                .value_name("PROFILE_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Solve optimal per-layer schedules from an existing --profile-sensitivity JSON without re-profiling"),
        )
        .arg(
            Arg::new("knapsack_budgets")
                .long("knapsack-budgets")
                .value_name("GIB_LIST")
                .value_delimiter(',')
                .num_args(1..)
                .value_parser(value_parser!(f64))
                .help("Comma-separated total GiB targets (e.g. 225,138,113) to solve globally optimal per-layer knapsack schedules from --profile-sensitivity"),
        )
        .arg(
            Arg::new("drafter")
                .long("drafter")
                .value_name("KIND")
                .value_parser(["dspark", "dfly2"])
                .help("Evaluate drafter quantization instead of full 40-layer backbone (`dspark` or `dfly2`)"),
        )
        .arg(
            Arg::new("dfly2_dir")
                .long("dfly2-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Reference DFly-2 checkpoint directory (required with --drafter dfly2)"),
        )
        .arg(
            Arg::new("dfly2_quant_dir")
                .long("dfly2-quant-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional pre-packed DFly-2 directory to compare against --dfly2-dir (otherwise quantizes in memory)"),
        )
        .arg(
            Arg::new("drafter_variant")
                .long("drafter-variant")
                .value_name("VARIANT")
                .help("Drafter quantization variant (dfly2: fp8, fp8-absvq, absvq; dspark: absvq, int8-markov, absvq-int8-markov)"),
        )
}

pub(crate) fn is_dsv41_checkpoint_dir(dir: &Path) -> bool {
    let Ok(Some(bytes)) =
        siphon_runtime::dsv41::remote_shards::read_file_or_http(dir, "config.json")
    else {
        return false;
    };
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let top = root.get("model_type").and_then(serde_json::Value::as_str);
    let inner = root
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str);
    matches!(top, Some("deepseek_v41" | "deepseek_v41_text"))
        || matches!(inner, Some("deepseek_v41" | "deepseek_v41_text"))
}

fn is_dfly2_checkpoint_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(text) = fs::read_to_string(cfg_path) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    root.get("dfly_config").is_some()
        || root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|m| m.contains("dfly"))
}

#[expect(
    clippy::too_many_lines,
    reason = "dispatches DFly-2, DeepSeek-V4.1 full/stage/delta, and Mistral 5 packing flows"
)]
pub(crate) fn run_pack(mut matches: clap::ArgMatches) -> Result<()> {
    let src = matches
        .remove_one::<PathBuf>("src_dir")
        .expect("src_dir is required");
    let dst = matches
        .remove_one::<PathBuf>("dst_dir")
        .expect("dst_dir is required");
    let recipe_opt = matches.remove_one::<String>("recipe");
    let stage_opt = matches.remove_one::<String>("stage");
    let delta_from = matches.remove_one::<PathBuf>("delta_from");
    let only_matrix = matches.remove_one::<String>("only_matrix");
    let mtp_t16 = matches.remove_one::<u32>("mtp_t16");
    let repack_mtp_only = matches.get_flag("repack_mtp_only");
    let t16_codebook_opt = matches
        .remove_one::<String>("t16_codebook")
        .map(|s| T16Codebook::parse(&s))
        .transpose()?;
    let t16_ue4m4_scales_flag = matches.get_flag("t16_ue4m4_scales");
    let int8_embed_flag = matches.get_flag("int8_embed");
    let dfly2_flag = matches.get_flag("dfly2");
    let absvq_experts = matches.get_flag("absvq_experts");
    let ldlq_flag = matches.get_flag("ldlq");
    let ldlq_damp = matches.remove_one::<f64>("ldlq_damp").unwrap_or(0.20) as f32;
    let ldlq_w2_damp = matches.remove_one::<f64>("ldlq_w2_damp").map(|v| v as f32);
    let ldlq_hw2_shrinkage = matches
        .remove_one::<f64>("ldlq_hw2_shrinkage")
        .unwrap_or(DEFAULT_LDLQ_HW2_SHRINKAGE);
    let output_gain_str = matches
        .remove_one::<String>("output_gain_correction")
        .unwrap_or_else(|| "off".to_owned());
    let output_gain = OutputGainMode::parse(&output_gain_str)?;
    let ldlq_joint_scale_refit = matches.get_flag("ldlq_joint_scale_refit");
    let ldlq_scale_distill_str = matches
        .remove_one::<String>("ldlq_scale_distill")
        .unwrap_or_else(|| "off".to_owned());
    let ldlq_scale_distill = ScaleDistillMode::parse(&ldlq_scale_distill_str)?;
    let ldlq_cal_tokens = matches
        .remove_one::<usize>("ldlq_cal_tokens")
        .unwrap_or(512);
    let ldlq_corpus = matches.remove_one::<PathBuf>("ldlq_corpus");

    if dfly2_flag || (recipe_opt.is_none() && delta_from.is_none() && is_dfly2_checkpoint_dir(&src))
    {
        let summary = pack_dfly2_dir(&src, &dst, absvq_experts)?;
        let dense_ratio = if summary.dense_fp8_bytes_after > 0 {
            (summary.dense_bf16_bytes_before as f64) / (summary.dense_fp8_bytes_after as f64)
        } else {
            1.0
        };
        eprintln!(
            "packed DFly-2 -> {} ({} shards, {} tensors, {} dense FP8-B32 matrices [{dense_ratio:.2}x, mean SQNR {:.2} dB / min {:.2} dB], {} AbsVQ expert slabs, {:.2} -> {:.2} GiB in {:.1}s)",
            dst.display(),
            summary.num_shards,
            summary.num_tensors,
            summary.num_quantized_dense,
            summary.mean_dense_sqnr_db,
            summary.min_dense_sqnr_db,
            summary.num_absvq_expert_slabs,
            summary.src_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            summary.dst_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            summary.elapsed_secs
        );
        return Ok(());
    }

    let is_dsv41 = delta_from.is_some()
        || repack_mtp_only
        || mtp_t16.is_some()
        || is_dsv41_checkpoint_dir(&src)
        || recipe_opt
            .as_deref()
            .is_some_and(|r| DSV41_PACK_RECIPES.contains(&r) && r != "nvfp4");
    if is_dsv41 {
        if repack_mtp_only && mtp_t16.is_none() {
            bail!("--repack-mtp-only requires --mtp-t16 <K> (K in 2..=8)");
        }
        let recipe_str = recipe_opt.as_deref().unwrap_or("spark-2x-3bpw");
        let recipe = Dsv41PackRecipe::parse(recipe_str)?;
        let stage = stage_opt
            .as_deref()
            .map(worker::parse_layer_range)
            .transpose()?;
        let mut opts = match stage {
            Some((s, e)) => Dsv41PackOptions::for_stage(recipe, s, e),
            None => Dsv41PackOptions::full(recipe),
        };
        if let Some(base_dir) = delta_from {
            opts = opts.with_delta_from(base_dir);
        }
        if let Some(mat) = only_matrix {
            opts = opts.with_only_matrix(mat);
        }
        if let Some(k) = mtp_t16 {
            opts = opts.with_mtp_t16_k(k);
        }
        if repack_mtp_only {
            opts = opts.with_repack_mtp_only(true);
        }
        if let Some(cb) = t16_codebook_opt {
            opts = opts.with_t16_codebook(cb);
        }
        if t16_ue4m4_scales_flag {
            opts = opts.with_t16_ue4m4_scales(true);
        }
        if int8_embed_flag {
            opts = opts.with_int8_embed(true);
        }
        if ldlq_flag {
            opts = opts.with_ldlq(
                Dsv41LdlqConfig::enabled(ldlq_damp, ldlq_cal_tokens)
                    .with_w2_damp(ldlq_w2_damp)
                    .with_hw2_shrinkage(ldlq_hw2_shrinkage)
                    .with_output_gain(output_gain)
                    .with_joint_scale_refit(ldlq_joint_scale_refit)
                    .with_scale_distill(ldlq_scale_distill),
            );
            if let Ok(cal_toks) = load_eval_tokens_with_default(
                &src,
                ldlq_corpus.as_deref(),
                ldlq_cal_tokens,
                DEFAULT_LDLQ_CALIBRATION_CORPUS,
            ) {
                opts = opts.with_ldlq_tokens(cal_toks);
            }
        } else if output_gain != OutputGainMode::Off || ldlq_scale_distill != ScaleDistillMode::Off
        {
            opts = opts.with_ldlq(
                Dsv41LdlqConfig::disabled()
                    .with_output_gain(output_gain)
                    .with_scale_distill(ldlq_scale_distill),
            );
            if ldlq_scale_distill != ScaleDistillMode::Off
                && let Ok(cal_toks) = load_eval_tokens_with_default(
                    &src,
                    ldlq_corpus.as_deref(),
                    ldlq_cal_tokens,
                    DEFAULT_LDLQ_CALIBRATION_CORPUS,
                )
            {
                opts = opts.with_ldlq_tokens(cal_toks);
            }
        }
        let summary = pack_dsv41_checkpoint(&src, &dst, &opts)?;
        if repack_mtp_only {
            eprintln!(
                "repacked DeepSeek-V4.1 MTP (T16 K={}) -> {} ({} MTP shards written, {} base shards reused, {} engram shards, {} tensors, {:.2} GiB MTP written in {:.1}s)",
                mtp_t16.unwrap_or(0),
                dst.display(),
                summary.num_shards,
                summary.num_reused_shards,
                summary.num_engram_shards,
                summary.num_tensors,
                summary.total_written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                summary.elapsed_secs
            );
        } else if summary.num_reused_shards > 0 {
            eprintln!(
                "delta-packed DeepSeek-V4.1 ({}) -> {} ({} delta shards written, {} base shards reused, {} engram shards, {} tensors, {:.2} GiB delta written in {:.1}s)",
                summary.recipe.as_str(),
                dst.display(),
                summary.num_shards,
                summary.num_reused_shards,
                summary.num_engram_shards,
                summary.num_tensors,
                summary.total_written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                summary.elapsed_secs
            );
        } else {
            eprintln!(
                "packed DeepSeek-V4.1 ({}) -> {} ({} shards, {} engram shards, {} tensors, {:.2} GiB in {:.1}s)",
                summary.recipe.as_str(),
                dst.display(),
                summary.num_shards,
                summary.num_engram_shards,
                summary.num_tensors,
                summary.total_written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                summary.elapsed_secs
            );
        }
        return Ok(());
    }

    if let Some(st) = stage_opt {
        bail!("--stage {st} is currently supported only for DeepSeek-V4.1 checkpoints");
    }
    if only_matrix.is_some() {
        bail!("--only-matrix is supported only for DeepSeek-V4.1 delta packs");
    }
    let recipe_str = recipe_opt.as_deref().unwrap_or("5090-maxq");
    let calib_lat = matches.remove_one::<PathBuf>("calib_lat").or_else(|| {
        std::env::var_os("SIPHON_CALIB_LAT")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    let recipe = siphon_runtime::mistral5_pack::PackRecipe::parse(recipe_str)?;
    siphon_runtime::mistral5_pack::pack_mistral5_checkpoint_with_calib(
        &src,
        &dst,
        recipe,
        calib_lat.as_deref(),
    )?;
    Ok(())
}

fn load_eval_tokens_with_default(
    model_dir: &Path,
    corpus_file: Option<&Path>,
    max_tokens: usize,
    default_corpus: &str,
) -> Result<Vec<u32>> {
    ensure!(max_tokens >= 2, "--max-tokens must be >= 2");
    if let Some(path) = corpus_file
        && path.extension().is_some_and(|e| e == "json")
    {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading token IDs from {}", path.display()))?;
        let mut ids: Vec<u32> = serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON token ID array from {}", path.display()))?;
        ids.truncate(max_tokens);
        ensure!(ids.len() >= 2, "corpus JSON must contain at least 2 tokens");
        return Ok(ids);
    }

    let corpus_text = if let Some(path) = corpus_file {
        fs::read_to_string(path)
            .with_context(|| format!("reading corpus file {}", path.display()))?
    } else {
        default_corpus.to_owned()
    };

    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer {}: {e}", tok_path.display()))?;
    let encoding = tokenizer
        .encode(corpus_text.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenizing calibration corpus: {e}"))?;
    let mut ids: Vec<u32> = encoding.get_ids().to_vec();
    ids.truncate(max_tokens);
    ensure!(
        ids.len() >= 2,
        "tokenized calibration corpus produced fewer than 2 tokens"
    );
    Ok(ids)
}

#[expect(
    clippy::too_many_lines,
    reason = "dispatches drafter quant eval, single-pass multi-recipe sweep, and single-recipe streaming eval"
)]
pub(crate) fn run_eval_dsv41(mut matches: clap::ArgMatches) -> Result<()> {
    let model_dir = matches
        .remove_one::<PathBuf>("model_dir")
        .expect("model_dir is required");
    let single_recipe_opt = matches.remove_one::<String>("recipe");
    let multi_recipes_opt: Option<Vec<String>> = matches
        .remove_many::<String>("recipes")
        .map(Iterator::collect);
    let dense_nvfp4_flag = matches.get_flag("dense_nvfp4");
    let dense_t16k8_flag = matches.get_flag("dense_t16k8");
    let ref_logits_path = matches.remove_one::<PathBuf>("ref_logits");
    let corpus_file = matches.remove_one::<PathBuf>("corpus_file");
    let max_tokens = matches.remove_one::<usize>("max_tokens").unwrap_or(256);
    let cpu_flag = matches.get_flag("cpu");
    let no_gpu_quant = matches.get_flag("no_gpu_quant");
    let ldlq_flag = matches.get_flag("ldlq");
    let ldlq_damp = matches.remove_one::<f64>("ldlq_damp").unwrap_or(0.20) as f32;
    let ldlq_w2_damp = matches.remove_one::<f64>("ldlq_w2_damp").map(|v| v as f32);
    let ldlq_hw2_shrinkage = matches
        .remove_one::<f64>("ldlq_hw2_shrinkage")
        .unwrap_or(DEFAULT_LDLQ_HW2_SHRINKAGE);
    let output_gain_str = matches
        .remove_one::<String>("output_gain_correction")
        .unwrap_or_else(|| "off".to_owned());
    let output_gain = OutputGainMode::parse(&output_gain_str)?;
    let ldlq_joint_scale_refit = matches.get_flag("ldlq_joint_scale_refit");
    let ldlq_scale_distill_str = matches
        .remove_one::<String>("ldlq_scale_distill")
        .unwrap_or_else(|| "off".to_owned());
    let ldlq_scale_distill = ScaleDistillMode::parse(&ldlq_scale_distill_str)?;
    let ldlq_cal_tokens = matches
        .remove_one::<usize>("ldlq_cal_tokens")
        .unwrap_or(512);
    let ldlq_compensated = matches.get_flag("ldlq_compensated");
    let ldlq_comp_alpha = matches
        .remove_one::<f32>("ldlq_comp_alpha")
        .unwrap_or(DEFAULT_LDLQ_COMP_ALPHA);
    let ldlq_comp_damp = matches
        .remove_one::<f32>("ldlq_comp_damp")
        .unwrap_or(DEFAULT_LDLQ_COMP_DAMP);
    let cal_corpus_file = matches.remove_one::<PathBuf>("cal_corpus_file");
    let profile_expert_freq_out = matches.remove_one::<PathBuf>("profile_expert_freq");
    let prefetch_probe_flag = matches.get_flag("prefetch_probe");
    let profile_sensitivity_out = matches.remove_one::<PathBuf>("profile_sensitivity");
    let solve_knapsack_in = matches.remove_one::<PathBuf>("solve_knapsack");
    let knapsack_budgets: Option<Vec<f64>> = matches
        .remove_many::<f64>("knapsack_budgets")
        .map(Iterator::collect);
    let ldlq_cfg = Dsv41LdlqConfig {
        enabled: ldlq_flag,
        damp: ldlq_damp,
        w2_damp: ldlq_w2_damp,
        cal_tokens: ldlq_cal_tokens,
        hw2_shrinkage: ldlq_hw2_shrinkage,
        compensated: ldlq_compensated,
        comp_alpha: ldlq_comp_alpha,
        comp_damp: ldlq_comp_damp,
        output_gain,
        joint_scale_refit: ldlq_joint_scale_refit,
        scale_distill: ldlq_scale_distill,
        ..Dsv41LdlqConfig::default()
    };
    let drafter_opt = matches.remove_one::<String>("drafter");
    let dfly2_dir = matches.remove_one::<PathBuf>("dfly2_dir");
    let dfly2_quant_dir = matches.remove_one::<PathBuf>("dfly2_quant_dir");
    let drafter_variant = matches.remove_one::<String>("drafter_variant");

    // Eval uses strictly disjoint OOD corpus by default; LDLQ calibration uses the separate
    // multi-domain calibration corpus so calibration tokens NEVER leak into OOD eval!
    let tokens = load_eval_tokens_with_default(
        &model_dir,
        corpus_file.as_deref(),
        max_tokens,
        DEFAULT_OOD_EVAL_CORPUS,
    )?;
    let cal_tokens = load_eval_tokens_with_default(
        &model_dir,
        cal_corpus_file.as_deref(),
        ldlq_cal_tokens,
        DEFAULT_LDLQ_CALIBRATION_CORPUS,
    )?;

    if let Some(profile_path) = solve_knapsack_in {
        let profile = Dsv41SensitivityProfile::load_json(&profile_path)?;
        let budgets = knapsack_budgets.ok_or_else(|| {
            anyhow::anyhow!("--knapsack-budgets <GIB_LIST> is required with --solve-knapsack")
        })?;
        let parent = profile_path.parent().unwrap_or_else(|| Path::new("."));
        for target_gib in budgets {
            let use_dense_nvfp4 = dense_nvfp4_flag;
            #[expect(clippy::cast_sign_loss, reason = "target_gib is clamped non-negative")]
            let gib_tag = target_gib.max(0.0).round() as u64;
            let suffix = if use_dense_nvfp4 { "_dnvfp4" } else { "" };
            let name = format!("knapsack-{gib_tag}gib{suffix}");
            let (sched, actual_gib, est_err) =
                solve_dsv41_layer_knapsack(&profile, target_gib, use_dense_nvfp4, &name)?;
            let out_sched = parent.join(format!("schedule_{gib_tag}gib{suffix}.json"));
            sched.save_json(&out_sched)?;
            eprintln!(
                "[knapsack] {name}: target={target_gib:.1} GiB -> actual={actual_gib:.1} GiB (dense_nvfp4={use_dense_nvfp4}, sum_rel_mse={est_err:.4e}) -> {}",
                out_sched.display()
            );
        }
        return Ok(());
    }

    if let Some(out_json) = profile_expert_freq_out {
        let opts = ExpertFreqOptions {
            prefetch_probe: prefetch_probe_flag,
            ..ExpertFreqOptions::default()
        };
        let _profile =
            profile_dsv41_expert_freq_gpu_with_options(&model_dir, &tokens, &out_json, &opts)?;
        return Ok(());
    }

    if let Some(out_json) = profile_sensitivity_out {
        eprintln!(
            "[sensitivity] profiling 40-layer OOD sensitivity with {} cal tokens (disjoint) vs {} eval tokens (damp={:.2})",
            cal_tokens.len(),
            tokens.len(),
            ldlq_cfg.damp
        );
        let profile = profile_dsv41_layer_sensitivity(
            &model_dir,
            &cal_tokens,
            &tokens,
            &ldlq_cfg,
            64 * 1024 * 1024,
            true,
        )?;
        profile.save_json(&out_json)?;
        print!("{}", profile.format_summary_table());
        eprintln!("[sensitivity] wrote profile to {}", out_json.display());

        if let Some(budgets) = knapsack_budgets {
            let parent = out_json.parent().unwrap_or_else(|| Path::new("."));
            for target_gib in budgets {
                let use_dense_nvfp4 = dense_nvfp4_flag;
                #[expect(clippy::cast_sign_loss, reason = "target_gib is clamped non-negative")]
                let gib_tag = target_gib.max(0.0).round() as u64;
                let suffix = if use_dense_nvfp4 { "_dnvfp4" } else { "" };
                let name = format!("knapsack-{gib_tag}gib{suffix}");
                let (sched, actual_gib, est_err) =
                    solve_dsv41_layer_knapsack(&profile, target_gib, use_dense_nvfp4, &name)?;
                let out_sched = parent.join(format!("schedule_{gib_tag}gib{suffix}.json"));
                sched.save_json(&out_sched)?;
                eprintln!(
                    "[knapsack] {name}: target={target_gib:.1} GiB -> actual={actual_gib:.1} GiB (dense_nvfp4={use_dense_nvfp4}, sum_rel_mse={est_err:.4e}) -> {}",
                    out_sched.display()
                );
            }
        }
        return Ok(());
    }

    if let Some(drafter) = drafter_opt {
        let rep = match drafter.as_str() {
            "dspark" => {
                let var = DSparkQuantEvalVariant::parse(
                    drafter_variant.as_deref().unwrap_or("absvq-int8-markov"),
                )?;
                eval_dspark_quant_from_dir(&model_dir, var, &tokens)?
            }
            "dfly2" => {
                let ref_dir = dfly2_dir.ok_or_else(|| {
                    anyhow::anyhow!("--dfly2-dir <DIR> is required when --drafter dfly2")
                })?;
                let var =
                    Dfly2QuantEvalVariant::parse(drafter_variant.as_deref().unwrap_or("fp8"))?;
                eval_dfly2_quant_dirs(
                    &model_dir,
                    &ref_dir,
                    dfly2_quant_dir.as_deref(),
                    var,
                    &tokens,
                )?
            }
            other => bail!("unsupported drafter `{other}`"),
        };
        println!(
            "drafter={} variant={} rounds={} slots={} mean_kl={:.6} max_kl={:.6} top1_agree={:.2}% top5_agree={:.2}% size={:.2}->{:.2} GiB (-{:.1}%)",
            rep.drafter_name,
            rep.variant_label,
            rep.num_rounds,
            rep.num_slots,
            rep.mean_kl,
            rep.max_kl,
            rep.top1_agree_pct,
            rep.top5_agree_pct,
            rep.bytes_before as f64 / (1024.0 * 1024.0 * 1024.0),
            rep.bytes_after as f64 / (1024.0 * 1024.0 * 1024.0),
            rep.size_reduction_pct
        );
        return Ok(());
    }

    if let Some(raw_recipes) = multi_recipes_opt {
        let mut parsed = Vec::with_capacity(raw_recipes.len());
        for r in &raw_recipes {
            let ov = Dsv41EvalQuantOverride::parse(r)?.map(|ov| {
                if dense_t16k8_flag {
                    ov.with_dense_t16k8(true)
                } else if dense_nvfp4_flag {
                    ov.with_dense_nvfp4(true)
                } else {
                    ov
                }
            });
            parsed.push(ov);
        }
        let mut mcfg = Dsv41MultiRecipeEvalConfig::new(&model_dir, parsed);
        mcfg.ref_logits_path = ref_logits_path;
        mcfg.use_gpu_forward = !cpu_flag;
        mcfg.use_gpu_quant = !no_gpu_quant;
        mcfg.ldlq = ldlq_cfg;
        mcfg.cal_tokens = Some(cal_tokens);

        eprintln!(
            "[eval-dsv41] disjoint calibration ({} tok) vs OOD eval ({} tok)",
            mcfg.cal_tokens.as_ref().map_or(0, Vec::len),
            tokens.len()
        );
        let reps = eval_dsv41_multi_recipe_streaming(&mcfg, &tokens)?;
        print!("{}", format_multi_recipe_table(&reps));
        if let Some(first) = reps.first() {
            eprintln!(
                "evaluated {} recipe(s) over {} tokens in {:.1}s",
                reps.len(),
                first.num_tokens,
                first.elapsed_secs
            );
        }
        return Ok(());
    }

    let dense_only_override = || {
        if dense_t16k8_flag {
            Some(Dsv41EvalQuantOverride::DenseT16K8Only)
        } else if dense_nvfp4_flag {
            Some(Dsv41EvalQuantOverride::DenseNvfp4Only)
        } else {
            None
        }
    };
    let quant_override = match single_recipe_opt.as_deref() {
        None => dense_only_override(),
        Some(r) => match Dsv41EvalQuantOverride::parse(r)? {
            None => dense_only_override(),
            Some(ov) => Some(if dense_t16k8_flag {
                ov.with_dense_t16k8(true)
            } else if dense_nvfp4_flag {
                ov.with_dense_nvfp4(true)
            } else {
                ov
            }),
        },
    };

    let mut cfg = Dsv41StreamingEvalConfig::new(&model_dir);
    cfg.quant_override = quant_override;
    cfg.ref_logits_path = ref_logits_path;
    cfg.use_gpu_forward = !cpu_flag;
    cfg.use_gpu_quant = !no_gpu_quant;
    cfg.ldlq = ldlq_cfg;
    cfg.cal_tokens = Some(cal_tokens);

    let rep = eval_dsv41_streaming(&cfg, &tokens)?;
    println!(
        "recipe={} tokens={} ppl={:.4} delta_ppl={} mean_kl={} max_kl={} top1={} top5={} total_gib={:.2} (stage0={:.2} stage1={:.2}) moe_bpw={:.3} active_mb_per_tok={:.1} elapsed={:.1}s",
        rep.label,
        rep.num_tokens,
        rep.ppl,
        rep.delta_ppl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:+.4}")),
        rep.mean_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}")),
        rep.max_kl
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}")),
        rep.top1_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.2}%")),
        rep.top5_agree_pct
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.2}%")),
        rep.size_estimate.estimated_total_gib,
        rep.size_estimate.stage0_gib,
        rep.size_estimate.stage1_gib,
        rep.size_estimate.avg_moe_bpw,
        rep.size_estimate.active_bytes_per_tok as f64 / (1024.0 * 1024.0),
        rep.elapsed_secs
    );
    Ok(())
}
