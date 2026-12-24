//! Zero-bandwidth 1-layer-at-a-time streaming Perplexity (PPL) & KL-Divergence quantization lab
//! for DeepSeek-V4.1-Flash and its speculative drafters (DFly-2 and DSpark).
//!
//! Streams a single decoder layer `l` at a time from a raw NVFP4 (or pre-packed) checkpoint on
//! local disk, optionally applies on-the-fly in-memory MoE (`AbsVQ-4D-256`, `AbsVQ-8D-4096`,
//! `AbsVQ-8D-256`, `AbsVQ-8D-16`, `NVFP4`) and/or dense `NVFP4` quantization with **zero disk
//! writes**, executes exact DeepSeek-V4.1 forward math (including Engram, SWA, `r=2`/`r=1`
//! Compressor, two-level Indexer, mHC Sinkhorn-Knopp, and MoE), and drops layer `l` immediately so
//! peak host RAM stays `< 15 GiB` even on the full 400 GiB checkpoint.

mod cpu_eval;
mod drafter_eval;
pub mod expert_freq;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod gpu_eval;
mod quant_sim;
mod recipes;
mod ref_logits;
mod runner;
mod sensitivity;

#[cfg(test)]
mod tests;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Result, ensure};

use self::runner::StreamingDsv41Runner;
use crate::{
    dsv41_ldlq::{Dsv41LdlqConfig, LayerLdlqFactors, collect_layer_ldlq_factors_with_config},
    dsv41_pack::Dsv41QuantManifest,
};
use siphon_runtime::{
    dsv41::{
        Dsv41Config, Dsv41ScoringFunc,
        cpu::sigmoid_f32,
        weights::{Dsv41LayerWeights, SafetensorsShardIndex},
    },
    engram::{EngramDiskStore, load_or_build_compressed_token_map},
};

pub use crate::dsv41_ldlq::DEFAULT_LDLQ_CALIBRATION_CORPUS as DEFAULT_CALIBRATION_CORPUS;

pub use cpu_eval::{
    eval_dsv41_multi_recipe_streaming, eval_dsv41_multi_recipe_weights,
    eval_dsv41_multi_recipe_weights_with_ldlq, eval_dsv41_streaming, eval_dsv41_streaming_cpu,
    eval_dsv41_streaming_weights, format_multi_recipe_table,
};
pub use drafter_eval::{
    DSparkEvalProbe, DSparkQuantEvalVariant, Dfly2EvalProbe, Dfly2QuantEvalVariant,
    DrafterQuantEvalReport, eval_dfly2_quant_dirs, eval_dfly2_quant_in_memory,
    eval_dspark_quant_from_dir, eval_dspark_quant_in_memory, quantize_dfly2_weights_in_memory,
};
pub use expert_freq::{
    DEFAULT_LRU_RESIDENT_FRACS, ExpertFreqProfile, LayerExpertFreq, LruBudgetSim,
    simulate_lru_cache_hits, summarize_layer_expert_freq,
};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu_eval::{eval_dsv41_streaming_gpu, eval_dsv41_streaming_weights_gpu};
pub use quant_sim::{
    quantize_linear_to_nvfp4, simulate_linear_int8_per_row, simulate_linear_nvfp4,
    simulate_linear_t16k8,
};
pub use recipes::{DenseQuantMode, Dsv41EvalQuantOverride, Dsv41SizeEstimate, estimate_dsv41_size};
pub use ref_logits::{
    Dsv41LogitMetrics, Dsv41RefLogits, Dsv41RefPosition, compare_logits_against_ref,
};
pub use sensitivity::{
    DEFAULT_OOD_EVAL_CORPUS, Dsv41LayerFormats, Dsv41LayerSchedule, Dsv41LayerSensitivity,
    Dsv41SensitivityProfile, profile_dsv41_layer_sensitivity, solve_dsv41_layer_knapsack,
};

/// Applies DeepSeek-V4.1 router activation (`SqrtSoftplus`, `Sigmoid`, or `Softmax`) in-place
/// to temperature-scaled router logits `scores`.
pub(crate) fn apply_router_scoring(scores: &mut [f32], scoring: Dsv41ScoringFunc) {
    match scoring {
        Dsv41ScoringFunc::SqrtSoftplus => {
            for s in scores {
                let sp = if *s > 20.0 {
                    *s
                } else if *s < -20.0 {
                    s.exp()
                } else {
                    s.exp().ln_1p()
                };
                *s = sp.sqrt();
            }
        }
        Dsv41ScoringFunc::Sigmoid => {
            for s in scores {
                *s = sigmoid_f32(*s);
            }
        }
        Dsv41ScoringFunc::Softmax => {
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv_sum = 1.0 / sum.max(1e-20);
            for s in scores {
                *s *= inv_sum;
            }
        }
    }
}

/// Shared 1-layer-at-a-time streaming checkpoint handle (`config`, optional `dsv41_quant.json`,
/// safetensors index, and optional disk-offloaded Engram store + compressed token map).
pub(crate) struct StreamingCheckpointCtx {
    pub(crate) cfg: Dsv41Config,
    pub(crate) manifest: Option<Dsv41QuantManifest>,
    pub(crate) reader: SafetensorsShardIndex,
    pub(crate) engram_layers: Vec<usize>,
    pub(crate) engram_store: Option<Arc<EngramDiskStore>>,
    pub(crate) engram_token_map: Option<(Vec<i32>, usize)>,
}

impl StreamingCheckpointCtx {
    pub(crate) fn open(model_dir: &Path, engram_cache_bytes: usize) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let manifest = Dsv41QuantManifest::load_optional(model_dir)?;
        let reader = SafetensorsShardIndex::open(model_dir)?;
        let engram_layers = cfg.engram_layer_ids.clone();
        let engram_store = (!engram_layers.is_empty())
            .then(|| EngramDiskStore::open_from_dir(model_dir, &engram_layers, engram_cache_bytes))
            .transpose()?
            .map(Arc::new);
        let engram_token_map = (!engram_layers.is_empty())
            .then(|| load_or_build_compressed_token_map(model_dir))
            .transpose()?;
        Ok(Self {
            cfg,
            manifest,
            reader,
            engram_layers,
            engram_store,
            engram_token_map,
        })
    }

    pub(crate) fn load_layer(&mut self, layer_id: usize) -> Result<Dsv41LayerWeights> {
        self.reader.load_single_layer(
            layer_id,
            &self.cfg,
            self.manifest.as_ref(),
            self.engram_store.as_ref(),
            &self.engram_layers,
        )
    }

    pub(crate) fn evict_after(&mut self, layer_id: usize, keep_head: bool) {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = self.reader.shard_paths_needed_after(
                layer_id + 1,
                self.cfg.num_hidden_layers,
                keep_head,
            );
            self.reader.evict_shard_files_not_in(&keep);
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (&self.reader, layer_id, keep_head);
    }
}

// ---------------------------------------------------------------------------
// Reusable 1-Layer Calibration Activation Streamer (for `siphon pack --ldlq`)
// ---------------------------------------------------------------------------

/// Streams calibration tokens 1 layer at a time through a DeepSeek-V4.1 checkpoint directory
/// (`< 15 GiB` peak host RAM) and collects Hybrid Hessian LDLQ factors (`H_ffn` + per-expert
/// Block-256 `H_w2`) for each requested decoder layer.
pub(crate) struct Dsv41CalibStreamer {
    ckpt: StreamingCheckpointCtx,
    runner: StreamingDsv41Runner,
    next_layer: usize,
}

impl Dsv41CalibStreamer {
    /// Opens `model_dir` and embeds `cal_tokens` (dropping `embed` immediately).
    pub(crate) fn open(
        model_dir: &Path,
        cal_tokens: &[u32],
        engram_cache_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            !cal_tokens.is_empty(),
            "calibration token slice must be non-empty"
        );
        let mut ckpt = StreamingCheckpointCtx::open(model_dir, engram_cache_bytes)?;
        let runner = {
            let embed = ckpt.reader.load_linear("embed")?;
            StreamingDsv41Runner::new(
                &ckpt.cfg,
                &embed,
                cal_tokens,
                ckpt.engram_token_map.as_ref(),
            )?
        };
        Ok(Self {
            ckpt,
            runner,
            next_layer: 0,
        })
    }

    /// Streams any skipped layers `self.next_layer..layer_id`, then collects Hybrid Hessian LDLQ
    /// factors at `layer_id` (honoring all [`Dsv41LdlqConfig`] hyperparameters) and advances the
    /// hidden state through `layer_id`.
    pub(crate) fn collect_layer_factors(
        &mut self,
        layer_id: usize,
        ldlq_cfg: &Dsv41LdlqConfig,
    ) -> Result<LayerLdlqFactors> {
        ensure!(
            layer_id >= self.next_layer && layer_id < self.ckpt.cfg.num_hidden_layers,
            "Dsv41CalibStreamer cannot step backwards to layer {layer_id} (at {})",
            self.next_layer
        );
        while self.next_layer < layer_id {
            let l = self.next_layer;
            let lw = self.ckpt.load_layer(l)?;
            let pre = self.runner.run_layer_pre_moe(&self.ckpt.cfg, &lw, None)?;
            self.runner.run_layer_moe(&self.ckpt.cfg, &lw.ffn, l, pre);
            drop(lw);
            self.ckpt.evict_after(l, false);
            self.next_layer += 1;
        }

        let lw = self.ckpt.load_layer(layer_id)?;
        let pre = self.runner.run_layer_pre_moe(&self.ckpt.cfg, &lw, None)?;
        let factors = collect_layer_ldlq_factors_with_config(
            &self.ckpt.cfg,
            &lw,
            &pre.x_in,
            self.runner.seq_len,
            ldlq_cfg,
            None,
        );
        self.runner
            .run_layer_moe(&self.ckpt.cfg, &lw.ffn, layer_id, pre);
        self.ckpt.evict_after(layer_id, false);
        self.next_layer = layer_id + 1;
        Ok(factors)
    }
}

// ---------------------------------------------------------------------------
// Public Streaming Evaluator API
// ---------------------------------------------------------------------------

/// Configuration for [`eval_dsv41_streaming`] / [`eval_dsv41_streaming_cpu`] /
/// `eval_dsv41_streaming_gpu`.
#[derive(Debug, Clone)]
pub struct Dsv41StreamingEvalConfig {
    /// Raw NVFP4 or packed DeepSeek-V4.1 checkpoint directory.
    pub model_dir: PathBuf,
    /// Optional on-the-fly quantization override (`None` = exact checkpoint reference).
    pub quant_override: Option<Dsv41EvalQuantOverride>,
    /// Optional compact reference logits file (`~1 MB` for 512 tokens):
    /// - When `quant_override.is_none()`: writes reference logits to this path.
    /// - When `quant_override.is_some()`: reads reference logits from this path to compute exact
    ///   `KL(P_ref || P_quant)`, `ΔPPL`, `Top-1 %`, and `Top-5 %`.
    pub ref_logits_path: Option<PathBuf>,
    /// LRU byte budget for disk-offloaded Engram tables (default `64 MiB`).
    pub engram_cache_bytes: usize,
    /// Whether to use CUDA 1-layer GPU forward on Linux/Windows when available (default `true`).
    pub use_gpu_forward: bool,
    /// Whether to use CUDA GPU AbsVQ quantizer on Linux/Windows when available (default `true`).
    pub use_gpu_quant: bool,
    /// Hybrid Hessian LDLQ configuration (default disabled for backward compatibility).
    pub ldlq: Dsv41LdlqConfig,
    /// Optional strictly disjoint calibration token IDs used exclusively for Hybrid LDLQ Hessian
    /// collection (preventing calibration/eval leakage). When `None`, falls back to the eval tokens.
    pub cal_tokens: Option<Vec<u32>>,
    /// Emit per-layer timing/progress logs to stderr.
    pub verbose: bool,
}

impl Dsv41StreamingEvalConfig {
    /// Creates a streaming evaluation config for `model_dir` with sensible defaults.
    #[must_use]
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            quant_override: None,
            ref_logits_path: None,
            engram_cache_bytes: 64 * 1024 * 1024,
            use_gpu_forward: true,
            use_gpu_quant: true,
            ldlq: Dsv41LdlqConfig::default(),
            cal_tokens: None,
            verbose: true,
        }
    }
}

/// Configuration for single-pass multi-recipe streaming evaluation
/// ([`eval_dsv41_multi_recipe_streaming`]).
#[derive(Debug, Clone)]
pub struct Dsv41MultiRecipeEvalConfig {
    /// Raw NVFP4 or packed DeepSeek-V4.1 checkpoint directory.
    pub model_dir: PathBuf,
    /// Ordered list of recipes to evaluate in ONE NVMe read pass (`None` = untouched raw/reference).
    pub recipes: Vec<Option<Dsv41EvalQuantOverride>>,
    /// Optional compact reference logits file (`~1 MB`): written if any recipe is `None` (raw/ref),
    /// otherwise loaded if present on disk to compute `KL(P_ref || P_quant)`, `ΔPPL`, `Top-1 %`,
    /// and `Top-5 %`.
    pub ref_logits_path: Option<PathBuf>,
    /// LRU byte budget for disk-offloaded Engram tables (default `64 MiB`).
    pub engram_cache_bytes: usize,
    /// Whether to use CUDA 1-layer GPU forward on Linux/Windows when available (default `true`).
    pub use_gpu_forward: bool,
    /// Whether to use CUDA GPU AbsVQ quantizer on Linux/Windows when available (default `true`).
    pub use_gpu_quant: bool,
    /// Hybrid Hessian LDLQ configuration (default disabled for backward compatibility; when
    /// `ldlq.enabled == true`, applies Hybrid LDLQ to every quantized recipe in the sweep;
    /// individual `+ldlq` recipes always use `ldlq.damp` / `ldlq.cal_tokens`).
    pub ldlq: Dsv41LdlqConfig,
    /// Optional strictly disjoint calibration token IDs used exclusively for Hybrid LDLQ Hessian
    /// collection (preventing calibration/eval leakage). When `None`, falls back to the eval tokens.
    pub cal_tokens: Option<Vec<u32>>,
    /// Emit per-layer timing/progress logs to stderr.
    pub verbose: bool,
}

impl Dsv41MultiRecipeEvalConfig {
    /// Creates a single-pass multi-recipe streaming config for `model_dir` and `recipes`.
    #[must_use]
    pub fn new(
        model_dir: impl Into<PathBuf>,
        recipes: Vec<Option<Dsv41EvalQuantOverride>>,
    ) -> Self {
        Self {
            model_dir: model_dir.into(),
            recipes,
            ref_logits_path: None,
            engram_cache_bytes: 64 * 1024 * 1024,
            use_gpu_forward: true,
            use_gpu_quant: true,
            ldlq: Dsv41LdlqConfig::default(),
            cal_tokens: None,
            verbose: true,
        }
    }
}

/// Complete Perplexity, KL-Divergence, agreement, and footprint report for one evaluation run.
#[derive(Debug, Clone)]
pub struct Dsv41StreamingEvalReport {
    pub label: String,
    pub num_tokens: usize,
    pub num_scored_positions: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub ref_ppl: Option<f64>,
    pub delta_ppl: Option<f64>,
    pub mean_kl: Option<f64>,
    pub max_kl: Option<f64>,
    pub top1_agree_pct: Option<f64>,
    pub top5_agree_pct: Option<f64>,
    pub size_estimate: Dsv41SizeEstimate,
    pub elapsed_secs: f64,
}
