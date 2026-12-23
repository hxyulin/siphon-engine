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
    dsv41::{Dsv41Config, weights::SafetensorsShardIndex},
    dsv41_ldlq::{Dsv41LdlqConfig, LayerLdlqFactors, collect_layer_ldlq_factors_with_config},
    dsv41_pack::Dsv41QuantManifest,
    engram::{EngramDiskStore, load_or_build_compressed_token_map},
};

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
    profile_dsv41_expert_freq_gpu, simulate_lru_cache_hits, summarize_layer_expert_freq,
};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use gpu_eval::{eval_dsv41_streaming_gpu, eval_dsv41_streaming_weights_gpu};
pub use quant_sim::{
    quantize_linear_to_nvfp4, quantize_linear_to_nvfp4_with_gain, simulate_linear_int8_per_row,
    simulate_linear_nvfp4, simulate_linear_rht_nvfp4, simulate_linear_t16k8,
    simulate_linear_t16k8_with_gain,
};
pub use recipes::{DenseQuantMode, Dsv41EvalQuantOverride, Dsv41SizeEstimate, estimate_dsv41_size};
pub use ref_logits::{
    Dsv41LogitMetrics, Dsv41RefLogits, Dsv41RefPosition, compare_logits_against_ref,
};
pub use sensitivity::{
    DEFAULT_OOD_EVAL_CORPUS, Dsv41LayerFormats, Dsv41LayerSchedule, Dsv41LayerSensitivity,
    Dsv41SensitivityProfile, profile_dsv41_layer_sensitivity, solve_dsv41_layer_knapsack,
};

/// Default multi-domain calibration corpus (~380–450 tokens across most BPE tokenizers) covering
/// technical prose, Rust systems code, structured JSON tool calls, and STEM math/physics.
pub const DEFAULT_CALIBRATION_CORPUS: &str = r#"# Systems & Reasoning Calibration Prompt

In modern Mixture-of-Experts (MoE) language models, decoding latency is fundamentally bounded by
memory bandwidth rather than peak arithmetic throughput. When routing 6 out of 384 experts per
token, the down-projection matrix W2 carries higher quantization sensitivity than W1 or W3 because
SwiGLU multiplicative gating amplifies small perturbations right before accumulation into the
hyper-connected residual stream.

```rust
pub fn kl_divergence_exact(ref_logits: &[f32], quant_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), quant_logits.len());
    let log_z = |xs: &[f32]| -> f64 {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + xs.iter().map(|&v| ((v as f64) - m).exp()).sum::<f64>().ln()
    };
    let (lz_p, lz_q) = (log_z(ref_logits), log_z(quant_logits));
    ref_logits
        .iter()
        .zip(quant_logits)
        .map(|(&p, &q)| {
            let lp = (p as f64) - lz_p;
            let lq = (q as f64) - lz_q;
            lp.exp() * (lp - lq)
        })
        .sum::<f64>()
        .max(0.0)
}
```

Tool call example:
```json
{
  "id": "call_01HZX9K2",
  "type": "function",
  "function": {
    "name": "benchmark_quant_recipe",
    "arguments": {
      "recipe": "spark-2x-heavy-2.6bpw",
      "dense_nvfp4": true,
      "stage_cut": [20, 40],
      "max_kl_budget": 0.035
    }
  }
}
```

Mathematics & Physics Derivation:
Consider the Gaussian integral I = integral_{-inf}^{inf} exp(-alpha * x^2) dx = sqrt(pi / alpha)
for alpha > 0. Differentiating with respect to alpha gives the second moment E[X^2] = 1/(2*alpha).
For an orthogonal Walsh-Hadamard transform H_n satisfying H_n^T H_n = I_n, rotating a heavy-tailed
weight vector w -> u = H_n w preserves the Euclidean norm ||u||_2 = ||w||_2 while concentrating
coordinates toward an isotropic Gaussian distribution N(0, sigma^2 I_n), reducing vector-quantizer
distortion D = (1/n) E[||u - Q(u)||_2^2] by more than 2.4 dB at 3 bits per weight.
"#;

// ---------------------------------------------------------------------------
// Reusable 1-Layer Calibration Activation Streamer (for `siphon pack --ldlq`)
// ---------------------------------------------------------------------------

/// Streams calibration tokens 1 layer at a time through a DeepSeek-V4.1 checkpoint directory
/// (`< 15 GiB` peak host RAM) and collects Hybrid Hessian LDLQ factors (`H_ffn` + per-expert
/// Block-256 `H_w2`) for each requested decoder layer.
pub(crate) struct Dsv41CalibStreamer {
    cfg: Dsv41Config,
    manifest: Option<Dsv41QuantManifest>,
    reader: SafetensorsShardIndex,
    engram_layers: Vec<usize>,
    engram_store: Option<Arc<EngramDiskStore>>,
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
        let cfg = Dsv41Config::from_dir(model_dir)?;
        let manifest = Dsv41QuantManifest::load_optional(model_dir)?;
        let mut reader = SafetensorsShardIndex::open(model_dir)?;
        let engram_layers = cfg.engram_layer_ids.clone();
        let engram_store = if engram_layers.is_empty() {
            None
        } else {
            Some(Arc::new(EngramDiskStore::open_from_dir(
                model_dir,
                &engram_layers,
                engram_cache_bytes,
            )?))
        };
        let engram_token_map = if engram_layers.is_empty() {
            None
        } else {
            Some(load_or_build_compressed_token_map(model_dir)?)
        };
        let runner = {
            let embed = reader.load_linear("embed")?;
            StreamingDsv41Runner::new(&cfg, &embed, cal_tokens, engram_token_map.as_ref())?
        };
        Ok(Self {
            cfg,
            manifest,
            reader,
            engram_layers,
            engram_store,
            runner,
            next_layer: 0,
        })
    }

    /// Streams to `layer_id`, captures the exact pre-MoE FFN input `[seq_len, hidden]` and layer
    /// weights, advances the hidden state through `layer_id`, and returns `(layer_weights, x_in)`.
    #[cfg(test)]
    pub(crate) fn advance_to_layer_ffn_input(
        &mut self,
        layer_id: usize,
    ) -> Result<(crate::dsv41::weights::Dsv41LayerWeights, Vec<f32>)> {
        ensure!(
            layer_id >= self.next_layer && layer_id < self.cfg.num_hidden_layers,
            "Dsv41CalibStreamer cannot step backwards to layer {layer_id} (at {})",
            self.next_layer
        );
        while self.next_layer < layer_id {
            let l = self.next_layer;
            let lw = self.reader.load_single_layer(
                l,
                &self.cfg,
                self.manifest.as_ref(),
                self.engram_store.as_ref(),
                &self.engram_layers,
            )?;
            let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
            self.runner.run_layer_moe(&self.cfg, &lw.ffn, l, pre);
            drop(lw);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let keep =
                    self.reader
                        .shard_paths_needed_after(l + 1, self.cfg.num_hidden_layers, false);
                self.reader.evict_shard_files_not_in(&keep);
            }
            self.next_layer += 1;
        }
        let lw = self.reader.load_single_layer(
            layer_id,
            &self.cfg,
            self.manifest.as_ref(),
            self.engram_store.as_ref(),
            &self.engram_layers,
        )?;
        let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
        let x_in = pre.x_in.clone();
        self.runner.run_layer_moe(&self.cfg, &lw.ffn, layer_id, pre);
        self.next_layer = layer_id + 1;
        Ok((lw, x_in))
    }

    /// Streams any skipped layers `self.next_layer..layer_id`, then collects Hybrid Hessian LDLQ
    /// factors at `layer_id` (honoring all [`Dsv41LdlqConfig`] hyperparameters) and advances the
    /// hidden state through `layer_id`.
    pub(crate) fn collect_layer_factors(
        &mut self,
        layer_id: usize,
        ldlq_cfg: &Dsv41LdlqConfig,
    ) -> Result<LayerLdlqFactors> {
        let (factors, _) = self.collect_layer_with_distill(layer_id, ldlq_cfg, false)?;
        Ok(factors.expect("collect_layer_factors always computes LDLQ factors"))
    }

    /// Streams to `layer_id`, optionally collecting [`LayerLdlqFactors`] (when `ldlq_cfg.enabled`)
    /// and/or a calibration snapshot [`CalibDistillContext`] (when `want_distill` is true).
    pub(crate) fn collect_layer_with_distill(
        &mut self,
        layer_id: usize,
        ldlq_cfg: &Dsv41LdlqConfig,
        want_distill: bool,
    ) -> Result<(Option<LayerLdlqFactors>, Option<CalibDistillContext>)> {
        ensure!(
            layer_id >= self.next_layer && layer_id < self.cfg.num_hidden_layers,
            "Dsv41CalibStreamer cannot step backwards to layer {layer_id} (at {})",
            self.next_layer
        );
        while self.next_layer < layer_id {
            let l = self.next_layer;
            let lw = self.reader.load_single_layer(
                l,
                &self.cfg,
                self.manifest.as_ref(),
                self.engram_store.as_ref(),
                &self.engram_layers,
            )?;
            let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
            self.runner.run_layer_moe(&self.cfg, &lw.ffn, l, pre);
            drop(lw);
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let keep =
                    self.reader
                        .shard_paths_needed_after(l + 1, self.cfg.num_hidden_layers, false);
                self.reader.evict_shard_files_not_in(&keep);
            }
            self.next_layer += 1;
        }

        let lw = self.reader.load_single_layer(
            layer_id,
            &self.cfg,
            self.manifest.as_ref(),
            self.engram_store.as_ref(),
            &self.engram_layers,
        )?;
        let pre = self.runner.run_layer_pre_moe(&self.cfg, &lw, None)?;
        let factors = if ldlq_cfg.enabled || !want_distill {
            Some(collect_layer_ldlq_factors_with_config(
                &self.cfg,
                &lw,
                &pre.x_in,
                self.runner.seq_len,
                ldlq_cfg,
                None,
            ))
        } else {
            None
        };
        let x_in_saved = want_distill.then(|| pre.x_in.clone());
        self.runner.run_layer_moe(&self.cfg, &lw.ffn, layer_id, pre);
        let distill_ctx = x_in_saved.map(|x_in| CalibDistillContext {
            cfg: self.cfg.clone(),
            raw_ffn: lw.ffn,
            x_in,
            seq_len: self.runner.seq_len,
        });
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let keep = self.reader.shard_paths_needed_after(
                layer_id + 1,
                self.cfg.num_hidden_layers,
                false,
            );
            self.reader.evict_shard_files_not_in(&keep);
        }
        self.next_layer = layer_id + 1;
        Ok((factors, distill_ctx))
    }
}

/// Calibration snapshot for one decoder layer used by `dsv41_pack` when
/// `--ldlq-scale-distill` (`w2-row` / `block-adam`) is enabled.
pub(crate) struct CalibDistillContext {
    pub(crate) cfg: Dsv41Config,
    pub(crate) raw_ffn: crate::dsv41::Dsv41MoeWeights,
    pub(crate) x_in: Vec<f32>,
    pub(crate) seq_len: usize,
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
