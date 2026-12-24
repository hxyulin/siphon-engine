//! Complete DeepSeek-V4.1-Flash runtime: exact backbone (single-node and arbitrary pipeline
//! stage ranges), built-in DSpark drafter (`mtp.0..2`), zero-KV-cache DFly-2 drafter
//! (`AngelSlim/DS-V4.1-Flash-DFly2-B6`), DFlash-2 hook, hybrid Prompt Lookup, and unified
//! lossless speculative verification with exact cache rollback.

pub mod cpu;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod cuda;
pub mod dfly2;
pub mod dspark;
pub mod freelong;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod pp_net;
pub mod quant_manifest;
pub mod remote_shards;
pub mod spec;
pub mod weights;

#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engram::EngramLayout;

pub use cpu::{
    Dsv41CacheSnapshot, Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41Dfly2TargetState,
    Dsv41StageBoundary, Dsv41StageOutput, Dsv41State, Dsv41StepOutput,
};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use cuda::{
    Dsv41CudaDSpark, Dsv41CudaDfly2, Dsv41CudaEngine, Dsv41CudaGraphStats, Dsv41CudaKernels,
    Dsv41CudaMemStats, Dsv41CudaOptions, Dsv41CudaSpecSession, Dsv41CudaState, Dsv41EmbedStore,
    Dsv41HybridMoeStats,
};
pub use dfly2::{
    Dfly2AttentiveCorrectionConfig, Dfly2Config, Dfly2DraftOutput, Dfly2Drafter, Dfly2RopeConfig,
    Dfly2TargetLayerContext, Dfly2Weights,
};
pub use dspark::{DSparkDraftOutput, DSparkDrafter, DSparkState};
pub use freelong::{
    DSparkAdaptiveVerifier, FreeLongConfig, FreeLongWorkingSet, dspark_draft_to_features,
    select_freelong_working_set,
};
#[cfg(target_os = "macos")]
pub use metal::{
    Dsv41MetalBatchSession, Dsv41MetalDSpark, Dsv41MetalEmbedStore, Dsv41MetalEngine,
    Dsv41MetalKernels, Dsv41MetalMemStats, Dsv41MetalOptions, Dsv41MetalSpecSession,
    Dsv41MetalState, MetalExpertLruStats,
};
pub use pp_net::{
    Dsv41Stage0Client, Dsv41Stage0Info, Dsv41Stage0Server, Dsv41WireFormat,
    decode_boundary_payload, encode_boundary_payload,
};
pub use quant_manifest::{
    DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec, Dsv41QuantManifest,
    GpuMoeSwigluCapture, T16Codebook,
};
pub use spec::{
    DSPARK_ADAPTIVE_EXTEND_PROB, DSPARK_ADAPTIVE_MAX_K, DSPARK_ADAPTIVE_STOP_PROB,
    DSPARK_TREE_MAX_TOP1_PROB, DSPARK_TREE_MIN_TOP2_PROB, DSparkTreeBranch, Dsv41Dflash2Bridge,
    Dsv41SpecMode, Dsv41SpecRunner, Dsv41SpecSession, Dsv41SpecStats, Dsv41VerifyPolicy,
    HYBRID_EXACT_SPAN_DIRECT_MIN_LEN, select_dspark_tree_branch, verify_relaxed_acceptance,
};
pub use weights::{
    Dsv41AttentionWeights, Dsv41CompressorWeights, Dsv41ConfidenceHeadWeights, Dsv41EngramTable,
    Dsv41EngramWeights, Dsv41ExpertWeight, Dsv41IndexerWeights, Dsv41LayerWeights,
    Dsv41LinearWeight, Dsv41MarkovHeadWeights, Dsv41ModelWeights, Dsv41MoeWeights,
    Dsv41MtpLayerWeights,
};

/// MoE router scoring nonlinearity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dsv41ScoringFunc {
    /// `sqrt(softplus(x))` (DeepSeek-V4.1 default).
    #[default]
    SqrtSoftplus,
    /// `sigmoid(x)`.
    Sigmoid,
    /// `softmax(x)`.
    Softmax,
}

impl Dsv41ScoringFunc {
    /// Parses a Hugging Face `scoring_func` string.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "sqrtsoftplus" => Ok(Self::SqrtSoftplus),
            "sigmoid" => Ok(Self::Sigmoid),
            "softmax" => Ok(Self::Softmax),
            other => anyhow::bail!("unsupported DeepSeek-V4.1 scoring_func `{other}`"),
        }
    }
}

/// YaRN rotary extrapolation parameters used on compressed-KV layers (`compress_ratio > 0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Dsv41RopeScaling {
    /// Original pre-extension context length (`65536`; `0` disables YaRN).
    pub original_max_position_embeddings: usize,
    /// YaRN frequency scaling factor (`16.0`).
    pub factor: f32,
    /// Fast-rotation boundary (`32.0`).
    pub beta_fast: f32,
    /// Slow-rotation boundary (`1.0`).
    pub beta_slow: f32,
}

impl Default for Dsv41RopeScaling {
    fn default() -> Self {
        Self {
            original_max_position_embeddings: 65_536,
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Complete architectural configuration for DeepSeek-V4.1-Flash (backbone + Engram + DSpark).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dsv41Config {
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_scaling: Dsv41RopeScaling,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: Dsv41ScoringFunc,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

impl Dsv41Config {
    /// Parses a Hugging Face `config.json` string (supporting both nested `text_config` and flat).
    #[expect(
        clippy::too_many_lines,
        reason = "parses all DeepSeek-V4.1 text_config, YaRN, Engram, and DSpark fields from HF JSON"
    )]
    pub fn from_hf_config_str(json: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(json).context("parsing DeepSeek-V4.1 config JSON")?;
        let text = root.get("text_config").unwrap_or(&root);

        let req_usize = |key: &str| -> Result<usize> {
            let v = text
                .get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("missing integer config key `{key}`"))?;
            usize::try_from(v).context(key.to_owned())
        };
        let opt_usize = |key: &str, default: usize| -> usize {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(default)
        };
        let opt_u32 = |key: &str, default: u32| -> u32 {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(default)
        };
        let opt_u64 = |key: &str, default: u64| -> u64 {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_u64)
                .unwrap_or(default)
        };
        let opt_float = |key: &str, default: f32| -> f32 {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_f64)
                .map_or(default, |v| v as f32)
        };
        let opt_bool = |key: &str, default: bool| -> bool {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_bool)
                .unwrap_or(default)
        };
        let opt_usize_vec = |key: &str| -> Vec<usize> {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|u| usize::try_from(u).ok()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let opt_u64_vec = |key: &str| -> Vec<u64> {
            text.get(key)
                .or_else(|| root.get(key))
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default()
        };

        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let num_nextn_predict_layers = opt_usize("num_nextn_predict_layers", 0);
        let mut compress_ratios = opt_usize_vec("compress_ratios");
        if compress_ratios.is_empty() {
            compress_ratios = vec![0; num_hidden_layers + num_nextn_predict_layers];
        }

        let candidate_source_layer_id = text
            .get("candidate_source_layer_id")
            .or_else(|| root.get("candidate_source_layer_id"))
            .and_then(Value::as_i64)
            .and_then(|v| (v >= 0).then(|| usize::try_from(v).ok()).flatten());

        let rope_scaling = if let Some(rs) = text.get("rope_scaling").and_then(Value::as_object) {
            Dsv41RopeScaling {
                original_max_position_embeddings: rs
                    .get("original_max_position_embeddings")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0),
                factor: rs
                    .get("factor")
                    .and_then(Value::as_f64)
                    .map_or(1.0, |v| v as f32),
                beta_fast: rs
                    .get("beta_fast")
                    .and_then(Value::as_f64)
                    .map_or(32.0, |v| v as f32),
                beta_slow: rs
                    .get("beta_slow")
                    .and_then(Value::as_f64)
                    .map_or(1.0, |v| v as f32),
            }
        } else {
            Dsv41RopeScaling {
                original_max_position_embeddings: 0,
                factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }
        };

        let scoring_str = text
            .get("scoring_func")
            .and_then(Value::as_str)
            .unwrap_or("sqrtsoftplus");
        let scoring_func = Dsv41ScoringFunc::parse(scoring_str)?;

        let cfg = Self {
            vocab_size: req_usize("vocab_size")?,
            bos_token_id: opt_u32("bos_token_id", 0),
            eos_token_id: opt_u32("eos_token_id", 1),
            pad_token_id: opt_u32("pad_token_id", 2),
            image_token_id: opt_u32("image_token_id", 129_264),
            hidden_size: req_usize("hidden_size")?,
            moe_intermediate_size: req_usize("moe_intermediate_size")?,
            num_hidden_layers,
            num_nextn_predict_layers,
            num_attention_heads: req_usize("num_attention_heads")?,
            head_dim: req_usize("head_dim")?,
            qk_rope_head_dim: req_usize("qk_rope_head_dim")?,
            q_lora_rank: req_usize("q_lora_rank")?,
            o_lora_rank: req_usize("o_lora_rank")?,
            o_groups: opt_usize("o_groups", 8),
            rms_norm_eps: opt_float("rms_norm_eps", 1e-20),
            max_position_embeddings: opt_usize("max_position_embeddings", 1_048_576),
            sliding_window: opt_usize("sliding_window", 128),
            compress_ratios,
            kv_source_layer_ids: opt_usize_vec("kv_source_layer_ids"),
            index_source_layer_ids: opt_usize_vec("index_source_layer_ids"),
            rope_theta: opt_float("rope_theta", 10_000.0),
            compress_rope_theta: opt_float("compress_rope_theta", 160_000.0),
            rope_scaling,
            index_n_heads: opt_usize("index_n_heads", 32),
            index_head_dim: opt_usize("index_head_dim", 128),
            index_topk: opt_usize("index_topk", 512),
            candidate_source_layer_id,
            candidate_topk_blocks: opt_usize("candidate_topk_blocks", 2048),
            candidate_block_size: opt_usize("candidate_block_size", 8),
            hc_mult: opt_usize("hc_mult", 4),
            hc_sinkhorn_iters: opt_usize("hc_sinkhorn_iters", 20),
            hc_eps: opt_float("hc_eps", 1e-6),
            n_routed_experts: req_usize("n_routed_experts")?,
            n_shared_experts: opt_usize("n_shared_experts", 1),
            num_experts_per_tok: req_usize("num_experts_per_tok")?,
            scoring_func,
            gate_temp: opt_float("gate_temp", 1.0),
            norm_topk_prob: opt_bool("norm_topk_prob", true),
            routed_scaling_factor: opt_float("routed_scaling_factor", 1.5),
            swiglu_limit: opt_float("swiglu_limit", 10.0),
            engram_layer_ids: opt_usize_vec("engram_layer_ids"),
            engram_num_embeddings: opt_u64_vec("engram_num_embeddings"),
            engram_max_ngram_size: opt_usize("engram_max_ngram_size", 4),
            engram_vocab_size: opt_u64("engram_vocab_size", 0),
            engram_n_heads: opt_usize("engram_n_heads", 0),
            engram_head_dim: opt_usize("engram_head_dim", 0),
            engram_pad_token_id: opt_u32("engram_pad_token_id", 2),
            engram_compressed_vocab_size: opt_usize("engram_compressed_vocab_size", 0),
            dspark_block_size: opt_usize("dspark_block_size", 0),
            dspark_noise_token_id: opt_u32("dspark_noise_token_id", 128_799),
            dspark_target_layer_ids: opt_usize_vec("dspark_target_layer_ids"),
            dspark_markov_rank: opt_usize("dspark_markov_rank", 256),
            dspark_n_routed_experts: opt_usize("dspark_n_routed_experts", 0),
            dspark_num_experts_per_tok: opt_usize("dspark_num_experts_per_tok", 0),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads `config.json` from `model_dir` (local directory or remote `http://...` URL).
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let bytes = remote_shards::read_file_or_http(model_dir, "config.json")?
            .ok_or_else(|| anyhow::anyhow!("missing config.json in {}", model_dir.display()))?;
        let text = String::from_utf8(bytes).context("config.json is not valid UTF-8")?;
        Self::from_hf_config_str(&text)
    }

    /// Validates core architectural invariants.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden_size > 0, "hidden_size must be positive");
        ensure!(
            self.num_hidden_layers > 0,
            "num_hidden_layers must be positive"
        );
        ensure!(
            self.num_attention_heads > 0
                && self.o_groups > 0
                && self.num_attention_heads.is_multiple_of(self.o_groups),
            "num_attention_heads ({}) must be a positive multiple of o_groups ({})",
            self.num_attention_heads,
            self.o_groups
        );
        ensure!(
            self.qk_rope_head_dim <= self.head_dim && self.qk_rope_head_dim.is_multiple_of(2),
            "qk_rope_head_dim ({}) must be even and <= head_dim ({})",
            self.qk_rope_head_dim,
            self.head_dim
        );
        ensure!(self.hc_mult > 0, "hc_mult must be positive");
        ensure!(
            self.compress_ratios.len() >= self.num_hidden_layers,
            "compress_ratios len ({}) < num_hidden_layers ({})",
            self.compress_ratios.len(),
            self.num_hidden_layers
        );
        ensure!(
            self.n_shared_experts == 1,
            "DeepSeek-V4.1 requires n_shared_experts == 1 (got {})",
            self.n_shared_experts
        );
        Ok(())
    }

    /// Compression ratio for `layer_id` (`0` = SWA only, `1` = 1:1 global KV, `2` = 2:1 pooled KV).
    #[must_use]
    pub fn compress_ratio(&self, layer_id: usize) -> usize {
        self.compress_ratios.get(layer_id).copied().unwrap_or(0)
    }

    /// Returns `true` if backbone layer `layer_id` owns a `Compressor` and `compress_kv_cache`.
    #[must_use]
    pub fn is_kv_source(&self, layer_id: usize) -> bool {
        layer_id < self.num_hidden_layers && self.kv_source_layer_ids.contains(&layer_id)
    }

    /// Returns `true` if backbone layer `layer_id` owns an `Indexer`.
    #[must_use]
    pub fn is_index_source(&self, layer_id: usize) -> bool {
        layer_id < self.num_hidden_layers && self.index_source_layer_ids.contains(&layer_id)
    }

    /// Returns the KV-source layer ID serving `layer_id` when `compress_ratio(layer_id) > 0`.
    #[must_use]
    pub fn kv_source_for_layer(&self, layer_id: usize) -> Option<usize> {
        if self.compress_ratio(layer_id) == 0 || layer_id >= self.num_hidden_layers {
            return None;
        }
        self.kv_source_layer_ids
            .iter()
            .copied()
            .filter(|&s| s <= layer_id)
            .max()
    }

    /// Returns the index-source layer ID serving `layer_id` when `compress_ratio(layer_id) > 0`.
    #[must_use]
    pub fn index_source_for_layer(&self, layer_id: usize) -> Option<usize> {
        if self.compress_ratio(layer_id) == 0 || layer_id >= self.num_hidden_layers {
            return None;
        }
        self.index_source_layer_ids
            .iter()
            .copied()
            .filter(|&s| s <= layer_id)
            .max()
    }

    /// Returns `(n_routed_experts, num_experts_per_tok)` for backbone (`< n_layers`) or MTP layers.
    #[must_use]
    pub fn moe_counts_for_layer(&self, layer_id: usize) -> (usize, usize) {
        if layer_id < self.num_hidden_layers {
            (self.n_routed_experts, self.num_experts_per_tok)
        } else {
            (
                if self.dspark_n_routed_experts > 0 {
                    self.dspark_n_routed_experts
                } else {
                    self.n_routed_experts
                },
                if self.dspark_num_experts_per_tok > 0 {
                    self.dspark_num_experts_per_tok
                } else {
                    self.num_experts_per_tok
                },
            )
        }
    }

    /// Builds the [`EngramLayout`] for all configured Engram layers (or `None` if disabled).
    pub fn engram_layout(&self) -> Result<Option<EngramLayout>> {
        if self.engram_layer_ids.is_empty()
            || self.engram_n_heads == 0
            || self.engram_head_dim == 0
            || self.engram_vocab_size <= 1
        {
            return Ok(None);
        }
        let layout = EngramLayout::build(
            self.engram_layer_ids.clone(),
            self.engram_max_ngram_size,
            self.engram_vocab_size,
            self.engram_n_heads,
            self.engram_head_dim,
            &self.engram_num_embeddings,
        )?;
        Ok(Some(layout))
    }

    /// Compact synthetic config exercising every DeepSeek-V4.1 feature (SWA + `r=2` + `r=1` +
    /// two-level candidate blocks + Engram + mHC-4 + MoE + DSpark `mtp.0..2` + 2-stage split
    /// `[0..4] -> [4..6]`).
    #[must_use]
    pub fn synthetic_small() -> Self {
        Self {
            vocab_size: 128,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 127,
            hidden_size: 32,
            moe_intermediate_size: 32,
            num_hidden_layers: 6,
            num_nextn_predict_layers: 2,
            num_attention_heads: 4,
            head_dim: 32,
            qk_rope_head_dim: 8,
            q_lora_rank: 16,
            o_lora_rank: 16,
            o_groups: 2,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 4096,
            sliding_window: 8,
            compress_ratios: vec![0, 0, 2, 2, 1, 1, 0, 0],
            kv_source_layer_ids: vec![2, 4],
            index_source_layer_ids: vec![2, 4, 5],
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
            index_topk: 8,
            candidate_source_layer_id: Some(4),
            candidate_topk_blocks: 3,
            candidate_block_size: 4,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: 8,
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
            engram_compressed_vocab_size: 128,
            dspark_block_size: 5,
            dspark_noise_token_id: 126,
            dspark_target_layer_ids: vec![4, 5],
            dspark_markov_rank: 16,
            dspark_n_routed_experts: 6,
            dspark_num_experts_per_tok: 2,
        }
    }
}
