//! Mistral 5 (`NemoChonk`) architecture configuration, hybrid layer-pattern parsing,
//! and consolidated sublayer weight-name canonicalization.

use std::{fs, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Deserialize;

/// Mixer kind of a Mistral 5 decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5MixerType {
    /// Gated DeltaProduct linear attention (`M`).
    LinearAttention,
    /// Sparse Multi-Query Attention with Lightning Indexer (`*`).
    FullAttention,
}

/// Feed-forward kind of a Mistral 5 decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5FfnType {
    /// Mixer-only block with no FFN.
    None,
    /// Dense clamped squared-ReLU FFN (`-`).
    Dense,
    /// Shortcut latent MoE with clamped squared-ReLU routed + shared experts (`E`).
    Moe,
}

/// Resolved per-block architecture specification for a Mistral 5 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mistral5BlockSpec {
    /// Decoder block index (`0..num_blocks`).
    pub block_idx: usize,
    /// Mixer kind (GDP linear attention or DSA sparse MQA).
    pub mixer: Mistral5MixerType,
    /// Optional FFN kind (none, dense, or shortcut latent MoE).
    pub ffn: Mistral5FfnType,
    /// Whether this block uses DSA sparse top-k attention.
    pub use_sparse: bool,
    /// Whether this block owns a DSA lightning indexer (vs. sharing or none).
    pub has_indexer: bool,
}

impl Mistral5BlockSpec {
    /// Whether this block's mixer is Gated DeltaProduct linear attention.
    #[must_use]
    pub const fn is_linear_attention(self) -> bool {
        matches!(self.mixer, Mistral5MixerType::LinearAttention)
    }

    /// Whether this block has an FFN sublayer.
    #[must_use]
    pub const fn has_ffn(self) -> bool {
        !matches!(self.ffn, Mistral5FfnType::None)
    }

    /// Whether this block's FFN is a shortcut latent MoE.
    #[must_use]
    pub const fn is_moe(self) -> bool {
        matches!(self.ffn, Mistral5FfnType::Moe)
    }
}

/// DSA sparse attention and lightning indexer parameters from `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5DsaConfig {
    /// Number of top-k past key positions attended by each query token.
    pub topk: usize,
    /// Number of indexer query heads.
    pub n_heads: usize,
    /// Head dimension of indexer queries and keys.
    pub head_dim: usize,
    /// LayerNorm epsilon inside the indexer (`q_input_norm` and `k_norm`).
    #[serde(default = "default_indexer_eps")]
    pub norm_eps: f32,
    /// Per-sublayer sharing CSV (`"off,off,...,full,..."`), if present.
    #[serde(default)]
    pub sharing: Option<String>,
    /// Whether the indexer was trained with FP8 quantization.
    #[serde(default = "default_true")]
    pub fp8_indexer: bool,
    /// Whether the KV cache was trained with FP8 quantization.
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

/// Shortcut latent MoE parameters from `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5MoeConfig {
    /// Total routed experts per MoE block.
    pub num_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Output scaling multiplier applied to renormalized sigmoid router weights.
    #[serde(default = "default_one")]
    pub routed_scale: f32,
    /// Intermediate dimension of each routed expert and each shared expert.
    pub expert_hidden_dim: usize,
    /// Number of shared experts per MoE block.
    #[serde(default = "default_num_shared")]
    pub num_shared_experts: usize,
    /// Latent bottleneck dimension between router projection and routed experts.
    pub expert_latent_dim: usize,
    /// Whether a latent RMSNorm runs after routed expert combination.
    #[serde(default = "default_true")]
    pub expert_latent_rms_norm: bool,
    /// Whether the routed MoE reads the wide residual stream before the mixer writes.
    #[serde(default = "default_true")]
    pub shortcut_moe_pos1: bool,
    /// Quantization format of routed experts (e.g. `"mxfp4"`).
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    /// Whether load-balancing router biases are used.
    #[serde(default = "default_true")]
    pub use_load_balancing_bias: bool,
    /// Space where router biases are added (`"score"` or `"logit"`).
    #[serde(default = "default_router_bias_space")]
    pub router_bias_space: String,
}

/// Gated DeltaProduct (GDP) linear attention parameters from `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5GdpConfig {
    /// Number of query/key heads.
    pub n_qk_heads: usize,
    /// Number of value heads.
    pub n_v_heads: usize,
    /// Dimension of each query/key head.
    pub qk_head_dim: usize,
    /// Dimension of each value head.
    pub v_head_dim: usize,
    /// Causal depthwise conv1d kernel size.
    pub conv_kernel_size: usize,
    /// Number of Householder delta-rule updates per token.
    pub num_householder: usize,
    /// Optional lower bound clamp on log-decay.
    #[serde(default)]
    pub decay: Option<Mistral5GdpDecayConfig>,
}

/// GDP decay activation parameters.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5GdpDecayConfig {
    /// Optional minimum log-decay clamp.
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

/// Wide residual stream retention parameters.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5RetentionConfig {
    /// Maximum per-step forget fraction (`retention = 1 - max_forget * sigmoid(-logit)`).
    #[serde(default = "default_max_forget")]
    pub max_forget: f32,
}

/// Wide residual stream settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5WideResidualConfig {
    /// Number of parallel residual streams (`3` for NemoChonk-Nano).
    pub num_residuals: usize,
    /// Retention configuration.
    #[serde(default = "default_retention")]
    pub retention: Mistral5RetentionConfig,
}

/// Residual wrapper block inside `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5ResidualConfig {
    /// Wide residual stream configuration.
    pub wide_residual: Option<Mistral5WideResidualConfig>,
}

/// Bundled Multi-Token Prediction (MTP) drafter configuration from `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5MtpConfig {
    /// Number of MTP transformer layers (`1` for Nano).
    pub n_layers: usize,
    /// Recommended speculative draft depth (`3` for Nano).
    #[serde(default = "default_mtp_depth")]
    pub depth: usize,
    /// Norm strategy (`"megatron"` uses `mtp_norm_e` + `mtp_norm_h`; `"eagle"` skips them).
    #[serde(default = "default_mtp_norm_strategy")]
    pub norm_strategy: String,
    /// Whether the MTP layer uses a latent MoE FFN.
    #[serde(default = "default_true")]
    pub is_moe: bool,
    /// Whether the MTP MoE uses pre-attention shortcut routing.
    #[serde(default = "default_true")]
    pub shortcut_moe: bool,
    /// Optional DSA sparse attention config for the MTP layer.
    #[serde(default)]
    pub dsa: Option<Mistral5DsaConfig>,
}

/// Top-level Mistral 5 (`NemoChonk`) configuration parsed from `params.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mistral5Config {
    /// Model hidden dimension (`3072` for Nano).
    pub dim: usize,
    /// Total sublayer count (`72` for Nano, collapsing into 40 decoder blocks).
    pub n_layers: usize,
    /// Attention head dimension (`256` for Nano).
    pub head_dim: usize,
    /// Dense FFN intermediate dimension (`12288` for Nano).
    pub hidden_dim: usize,
    /// Attention query head count (`16` for Nano).
    pub n_heads: usize,
    /// Attention KV head count (`1` for Nano MQA).
    pub n_kv_heads: usize,
    /// RMSNorm epsilon (`1e-5` for Nano).
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    /// Vocabulary size (`262144` for Nano).
    pub vocab_size: usize,
    /// Whether token embeddings and LM head share weights.
    #[serde(default)]
    pub tied_embeddings: bool,
    /// Maximum context length (`1048576` for Nano).
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// Hybrid layer pattern string (`M`, `*`, `-`, `E`).
    pub hybrid_layer_pattern: String,
    /// Tanh clamp limit for clamped squared-ReLU (`16.0` for Nano).
    #[serde(default = "default_clamp_scale")]
    pub squared_relu_tanh_clamp_scale: f32,
    /// DSA sparse attention configuration.
    #[serde(default)]
    pub dsa: Option<Mistral5DsaConfig>,
    /// Shortcut latent MoE configuration.
    #[serde(default)]
    pub moe: Option<Mistral5MoeConfig>,
    /// Gated DeltaProduct configuration.
    #[serde(default)]
    pub gdp: Option<Mistral5GdpConfig>,
    /// Wide residual stream configuration.
    #[serde(default)]
    pub residual: Option<Mistral5ResidualConfig>,
    /// Bundled sequential MTP speculative drafter configuration, if present.
    #[serde(default)]
    pub mtp: Option<Mistral5MtpConfig>,
}

const fn default_mtp_depth() -> usize {
    3
}

fn default_mtp_norm_strategy() -> String {
    "megatron".to_owned()
}

const fn default_indexer_eps() -> f32 {
    1e-6
}

const fn default_norm_eps() -> f32 {
    1e-5
}

const fn default_max_pos() -> usize {
    1_048_576
}

const fn default_clamp_scale() -> f32 {
    16.0
}

const fn default_one() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

const fn default_num_shared() -> usize {
    1
}

const fn default_max_forget() -> f32 {
    0.1
}

fn default_router_bias_space() -> String {
    "score".to_owned()
}

const fn default_retention() -> Mistral5RetentionConfig {
    Mistral5RetentionConfig { max_forget: 0.1 }
}

/// Splits a Mistral 5 `hybrid_layer_pattern` into `(mixer, ffn)` decoder block pairs.
///
/// Each character is a sublayer: `M` (GDP linear attention) or `*` (DSA sparse attention)
/// opens a new block, and an optional following `-` (dense FFN) or `E` (MoE) attaches to
/// that block.
///
/// # Errors
///
/// Returns an error if the pattern is empty or contains an invalid symbol sequence.
pub fn parse_hybrid_layer_pattern(
    pattern: &str,
) -> Result<Vec<(Mistral5MixerType, Mistral5FfnType)>> {
    let mut blocks: Vec<(Mistral5MixerType, Mistral5FfnType)> = Vec::new();
    for (idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' => blocks.push((Mistral5MixerType::LinearAttention, Mistral5FfnType::None)),
            '*' => blocks.push((Mistral5MixerType::FullAttention, Mistral5FfnType::None)),
            '-' => {
                let Some((_, ffn)) = blocks.last_mut() else {
                    bail!("unexpected '-' at position {idx} of hybrid_layer_pattern");
                };
                ensure!(
                    *ffn == Mistral5FfnType::None,
                    "duplicate FFN '-' at position {idx} of hybrid_layer_pattern"
                );
                *ffn = Mistral5FfnType::Dense;
            }
            'E' => {
                let Some((_, ffn)) = blocks.last_mut() else {
                    bail!("unexpected 'E' at position {idx} of hybrid_layer_pattern");
                };
                ensure!(
                    *ffn == Mistral5FfnType::None,
                    "duplicate FFN 'E' at position {idx} of hybrid_layer_pattern"
                );
                *ffn = Mistral5FfnType::Moe;
            }
            other => bail!("unexpected symbol {other:?} at position {idx} of hybrid_layer_pattern"),
        }
    }
    ensure!(!blocks.is_empty(), "hybrid_layer_pattern must not be empty");
    Ok(blocks)
}

/// Maps each sublayer index in `pattern` to its decoder block index (`0..num_blocks`).
///
/// # Errors
///
/// Returns an error if `pattern` does not start with a mixer symbol (`M` or `*`).
pub fn blocks_of_sublayers(pattern: &str) -> Result<Vec<usize>> {
    let mut blocks = Vec::with_capacity(pattern.len());
    let mut current: Option<usize> = None;
    for (idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                current = Some(current.map_or(0, |b| b + 1));
            }
            '-' | 'E' => {
                ensure!(
                    current.is_some(),
                    "FFN symbol {ch:?} at position {idx} before any mixer"
                );
            }
            other => bail!("unexpected symbol {other:?} at position {idx} of hybrid_layer_pattern"),
        }
        blocks.push(current.expect("checked above"));
    }
    Ok(blocks)
}

/// Canonicalizes a consolidated Mistral 5 safetensors weight name into block-indexed form:
/// - `tok_embeddings.weight` -> `embed_tokens.weight`
/// - `norm.weight` -> `norm.weight`
/// - `output.weight` -> `lm_head.weight`
/// - `wide_residual_readout.read_logit` -> `wide_residual_readout.read_logit`
/// - `layers.{sublayer}.{rest}` -> `blocks.{block_idx}.{mapped_rest}`
/// - Vision / MTP / `qscale_weight` auxiliary tensors return `None`.
#[must_use]
pub fn canonicalize_weight_name(name: &str, sublayer_blocks: &[usize]) -> Option<String> {
    if name.starts_with("mtp_")
        || name.starts_with("vision_encoder.")
        || name.starts_with("mm_embeddings.vision_encoder.")
        || name.starts_with("mm_embeddings.patch_merger.")
        || name.starts_with("mm_embeddings.pre_mm_projector_norm.")
        || name.starts_with("mm_embeddings.vision_language_projection.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("vision_language_adapter.")
        || name.contains(".image_tokens_fake_quantizer")
        || name.ends_with(".qscale_weight")
    {
        return None;
    }
    match name {
        "tok_embeddings.weight" | "mm_embeddings.tok_embeddings.weight" => {
            return Some("embed_tokens.weight".to_owned());
        }
        "norm.weight" => return Some("norm.weight".to_owned()),
        "output.weight" => return Some("lm_head.weight".to_owned()),
        "output.int8_scale" => return Some("lm_head.int8_scale".to_owned()),
        "wide_residual_readout.read_logit" => {
            return Some("wide_residual_readout.read_logit".to_owned());
        }
        _ => {}
    }

    let rest = name.strip_prefix("layers.")?;
    let (idx_str, sub) = rest.split_once('.')?;
    let sublayer_idx: usize = idx_str.parse().ok()?;
    let &block_idx = sublayer_blocks.get(sublayer_idx)?;
    let mapped = map_layer_subname(sub);
    Some(format!("blocks.{block_idx}.{mapped}"))
}

fn map_layer_subname(sub: &str) -> String {
    match sub {
        "attention_connection.reader.read_logit" => {
            return "attention_wide_residual.read_logit".to_owned();
        }
        "attention_connection.writer.write_logit" => {
            return "attention_wide_residual.write_logit".to_owned();
        }
        "attention_connection.writer.discount.retention_logit" => {
            return "attention_wide_residual.retention_logit".to_owned();
        }
        "ffn_connection.reader.read_logit" => {
            return "ffn_wide_residual.read_logit".to_owned();
        }
        "ffn_connection.writer.write_logit" => {
            return "ffn_wide_residual.write_logit".to_owned();
        }
        "ffn_connection.writer.discount.retention_logit" => {
            return "ffn_wide_residual.retention_logit".to_owned();
        }
        "shortcut_moe_reader.read_logit" => {
            return "mlp.shortcut_wide_residual.read_logit".to_owned();
        }
        "attention.decay.A_log" => return "self_attn.A_log".to_owned(),
        "attention.decay.dt_bias" => return "self_attn.dt_bias".to_owned(),
        _ => {}
    }
    if let Some(tail) = sub.strip_prefix("attention_norm.") {
        return format!("input_layernorm.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("ffn_norm.") {
        return format!("post_attention_layernorm.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("shortcut_moe_pre_norm.") {
        return format!("mlp.shortcut_norm.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("attention.wo.") {
        return format!("self_attn.o_proj.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("attention.") {
        return format!("self_attn.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("ffn.ffn.") {
        return format!("mlp.{tail}");
    }
    if let Some(tail) = sub.strip_prefix("feed_forward.") {
        return format!("mlp.{tail}");
    }
    if sub.starts_with("gate.")
        || sub == "router_biases"
        || sub.starts_with("routed_expert_")
        || sub.starts_with("shared_experts.")
        || sub.starts_with("experts.")
    {
        return format!("mlp.{sub}");
    }
    sub.to_owned()
}

impl Mistral5Config {
    /// Returns `true` when `dir` looks like a Mistral 5 (`NemoChonk`) consolidated checkpoint
    /// (`params.json` with a `hybrid_layer_pattern` field).
    #[must_use]
    pub fn is_mistral5_dir(dir: impl AsRef<Path>) -> bool {
        let params_path = dir.as_ref().join("params.json");
        let Ok(raw) = fs::read_to_string(params_path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        val.get("hybrid_layer_pattern").is_some()
    }

    /// Loads `params.json` from a Mistral 5 checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns an error if `params.json` cannot be read, parsed, or validated.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("params.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("reading Mistral 5 config {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing Mistral 5 config {}", path.display()))?;
        ensure!(
            cfg.hybrid_layer_pattern.chars().count() == cfg.n_layers,
            "hybrid_layer_pattern length {} does not match n_layers {}",
            cfg.hybrid_layer_pattern.chars().count(),
            cfg.n_layers
        );
        let _ = cfg.block_specs()?;
        Ok(cfg)
    }

    /// Number of wide residual streams (`3` for NemoChonk-Nano, `1` if absent).
    #[must_use]
    pub fn num_residual_streams(&self) -> usize {
        self.residual
            .as_ref()
            .and_then(|r| r.wide_residual.as_ref())
            .map_or(1, |w| w.num_residuals)
    }

    /// Maximum wide-residual forget fraction (`0.1` for NemoChonk-Nano).
    #[must_use]
    pub fn wide_residual_max_forget(&self) -> f32 {
        self.residual
            .as_ref()
            .and_then(|r| r.wide_residual.as_ref())
            .map_or(0.1, |w| w.retention.max_forget)
    }

    /// Resolves every decoder block's mixer, FFN, and DSA indexer specification.
    ///
    /// # Errors
    ///
    /// Returns an error if `hybrid_layer_pattern` is malformed.
    pub fn block_specs(&self) -> Result<Vec<Mistral5BlockSpec>> {
        let pairs = parse_hybrid_layer_pattern(&self.hybrid_layer_pattern)?;
        let sublayer_blocks = blocks_of_sublayers(&self.hybrid_layer_pattern)?;

        // Map optional per-sublayer `dsa.sharing` CSV to per-block modes.
        let mut block_sharing: Vec<Option<String>> = vec![None; pairs.len()];
        if let Some(sharing_csv) = self.dsa.as_ref().and_then(|d| d.sharing.as_deref()) {
            for (sub_idx, mode) in sharing_csv.split(',').map(str::trim).enumerate() {
                if let Some(&b) = sublayer_blocks.get(sub_idx)
                    && mode != "off"
                {
                    block_sharing[b] = Some(mode.to_owned());
                }
            }
        }

        let has_dsa = self.dsa.is_some();
        let mut specs = Vec::with_capacity(pairs.len());
        for (block_idx, (mixer, ffn)) in pairs.into_iter().enumerate() {
            let (use_sparse, has_indexer) = if !has_dsa || mixer != Mistral5MixerType::FullAttention
            {
                (false, false)
            } else if let Some(mode) = block_sharing[block_idx].as_deref() {
                (mode == "full" || mode == "shared", mode == "full")
            } else {
                (true, true)
            };
            specs.push(Mistral5BlockSpec {
                block_idx,
                mixer,
                ffn,
                use_sparse,
                has_indexer,
            });
        }
        Ok(specs)
    }

    /// Maps each sublayer index (`0..n_layers`) to its decoder block index.
    ///
    /// # Errors
    ///
    /// Returns an error if `hybrid_layer_pattern` is malformed.
    pub fn sublayer_blocks(&self) -> Result<Vec<usize>> {
        blocks_of_sublayers(&self.hybrid_layer_pattern)
    }

    /// Concise human-readable summary of the architecture.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let specs = self.block_specs().unwrap_or_default();
        let n_gdp = specs.iter().filter(|s| s.is_linear_attention()).count();
        let n_dsa = specs.len().saturating_sub(n_gdp);
        let n_moe = specs.iter().filter(|s| s.is_moe()).count();
        let n_dense = specs
            .iter()
            .filter(|s| s.ffn == Mistral5FfnType::Dense)
            .count();
        format!(
            "Mistral5 (dim={}, {} blocks: {} GDP + {} DSA, {} MoE + {} dense, {} streams, vocab={})",
            self.dim,
            specs.len(),
            n_gdp,
            n_dsa,
            n_moe,
            n_dense,
            self.num_residual_streams(),
            self.vocab_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NANO_PATTERN: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn nano_pattern_parses_to_40_blocks() {
        assert_eq!(NANO_PATTERN.len(), 72);
        let pairs = parse_hybrid_layer_pattern(NANO_PATTERN).expect("parse Nano pattern");
        assert_eq!(pairs.len(), 40);
        let n_gdp = pairs
            .iter()
            .filter(|(m, _)| *m == Mistral5MixerType::LinearAttention)
            .count();
        let n_dsa = pairs
            .iter()
            .filter(|(m, _)| *m == Mistral5MixerType::FullAttention)
            .count();
        let n_dense = pairs
            .iter()
            .filter(|(_, f)| *f == Mistral5FfnType::Dense)
            .count();
        let n_moe = pairs
            .iter()
            .filter(|(_, f)| *f == Mistral5FfnType::Moe)
            .count();
        let n_none = pairs
            .iter()
            .filter(|(_, f)| *f == Mistral5FfnType::None)
            .count();
        assert_eq!((n_gdp, n_dsa, n_dense, n_moe, n_none), (32, 8, 4, 28, 8));

        let sub = blocks_of_sublayers(NANO_PATTERN).expect("sublayer blocks");
        assert_eq!(sub.len(), 72);
        assert_eq!(sub[0], 0);
        assert_eq!(sub[1], 0);
        assert_eq!(sub[2], 1);
        assert_eq!(sub[3], 1);
        assert_eq!(sub[4], 2);
        assert_eq!(sub[5], 3);
        assert_eq!(sub[6], 3);
        assert_eq!(sub[70], 39);
        assert_eq!(sub[71], 39);
    }

    #[test]
    fn canonicalize_maps_dense_and_moe_sublayers_to_same_block() {
        let sub = blocks_of_sublayers(NANO_PATTERN).expect("sublayer blocks");
        assert_eq!(
            canonicalize_weight_name("layers.0.attention.wq.weight", &sub).as_deref(),
            Some("blocks.0.self_attn.wq.weight")
        );
        assert_eq!(
            canonicalize_weight_name("layers.1.ffn.ffn.w1.weight", &sub).as_deref(),
            Some("blocks.0.mlp.w1.weight")
        );
        assert_eq!(
            canonicalize_weight_name("layers.5.experts.42.w1.weight", &sub).as_deref(),
            Some("blocks.3.mlp.experts.42.w1.weight")
        );
        assert_eq!(
            canonicalize_weight_name("layers.5.shortcut_moe_reader.read_logit", &sub).as_deref(),
            Some("blocks.3.mlp.shortcut_wide_residual.read_logit")
        );
        assert_eq!(
            canonicalize_weight_name("layers.5.attention.wo.weight", &sub).as_deref(),
            Some("blocks.3.self_attn.o_proj.weight")
        );
        assert_eq!(
            canonicalize_weight_name("layers.5.shared_experts.w1.qscale_weight", &sub),
            None
        );
        assert_eq!(
            canonicalize_weight_name("mtp_layers.0.attention.wq.weight", &sub),
            None
        );
        assert_eq!(
            canonicalize_weight_name("tok_embeddings.weight", &sub).as_deref(),
            Some("embed_tokens.weight")
        );
        assert_eq!(
            canonicalize_weight_name("output.weight", &sub).as_deref(),
            Some("lm_head.weight")
        );
    }
}
