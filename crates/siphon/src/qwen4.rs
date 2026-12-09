use std::{fs, path::Path};

use anyhow::{Context as _, ensure};
use serde::Deserialize;

pub use crate::arch::{ModelArch, detect_model_arch};

/// RoPE parameters for Qwen 4 text attention layers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen4RopeParameters {
    /// Base frequency (`10_000_000` for Qwen4-35B-A3B).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Fraction of `head_dim` rotated by RoPE (`0.25` -> 64 of 256 dims).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// M-RoPE section sizes `[T, H, W]` (`[11, 11, 10]`).
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    /// Whether M-RoPE frequencies are interleaved.
    #[serde(default)]
    pub mrope_interleaved: bool,
}

impl Default for Qwen4RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            mrope_section: default_mrope_section(),
            mrope_interleaved: true,
        }
    }
}

/// EOS token ID field in Hugging Face configs, which may be a single integer or a list.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum TokenIdOrList {
    /// Single token ID.
    Single(u32),
    /// Multiple token IDs; the first is primary.
    List(Vec<u32>),
}

impl TokenIdOrList {
    /// Primary token ID (`None` only if an empty list was given).
    #[must_use]
    pub fn primary(&self) -> Option<u32> {
        match self {
            Self::Single(id) => Some(*id),
            Self::List(ids) => ids.first().copied(),
        }
    }

    /// All token IDs in order.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Single(id) => std::slice::from_ref(id),
            Self::List(ids) => ids.as_slice(),
        }
    }
}

/// Layer attention type in a Qwen 4 text decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen4LayerType {
    /// Gated DeltaNet linear attention layer.
    LinearAttention,
    /// Qwen Sparse Attention (QSA) full attention layer.
    FullAttention,
}

/// Text-model hyperparameters for Qwen 4 MoE (`qwen4_moe_text`), read from `config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Qwen4Config {
    /// Decoder hidden width (`2048`).
    pub hidden_size: usize,
    /// Number of decoder layers (`40`).
    pub num_hidden_layers: usize,
    /// Token vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Primary EOS token ID (also used as PLE n-gram boundary pad).
    pub eos_token_id: TokenIdOrList,
    /// BOS token ID, if present.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// Attention type of each decoder layer (`len == num_hidden_layers`).
    pub layer_types: Vec<Qwen4LayerType>,
    /// Number of parallel hyper-connection residual streams (`4`).
    pub hc_count: usize,
    /// Bottleneck rank of the hyper-connection input mixer (`256`).
    pub hc_lowrank: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Native context window (`1_048_576`).
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    // -- Qwen Sparse Attention (QSA) --
    /// Number of query heads (`16`).
    pub num_attention_heads: usize,
    /// Number of key/value heads (`2`).
    pub num_key_value_heads: usize,
    /// Width of each Q/K/V head (`256`).
    pub head_dim: usize,
    /// QSA indexer query heads (`4`).
    pub indexer_n_heads: usize,
    /// QSA indexer key heads (`1`).
    pub indexer_kv_heads: usize,
    /// QSA indexer head width (`128`).
    pub indexer_head_dim: usize,
    /// QSA indexer token pooling group size (`4`).
    pub indexer_compress_ratio: usize,
    /// QSA sparse token budget (`2048`).
    pub indexer_budget: usize,
    /// Top-level partial rotary factor (`0.25`).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: Qwen4RopeParameters,

    // -- Gated DeltaNet (linear attention) --
    /// Causal depthwise conv1d kernel size (`4`).
    pub linear_conv_kernel_dim: usize,
    /// Number of key/query heads in linear attention (`16`).
    pub linear_num_key_heads: usize,
    /// Width of each linear-attention key/query head (`128`).
    pub linear_key_head_dim: usize,
    /// Number of value heads in linear attention (`32`).
    pub linear_num_value_heads: usize,
    /// Width of each linear-attention value head (`128`).
    pub linear_value_head_dim: usize,
    /// Output gate activation (`"sigmoid"` or `"silu"`).
    #[serde(default)]
    pub output_gate_type: Option<String>,

    // -- Mixture of Experts --
    /// Number of routed experts per layer (`256`).
    pub num_experts: usize,
    /// Experts activated per token (`8`).
    pub num_experts_per_tok: usize,
    /// Per-routed-expert FFN width (`512`).
    pub moe_intermediate_size: usize,
    /// Shared expert FFN width (`512`).
    pub shared_expert_intermediate_size: usize,
    /// Whether top-k router probabilities are renormalized to sum to 1 (default `true`).
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // -- Per-Layer N-gram Embedding (PLE) --
    /// One-indexed decoder layer IDs that have a PLE module (`[2]` -> layer index `1`).
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// Output dimension of the PLE n-gram embedding (`2048`).
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// Kernel size of PLE's dilated causal depthwise conv1d (`4`).
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    /// Maximum n-gram length (`3` -> bigrams + trigrams).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (`8` -> 16 heads total for `ngram_size == 3`).
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    /// Base prime search start for n-gram vocab sizes (`10_000_000`).
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    /// Number of sharded weight tensors storing the PLE n-gram table (`128`).
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    /// Alignment divisor for total PLE n-gram rows (`512`).
    #[serde(default = "default_ngram_divisible_by")]
    pub make_ngram_vocab_size_divisible_by: usize,
    /// Seed for deterministic hash multipliers (`1234`).
    #[serde(default = "default_seed")]
    pub seed: u64,

    // -- Bundled Multi-Token Prediction (MTP) drafter --
    /// Number of bundled MTP layers (`1` for Qwen4-35B-A3B, `0` if absent).
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

/// Vision-tower hyperparameters for Qwen 4 MoE (`qwen4_moe_vision`), read from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Qwen4VisionConfig {
    /// Number of ViT encoder blocks (`27`).
    pub depth: usize,
    /// ViT hidden width (`1152`).
    pub hidden_size: usize,
    /// ViT attention head count (`16`, `head_dim = 72`).
    pub num_heads: usize,
    /// ViT MLP intermediate width (`4304`).
    pub intermediate_size: usize,
    /// Input color channels (`3`).
    #[serde(default = "default_vision_in_channels")]
    pub in_channels: usize,
    /// Spatial patch size in pixels (`16`).
    pub patch_size: usize,
    /// Temporal patch depth (`2`).
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    /// Spatial merge side (`2` -> 2×2 patches merged per visual token).
    pub spatial_merge_size: usize,
    /// Number of learned 2D position embeddings (`2304` = `48 × 48`).
    pub num_position_embeddings: usize,
    /// Projected output hidden size matching text decoder (`2048`).
    pub out_hidden_size: usize,
    /// DeepStack visual layer indices (empty for Qwen4-35B-A3B).
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

const fn default_vision_in_channels() -> usize {
    3
}

const fn default_temporal_patch_size() -> usize {
    2
}

impl Qwen4VisionConfig {
    /// Side of the learned 2D position embedding table (`48` for 2304 entries).
    #[must_use]
    pub fn pos_grid_side(&self) -> usize {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "num_position_embeddings is a small square integer (e.g. 2304)"
        )]
        {
            (self.num_position_embeddings as f64).sqrt().round() as usize
        }
    }

    /// Pixels per merged visual token side (`patch_size * spatial_merge_size = 32`).
    #[must_use]
    pub const fn token_size(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    /// Values per raw input patch (`in_channels * temporal_patch_size * patch_size^2 = 1536`).
    #[must_use]
    pub const fn patch_values(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Loads `vision_config` and multimodal token IDs from `<model_dir>/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if `config.json` cannot be read or contains no `vision_config`.
    pub fn load_with_tokens(
        model_dir: impl AsRef<Path>,
    ) -> anyhow::Result<(Self, Qwen4VisionTokens)> {
        let path = model_dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let file: Qwen4ConfigFile =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let vision = file
            .vision_config
            .context("config.json has no vision_config")?;
        let tokens = Qwen4VisionTokens {
            vision_start_token_id: file
                .vision_start_token_id
                .context("config.json missing vision_start_token_id")?,
            vision_end_token_id: file
                .vision_end_token_id
                .context("config.json missing vision_end_token_id")?,
            image_token_id: file
                .image_token_id
                .context("config.json missing image_token_id")?,
            video_token_id: file
                .video_token_id
                .unwrap_or_else(|| file.image_token_id.unwrap_or(0)),
        };
        Ok((vision, tokens))
    }
}

/// Multimodal delimiter and placeholder token IDs from Qwen 4 `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4VisionTokens {
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

/// Computes 3D M-RoPE `(pos_t, pos_h, pos_w)` arrays of length `prompt_len` and the scalar
/// `rope_delta = max_pos + 1 - prompt_len` for subsequent decode tokens, matching
/// `Qwen3VLForConditionalGeneration._get_mrope_input_positions`.
///
/// Each span `(offset, grid)` describes one contiguous visual placeholder run starting at
/// prompt index `offset` with raw patch grid `[frames, grid_h, grid_w]` and `merge_size = 2`
/// (merged token count = `frames * (grid_h / 2) * (grid_w / 2)`). Spans must be sorted and
/// non-overlapping.
#[must_use]
pub fn compute_mrope_positions(
    prompt_len: usize,
    spans: &[(usize, [usize; 3])],
) -> (Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let mut pos_t = Vec::with_capacity(prompt_len);
    let mut pos_h = Vec::with_capacity(prompt_len);
    let mut pos_w = Vec::with_capacity(prompt_len);
    let mut st = 0usize;
    let mut next_pos = 0i32;

    for &(offset, grid) in spans {
        let clamped_offset = offset.min(prompt_len);
        if clamped_offset > st {
            for _ in st..clamped_offset {
                pos_t.push(next_pos);
                pos_h.push(next_pos);
                pos_w.push(next_pos);
                next_pos += 1;
            }
        }
        let llm_t = grid[0].max(1);
        let llm_h = (grid[1] / 2).max(1);
        let llm_w = (grid[2] / 2).max(1);
        let span_tokens = (llm_t * llm_h * llm_w).min(prompt_len.saturating_sub(clamped_offset));
        let mut emitted = 0usize;
        'outer: for ti in 0..llm_t {
            for hi in 0..llm_h {
                for wi in 0..llm_w {
                    if emitted >= span_tokens {
                        break 'outer;
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "grid dimensions are small positive integers"
                    )]
                    {
                        pos_t.push(next_pos + ti as i32);
                        pos_h.push(next_pos + hi as i32);
                        pos_w.push(next_pos + wi as i32);
                    }
                    emitted += 1;
                }
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "grid dimensions are small positive integers"
        )]
        {
            next_pos += llm_t.max(llm_h).max(llm_w) as i32;
        }
        st = clamped_offset + span_tokens;
    }

    if st < prompt_len {
        for _ in st..prompt_len {
            pos_t.push(next_pos);
            pos_h.push(next_pos);
            pos_w.push(next_pos);
            next_pos += 1;
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "prompt length fits comfortably in i32"
    )]
    let rope_delta = next_pos - prompt_len as i32;
    (pos_t, pos_h, pos_w, rope_delta)
}

#[derive(Deserialize)]
struct Qwen4ConfigFile {
    text_config: Qwen4Config,
    #[serde(default)]
    vision_config: Option<Qwen4VisionConfig>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
}

impl Qwen4Config {
    /// Reads `text_config` from a Qwen 4 checkpoint's `<model_dir>/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, cannot be parsed, or fails
    /// structural invariants.
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let file: Qwen4ConfigFile =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        file.text_config.validate()?;
        Ok(file.text_config)
    }

    /// Validates dimensions required by the CUDA kernels.
    ///
    /// # Errors
    ///
    /// Returns an error if any dimension violates model or kernel invariants.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.layer_types.len() == self.num_hidden_layers,
            "layer_types len {} != num_hidden_layers {}",
            self.layer_types.len(),
            self.num_hidden_layers
        );
        ensure!(self.hc_count > 1, "hc_count must be > 1");
        ensure!(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "num_attention_heads ({}) must divide num_key_value_heads ({})",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        ensure!(
            self.linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads),
            "linear_num_value_heads ({}) must divide linear_num_key_heads ({})",
            self.linear_num_value_heads,
            self.linear_num_key_heads
        );
        ensure!(
            self.eos_token_id.primary().is_some(),
            "eos_token_id must contain at least one token ID"
        );
        Ok(())
    }

    /// Primary EOS token ID (also the PLE n-gram boundary pad token).
    #[must_use]
    pub fn primary_eos_id(&self) -> u32 {
        self.eos_token_id.primary().unwrap_or(0)
    }

    /// Total width of the stacked hyper-connection streams (`hc_count * hidden_size`).
    #[must_use]
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Number of rotary dimensions per attention head (`64` for Qwen4-35B-A3B).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "head_dim is small (256) and partial_rotary_factor is in (0, 1]"
    )]
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        ((self.head_dim as f64) * factor) as usize
    }

    /// Total linear-attention key width (`linear_num_key_heads * linear_key_head_dim`).
    #[must_use]
    pub const fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total linear-attention value width (`linear_num_value_heads * linear_value_head_dim`).
    #[must_use]
    pub const fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Total linear-attention QKV conv width (`2 * key_dim + value_dim`).
    #[must_use]
    pub const fn linear_conv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_value_dim()
    }

    /// Whether the linear-attention gated RMSNorm uses `sigmoid` (vs `silu`).
    #[must_use]
    pub fn linear_gate_is_sigmoid(&self) -> bool {
        self.output_gate_type.as_deref() == Some("sigmoid")
    }

    /// PLE embedding output dimension (`ple_embed_dim` or `hidden_size`).
    #[must_use]
    pub fn ple_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Total PLE n-gram hash heads (`(ngram_size - 1) * heads_per_ngram`).
    #[must_use]
    pub const fn ple_ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Per-head PLE n-gram embedding width (`ple_dim / ple_ngram_heads`).
    #[must_use]
    pub fn ple_head_dim(&self) -> usize {
        self.ple_dim() / self.ple_ngram_heads()
    }

    /// Whether 0-indexed `layer_idx` has a PLE module (`ple_layer_ids` is 1-indexed).
    #[must_use]
    pub fn has_ple(&self, layer_idx: usize) -> bool {
        self.ple_layer_ids.contains(&(layer_idx + 1))
    }

    /// Number of full-attention (QSA) layers.
    #[must_use]
    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::FullAttention)
            .count()
    }

    /// Number of linear-attention (Gated DeltaNet) layers.
    #[must_use]
    pub fn num_linear_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == Qwen4LayerType::LinearAttention)
            .count()
    }
}

const fn default_rope_theta() -> f64 {
    10_000_000.0
}

const fn default_partial_rotary_factor() -> f64 {
    0.25
}

const fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_max_position_embeddings() -> usize {
    1_048_576
}

const fn default_true() -> bool {
    true
}

const fn default_ple_conv_kernel_size() -> usize {
    4
}

const fn default_ngram_size() -> usize {
    3
}

const fn default_heads_per_ngram() -> usize {
    8
}

const fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}

const fn default_split_ngram_parts() -> usize {
    128
}

const fn default_ngram_divisible_by() -> usize {
    512
}

const fn default_seed() -> u64 {
    1234
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen4_35b_a3b_config() {
        let json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "bos_token_id": 248044,
                "eos_token_id": 248044,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_size": 2048,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "make_ngram_vocab_size_divisible_by": 512,
                "max_position_embeddings": 1048576,
                "moe_intermediate_size": 512,
                "ngram_size": 3,
                "ngram_vocab_size_base": 10000000,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000
                },
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "vocab_size": 248320
            }
        }"#;
        let file: Qwen4ConfigFile = serde_json::from_str(json).expect("parse config");
        let cfg = file.text_config;
        cfg.validate().expect("valid config");
        assert_eq!(cfg.hc_hidden_size(), 8192);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.linear_conv_dim(), 8192);
        assert_eq!(cfg.ple_ngram_heads(), 16);
        assert_eq!(cfg.ple_head_dim(), 128);
        assert!(!cfg.has_ple(0));
        assert!(cfg.has_ple(1));
        assert!(cfg.linear_gate_is_sigmoid());
        assert!(cfg.norm_topk_prob);
        assert_eq!(cfg.num_linear_attention_layers(), 3);
        assert_eq!(cfg.num_full_attention_layers(), 1);
    }

    #[test]
    fn mrope_positions_text_only_and_multimodal() {
        // Text-only prompt: linear 0..N, rope_delta == 0.
        let (t, h, w, delta) = compute_mrope_positions(5, &[]);
        assert_eq!(t, vec![0, 1, 2, 3, 4]);
        assert_eq!(h, vec![0, 1, 2, 3, 4]);
        assert_eq!(w, vec![0, 1, 2, 3, 4]);
        assert_eq!(delta, 0);

        // Single image: 2 prefix tokens (e.g. role + <|vision_start|>),
        // 2x3 merged visual tokens (grid = [1, 4, 6]), 2 suffix tokens.
        // Prefix: pos 0, 1 -> next_pos = 2.
        // Image (6 tokens): t=2, h in {2,3}, w in {2,3,4} -> max_pos = 4 -> next_pos = 5.
        // Suffix (2 tokens): pos 5, 6 -> max_pos = 6 -> rope_delta = 6 + 1 - 10 = -3.
        let (t, h, w, delta) = compute_mrope_positions(10, &[(2, [1, 4, 6])]);
        assert_eq!(t, vec![0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(h, vec![0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(w, vec![0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        assert_eq!(delta, -3);

        // Two images (or two video frames) with text between them:
        // [text(1), img1(2x2 -> 4 tok), text(2), img2(2x2 -> 4 tok), text(1)] = 12 tokens.
        // img1 starts at 1: t=1, h=1..3, w=1..3 -> next_pos = 3.
        // mid text: pos 3, 4 -> next_pos = 5.
        // img2 starts at 7: t=5, h=5..7, w=5..7 -> next_pos = 7.
        // tail text: pos 7 -> max_pos = 7 -> delta = 7 + 1 - 12 = -4.
        let (t, h, w, delta) = compute_mrope_positions(12, &[(1, [1, 4, 4]), (7, [1, 4, 4])]);
        assert_eq!(t, vec![0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 5, 7]);
        assert_eq!(h, vec![0, 1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7]);
        assert_eq!(w, vec![0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7]);
        assert_eq!(delta, -4);
    }
}
