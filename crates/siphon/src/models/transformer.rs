//! Standard decoder-only transformer configuration (Llama 3, Qwen 2.5, Qwen 3, Qwen 3 MoE,
//! Mistral, Gemma) and host-side KV/memory estimation.

use std::fmt::Write as _;

use anyhow::ensure;
use serde::Deserialize;

use crate::arch::ModelArch;

/// Hyperparameters for standard GQA dense or MoE decoder-only Hugging Face transformers.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TransformerConfig {
    /// Hugging Face `model_type` string (e.g. `"llama"`, `"qwen3"`, `"qwen3_moe"`).
    #[serde(default)]
    pub model_type: String,
    /// Residual stream width.
    pub hidden_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Query attention heads per layer.
    pub num_attention_heads: usize,
    /// Key/value attention heads per layer (defaults to `num_attention_heads` for MHA).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Explicit per-head width (defaults to `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Dense FFN intermediate size.
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    /// Routed expert FFN intermediate size (for MoE models such as `qwen3_moe`).
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Total routed experts (`num_experts` / `num_local_experts` / `n_routed_experts`).
    #[serde(default, alias = "num_local_experts", alias = "n_routed_experts")]
    pub num_experts: Option<usize>,
    /// Active experts routed per token.
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// Maximum context length.
    #[serde(default = "default_max_pos", alias = "model_max_length")]
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct MaybeNested {
    #[serde(default)]
    text_config: Option<TransformerConfig>,
    #[serde(flatten)]
    flat: Option<TransformerConfig>,
}

impl TransformerConfig {
    /// Parses a [`TransformerConfig`] from top-level or nested `text_config` JSON.
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let parsed: MaybeNested = serde_json::from_str(text)?;
        let cfg = parsed
            .text_config
            .or(parsed.flat)
            .ok_or_else(|| anyhow::anyhow!("missing transformer config fields in config.json"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates basic structural invariants.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.hidden_size > 0, "hidden_size must be positive");
        ensure!(
            self.num_hidden_layers > 0,
            "num_hidden_layers must be positive"
        );
        ensure!(
            self.num_attention_heads > 0,
            "num_attention_heads must be positive"
        );
        let kv = self.kv_heads();
        ensure!(
            kv > 0 && self.num_attention_heads.is_multiple_of(kv),
            "num_attention_heads ({}) must divide num_key_value_heads ({kv})",
            self.num_attention_heads
        );
        ensure!(self.head_dim() > 0, "head_dim must be positive");
        Ok(())
    }

    /// Effective number of KV heads per layer.
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    /// Effective per-head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    /// KV cache bytes per token position across all layers for `kv_elem_bytes` (`1` for FP8, `2` for BF16).
    #[must_use]
    pub fn kv_bytes_per_pos(&self, kv_elem_bytes: usize) -> usize {
        self.num_hidden_layers * 2 * self.kv_heads() * self.head_dim() * kv_elem_bytes
    }

    /// Estimates maximum per-slot context tokens that fit within `budget_bytes` after
    /// subtracting `gpu_ckpt_bytes` and `scratch_reserve`.
    #[must_use]
    pub fn estimate_max_context(
        &self,
        budget_bytes: usize,
        gpu_ckpt_bytes: usize,
        scratch_reserve: usize,
        streams: usize,
        kv_elem_bytes: usize,
    ) -> usize {
        let avail = budget_bytes.saturating_sub(gpu_ckpt_bytes.saturating_add(scratch_reserve));
        let per_pos = self.kv_bytes_per_pos(kv_elem_bytes) * streams.max(1);
        avail
            .checked_div(per_pos)
            .unwrap_or(0)
            .min(self.max_position_embeddings)
    }

    /// Single-line summary formatted for `siphon inspect`.
    #[must_use]
    pub fn summary_line(&self, arch: ModelArch) -> String {
        let label = if self.model_type.is_empty() {
            arch.label()
        } else {
            self.model_type.as_str()
        };
        let mut s = format!(
            "arch {label} | hidden {} | layers {} ({}q/{}kv x {})",
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.kv_heads(),
            self.head_dim(),
        );
        if let (Some(e), Some(k)) = (self.num_experts, self.num_experts_per_tok) {
            let w = self.moe_intermediate_size.or(self.intermediate_size);
            if let Some(w) = w {
                let _ = write!(s, " | experts {e} top-{k} width {w}");
            } else {
                let _ = write!(s, " | experts {e} top-{k}");
            }
        } else if let Some(w) = self.intermediate_size {
            let _ = write!(s, " | ffn {w}");
        }
        let _ = write!(
            s,
            " | vocab {} | max_ctx {}",
            self.vocab_size, self.max_position_embeddings
        );
        s
    }
}

const fn default_max_pos() -> usize {
    131_072
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f64 {
    1_000_000.0
}
