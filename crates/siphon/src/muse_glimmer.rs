//! Meta Muse Glimmer 1.5 (`muse_glimmer` / `muse_glimmer_text`) configuration,
//! DFlash-2 speculative drafter config, and chat-template helpers.

use std::{fmt::Write as _, fs, path::Path};

use anyhow::{Context as _, ensure};
use serde::Deserialize;
use serde_json::Value;

/// Parsed text-decoder configuration for Meta Muse Glimmer 1.5 (`30B` dense hybrid SWA + global NoPE).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerConfig {
    /// Decoder hidden dimension (`6656`).
    pub hidden_size: usize,
    /// SwiGLU intermediate dimension (`19968`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`52`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`32`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`2`, GQA 16:1).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Vocabulary size (`202048`).
    pub vocab_size: usize,
    /// Maximum supported position (`1048576`).
    pub max_position_embeddings: usize,
    /// Local sliding-window size (`2048`).
    pub sliding_window: usize,
    /// Pre-norm / embed-norm / qk-norm / final-norm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Post-attention / post-FFN centered RMSNorm epsilon (`1e-8`).
    pub post_norm_eps: f32,
    /// QK-norm multiplier applied to queries (`3.87`, folded into attention scale `qk_scale_factor / sqrt(head_dim)`).
    pub qk_scale_factor: f32,
    /// Output logit multiplier (`0.19611613513818404`).
    pub output_multiplier: f32,
    /// Final tanh logit softcapping (`20.0`).
    pub final_logit_softcapping: f32,
    /// RoPE base frequency on local sliding-window layers (`500000.0`).
    pub rope_theta: f32,
    /// Per-layer boolean: `true` for local sliding-window + RoPE layers (`layer % 4 != 3`),
    /// `false` for global full-attention NoPE layers (`layer % 4 == 3`).
    pub is_sliding: Vec<bool>,
    /// BOS token ID (`200000`, `<|begin_of_text|>`).
    pub bos_token_id: u32,
    /// Primary EOS token ID (`200001`, `<|end_of_text|>`).
    pub eos_token_id: u32,
    /// Stop token IDs (includes `<|end_of_text|>` and `<|eot|>`).
    pub stop_token_ids: Vec<u32>,
    /// Whether checkpoint uses `model.language_model.*` prefix (multimodal HF export) vs `model.*`.
    pub uses_language_model_prefix: bool,
}

impl MuseGlimmerConfig {
    /// Loads and validates a Muse Glimmer 1.5 checkpoint `config.json`.
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parses raw `config.json` text into a validated [`MuseGlimmerConfig`].
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing config.json")?;
        let has_nested = root.get("text_config").is_some();
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = get_usize(tc, "hidden_size", 6656);
        let intermediate_size = get_usize(tc, "intermediate_size", 19968);
        let num_hidden_layers = get_usize(tc, "num_hidden_layers", 52);
        let num_attention_heads = get_usize(tc, "num_attention_heads", 32);
        let num_key_value_heads = get_usize(tc, "num_key_value_heads", 2);
        let head_dim = get_usize(tc, "head_dim", 128);
        let vocab_size = get_usize(tc, "vocab_size", 202_048);
        let max_position_embeddings = get_usize(tc, "max_position_embeddings", 1_048_576);
        let sliding_window = get_usize(tc, "sliding_window", 2048);
        let rms_norm_eps = get_f32(tc, "rms_norm_eps", 1e-5);
        let post_norm_eps = get_f32(tc, "post_norm_eps", 1e-8);
        let qk_scale_factor = get_f32(tc, "qk_scale_factor", 3.87);
        let output_multiplier = get_f32(tc, "output_multiplier", 0.196_116_13);
        let final_logit_softcapping = get_f32(tc, "final_logit_softcapping", 20.0);
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| tc.get("rope_theta").and_then(Value::as_f64))
            .map_or(500_000.0, |v| v as f32);

        let is_sliding: Vec<bool> =
            if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
                arr.iter()
                    .map(|v| v.as_str() == Some("sliding_attention"))
                    .collect()
            } else {
                (0..num_hidden_layers).map(|i| i % 4 != 3).collect()
            };
        ensure!(
            is_sliding.len() == num_hidden_layers,
            "layer_types len {} != num_hidden_layers {num_hidden_layers}",
            is_sliding.len()
        );

        let bos_token_id = get_u32(tc, "bos_token_id", 200_000);
        let eos_token_id = get_u32(tc, "eos_token_id", 200_001);
        let mut stop_token_ids = vec![eos_token_id];
        // <|eot|> is token 200008 in Muse Glimmer 1.5 tokenizer.
        if !stop_token_ids.contains(&200_008) {
            stop_token_ids.push(200_008);
        }

        let cfg = Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            rope_theta,
            is_sliding,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            uses_language_model_prefix: has_nested,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates invariants required by the Laminar Muse Glimmer 1.5 kernel suite.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.hidden_size > 0 && self.hidden_size.is_multiple_of(16));
        ensure!(self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(16));
        ensure!(self.head_dim == 128, "head_dim must be 128");
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
        );
        Ok(())
    }

    /// Number of local sliding-window layers (`39`).
    #[must_use]
    pub fn num_sliding_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| s).count()
    }

    /// Number of global full-attention NoPE layers (`13`).
    #[must_use]
    pub fn num_global_layers(&self) -> usize {
        self.is_sliding.iter().filter(|&&s| !s).count()
    }

    /// Effective attention dot-product scale (`qk_scale_factor / sqrt(head_dim)`).
    #[must_use]
    pub fn attn_scale(&self) -> f32 {
        self.qk_scale_factor / (self.head_dim as f32).sqrt()
    }

    /// Tensor prefix for decoder weights (`"model.language_model."` or `"model."`).
    #[must_use]
    pub const fn weight_prefix(&self) -> &'static str {
        if self.uses_language_model_prefix {
            "model.language_model."
        } else {
            "model."
        }
    }

    /// Human-readable one-line summary for `siphon inspect` and `siphon bench`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "arch muse_glimmer | hidden {} | layers {} ({} SWA-{} + {} global NoPE) | heads {}Q/{}KVx{} | ffn {} | vocab {}",
            self.hidden_size,
            self.num_hidden_layers,
            self.num_sliding_layers(),
            self.sliding_window,
            self.num_global_layers(),
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.intermediate_size,
            self.vocab_size,
        )
    }
}

/// Configuration for Muse Glimmer 1.5's DFlash-2 speculative drafter
/// (`Muse-Glimmer-1.5-30B-NVFP4-assistant` or BF16 `Muse-Glimmer-1.5-30B-assistant`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerDflashConfig {
    /// Number of Qwen3 draft layers (`5`).
    pub num_hidden_layers: usize,
    /// Hidden width (`6656`).
    pub hidden_size: usize,
    /// FFN intermediate width (`19968`).
    pub intermediate_size: usize,
    /// Query heads (`32`).
    pub num_attention_heads: usize,
    /// KV heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dim (`128`).
    pub head_dim: usize,
    /// Sliding window (`2048`).
    pub sliding_window: usize,
    /// RoPE theta (`500000.0`).
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Vocabulary size (`202048`).
    pub vocab_size: usize,
    /// Draft block length (`16`: 1 anchor + 15 mask slots).
    pub block_size: usize,
    /// Mask token ID (`201818`).
    pub mask_token_id: u32,
    /// Target layer inputs tapped (`[1, 13, 25, 37, 49]`).
    pub target_layer_ids: Vec<usize>,
    /// Dynamic grouped conv tap count (`2`).
    pub conv_kernel_size: usize,
    /// Dynamic grouped conv channel group size (`16`).
    pub conv_group_size: usize,
    /// Candidate selector bilinear rank (`256`).
    pub selector_rank: usize,
    /// Candidate selector top-k (`16`).
    pub selector_top_k: usize,
    /// Optional logit output multiplier (defaults to `1.0` for Muse Glimmer DFlash-2).
    pub output_multiplier: f32,
    /// Optional final logit softcap (`0.0` = disabled for Muse Glimmer DFlash-2).
    pub final_logit_softcapping: f32,
    /// `true` if backbone linears (`fc`, `q/k/v/o_proj`, `gate/up/down_proj`) are ModelOpt `W4A16_NVFP4`.
    pub is_nvfp4: bool,
}

#[derive(Deserialize)]
struct RawDflashSubConfig {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    #[serde(default = "default_two")]
    conv_kernel_size: usize,
    #[serde(default = "default_sixteen")]
    conv_group_size: usize,
    #[serde(default = "default_256")]
    selector_rank: usize,
    #[serde(default = "default_sixteen")]
    selector_top_k: usize,
    #[serde(default = "default_one_f32")]
    output_multiplier: f32,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

const fn default_two() -> usize {
    2
}
const fn default_sixteen() -> usize {
    16
}
const fn default_256() -> usize {
    256
}
const fn default_one_f32() -> f32 {
    1.0
}

impl MuseGlimmerDflashConfig {
    /// Loads and validates a Muse Glimmer 1.5 DFlash-2 drafter `config.json`.
    pub fn load(dir: impl AsRef<Path>, target: &MuseGlimmerConfig) -> anyhow::Result<Self> {
        let path = dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let root: Value = serde_json::from_str(&text).context("parsing dflash config.json")?;
        let arch = root.pointer("/architectures/0").and_then(Value::as_str);
        ensure!(
            arch == Some("DFlash2DraftModel"),
            "expected DFlash2DraftModel drafter, got {arch:?}"
        );
        let dc_val = root
            .get("dflash_config")
            .context("dflash config.json missing dflash_config")?;
        let dc: RawDflashSubConfig =
            serde_json::from_value(dc_val.clone()).context("parsing dflash_config")?;
        let is_nvfp4 = root
            .pointer("/quantization_config/quant_algo")
            .and_then(Value::as_str)
            .is_some_and(|a| a.contains("NVFP4"));

        let cfg = Self {
            num_hidden_layers: get_usize(&root, "num_hidden_layers", 5),
            hidden_size: get_usize(&root, "hidden_size", 6656),
            intermediate_size: get_usize(&root, "intermediate_size", 19968),
            num_attention_heads: get_usize(&root, "num_attention_heads", 32),
            num_key_value_heads: get_usize(&root, "num_key_value_heads", 8),
            head_dim: get_usize(&root, "head_dim", 128),
            sliding_window: get_usize(&root, "sliding_window", 2048),
            rope_theta: root
                .pointer("/rope_parameters/rope_theta")
                .and_then(Value::as_f64)
                .or_else(|| root.get("rope_theta").and_then(Value::as_f64))
                .map_or(500_000.0, |v| v as f32),
            rms_norm_eps: get_f32(&root, "rms_norm_eps", 1e-5),
            vocab_size: get_usize(&root, "vocab_size", target.vocab_size),
            block_size: dc.block_size,
            mask_token_id: dc.mask_token_id,
            target_layer_ids: dc.target_layer_ids,
            conv_kernel_size: dc.conv_kernel_size,
            conv_group_size: dc.conv_group_size,
            selector_rank: dc.selector_rank,
            selector_top_k: dc.selector_top_k,
            output_multiplier: dc.output_multiplier,
            final_logit_softcapping: dc.final_logit_softcapping.unwrap_or(0.0),
            is_nvfp4,
        };
        ensure!(
            cfg.hidden_size == target.hidden_size,
            "drafter hidden_size {} != target {}",
            cfg.hidden_size,
            target.hidden_size
        );
        ensure!(
            cfg.target_layer_ids.len() == 5,
            "expected 5 DFlash-2 target taps, got {}",
            cfg.target_layer_ids.len()
        );
        ensure!(
            cfg.target_layer_ids
                .iter()
                .all(|&id| id < target.num_hidden_layers),
            "target_layer_ids {:?} out of range for {} layers",
            cfg.target_layer_ids,
            target.num_hidden_layers
        );
        ensure!(cfg.block_size >= 2 && cfg.block_size <= 16);
        ensure!(cfg.conv_kernel_size == 2 && cfg.conv_group_size == 16);
        ensure!(cfg.selector_rank == 256 && cfg.selector_top_k == 16);
        Ok(cfg)
    }

    /// Number of speculative draft tokens proposed per round (`block_size - 1 = 15`).
    #[must_use]
    pub const fn num_draft_tokens(&self) -> usize {
        self.block_size - 1
    }
}

/// Maps `reasoning_effort` (`low|medium|high|xhigh|none`) to Muse Glimmer 1.5's
/// `Reasoning strength: <N>.` system directive (matching `chat_template.jinja`).
#[must_use]
pub fn reasoning_strength_value(effort: Option<&str>) -> Option<u32> {
    match effort.map(str::to_ascii_lowercase).as_deref() {
        Some("none" | "off" | "0") => None,
        Some("low") => Some(8),
        Some("medium") => Some(32),
        Some("high") => Some(256),
        Some("xhigh") | None => Some(512),
        Some(other) => other.parse::<u32>().ok().or(Some(512)),
    }
}

/// Formats a simple single-turn user prompt with Muse Glimmer 1.5's chat template tokens.
#[must_use]
pub fn format_single_turn_prompt(
    system: Option<&str>,
    user_prompt: &str,
    reasoning_effort: Option<&str>,
) -> String {
    let mut out = String::from("<|begin_of_text|><|start|>system<|message|>");
    if let Some(strength) = reasoning_strength_value(reasoning_effort) {
        let _ = write!(out, "Reasoning strength: {strength}.");
        if let Some(sys) = system
            && !sys.is_empty()
        {
            out.push_str("\n\n");
            out.push_str(sys);
        }
    } else if let Some(sys) = system
        && !sys.is_empty()
    {
        out.push_str(sys);
    }
    out.push_str("<|eot|><|start|>user<|message|>");
    out.push_str(user_prompt);
    out.push_str("<|eot|>");
    if reasoning_strength_value(reasoning_effort).is_none() {
        out.push_str("<|start|>assistant to=user<|message|>");
    } else {
        out.push_str("<|start|>assistant to=self<|message|>");
    }
    out
}

fn get_usize(val: &Value, key: &str, default: usize) -> usize {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

fn get_u32(val: &Value, key: &str, default: u32) -> u32 {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(default)
}

fn get_f32(val: &Value, key: &str, default: f32) -> f32 {
    val.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_muse_glimmer_15_config_and_hybrid_pattern() {
        let json = r#"{
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rope_parameters": { "rope_theta": 500000.0 },
                "bos_token_id": 200000,
                "eos_token_id": 200001
            }
        }"#;
        let cfg = MuseGlimmerConfig::from_json_str(json).expect("parse MuseGlimmerConfig");
        assert_eq!(cfg.num_sliding_layers(), 39);
        assert_eq!(cfg.num_global_layers(), 13);
        assert!(cfg.uses_language_model_prefix);
        assert!((cfg.attn_scale() - 3.87 / 128.0_f32.sqrt()).abs() < 1e-6);
    }
}
