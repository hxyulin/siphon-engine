//! Model architecture detection, unified checkpoint config, and per-architecture capabilities.

use std::{fmt, path::Path};

use anyhow::Context as _;
use serde::Deserialize;

use crate::{
    DecoderArchSpec, Mistral5Config, MuseGlimmerConfig, Qwen4Config, TextConfig,
    models::transformer::TransformerConfig,
};

/// Model architecture family detected from a checkpoint's `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArch {
    /// Thinking Machines Lab Inkling 2 Mini (looped MoE transformer).
    Inkling2,
    /// Alibaba Qwen 4 MoE (`qwen4_moe`: hybrid Gated DeltaNet + QSA + 4-stream HC + PLE).
    Qwen4Moe,
    /// Meta Llama family (`llama` / `mllama` standard GQA dense transformer).
    Llama,
    /// Alibaba Qwen 2.5 / Qwen 3 dense transformer (`qwen2` / `qwen3`).
    Qwen3,
    /// Alibaba Qwen 3 MoE (`qwen3_moe`).
    Qwen3Moe,
    /// Mistral / Mixtral GQA dense or MoE transformer (`mistral` / `mixtral`).
    Mistral,
    /// Mistral 5 (`NemoChonk`: 3-stream wide residuals + GDP + DSA sparse MQA + MXFP4 MoE).
    Mistral5,
    /// Meta Muse Glimmer 1.5 (`muse_glimmer`: 30B dense 3:1 SWA-2048/global NoPE + DFlash-2).
    MuseGlimmer,
    /// Google Gemma 2 / Gemma 3 transformer (`gemma` / `gemma2` / `gemma3`).
    Gemma,
    /// DeepSeek V2 / V3 / R1 MLA + MoE (`deepseek_v2` / `deepseek_v3`).
    DeepSeek,
    /// NVIDIA Nemotron-H hybrid Mamba-2 + NoPE Attention + Relu2 MoE (`nemotron_h`).
    NemotronH,
    /// Any other Hugging Face checkpoint architecture without a dedicated schema yet.
    Other,
}

impl ModelArch {
    /// Human-readable architecture label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Inkling2 => "inkling2",
            Self::Qwen4Moe => "qwen4_moe",
            Self::Llama => "llama",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Mistral => "mistral",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
            Self::Gemma => "gemma",
            Self::DeepSeek => "deepseek",
            Self::NemotronH => "nemotron_h",
            Self::Other => "generic",
        }
    }

    /// Maps a normalized [`DecoderArchSpec::arch_name`] string back to [`ModelArch`].
    #[must_use]
    pub fn from_arch_name(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "inkling2" => Self::Inkling2,
            "qwen4_moe" => Self::Qwen4Moe,
            "mistral5" => Self::Mistral5,
            "muse_glimmer" => Self::MuseGlimmer,
            "nemotron_h" => Self::NemotronH,
            "qwen3_moe" => Self::Qwen3Moe,
            "qwen3" | "qwen2" => Self::Qwen3,
            "llama" | "mllama" => Self::Llama,
            "mistral" | "mixtral" => Self::Mistral,
            s if s.starts_with("gemma") => Self::Gemma,
            s if s.starts_with("deepseek") => Self::DeepSeek,
            _ => Self::Other,
        }
    }

    /// Default API model name reported by `siphon serve` when `--name` is not supplied.
    #[must_use]
    pub const fn default_model_name(self) -> Option<&'static str> {
        match self {
            Self::Inkling2 => Some("inkling-2-mini"),
            Self::Qwen4Moe => Some("qwen4-35b-a3b"),
            Self::Mistral5 => Some("nemochonk-nano"),
            Self::MuseGlimmer => Some("muse-glimmer-1.5-30b"),
            Self::Llama
            | Self::Qwen3
            | Self::Qwen3Moe
            | Self::Mistral
            | Self::Gemma
            | Self::DeepSeek
            | Self::NemotronH
            | Self::Other => None,
        }
    }

    /// Static runtime capability matrix for this architecture family.
    ///
    /// Prefer [`ModelConfig::capabilities`] or [`DecoderArchSpec::capabilities`] when a full
    /// checkpoint config is available (e.g. to distinguish dense Mistral from Mixtral MoE).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "flat static capability table across all supported model architectures"
    )]
    pub const fn capabilities(self) -> ModelCapabilities {
        match self {
            Self::Inkling2 => ModelCapabilities {
                serve_cuda: true,
                serve_metal: false,
                serve_vulkan: false,
                serve_cpu: false,
                serve_mlx: true,
                plan: true,
                vision: true,
                prefix_cache: true,
                host_cache: true,
                abliterate: false,
                bundled_draft: true,
                dflash2: true,
                max_batch: crate::memory::BATCH_ROWS,
            },
            Self::Qwen4Moe => ModelCapabilities {
                serve_cuda: true,
                serve_metal: false,
                serve_vulkan: false,
                serve_cpu: false,
                serve_mlx: true,
                plan: false,
                vision: true,
                prefix_cache: false,
                host_cache: false,
                abliterate: true,
                bundled_draft: true,
                dflash2: true,
                max_batch: crate::models::qwen4::MAX_QWEN4_STREAMS,
            },
            Self::Mistral5 => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: false,
                serve_cpu: false,
                serve_mlx: false,
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: false,
                abliterate: false,
                bundled_draft: true,
                dflash2: false,
                max_batch: 1,
            },
            Self::MuseGlimmer => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: true,
                serve_cpu: true,
                serve_mlx: false,
                plan: false,
                vision: true,
                prefix_cache: true,
                host_cache: false,
                abliterate: false,
                bundled_draft: false,
                dflash2: true,
                max_batch: 16,
            },
            Self::Llama | Self::Qwen3 | Self::Mistral | Self::Gemma => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: true,
                serve_cpu: true,
                serve_mlx: true,
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: false,
                abliterate: false,
                bundled_draft: false,
                dflash2: false,
                max_batch: 16,
            },
            Self::DeepSeek => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: false,
                serve_cpu: false,
                serve_mlx: false,
                plan: false,
                vision: false,
                prefix_cache: false,
                host_cache: false,
                abliterate: false,
                bundled_draft: true,
                dflash2: true,
                max_batch: 1,
            },
            Self::Qwen3Moe | Self::NemotronH | Self::Other => ModelCapabilities {
                serve_cuda: false,
                serve_metal: false,
                serve_vulkan: false,
                serve_cpu: false,
                serve_mlx: true,
                plan: false,
                vision: false,
                prefix_cache: false,
                host_cache: false,
                abliterate: false,
                bundled_draft: false,
                dflash2: false,
                max_batch: 1,
            },
        }
    }
}

impl fmt::Display for ModelArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Capabilities supported by a model architecture in Siphon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "flat static capability flags matching architecture features"
)]
pub struct ModelCapabilities {
    /// Whether `siphon serve --backend cuda` has a native CUDA implementation.
    pub serve_cuda: bool,
    /// Whether `siphon serve --backend metal` has a native Apple Silicon Metal implementation.
    pub serve_metal: bool,
    /// Whether `siphon serve --backend vulkan` has a Vulkan 1.3 compute implementation.
    pub serve_vulkan: bool,
    /// Whether `siphon serve --backend cpu` has a portable CPU implementation.
    pub serve_cpu: bool,
    /// Whether `siphon serve --backend mlx` can attempt to run this checkpoint via MLX-LM.
    pub serve_mlx: bool,
    /// Whether `siphon plan` has a full VRAM planner for this architecture.
    pub plan: bool,
    /// Whether multimodal image input (`--vision`) is implemented.
    pub vision: bool,
    /// Whether GPU prefix caching is implemented.
    pub prefix_cache: bool,
    /// Whether host/disk prefix cache tiers are implemented.
    pub host_cache: bool,
    /// Whether runtime output-space `--abliterate` is implemented.
    pub abliterate: bool,
    /// Whether a bundled drafter (`DSpark` or `MTP`) is supported.
    pub bundled_draft: bool,
    /// Whether external `DFlash 2` speculative drafting is supported.
    pub dflash2: bool,
    /// Maximum concurrent request batch size supported by the CUDA engine.
    pub max_batch: usize,
}

#[derive(Deserialize)]
struct ArchProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    text_config: Option<TextConfigProbe>,
    #[serde(default)]
    hybrid_layer_pattern: Option<String>,
}

#[derive(Deserialize)]
struct TextConfigProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    loop_config: Option<serde_json::Value>,
}

/// Detects the model architecture from `<model_dir>/config.json`.
///
/// # Errors
///
/// Returns an error if `config.json` cannot be read or parsed as JSON.
pub fn detect_model_arch(model_dir: impl AsRef<Path>) -> anyhow::Result<ModelArch> {
    let dir = model_dir.as_ref();
    if Mistral5Config::is_mistral5_dir(dir) {
        return Ok(ModelArch::Mistral5);
    }
    let bytes = crate::http_client::read_file_or_http(dir, "config.json")?
        .ok_or_else(|| anyhow::anyhow!("missing config.json in {}", dir.display()))?;
    let text = String::from_utf8(bytes)
        .with_context(|| format!("decoding {}/config.json as UTF-8", dir.display()))?;
    detect_model_arch_str(&text).with_context(|| format!("parsing {}/config.json", dir.display()))
}

/// Detects the model architecture from raw `config.json` text.
///
/// # Errors
///
/// Returns an error if `text` is not valid JSON.
pub fn detect_model_arch_str(text: &str) -> anyhow::Result<ModelArch> {
    let probe: ArchProbe = serde_json::from_str(text)?;
    let top = probe.model_type.as_deref();
    let nested = probe
        .text_config
        .as_ref()
        .and_then(|t| t.model_type.as_deref());
    let has_arch = |pfx: &str| probe.architectures.iter().any(|a| a.starts_with(pfx));

    if top == Some("qwen4_moe") || nested == Some("qwen4_moe_text") || has_arch("Qwen4Moe") {
        return Ok(ModelArch::Qwen4Moe);
    }
    if top.is_some_and(|t| t.starts_with("inkling2"))
        || nested.is_some_and(|t| t.starts_with("inkling2"))
        || has_arch("Inkling2")
        || probe
            .text_config
            .as_ref()
            .is_some_and(|t| t.loop_config.is_some())
    {
        return Ok(ModelArch::Inkling2);
    }
    if top == Some("muse_glimmer") || nested == Some("muse_glimmer_text") || has_arch("MuseGlimmer")
    {
        return Ok(ModelArch::MuseGlimmer);
    }
    if top == Some("mistral5") || nested == Some("mistral5") || probe.hybrid_layer_pattern.is_some()
    {
        return Ok(ModelArch::Mistral5);
    }
    if top == Some("nemotron_h") || nested == Some("nemotron_h") || has_arch("NemotronH") {
        return Ok(ModelArch::NemotronH);
    }
    if top == Some("qwen3_moe") || nested == Some("qwen3_moe") || has_arch("Qwen3Moe") {
        return Ok(ModelArch::Qwen3Moe);
    }
    if matches!(top, Some("qwen3" | "qwen2"))
        || matches!(nested, Some("qwen3" | "qwen2"))
        || has_arch("Qwen3For")
        || has_arch("Qwen2For")
    {
        return Ok(ModelArch::Qwen3);
    }
    if matches!(top, Some("llama" | "mllama"))
        || matches!(nested, Some("llama" | "mllama"))
        || has_arch("LlamaFor")
        || has_arch("MllamaFor")
    {
        return Ok(ModelArch::Llama);
    }
    if matches!(top, Some("mistral" | "mixtral"))
        || matches!(nested, Some("mistral" | "mixtral"))
        || has_arch("MistralFor")
        || has_arch("MixtralFor")
    {
        return Ok(ModelArch::Mistral);
    }
    if top.is_some_and(|t| t.starts_with("gemma"))
        || nested.is_some_and(|t| t.starts_with("gemma"))
        || has_arch("Gemma")
    {
        return Ok(ModelArch::Gemma);
    }
    if top.is_some_and(|t| t.starts_with("deepseek"))
        || nested.is_some_and(|t| t.starts_with("deepseek"))
        || has_arch("Deepseek")
    {
        return Ok(ModelArch::DeepSeek);
    }

    Ok(ModelArch::Other)
}

/// Generic Hugging Face transformer hyperparameters extracted from any `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GenericConfig {
    /// Top-level or nested `model_type` string, if present.
    pub model_type: Option<String>,
    /// Hugging Face `architectures` class names.
    pub architectures: Vec<String>,
    /// Hidden dimension (`hidden_size`).
    pub hidden_size: Option<usize>,
    /// Number of decoder layers (`num_hidden_layers`).
    pub num_hidden_layers: Option<usize>,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: Option<usize>,
    /// Query attention heads (`num_attention_heads`).
    pub num_attention_heads: Option<usize>,
    /// Key/value attention heads (`num_key_value_heads`).
    pub num_key_value_heads: Option<usize>,
    /// Per-head dimension (`head_dim`).
    pub head_dim: Option<usize>,
    /// Dense FFN or expert intermediate width (`intermediate_size` / `moe_intermediate_size`).
    pub intermediate_size: Option<usize>,
    /// Total routed experts (`num_experts` / `n_routed_experts` / `num_local_experts`).
    pub num_experts: Option<usize>,
    /// Active experts per token (`num_experts_per_tok`).
    pub num_experts_per_tok: Option<usize>,
    /// Maximum context length (`max_position_embeddings` / `model_max_length`).
    pub max_position_embeddings: Option<usize>,
}

#[derive(Deserialize, Default)]
struct RawGenericFields {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_local_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    model_max_length: Option<usize>,
    #[serde(default)]
    text_config: Option<Box<Self>>,
}

impl GenericConfig {
    fn from_json_str(text: &str) -> anyhow::Result<Self> {
        let top: RawGenericFields = serde_json::from_str(text)?;
        let inner = top.text_config.as_deref();
        let pick = |a: Option<usize>, b: Option<usize>| a.or(b);
        Ok(Self {
            model_type: top
                .model_type
                .or_else(|| inner.and_then(|t| t.model_type.clone())),
            architectures: if top.architectures.is_empty() {
                inner.map_or_else(Vec::new, |t| t.architectures.clone())
            } else {
                top.architectures
            },
            hidden_size: pick(top.hidden_size, inner.and_then(|t| t.hidden_size)),
            num_hidden_layers: pick(
                top.num_hidden_layers,
                inner.and_then(|t| t.num_hidden_layers),
            ),
            vocab_size: pick(top.vocab_size, inner.and_then(|t| t.vocab_size)),
            num_attention_heads: pick(
                top.num_attention_heads,
                inner.and_then(|t| t.num_attention_heads),
            ),
            num_key_value_heads: pick(
                top.num_key_value_heads,
                inner.and_then(|t| t.num_key_value_heads),
            ),
            head_dim: pick(top.head_dim, inner.and_then(|t| t.head_dim)),
            intermediate_size: pick(
                top.moe_intermediate_size.or(top.intermediate_size),
                inner.and_then(|t| t.moe_intermediate_size.or(t.intermediate_size)),
            ),
            num_experts: top
                .num_experts
                .or(top.n_routed_experts)
                .or(top.num_local_experts)
                .or_else(|| {
                    inner.and_then(|t| t.num_experts.or(t.n_routed_experts).or(t.num_local_experts))
                }),
            num_experts_per_tok: pick(
                top.num_experts_per_tok,
                inner.and_then(|t| t.num_experts_per_tok),
            ),
            max_position_embeddings: top
                .max_position_embeddings
                .or(top.model_max_length)
                .or_else(|| inner.and_then(|t| t.max_position_embeddings.or(t.model_max_length))),
        })
    }
}

/// Parsed checkpoint configuration across all model architectures recognized by Siphon.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelConfig {
    /// Thinking Machines Lab Inkling 2 Mini.
    Inkling2(Box<TextConfig>),
    /// Alibaba Qwen 4 MoE (`qwen4_moe`).
    Qwen4Moe(Box<Qwen4Config>),
    /// Mistral 5 (`NemoChonk`).
    Mistral5(Box<Mistral5Config>),
    /// Meta Muse Glimmer 1.5 (`muse_glimmer`).
    MuseGlimmer(Box<MuseGlimmerConfig>),
    /// NVIDIA Nemotron-H hybrid Mamba-2 + NoPE Attention + Relu2 MoE (`nemotron_h`).
    NemotronH(Box<DecoderArchSpec>),
    /// Generic decoder specification parsed directly into [`DecoderArchSpec`] (e.g. `hy_v4_flash`,
    /// `deepseek_v41`).
    GenericDecoder(Box<DecoderArchSpec>),
    /// Standard decoder-only GQA dense or MoE transformer (`Llama`, `Qwen3`, `Qwen3Moe`).
    Transformer(ModelArch, Box<TransformerConfig>),
    /// Generic Hugging Face checkpoint metadata.
    Other(Box<GenericConfig>),
}

#[derive(Deserialize)]
struct TextConfigWrapper {
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct Qwen4ConfigWrapper {
    text_config: Qwen4Config,
}

impl ModelConfig {
    /// Loads and parses `<model_dir>/config.json` into the matching architecture variant.
    ///
    /// # Errors
    ///
    /// Returns an error if `config.json` cannot be read or does not match its detected schema.
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        if Mistral5Config::is_mistral5_dir(model_dir.as_ref()) {
            return Ok(Self::Mistral5(Box::new(Mistral5Config::load(
                model_dir.as_ref(),
            )?)));
        }
        let dir = model_dir.as_ref();
        let path = dir.join("config.json");
        let text = if let Some(bytes) = crate::http_client::read_file_or_http(dir, "config.json")? {
            String::from_utf8(bytes)
                .with_context(|| format!("decoding {} as UTF-8", path.display()))?
        } else {
            anyhow::bail!("reading {}: file not found", path.display());
        };
        Self::from_json_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parses raw `config.json` text into the matching [`ModelConfig`] variant.
    ///
    /// # Errors
    ///
    /// Returns an error if `text` is invalid JSON or fails schema validation for a known
    /// architecture.
    pub fn from_json_str(text: &str) -> anyhow::Result<Self> {
        match detect_model_arch_str(text)? {
            ModelArch::Inkling2 => {
                let file: TextConfigWrapper = serde_json::from_str(text)?;
                Ok(Self::Inkling2(Box::new(file.text_config)))
            }
            ModelArch::Qwen4Moe => {
                let file: Qwen4ConfigWrapper = serde_json::from_str(text)?;
                file.text_config.validate()?;
                Ok(Self::Qwen4Moe(Box::new(file.text_config)))
            }
            arch @ (ModelArch::Llama
            | ModelArch::Qwen3
            | ModelArch::Qwen3Moe
            | ModelArch::Mistral
            | ModelArch::Gemma) => {
                let cfg = TransformerConfig::from_json_str(text)?;
                Ok(Self::Transformer(arch, Box::new(cfg)))
            }
            ModelArch::Mistral5 => {
                let cfg: Mistral5Config = serde_json::from_str(text)?;
                Ok(Self::Mistral5(Box::new(cfg)))
            }
            ModelArch::MuseGlimmer => {
                let cfg = MuseGlimmerConfig::from_json_str(text)?;
                Ok(Self::MuseGlimmer(Box::new(cfg)))
            }
            ModelArch::NemotronH => {
                let spec = DecoderArchSpec::from_hf_config_str(text)?;
                Ok(Self::NemotronH(Box::new(spec)))
            }
            ModelArch::DeepSeek | ModelArch::Other => {
                if let Ok(spec) = DecoderArchSpec::from_hf_config_str(text)
                    && spec.is_generic_decoder_supported()
                {
                    return Ok(Self::GenericDecoder(Box::new(spec)));
                }
                Ok(Self::Other(Box::new(GenericConfig::from_json_str(text)?)))
            }
        }
    }

    /// Architecture family of this configuration.
    #[must_use]
    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Inkling2(_) => ModelArch::Inkling2,
            Self::Qwen4Moe(_) => ModelArch::Qwen4Moe,
            Self::Mistral5(_) => ModelArch::Mistral5,
            Self::MuseGlimmer(_) => ModelArch::MuseGlimmer,
            Self::NemotronH(_) => ModelArch::NemotronH,
            Self::GenericDecoder(spec) => ModelArch::from_arch_name(&spec.arch_name),
            Self::Transformer(arch, _) => *arch,
            Self::Other(g) => {
                if g.model_type
                    .as_deref()
                    .is_some_and(|t| t.starts_with("deepseek"))
                    || g.architectures.iter().any(|a| a.starts_with("Deepseek"))
                {
                    ModelArch::DeepSeek
                } else {
                    ModelArch::Other
                }
            }
        }
    }

    /// Runtime capabilities derived from [`DecoderArchSpec`] (single source of truth),
    /// falling back to [`ModelArch::capabilities`] for unrecognized checkpoints.
    #[must_use]
    pub fn capabilities(&self) -> ModelCapabilities {
        DecoderArchSpec::from_model_config(self)
            .map_or_else(|_| self.arch().capabilities(), |s| s.capabilities())
    }

    /// Default API model name when the user did not override `--name`.
    #[must_use]
    pub fn default_model_name(&self, model_dir: &Path) -> String {
        if let Some(name) = self.arch().default_model_name() {
            return name.to_owned();
        }
        if let Some(dir_name) = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
        {
            return dir_name.to_owned();
        }
        match self {
            Self::Transformer(arch, t) => {
                if t.model_type.is_empty() {
                    arch.label().to_owned()
                } else {
                    t.model_type.clone()
                }
            }
            Self::NemotronH(spec) | Self::GenericDecoder(spec) => spec.arch_name.clone(),
            Self::Other(g) => g
                .model_type
                .clone()
                .unwrap_or_else(|| "unknown-model".to_owned()),
            Self::Inkling2(_) | Self::Qwen4Moe(_) | Self::Mistral5(_) | Self::MuseGlimmer(_) => {
                unreachable!("handled above")
            }
        }
    }

    /// Decoder hidden dimension, if known.
    #[must_use]
    pub const fn hidden_size(&self) -> Option<usize> {
        match self {
            Self::Inkling2(c) => Some(c.hidden_size),
            Self::Qwen4Moe(c) => Some(c.hidden_size),
            Self::Mistral5(c) => Some(c.dim),
            Self::MuseGlimmer(c) => Some(c.hidden_size),
            Self::NemotronH(c) | Self::GenericDecoder(c) => Some(c.hidden),
            Self::Transformer(_, c) => Some(c.hidden_size),
            Self::Other(c) => c.hidden_size,
        }
    }

    /// Number of decoder layers, if known.
    #[must_use]
    pub const fn num_hidden_layers(&self) -> Option<usize> {
        match self {
            Self::Inkling2(c) => Some(c.num_hidden_layers),
            Self::Qwen4Moe(c) => Some(c.num_hidden_layers),
            Self::Mistral5(c) => Some(c.n_layers),
            Self::MuseGlimmer(c) => Some(c.num_hidden_layers),
            Self::NemotronH(c) | Self::GenericDecoder(c) => Some(c.layers.len()),
            Self::Transformer(_, c) => Some(c.num_hidden_layers),
            Self::Other(c) => c.num_hidden_layers,
        }
    }

    /// Vocabulary size, if known.
    #[must_use]
    pub const fn vocab_size(&self) -> Option<usize> {
        match self {
            Self::Inkling2(c) => Some(c.vocab_size),
            Self::Qwen4Moe(c) => Some(c.vocab_size),
            Self::Mistral5(c) => Some(c.vocab_size),
            Self::MuseGlimmer(c) => Some(c.vocab_size),
            Self::NemotronH(c) | Self::GenericDecoder(c) => Some(c.vocab),
            Self::Transformer(_, c) => Some(c.vocab_size),
            Self::Other(c) => c.vocab_size,
        }
    }

    /// Maximum supported sequence length, if known.
    #[must_use]
    pub const fn max_position_embeddings(&self) -> Option<usize> {
        match self {
            Self::Inkling2(c) => Some(c.model_max_length),
            Self::Qwen4Moe(c) => Some(c.max_position_embeddings),
            Self::Mistral5(c) => Some(c.max_position_embeddings),
            Self::MuseGlimmer(c) => Some(c.max_position_embeddings),
            Self::NemotronH(c) | Self::GenericDecoder(c) => Some(c.max_position_embeddings),
            Self::Transformer(_, c) => Some(c.max_position_embeddings),
            Self::Other(c) => c.max_position_embeddings,
        }
    }

    /// Single-line human-readable configuration summary for `siphon inspect`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        match self {
            Self::Inkling2(c) => format!(
                "arch inkling2 | hidden {} | layers {} ({} visits per token) | experts {} top-{} width {} | vocab {}",
                c.hidden_size,
                c.num_hidden_layers,
                c.layer_visits(),
                c.n_routed_experts,
                c.num_experts_per_tok,
                c.intermediate_size,
                c.vocab_size,
            ),
            Self::Qwen4Moe(c) => format!(
                "arch qwen4_moe | hidden {} | layers {} ({} GDN + {} QSA, {}x HC) | experts {} top-{} width {} | vocab {}",
                c.hidden_size,
                c.num_hidden_layers,
                c.num_linear_attention_layers(),
                c.num_full_attention_layers(),
                c.hc_count,
                c.num_experts,
                c.num_experts_per_tok,
                c.moe_intermediate_size,
                c.vocab_size,
            ),
            Self::Mistral5(c) => c.summary_line(),
            Self::MuseGlimmer(c) => c.summary_line(),
            Self::NemotronH(c) | Self::GenericDecoder(c) => c.summary_line(),
            Self::Transformer(arch, c) => c.summary_line(*arch),
            Self::Other(c) => {
                let mut parts = Vec::new();
                let label = c
                    .model_type
                    .as_deref()
                    .or_else(|| c.architectures.first().map(String::as_str))
                    .unwrap_or("unknown");
                parts.push(format!("arch {label}"));
                if let Some(h) = c.hidden_size {
                    parts.push(format!("hidden {h}"));
                }
                if let Some(l) = c.num_hidden_layers {
                    parts.push(format!("layers {l}"));
                }
                if let (Some(e), Some(k)) = (c.num_experts, c.num_experts_per_tok) {
                    if let Some(w) = c.intermediate_size {
                        parts.push(format!("experts {e} top-{k} width {w}"));
                    } else {
                        parts.push(format!("experts {e} top-{k}"));
                    }
                } else if let Some(w) = c.intermediate_size {
                    parts.push(format!("ffn {w}"));
                }
                if let Some(v) = c.vocab_size {
                    parts.push(format!("vocab {v}"));
                }
                if let Some(ctx) = c.max_position_embeddings {
                    parts.push(format!("max_ctx {ctx}"));
                }
                parts.join(" | ")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_inkling2_qwen4_llama_qwen3_and_generic_architectures() {
        let inkling = r#"{
            "model_type": "inkling2",
            "architectures": ["Inkling2ForConditionalGeneration"],
            "text_config": {"model_type": "inkling2_loop_text"}
        }"#;
        assert_eq!(detect_model_arch_str(inkling).unwrap(), ModelArch::Inkling2);

        let qwen4 = r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"]
        }"#;
        assert_eq!(detect_model_arch_str(qwen4).unwrap(), ModelArch::Qwen4Moe);

        let llama = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 128256,
            "max_position_embeddings": 131072
        }"#;
        assert_eq!(detect_model_arch_str(llama).unwrap(), ModelArch::Llama);
        let cfg = ModelConfig::from_json_str(llama).unwrap();
        assert_eq!(cfg.arch(), ModelArch::Llama);
        assert_eq!(cfg.hidden_size(), Some(4096));
        assert_eq!(cfg.num_hidden_layers(), Some(32));
        assert_eq!(cfg.vocab_size(), Some(128_256));
        assert_eq!(cfg.max_position_embeddings(), Some(131_072));
        assert_eq!(
            cfg.summary_line(),
            "arch llama | hidden 4096 | layers 32 (32q/8kv x 128) | ffn 14336 | vocab 128256 | max_ctx 131072"
        );
        assert_eq!(
            cfg.default_model_name(Path::new("/models/Llama-3.1-8B-Instruct")),
            "Llama-3.1-8B-Instruct"
        );

        let deepseek = r#"{
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "hidden_size": 7168,
            "num_hidden_layers": 61,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
            "vocab_size": 129280
        }"#;
        let ds_cfg = ModelConfig::from_json_str(deepseek).unwrap();
        assert_eq!(ds_cfg.arch(), ModelArch::DeepSeek);
        assert_eq!(
            ds_cfg.summary_line(),
            "arch deepseek_v3 | hidden 7168 | layers 61 | experts 256 top-8 width 2048 | vocab 129280"
        );

        let gemma = r#"{
            "model_type": "gemma3_text",
            "architectures": ["Gemma3ForCausalLM"],
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "intermediate_size": 15360,
            "vocab_size": 262208
        }"#;
        let g_cfg = ModelConfig::from_json_str(gemma).unwrap();
        assert_eq!(g_cfg.arch(), ModelArch::Gemma);
        assert_eq!(g_cfg.hidden_size(), Some(3840));
    }

    #[test]
    fn parses_qwen3_moe_transformer_and_kv_sizing() {
        let qwen3_moe = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
            "vocab_size": 151936,
            "max_position_embeddings": 40960
        }"#;
        let cfg = ModelConfig::from_json_str(qwen3_moe).unwrap();
        assert_eq!(cfg.arch(), ModelArch::Qwen3Moe);
        assert_eq!(
            cfg.summary_line(),
            "arch qwen3_moe | hidden 2048 | layers 48 (32q/4kv x 128) | experts 128 top-8 width 768 | vocab 151936 | max_ctx 40960"
        );
        let ModelConfig::Transformer(_, t) = cfg else {
            panic!("expected Transformer variant");
        };
        // 48 layers * 2 (K+V) * 4 kv_heads * 128 head_dim * 1 byte (FP8) = 49,152 B/pos.
        assert_eq!(t.kv_bytes_per_pos(1), 49_152);
    }

    #[test]
    fn detects_nemotron_h_and_uses_arch_spec_capabilities() {
        let nh_json = r#"{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "hidden_size": 2688,
            "num_hidden_layers": 3,
            "vocab_size": 131072,
            "max_position_embeddings": 262144,
            "hybrid_override_pattern": "ME*",
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856
        }"#;
        assert_eq!(
            detect_model_arch_str(nh_json).unwrap(),
            ModelArch::NemotronH
        );
        let cfg = ModelConfig::from_json_str(nh_json).unwrap();
        assert_eq!(cfg.arch(), ModelArch::NemotronH);
        assert_eq!(cfg.hidden_size(), Some(2688));
        assert_eq!(cfg.num_hidden_layers(), Some(3));
        assert_eq!(cfg.vocab_size(), Some(131_072));
        assert!(cfg.capabilities().serve_cuda);
        assert!(cfg.capabilities().serve_metal);
        assert!(cfg.summary_line().contains("arch nemotron_h"));

        // Mixtral MoE reports serve_cuda=false via DecoderArchSpec::capabilities
        // even though ModelArch::Mistral covers both dense Mistral and Mixtral.
        let mixtral = r#"{
            "model_type": "mixtral",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 32000
        }"#;
        let mx_cfg = ModelConfig::from_json_str(mixtral).unwrap();
        assert_eq!(mx_cfg.arch(), ModelArch::Mistral);
        assert!(!mx_cfg.capabilities().serve_cuda);
    }
}
