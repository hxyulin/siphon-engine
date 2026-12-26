//! Model-driven kernel profile inspection from Hugging Face `config.json` checkpoints.
//!
//! Drives both Mode A selective AOT builds (`SIPHON_KERNEL_PROFILE=all|qwen4|inkling2`) and
//! Mode B runtime JIT compilation specialized to a concrete checkpoint's dimensions and
//! quantization format.

use std::{env, fs, path::Path};

use anyhow::{Context as _, bail};
use laminar_core::dsl::QuantEncoding;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siphon::{DecoderArchSpec, FfnSpec, KvCacheEncSpec, MixerSpec, NormKind, PosEncSpec};

/// Environment variable selecting a subset of AOT kernel bundles during `cargo build`.
pub const ENV_KERNEL_PROFILE: &str = "SIPHON_KERNEL_PROFILE";

/// Expert weight encoding detected or requested for Qwen 4 checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen4ExpertKind {
    /// Default / mixed (emit NVFP4 + HINT4XL + FP8 bundles so any Qwen 4 checkpoint works).
    #[default]
    All,
    /// NVFP4 routed experts (`nvidia-nvfp4`, `qwen4-35b-a3b-nvfp4`).
    Nvfp4,
    /// HINT4XL (`L4G16M8-H256-B256F`) 4-bit LUT-quantized routed experts.
    Hint4Xl,
    /// FP8 block-128 or BF16 routed experts.
    Fp8,
}

/// Model-specialized Qwen 4 MoE profile extracted from `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Profile {
    /// Decoder hidden width (e.g. `2048`).
    pub hidden_size: usize,
    /// Per-expert intermediate width (e.g. `512`).
    pub intermediate_size: usize,
    /// Number of routed experts (e.g. `256`).
    pub num_experts: usize,
    /// Active experts per token (`top_k`, e.g. `8`).
    pub top_k: usize,
    /// Attention head dimension (e.g. `256`).
    pub head_dim: usize,
    /// Number of query heads (e.g. `16`).
    pub num_q_heads: usize,
    /// Number of KV heads (e.g. `2`).
    pub num_kv_heads: usize,
    /// RMSNorm epsilon (e.g. `1e-6`).
    pub rms_norm_eps: f32,
    /// Whether the checkpoint includes a vision tower (`vision_config`).
    pub has_vision: bool,
    /// Expert quantization flavor detected from checkpoint metadata.
    pub expert_kind: Qwen4ExpertKind,
}

impl Default for Qwen4Profile {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            intermediate_size: 512,
            num_experts: 256,
            top_k: 8,
            head_dim: 256,
            num_q_heads: 16,
            num_kv_heads: 2,
            rms_norm_eps: 1e-6,
            has_vision: true,
            expert_kind: Qwen4ExpertKind::All,
        }
    }
}

/// Model-specialized Inkling 2 Mini profile extracted from `config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2Profile {
    /// Decoder hidden width (e.g. `2304`).
    pub hidden_size: usize,
    /// Per-expert FFN width (e.g. `512`).
    pub intermediate_size: usize,
    /// Number of routed experts (e.g. `128`).
    pub num_experts: usize,
    /// Active experts per token (e.g. `8`).
    pub top_k: usize,
    /// Attention head dimension (e.g. `128`).
    pub head_dim: usize,
    /// Number of query heads.
    pub num_q_heads: usize,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

impl Default for Inkling2Profile {
    fn default() -> Self {
        Self {
            hidden_size: 2304,
            intermediate_size: 512,
            num_experts: 128,
            top_k: 8,
            head_dim: 128,
            num_q_heads: 18,
            num_kv_heads: 2,
            rms_norm_eps: 1e-6,
        }
    }
}

/// Model-specialized Mistral 5 (`NemoChonk`) hybrid GDP + DSA + MXFP4 MoE profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mistral5Profile {
    /// Decoder hidden dimension (e.g. `3072`).
    pub dim: usize,
    /// Number of routed MoE experts (e.g. `512`).
    pub num_experts: usize,
    /// Number of active experts per token (e.g. `12`).
    pub top_k: usize,
    /// Number of hybrid blocks (e.g. `40`).
    pub n_layers: usize,
    /// RMSNorm epsilon (e.g. `1e-5`).
    pub rms_norm_eps: f32,
}

impl Default for Mistral5Profile {
    fn default() -> Self {
        Self {
            dim: 3072,
            num_experts: 512,
            top_k: 12,
            n_layers: 40,
            rms_norm_eps: 1e-5,
        }
    }
}

/// Model-specialized Meta Muse Glimmer 1.5 (`30B` dense hybrid SWA + global NoPE + DFlash-2) profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerProfile {
    /// Decoder hidden dimension (`6656`).
    pub hidden_size: usize,
    /// SwiGLU FFN width (`19968`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`52`).
    pub n_layers: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
}

impl Default for MuseGlimmerProfile {
    fn default() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19968,
            n_layers: 52,
            rms_norm_eps: 1e-5,
        }
    }
}

/// Generic transformer profile synthesized directly from any Hugging Face `config.json`
/// (Llama 3, Qwen 2.5 / Qwen 3, Gemma 2/3, Mistral, DeepSeek, etc.).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenericDenseProfile {
    /// Normalized architecture tag (e.g. `"llama"`, `"qwen3"`, `"gemma3"`).
    pub arch_tag: String,
    /// Decoder hidden dimension (`H`).
    pub hidden_size: usize,
    /// FFN intermediate dimension (`I`).
    pub intermediate_size: usize,
    /// Per-head dimension (`D`).
    pub head_dim: usize,
    /// Number of query heads.
    pub num_q_heads: usize,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Uses `(1 + w)` RMSNorm weighting (Gemma / Qwen 4 style).
    pub one_plus_weight: bool,
    /// RoPE base frequency (`rope_theta`).
    pub rope_theta: f32,
    /// Weight quantization encoding for synthesized dense kernels.
    pub weight_enc: QuantEncoding,
    /// KV cache encoding for synthesized decode attention kernels.
    pub kv_enc: QuantEncoding,
}

/// Selects which model kernel suite(s) to emit and compile.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelKernelProfile {
    /// Full multi-model kernel suite (Qwen 4 + Inkling 2 + generic dense). Default for AOT builds.
    #[default]
    All,
    /// Qwen 4 MoE (`qwen4_moe` / `qwen4_moe_text`) specialized bundle set.
    Qwen4(Qwen4Profile),
    /// Inkling 2 Mini specialized bundle set.
    Inkling2(Inkling2Profile),
    /// Mistral 5 (`NemoChonk`) hybrid GDP + DSA + MXFP4 MoE suite (Metal + CUDA).
    Mistral5(Mistral5Profile),
    /// Meta Muse Glimmer 1.5 (+ DFlash-2) canonical Metal + CUDA suite (`stdlib/core_ops.lam`).
    MuseGlimmer(MuseGlimmerProfile),
    /// Dynamically synthesized declarative kernels for any dense transformer `config.json`.
    GenericDense(GenericDenseProfile),
}

impl ModelKernelProfile {
    /// Reads `SIPHON_KERNEL_PROFILE` (`"all"`, `"qwen4"`, `"inkling2"`), defaulting to [`Self::All`].
    pub fn from_env() -> anyhow::Result<Self> {
        match env::var(ENV_KERNEL_PROFILE) {
            Ok(raw) => Self::parse_name(&raw),
            Err(env::VarError::NotPresent) => Ok(Self::All),
            Err(err) => bail!("reading {ENV_KERNEL_PROFILE}: {err}"),
        }
    }

    /// Parses a named profile (`"all"`, `"qwen4"`, `"qwen4-nvfp4"`, `"qwen4-hint4xl"`, `"inkling2"`).
    pub fn parse_name(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "all" => Ok(Self::All),
            "qwen4" => Ok(Self::Qwen4(Qwen4Profile::default())),
            "qwen4-nvfp4" => Ok(Self::Qwen4(Qwen4Profile {
                expert_kind: Qwen4ExpertKind::Nvfp4,
                ..Qwen4Profile::default()
            })),
            "qwen4-hint4xl" | "hint4xl" => Ok(Self::Qwen4(Qwen4Profile {
                expert_kind: Qwen4ExpertKind::Hint4Xl,
                ..Qwen4Profile::default()
            })),
            "inkling2" | "inkling2-mini" => Ok(Self::Inkling2(Inkling2Profile::default())),
            "mistral5" | "nemochonk" => Ok(Self::Mistral5(Mistral5Profile::default())),
            "muse_glimmer" | "muse-glimmer" | "glimmer" => {
                Ok(Self::MuseGlimmer(MuseGlimmerProfile::default()))
            }
            other => bail!(
                "unknown kernel profile `{other}`; expected all, qwen4, qwen4-nvfp4, qwen4-hint4xl, inkling2, mistral5, or muse_glimmer"
            ),
        }
    }

    /// Inspects `<model_dir>/config.json` (and optional `quantization_config` / directory hints)
    /// to derive a model-specialized [`ModelKernelProfile`].
    pub fn from_model_dir(model_dir: &Path) -> anyhow::Result<Self> {
        let config_path = if model_dir.is_file() {
            model_dir.to_path_buf()
        } else {
            let params_path = model_dir.join("params.json");
            let cfg_path = model_dir.join("config.json");
            if params_path.is_file() && !cfg_path.is_file() {
                params_path
            } else {
                cfg_path
            }
        };
        let raw = fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;
        let mut profile = Self::from_config_json(&raw)?;
        if let Self::Qwen4(ref mut q4) = profile
            && q4.expert_kind == Qwen4ExpertKind::All
        {
            q4.expert_kind = detect_qwen4_expert_kind_from_dir(model_dir);
        }
        Ok(profile)
    }

    /// Parses a Hugging Face `config.json` string into a specialized [`ModelKernelProfile`].
    #[expect(
        clippy::too_many_lines,
        reason = "parses all supported model architecture config JSON variants"
    )]
    pub fn from_config_json(json_str: &str) -> anyhow::Result<Self> {
        let root: Value = serde_json::from_str(json_str).context("parsing config.json")?;
        let text = root.get("text_config").unwrap_or(&root);
        let model_type = text
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");

        // 1. Qwen 4 MoE (`qwen4_moe` / `qwen4_moe_text`)
        if matches!(model_type, "qwen4_moe" | "qwen4_moe_text" | "qwen3_5_moe")
            || root
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|a| a.contains("Qwen4"))
                })
        {
            let hidden_size = get_usize(text, "hidden_size", 2048);
            let intermediate_size = get_usize(text, "moe_intermediate_size", 0);
            let intermediate_size = if intermediate_size > 0 {
                intermediate_size
            } else {
                get_usize(text, "intermediate_size", 512)
            };
            let num_q_heads = get_usize(text, "num_attention_heads", 16);
            let num_kv_heads = get_usize(text, "num_key_value_heads", 2);
            let head_dim = get_usize(text, "head_dim", hidden_size / num_q_heads.max(1));
            let expert_kind = detect_qwen4_expert_kind_from_json(&root);
            return Ok(Self::Qwen4(Qwen4Profile {
                hidden_size,
                intermediate_size,
                num_experts: get_usize(text, "num_experts", 256),
                top_k: get_usize(text, "num_experts_per_tok", 8),
                head_dim,
                num_q_heads,
                num_kv_heads,
                rms_norm_eps: get_f32(text, "rms_norm_eps", 1e-6),
                has_vision: root.get("vision_config").is_some(),
                expert_kind,
            }));
        }

        // 2. Inkling 2 Mini (identified by `loop_config` or `n_layers_per_attn_res_block`)
        if text.get("loop_config").is_some() || text.get("n_layers_per_attn_res_block").is_some() {
            let hidden_size = get_usize(text, "hidden_size", 2304);
            let num_q_heads = get_usize(text, "num_attention_heads", 18);
            let num_kv_heads = get_usize(text, "num_key_value_heads", 2);
            return Ok(Self::Inkling2(Inkling2Profile {
                hidden_size,
                intermediate_size: get_usize(text, "intermediate_size", 512),
                num_experts: get_usize(text, "n_routed_experts", 128),
                top_k: get_usize(text, "num_experts_per_tok", 8),
                head_dim: get_usize(text, "head_dim", 128),
                num_q_heads,
                num_kv_heads,
                rms_norm_eps: get_f32(text, "rms_norm_eps", 1e-6),
            }));
        }

        // 2b. Mistral 5 (`NemoChonk`) `params.json` (identified by `hybrid_layer_pattern`)
        if text.get("hybrid_layer_pattern").is_some() {
            let moe = text.get("moe").unwrap_or(text);
            return Ok(Self::Mistral5(Mistral5Profile {
                dim: get_usize(text, "dim", 3072),
                num_experts: get_usize(moe, "num_experts", 512),
                top_k: get_usize(moe, "num_experts_per_tok", 12),
                n_layers: get_usize(text, "n_layers", 40),
                rms_norm_eps: get_f32(text, "norm_eps", 1e-5),
            }));
        }

        // 2c. Meta Muse Glimmer 1.5 (`muse_glimmer` / `muse_glimmer_text`)
        if matches!(model_type, "muse_glimmer" | "muse_glimmer_text")
            || root
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|a| a.starts_with("MuseGlimmer"))
                })
        {
            return Ok(Self::MuseGlimmer(MuseGlimmerProfile {
                hidden_size: get_usize(text, "hidden_size", 6656),
                intermediate_size: get_usize(text, "intermediate_size", 19968),
                n_layers: get_usize(text, "num_hidden_layers", 52),
                rms_norm_eps: get_f32(text, "rms_norm_eps", 1e-5),
            }));
        }

        // 3. Any other dense transformer checkpoint (Llama 3, Qwen 2.5/3, Gemma 2/3, Mistral, ...)
        let hidden_size = get_usize(text, "hidden_size", 4096);
        let intermediate_size = get_usize(text, "intermediate_size", hidden_size * 3);
        let num_q_heads = get_usize(text, "num_attention_heads", 32);
        let num_kv_heads = get_usize(text, "num_key_value_heads", num_q_heads);
        let head_dim = get_usize(text, "head_dim", hidden_size / num_q_heads.max(1));
        let one_plus_weight = model_type.contains("gemma");
        let rope_theta = text
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| text.get("rope_theta").and_then(Value::as_f64))
            .map_or(500_000.0, |v| v as f32);
        let weight_enc = detect_generic_weight_encoding(&root);
        let arch_tag = sanitize_tag(if model_type.is_empty() {
            "generic"
        } else {
            model_type
        });
        Ok(Self::GenericDense(GenericDenseProfile {
            arch_tag,
            hidden_size,
            intermediate_size,
            head_dim,
            num_q_heads,
            num_kv_heads,
            rms_norm_eps: get_f32(text, "rms_norm_eps", 1e-5),
            one_plus_weight,
            rope_theta,
            weight_enc,
            kv_enc: QuantEncoding::Fp8E4m3,
        }))
    }

    /// Derives a specialized [`ModelKernelProfile`] directly from a composable [`DecoderArchSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "maps all supported specialized and generic DecoderArchSpec variants"
    )]
    pub fn from_arch_spec(spec: &DecoderArchSpec) -> anyhow::Result<Self> {
        spec.validate()?;

        let first_moe = spec.layers.iter().find_map(|l| match &l.ffn {
            Some(FfnSpec::Moe {
                num_experts,
                top_k,
                expert_intermediate_size,
                ..
            }) => Some((*num_experts, *top_k, *expert_intermediate_size)),
            _ => None,
        });
        let first_dense_inter = spec.layers.iter().find_map(|l| match &l.ffn {
            Some(
                FfnSpec::DenseSwiGlu { intermediate_size }
                | FfnSpec::DenseRelu2 {
                    intermediate_size, ..
                },
            ) => Some(*intermediate_size),
            _ => None,
        });
        let first_attn = spec.layers.iter().find_map(|l| match &l.mixer {
            MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                pos_enc,
                kv_enc,
                ..
            }
            | MixerSpec::SparseAttn {
                n_q,
                n_kv,
                head_dim,
                pos_enc,
                kv_enc,
                ..
            } => Some((*n_q, *n_kv, *head_dim, pos_enc.clone(), *kv_enc)),
            MixerSpec::Mla {
                n_q,
                kv_lora_rank,
                qk_rope_head_dim,
                pos_enc,
                kv_enc,
                ..
            } => Some((
                *n_q,
                1,
                kv_lora_rank + qk_rope_head_dim,
                pos_enc.clone(),
                *kv_enc,
            )),
            _ => None,
        });

        match spec.arch_name.as_str() {
            "muse_glimmer" => Ok(Self::MuseGlimmer(MuseGlimmerProfile {
                hidden_size: spec.hidden,
                intermediate_size: first_dense_inter.unwrap_or(spec.hidden * 3),
                n_layers: spec.layers.len(),
                rms_norm_eps: spec.final_norm.eps,
            })),
            "mistral5" => {
                let (num_experts, top_k, _) = first_moe.unwrap_or((512, 12, 512));
                Ok(Self::Mistral5(Mistral5Profile {
                    dim: spec.hidden,
                    num_experts,
                    top_k,
                    n_layers: spec.layers.len(),
                    rms_norm_eps: spec.final_norm.eps,
                }))
            }
            "qwen4_moe" => {
                let (num_experts, top_k, intermediate_size) = first_moe.unwrap_or((256, 8, 512));
                let (num_q_heads, num_kv_heads, head_dim, _, _) =
                    first_attn.unwrap_or((16, 2, 256, PosEncSpec::None, KvCacheEncSpec::Fp8E4m3));
                Ok(Self::Qwen4(Qwen4Profile {
                    hidden_size: spec.hidden,
                    intermediate_size,
                    num_experts,
                    top_k,
                    head_dim,
                    num_q_heads,
                    num_kv_heads,
                    rms_norm_eps: spec.final_norm.eps,
                    has_vision: false,
                    expert_kind: Qwen4ExpertKind::All,
                }))
            }
            "inkling2" => {
                let (num_experts, top_k, intermediate_size) = first_moe.unwrap_or((128, 8, 512));
                let (num_q_heads, num_kv_heads, head_dim, _, _) =
                    first_attn.unwrap_or((18, 2, 128, PosEncSpec::None, KvCacheEncSpec::Fp8E4m3));
                Ok(Self::Inkling2(Inkling2Profile {
                    hidden_size: spec.hidden,
                    intermediate_size,
                    num_experts,
                    top_k,
                    head_dim,
                    num_q_heads,
                    num_kv_heads,
                    rms_norm_eps: spec.final_norm.eps,
                }))
            }
            other => {
                let (num_q_heads, num_kv_heads, head_dim, pos_enc, kv_enc) =
                    first_attn.ok_or_else(|| {
                        anyhow::anyhow!(
                            "generic DecoderArchSpec `{other}` requires at least one attention layer"
                        )
                    })?;
                let intermediate_size = first_dense_inter
                    .or_else(|| first_moe.map(|(_, _, inter)| inter))
                    .unwrap_or(spec.hidden * 3);
                let rope_theta = match pos_enc {
                    PosEncSpec::Rope { theta, .. }
                    | PosEncSpec::ScaledRope { theta, .. }
                    | PosEncSpec::MRope { theta, .. } => theta as f32,
                    PosEncSpec::None | PosEncSpec::RelativeBias { .. } => 500_000.0,
                };
                let kv_enc = match kv_enc {
                    KvCacheEncSpec::Bf16 => QuantEncoding::F16,
                    KvCacheEncSpec::Fp8E4m3 => QuantEncoding::Fp8E4m3,
                    KvCacheEncSpec::Nvfp4 => QuantEncoding::Nvfp4,
                };
                let one_plus_weight = matches!(
                    spec.final_norm.kind,
                    NormKind::OnePlusW | NormKind::Centered
                );
                Ok(Self::GenericDense(GenericDenseProfile {
                    arch_tag: sanitize_tag(other),
                    hidden_size: spec.hidden,
                    intermediate_size,
                    head_dim,
                    num_q_heads,
                    num_kv_heads,
                    rms_norm_eps: spec.final_norm.eps,
                    one_plus_weight,
                    rope_theta,
                    weight_enc: QuantEncoding::Int4G64,
                    kv_enc,
                }))
            }
        }
    }

    /// Concise human-readable profile identifier used in logs and cache directories.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::All => "all".to_owned(),
            Self::Qwen4(q4) => format!(
                "qwen4-h{}-e{}-{:?}",
                q4.hidden_size, q4.num_experts, q4.expert_kind
            )
            .to_ascii_lowercase(),
            Self::Inkling2(ink) => format!("inkling2-h{}-e{}", ink.hidden_size, ink.num_experts),
            Self::Mistral5(m5) => format!("mistral5-d{}-e{}", m5.dim, m5.num_experts),
            Self::MuseGlimmer(mg) => {
                format!("muse-glimmer-h{}-l{}", mg.hidden_size, mg.n_layers)
            }
            Self::GenericDense(g) => format!(
                "{}-h{}-i{}-d{}-q{}kv{}-{}",
                g.arch_tag,
                g.hidden_size,
                g.intermediate_size,
                g.head_dim,
                g.num_q_heads,
                g.num_kv_heads,
                g.weight_enc
            ),
        }
    }
}

fn get_usize(val: &Value, key: &str, default: usize) -> usize {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

fn get_f32(val: &Value, key: &str, default: f32) -> f32 {
    val.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

fn detect_qwen4_expert_kind_from_json(root: &Value) -> Qwen4ExpertKind {
    let qcfg = root.get("quantization_config");
    let raw = qcfg
        .map(Value::to_string)
        .unwrap_or_default()
        .to_ascii_lowercase();
    if raw.contains("hint4") {
        Qwen4ExpertKind::Hint4Xl
    } else if raw.contains("nvfp4") || raw.contains("fp4") {
        Qwen4ExpertKind::Nvfp4
    } else if raw.contains("fp8") {
        Qwen4ExpertKind::Fp8
    } else {
        Qwen4ExpertKind::All
    }
}

fn detect_qwen4_expert_kind_from_dir(dir: &Path) -> Qwen4ExpertKind {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("hint4") {
        Qwen4ExpertKind::Hint4Xl
    } else if name.contains("nvfp4") {
        Qwen4ExpertKind::Nvfp4
    } else {
        Qwen4ExpertKind::All
    }
}

fn detect_generic_weight_encoding(root: &Value) -> QuantEncoding {
    let raw = root
        .get("quantization_config")
        .map(Value::to_string)
        .unwrap_or_default()
        .to_ascii_lowercase();
    if raw.contains("nvfp4") {
        QuantEncoding::Nvfp4
    } else if raw.contains("fp8") {
        QuantEncoding::Fp8E4m3
    } else {
        QuantEncoding::Int4G64
    }
}

fn sanitize_tag(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "generic".to_owned()
    } else {
        trimmed.to_owned()
    }
}
