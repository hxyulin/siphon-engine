//! Composable, architecture-agnostic decoder descriptors ([`DecoderArchSpec`]).
//!
//! Translates architecture-specific checkpoint configs ([`MuseGlimmerConfig`],
//! [`Mistral5Config`], [`Qwen4Config`], Inkling 2 [`ModelConfig`]/[`TextConfig`], and
//! [`TransformerConfig`]) into one uniform, composable per-layer specification used by
//! kernel planning (`siphon-kernels`), memory budgeting, and generic runtime dispatch.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    LoopConfig, Mistral5Config, Mistral5FfnType, Mistral5MixerType, ModelConfig, MuseGlimmerConfig,
    MuseGlimmerDflashConfig, Qwen4Config, Qwen4LayerType, TextConfig, TransformerConfig,
};

/// Normalization weight formula applied by a layer or final RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    /// Standard RMSNorm (`w * x / rms(x)`).
    Standard,
    /// `(1 + w)` RMSNorm weighting (Qwen 4, Gemma, Muse Glimmer pre-norms).
    OnePlusW,
    /// Centered post-sublayer RMSNorm (`(1 + w) * x / rms(x)` with separate `post_norm_eps`).
    Centered,
    /// Parameter-free RMSNorm (`x / rms(x)`, e.g. Muse Glimmer embedding & QK norm).
    Weightless,
}

/// Specification of one normalization stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormSpec {
    /// Normalization formula variant.
    pub kind: NormKind,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl NormSpec {
    /// Standard RMSNorm (`w * x / rms(x)`).
    #[must_use]
    pub const fn standard(eps: f32) -> Self {
        Self {
            kind: NormKind::Standard,
            eps,
        }
    }

    /// `(1 + w)` RMSNorm weighting.
    #[must_use]
    pub const fn one_plus_w(eps: f32) -> Self {
        Self {
            kind: NormKind::OnePlusW,
            eps,
        }
    }

    /// Centered post-sublayer RMSNorm.
    #[must_use]
    pub const fn centered(eps: f32) -> Self {
        Self {
            kind: NormKind::Centered,
            eps,
        }
    }

    /// Parameter-free weightless RMSNorm.
    #[must_use]
    pub const fn weightless(eps: f32) -> Self {
        Self {
            kind: NormKind::Weightless,
            eps,
        }
    }
}

/// Positional encoding scheme applied inside an attention mixer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PosEncSpec {
    /// No positional encoding (NoPE, e.g. Muse Glimmer global layers, Mistral 5 DSA).
    None,
    /// Standard 1D Rotary Position Embedding (optionally partial).
    Rope {
        /// Base frequency (`rope_theta`).
        theta: f64,
        /// Fraction of `head_dim` rotated (`1.0` for full RoPE).
        partial_rotary_factor: f64,
    },
    /// Multimodal 3D M-RoPE (Qwen 4).
    MRope {
        /// Base frequency (`rope_theta`).
        theta: f64,
        /// Fraction of `head_dim` rotated.
        partial_rotary_factor: f64,
        /// `[T, H, W]` rotary section widths.
        section: [usize; 3],
        /// Whether M-RoPE frequency axes are interleaved.
        interleaved: bool,
    },
    /// Learned relative-position bias features (Inkling 2).
    RelativeBias {
        /// Width of per-head relative-position features (`d_rel`).
        d_rel: usize,
        /// Maximum relative distance with learned bias (`rel_extent`).
        rel_extent: usize,
    },
}

/// Query/key normalization or clipping applied prior to attention dot products.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QkNormSpec {
    /// No QK normalization.
    None,
    /// Parameter-free RMSNorm with scalar multiplier (`qk_scale_factor`, Muse Glimmer).
    Weightless {
        /// RMSNorm epsilon.
        eps: f32,
        /// Query multiplier folded into attention scale.
        scale_factor: f32,
    },
    /// Learned per-head RMSNorm on Q and K (Qwen 4 QSA, Qwen 3).
    RmsNorm {
        /// Norm weight formula.
        norm_kind: NormKind,
        /// RMSNorm epsilon.
        eps: f32,
    },
    /// L2 norm clipping threshold on Q and K (Inkling 2).
    L2Clip {
        /// Maximum L2 norm before clipping.
        threshold: f32,
    },
}

/// Native KV cache precision expected for an attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheEncSpec {
    /// Unquantized BF16 KV cache.
    Bf16,
    /// FP8 E4M3 quantized KV cache.
    Fp8E4m3,
    /// Unit-scale NVFP4 block-16 quantized KV cache.
    Nvfp4,
}

/// Sparse attention family variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseAttnKind {
    /// Qwen Sparse Attention (pooled top-k indexer over GQA).
    Qsa,
    /// DeepSeek / Mistral 5 Sparse Attention (Lightning Indexer over MQA/GQA).
    Dsa,
}

/// Sequence-mixing operator inside a decoder layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MixerSpec {
    /// Grouped-Query (or Multi-Head / Multi-Query) causal softmax attention.
    GqaAttn {
        /// Number of query heads.
        n_q: usize,
        /// Number of key/value heads.
        n_kv: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Sliding-window size (`None` = global full causal attention).
        window: Option<usize>,
        /// Positional encoding scheme.
        pos_enc: PosEncSpec,
        /// Query/key normalization scheme.
        qk_norm: QkNormSpec,
        /// Whether attention output is gated by a learned sigmoid/silu gate projection.
        output_gate: bool,
        /// Native KV cache encoding.
        kv_enc: KvCacheEncSpec,
    },
    /// Top-k sparse attention paired with a token-selection indexer (QSA or DSA).
    SparseAttn {
        /// Sparse attention family (`Qsa` or `Dsa`).
        kind: SparseAttnKind,
        /// Number of query heads.
        n_q: usize,
        /// Number of key/value heads.
        n_kv: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Positional encoding scheme.
        pos_enc: PosEncSpec,
        /// Query/key normalization scheme.
        qk_norm: QkNormSpec,
        /// Whether attention output is gated.
        output_gate: bool,
        /// Native KV cache encoding.
        kv_enc: KvCacheEncSpec,
        /// Number of past keys attended per query token.
        top_k: usize,
        /// Number of indexer query heads.
        indexer_heads: usize,
        /// Indexer head dimension.
        indexer_head_dim: usize,
        /// Whether this layer owns its own indexer (vs. sharing an earlier layer's top-k indices).
        has_indexer: bool,
    },
    /// Gated DeltaNet recurrent linear attention (Qwen 4).
    Gdn {
        /// Number of query/key heads.
        n_qk_heads: usize,
        /// Number of value heads.
        n_v_heads: usize,
        /// Query/key head dimension.
        qk_head_dim: usize,
        /// Value head dimension.
        v_head_dim: usize,
        /// Causal depthwise conv1d kernel size.
        conv_kernel_size: usize,
        /// Whether output is gated via SiLU/sigmoid RMSNorm.
        output_gate: bool,
    },
    /// Gated DeltaProduct linear attention with Householder updates (Mistral 5).
    Gdp {
        /// Number of query/key heads.
        n_qk_heads: usize,
        /// Number of value heads.
        n_v_heads: usize,
        /// Query/key head dimension.
        qk_head_dim: usize,
        /// Value head dimension.
        v_head_dim: usize,
        /// Causal depthwise conv1d kernel size.
        conv_kernel_size: usize,
        /// Number of Householder delta-rule updates per token.
        num_householder: usize,
    },
}

/// Expert FFN activation inside a Mixture-of-Experts sublayer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MoeActivation {
    /// Standard SwiGLU (`silu(gate) * up`).
    SwiGlu,
    /// Clamped squared-ReLU (`clamp(relu(x), max)^2`, Mistral 5).
    ClampedRelu2 {
        /// Tanh clamp scale.
        tanh_clamp: f32,
    },
    /// Softcapped SwiGLU (Inkling 2).
    SoftcappedSwiGlu {
        /// Softcap applied to gate projection.
        gate_softcap: f32,
        /// Softcap applied to up projection.
        up_softcap: f32,
    },
}

/// Feed-forward operator inside a decoder layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FfnSpec {
    /// Dense SwiGLU feed-forward network (`gate_proj`, `up_proj`, `down_proj`).
    DenseSwiGlu {
        /// Intermediate FFN width.
        intermediate_size: usize,
    },
    /// Dense squared-ReLU feed-forward network (optionally tanh-clamped).
    DenseRelu2 {
        /// Intermediate FFN width.
        intermediate_size: usize,
        /// Optional tanh clamp limit (`Some(16.0)` for Mistral 5).
        tanh_clamp: Option<f32>,
    },
    /// Sparse Mixture-of-Experts feed-forward network.
    Moe {
        /// Total routed experts.
        num_experts: usize,
        /// Active experts per token.
        top_k: usize,
        /// Per-routed-expert intermediate width.
        expert_intermediate_size: usize,
        /// Number of always-active shared experts (`0` if none).
        shared_experts: usize,
        /// Shared expert intermediate width (`0` if `shared_experts == 0`).
        shared_intermediate_size: usize,
        /// Optional latent bottleneck dimension (Mistral 5 shortcut latent MoE).
        latent_dim: Option<usize>,
        /// Activation used by routed/shared experts.
        activation: MoeActivation,
        /// Multiplier applied to router probabilities.
        route_scale: f32,
        /// Whether top-k router weights are renormalized to sum to 1.
        norm_topk_prob: bool,
    },
}

/// Complete specification of one decoder layer (mixer + optional FFN + surrounding norms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSpec {
    /// Pre-mixer normalization, if any.
    pub pre_mixer_norm: Option<NormSpec>,
    /// Post-mixer normalization applied before residual add, if any.
    pub post_mixer_norm: Option<NormSpec>,
    /// Sequence-mixing operator.
    pub mixer: MixerSpec,
    /// Pre-FFN normalization, if any.
    pub pre_ffn_norm: Option<NormSpec>,
    /// Post-FFN normalization applied before residual add, if any.
    pub post_ffn_norm: Option<NormSpec>,
    /// Feed-forward operator (`None` for mixer-only hybrid blocks such as Mistral 5).
    pub ffn: Option<FfnSpec>,
}

/// Token embedding stage configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EmbedSpec {
    /// Optional normalization applied directly to looked-up embeddings (e.g. Muse Glimmer).
    pub norm: Option<NormSpec>,
    /// Optional scalar multiplier applied to embeddings (e.g. Gemma `sqrt(hidden_size)`).
    pub scale: Option<f32>,
    /// Zero-indexed decoder layers that inject a per-layer n-gram embedding (Qwen 4 PLE).
    pub per_layer_embed_layers: Vec<usize>,
}

/// Language-modeling output head configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmHeadSpec {
    /// Whether `lm_head` shares weights with `embed_tokens`.
    pub tied_embeddings: bool,
    /// Scalar multiplier applied to output logits (`1.0` when unused).
    pub output_multiplier: f32,
    /// Optional final tanh logit softcap (`Some(20.0)` for Muse Glimmer).
    pub logit_softcap: Option<f32>,
}

impl Default for LmHeadSpec {
    fn default() -> Self {
        Self {
            tied_embeddings: false,
            output_multiplier: 1.0,
            logit_softcap: None,
        }
    }
}

/// Speculative decoding drafter metadata attached to a decoder architecture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeculatorSpec {
    /// No attached or bundled speculative drafter.
    None,
    /// External parallel block drafter with dynamic conv + candidate selector (DFlash-2).
    DFlash2 {
        /// Draft block length including anchor token (e.g. `16`).
        block_size: usize,
        /// Number of draft transformer layers (e.g. `5`).
        num_layers: usize,
        /// Target decoder layer indices tapped as drafter context.
        target_layer_ids: Vec<usize>,
    },
    /// Bundled Multi-Token Prediction drafter (Mistral 5, Qwen 4).
    Mtp {
        /// Number of bundled MTP layers.
        num_layers: usize,
        /// Recommended autoregressive draft depth.
        depth: usize,
        /// Whether MTP layers use MoE FFNs.
        is_moe: bool,
    },
    /// Bundled DSpark speculative drafter (Inkling 2 Mini).
    DSpark {
        /// Number of DSpark draft layers.
        num_layers: usize,
    },
}

/// Composable, architecture-agnostic decoder specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderArchSpec {
    /// Normalized architecture identifier (e.g. `"muse_glimmer"`, `"mistral5"`, `"qwen4_moe"`, `"inkling2"`, `"llama"`).
    pub arch_name: String,
    /// Residual stream width (`hidden_size`).
    pub hidden: usize,
    /// Vocabulary size (`vocab_size`).
    pub vocab: usize,
    /// Native maximum sequence length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// Number of parallel residual streams (`1` standard, `3` Mistral 5 wide residual, `4` Qwen 4 HC).
    pub residual_streams: usize,
    /// Optional looped-core recurrence schedule (Inkling 2).
    pub loop_config: Option<LoopConfig>,
    /// Token embedding stage specification.
    pub embed: EmbedSpec,
    /// Per-layer decoder specifications (`len == num_hidden_layers` / `num_blocks`).
    pub layers: Vec<LayerSpec>,
    /// Final normalization before the LM head.
    pub final_norm: NormSpec,
    /// Output projection specification.
    pub lm_head: LmHeadSpec,
    /// Attached or bundled speculative drafter metadata.
    pub speculator: SpeculatorSpec,
}

impl DecoderArchSpec {
    /// Builds a [`DecoderArchSpec`] from a Meta Muse Glimmer 1.5 [`MuseGlimmerConfig`].
    #[must_use]
    pub fn from_muse_glimmer(cfg: &MuseGlimmerConfig) -> Self {
        let layers = cfg
            .is_sliding
            .iter()
            .map(|&is_swa| LayerSpec {
                pre_mixer_norm: Some(NormSpec::one_plus_w(cfg.rms_norm_eps)),
                post_mixer_norm: Some(NormSpec::centered(cfg.post_norm_eps)),
                mixer: MixerSpec::GqaAttn {
                    n_q: cfg.num_attention_heads,
                    n_kv: cfg.num_key_value_heads,
                    head_dim: cfg.head_dim,
                    window: is_swa.then_some(cfg.sliding_window),
                    pos_enc: if is_swa {
                        PosEncSpec::Rope {
                            theta: f64::from(cfg.rope_theta),
                            partial_rotary_factor: 1.0,
                        }
                    } else {
                        PosEncSpec::None
                    },
                    qk_norm: QkNormSpec::Weightless {
                        eps: cfg.rms_norm_eps,
                        scale_factor: cfg.qk_scale_factor,
                    },
                    output_gate: true,
                    kv_enc: if is_swa {
                        KvCacheEncSpec::Bf16
                    } else {
                        KvCacheEncSpec::Nvfp4
                    },
                },
                pre_ffn_norm: Some(NormSpec::one_plus_w(cfg.rms_norm_eps)),
                post_ffn_norm: Some(NormSpec::centered(cfg.post_norm_eps)),
                ffn: Some(FfnSpec::DenseSwiGlu {
                    intermediate_size: cfg.intermediate_size,
                }),
            })
            .collect();

        Self {
            arch_name: "muse_glimmer".to_owned(),
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: 1,
            loop_config: None,
            embed: EmbedSpec {
                norm: Some(NormSpec::weightless(cfg.rms_norm_eps)),
                scale: None,
                per_layer_embed_layers: Vec::new(),
            },
            layers,
            final_norm: NormSpec::standard(cfg.rms_norm_eps),
            lm_head: LmHeadSpec {
                tied_embeddings: false,
                output_multiplier: cfg.output_multiplier,
                logit_softcap: (cfg.final_logit_softcapping > 0.0)
                    .then_some(cfg.final_logit_softcapping),
            },
            speculator: SpeculatorSpec::None,
        }
    }

    /// Attaches DFlash-2 drafter metadata to an existing [`DecoderArchSpec`].
    #[must_use]
    pub fn with_dflash(mut self, df: &MuseGlimmerDflashConfig) -> Self {
        self.speculator = SpeculatorSpec::DFlash2 {
            block_size: df.block_size,
            num_layers: df.num_hidden_layers,
            target_layer_ids: df.target_layer_ids.clone(),
        };
        self
    }

    /// Builds a [`DecoderArchSpec`] from a Mistral 5 (`NemoChonk`) [`Mistral5Config`].
    #[expect(
        clippy::too_many_lines,
        reason = "maps every Mistral 5 hybrid block (GDP/DSA + None/Dense/MoE) and MTP config"
    )]
    pub fn from_mistral5(cfg: &Mistral5Config) -> Result<Self> {
        let blocks = cfg.block_specs()?;
        let gdp = cfg.gdp.as_ref();
        let dsa = cfg.dsa.as_ref();
        let moe = cfg.moe.as_ref();

        let mut layers = Vec::with_capacity(blocks.len());
        for block in blocks {
            let mixer = match block.mixer {
                Mistral5MixerType::LinearAttention => {
                    let g = gdp.ok_or_else(|| {
                        anyhow::anyhow!("Mistral 5 pattern contains GDP block without `gdp` config")
                    })?;
                    MixerSpec::Gdp {
                        n_qk_heads: g.n_qk_heads,
                        n_v_heads: g.n_v_heads,
                        qk_head_dim: g.qk_head_dim,
                        v_head_dim: g.v_head_dim,
                        conv_kernel_size: g.conv_kernel_size,
                        num_householder: g.num_householder,
                    }
                }
                Mistral5MixerType::FullAttention => {
                    let kv_enc = if dsa.is_some_and(|d| d.fp8_kv_cache) {
                        KvCacheEncSpec::Fp8E4m3
                    } else {
                        KvCacheEncSpec::Bf16
                    };
                    if block.use_sparse
                        && let Some(d) = dsa
                    {
                        MixerSpec::SparseAttn {
                            kind: SparseAttnKind::Dsa,
                            n_q: cfg.n_heads,
                            n_kv: cfg.n_kv_heads,
                            head_dim: cfg.head_dim,
                            pos_enc: PosEncSpec::None,
                            qk_norm: QkNormSpec::None,
                            output_gate: false,
                            kv_enc,
                            top_k: d.topk,
                            indexer_heads: d.n_heads,
                            indexer_head_dim: d.head_dim,
                            has_indexer: block.has_indexer,
                        }
                    } else {
                        MixerSpec::GqaAttn {
                            n_q: cfg.n_heads,
                            n_kv: cfg.n_kv_heads,
                            head_dim: cfg.head_dim,
                            window: None,
                            pos_enc: PosEncSpec::None,
                            qk_norm: QkNormSpec::None,
                            output_gate: false,
                            kv_enc,
                        }
                    }
                }
            };

            let ffn = match block.ffn {
                Mistral5FfnType::None => None,
                Mistral5FfnType::Dense => Some(FfnSpec::DenseRelu2 {
                    intermediate_size: cfg.hidden_dim,
                    tanh_clamp: (cfg.squared_relu_tanh_clamp_scale > 0.0)
                        .then_some(cfg.squared_relu_tanh_clamp_scale),
                }),
                Mistral5FfnType::Moe => {
                    let m = moe.ok_or_else(|| {
                        anyhow::anyhow!("Mistral 5 pattern contains MoE block without `moe` config")
                    })?;
                    Some(FfnSpec::Moe {
                        num_experts: m.num_experts,
                        top_k: m.num_experts_per_tok,
                        expert_intermediate_size: m.expert_hidden_dim,
                        shared_experts: m.num_shared_experts,
                        shared_intermediate_size: m.expert_hidden_dim,
                        latent_dim: Some(m.expert_latent_dim),
                        activation: MoeActivation::ClampedRelu2 {
                            tanh_clamp: cfg.squared_relu_tanh_clamp_scale,
                        },
                        route_scale: m.routed_scale,
                        norm_topk_prob: true,
                    })
                }
            };

            layers.push(LayerSpec {
                pre_mixer_norm: Some(NormSpec::standard(cfg.norm_eps)),
                post_mixer_norm: None,
                mixer,
                pre_ffn_norm: ffn.as_ref().map(|_| NormSpec::standard(cfg.norm_eps)),
                post_ffn_norm: None,
                ffn,
            });
        }

        let speculator = cfg
            .mtp
            .as_ref()
            .map_or(SpeculatorSpec::None, |mtp| SpeculatorSpec::Mtp {
                num_layers: mtp.n_layers,
                depth: mtp.depth,
                is_moe: mtp.is_moe,
            });

        Ok(Self {
            arch_name: "mistral5".to_owned(),
            hidden: cfg.dim,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: cfg.num_residual_streams(),
            loop_config: None,
            embed: EmbedSpec::default(),
            layers,
            final_norm: NormSpec::standard(cfg.norm_eps),
            lm_head: LmHeadSpec {
                tied_embeddings: cfg.tied_embeddings,
                output_multiplier: 1.0,
                logit_softcap: None,
            },
            speculator,
        })
    }

    /// Builds a [`DecoderArchSpec`] from a Qwen 4 MoE [`Qwen4Config`].
    #[must_use]
    pub fn from_qwen4(cfg: &Qwen4Config) -> Self {
        let layers = cfg
            .layer_types
            .iter()
            .map(|&lt| {
                let mixer = match lt {
                    Qwen4LayerType::LinearAttention => MixerSpec::Gdn {
                        n_qk_heads: cfg.linear_num_key_heads,
                        n_v_heads: cfg.linear_num_value_heads,
                        qk_head_dim: cfg.linear_key_head_dim,
                        v_head_dim: cfg.linear_value_head_dim,
                        conv_kernel_size: cfg.linear_conv_kernel_dim,
                        output_gate: true,
                    },
                    Qwen4LayerType::FullAttention => MixerSpec::SparseAttn {
                        kind: SparseAttnKind::Qsa,
                        n_q: cfg.num_attention_heads,
                        n_kv: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        pos_enc: PosEncSpec::MRope {
                            theta: cfg.rope_parameters.rope_theta,
                            partial_rotary_factor: cfg.rope_parameters.partial_rotary_factor,
                            section: cfg.rope_parameters.mrope_section,
                            interleaved: cfg.rope_parameters.mrope_interleaved,
                        },
                        qk_norm: QkNormSpec::RmsNorm {
                            norm_kind: NormKind::OnePlusW,
                            eps: cfg.rms_norm_eps,
                        },
                        output_gate: true,
                        kv_enc: KvCacheEncSpec::Fp8E4m3,
                        top_k: cfg.indexer_budget,
                        indexer_heads: cfg.indexer_n_heads,
                        indexer_head_dim: cfg.indexer_head_dim,
                        has_indexer: true,
                    },
                };
                LayerSpec {
                    pre_mixer_norm: Some(NormSpec::one_plus_w(cfg.rms_norm_eps)),
                    post_mixer_norm: None,
                    mixer,
                    pre_ffn_norm: Some(NormSpec::one_plus_w(cfg.rms_norm_eps)),
                    post_ffn_norm: None,
                    ffn: Some(FfnSpec::Moe {
                        num_experts: cfg.num_experts,
                        top_k: cfg.num_experts_per_tok,
                        expert_intermediate_size: cfg.moe_intermediate_size,
                        shared_experts: usize::from(cfg.shared_expert_intermediate_size > 0),
                        shared_intermediate_size: cfg.shared_expert_intermediate_size,
                        latent_dim: None,
                        activation: MoeActivation::SwiGlu,
                        route_scale: 1.0,
                        norm_topk_prob: cfg.norm_topk_prob,
                    }),
                }
            })
            .collect();

        let ple_layers = cfg
            .ple_layer_ids
            .iter()
            .filter_map(|&id| id.checked_sub(1))
            .collect();

        let speculator = if cfg.mtp_num_hidden_layers > 0 {
            SpeculatorSpec::Mtp {
                num_layers: cfg.mtp_num_hidden_layers,
                depth: cfg.mtp_num_hidden_layers,
                is_moe: true,
            }
        } else {
            SpeculatorSpec::None
        };

        Self {
            arch_name: "qwen4_moe".to_owned(),
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: cfg.hc_count,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: None,
                per_layer_embed_layers: ple_layers,
            },
            layers,
            final_norm: NormSpec::one_plus_w(cfg.rms_norm_eps),
            lm_head: LmHeadSpec::default(),
            speculator,
        }
    }

    /// Builds a [`DecoderArchSpec`] from an Inkling 2 Mini [`ModelConfig`] variant.
    pub fn from_inkling2(cfg: &ModelConfig) -> Result<Self> {
        match cfg {
            ModelConfig::Inkling2(tc) => Ok(Self::from_inkling2_text(tc)),
            other => bail!(
                "expected ModelConfig::Inkling2, got architecture `{}`",
                other.arch()
            ),
        }
    }

    /// Builds a [`DecoderArchSpec`] directly from an Inkling 2 Mini [`TextConfig`].
    #[must_use]
    pub fn from_inkling2_text(tc: &TextConfig) -> Self {
        let layers = (0..tc.num_hidden_layers)
            .map(|layer| {
                let is_swa = tc.is_sliding(layer);
                LayerSpec {
                    pre_mixer_norm: Some(NormSpec::standard(tc.rms_norm_eps)),
                    post_mixer_norm: None,
                    mixer: MixerSpec::GqaAttn {
                        n_q: tc.num_attention_heads,
                        n_kv: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        window: is_swa.then_some(tc.sliding_window_size),
                        pos_enc: PosEncSpec::RelativeBias {
                            d_rel: tc.d_rel,
                            rel_extent: tc.rel_extent,
                        },
                        qk_norm: QkNormSpec::L2Clip {
                            threshold: tc.qk_l2_clip_threshold,
                        },
                        output_gate: false,
                        kv_enc: if is_swa {
                            KvCacheEncSpec::Bf16
                        } else {
                            KvCacheEncSpec::Fp8E4m3
                        },
                    },
                    pre_ffn_norm: Some(NormSpec::standard(tc.rms_norm_eps)),
                    post_ffn_norm: None,
                    ffn: Some(FfnSpec::Moe {
                        num_experts: tc.n_routed_experts,
                        top_k: tc.num_experts_per_tok,
                        expert_intermediate_size: tc.intermediate_size,
                        shared_experts: 0,
                        shared_intermediate_size: 0,
                        latent_dim: None,
                        activation: MoeActivation::SoftcappedSwiGlu {
                            gate_softcap: tc.mlp_gate_softcap,
                            up_softcap: tc.mlp_up_softcap,
                        },
                        route_scale: tc.route_scale,
                        norm_topk_prob: true,
                    }),
                }
            })
            .collect();

        Self {
            arch_name: "inkling2".to_owned(),
            hidden: tc.hidden_size,
            vocab: tc.vocab_size,
            max_position_embeddings: tc.model_max_length,
            residual_streams: 1,
            loop_config: Some(tc.loop_config),
            embed: EmbedSpec::default(),
            layers,
            final_norm: NormSpec::standard(tc.rms_norm_eps),
            lm_head: LmHeadSpec {
                tied_embeddings: false,
                output_multiplier: 1.0,
                logit_softcap: (tc.final_logit_softcapping > 0.0)
                    .then_some(tc.final_logit_softcapping),
            },
            speculator: SpeculatorSpec::DSpark { num_layers: 1 },
        }
    }

    /// Builds a [`DecoderArchSpec`] from a standard Hugging Face [`TransformerConfig`]
    /// (Llama 3, Qwen 2.5 / Qwen 3, Qwen 3 MoE, Mistral, Gemma).
    #[must_use]
    pub fn from_transformer(cfg: &TransformerConfig) -> Self {
        let model_type = cfg.model_type.to_ascii_lowercase();
        let is_gemma = model_type.contains("gemma");
        let is_qwen3 = model_type.starts_with("qwen3");
        let norm_kind = if is_gemma {
            NormKind::OnePlusW
        } else {
            NormKind::Standard
        };
        let norm = NormSpec {
            kind: norm_kind,
            eps: cfg.rms_norm_eps,
        };
        let qk_norm = if is_qwen3 {
            QkNormSpec::RmsNorm {
                norm_kind: NormKind::Standard,
                eps: cfg.rms_norm_eps,
            }
        } else if is_gemma {
            QkNormSpec::RmsNorm {
                norm_kind: NormKind::OnePlusW,
                eps: cfg.rms_norm_eps,
            }
        } else {
            QkNormSpec::None
        };

        let ffn =
            if let (Some(num_experts), Some(top_k)) = (cfg.num_experts, cfg.num_experts_per_tok) {
                FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size: cfg
                        .moe_intermediate_size
                        .or(cfg.intermediate_size)
                        .unwrap_or(cfg.hidden_size * 4),
                    shared_experts: 0,
                    shared_intermediate_size: 0,
                    latent_dim: None,
                    activation: MoeActivation::SwiGlu,
                    route_scale: 1.0,
                    norm_topk_prob: true,
                }
            } else {
                FfnSpec::DenseSwiGlu {
                    intermediate_size: cfg.intermediate_size.unwrap_or(cfg.hidden_size * 4),
                }
            };

        let layers = (0..cfg.num_hidden_layers)
            .map(|_| LayerSpec {
                pre_mixer_norm: Some(norm),
                post_mixer_norm: is_gemma.then_some(norm),
                mixer: MixerSpec::GqaAttn {
                    n_q: cfg.num_attention_heads,
                    n_kv: cfg.kv_heads(),
                    head_dim: cfg.head_dim(),
                    window: None,
                    pos_enc: PosEncSpec::Rope {
                        theta: cfg.rope_theta,
                        partial_rotary_factor: 1.0,
                    },
                    qk_norm,
                    output_gate: false,
                    kv_enc: KvCacheEncSpec::Fp8E4m3,
                },
                pre_ffn_norm: Some(norm),
                post_ffn_norm: is_gemma.then_some(norm),
                ffn: Some(ffn.clone()),
            })
            .collect();

        let arch_name = if model_type.is_empty() {
            "transformer".to_owned()
        } else {
            model_type
        };

        Self {
            arch_name,
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: 1,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: is_gemma.then_some((cfg.hidden_size as f32).sqrt()),
                per_layer_embed_layers: Vec::new(),
            },
            layers,
            final_norm: norm,
            lm_head: LmHeadSpec {
                tied_embeddings: cfg.tie_word_embeddings,
                output_multiplier: 1.0,
                logit_softcap: None,
            },
            speculator: SpeculatorSpec::None,
        }
    }

    /// Converts any supported [`ModelConfig`] variant into a [`DecoderArchSpec`].
    pub fn from_model_config(cfg: &ModelConfig) -> Result<Self> {
        match cfg {
            ModelConfig::MuseGlimmer(mg) => Ok(Self::from_muse_glimmer(mg)),
            ModelConfig::Mistral5(m5) => Self::from_mistral5(m5),
            ModelConfig::Qwen4Moe(q4) => Ok(Self::from_qwen4(q4)),
            ModelConfig::Inkling2(tc) => Ok(Self::from_inkling2_text(tc)),
            ModelConfig::Transformer(_, tf) => Ok(Self::from_transformer(tf)),
            ModelConfig::Other(g) => bail!(
                "cannot synthesize DecoderArchSpec for unrecognized generic checkpoint `{}`",
                g.model_type.as_deref().unwrap_or("unknown")
            ),
        }
    }

    /// Total number of per-token layer visits (expanding `loop_config` when present).
    #[must_use]
    pub fn layer_visits(&self) -> usize {
        match self.loop_config {
            Some(lc) => {
                let core_len = lc.core_end.saturating_sub(lc.core_start);
                self.layers.len().saturating_sub(core_len) + core_len * lc.num_passes
            }
            None => self.layers.len(),
        }
    }

    /// Validates structural invariants across all layers of the specification.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden > 0, "DecoderArchSpec.hidden must be positive");
        ensure!(self.vocab > 0, "DecoderArchSpec.vocab must be positive");
        ensure!(
            self.residual_streams > 0,
            "DecoderArchSpec.residual_streams must be positive"
        );
        ensure!(
            !self.layers.is_empty(),
            "DecoderArchSpec.layers must not be empty"
        );
        for (idx, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                MixerSpec::GqaAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    ..
                }
                | MixerSpec::SparseAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    ..
                } => {
                    ensure!(
                        *n_q > 0 && *n_kv > 0 && n_q.is_multiple_of(*n_kv),
                        "layer {idx}: invalid GQA heads n_q={n_q} n_kv={n_kv}"
                    );
                    ensure!(*head_dim > 0, "layer {idx}: head_dim must be positive");
                }
                MixerSpec::Gdn {
                    n_qk_heads,
                    n_v_heads,
                    qk_head_dim,
                    v_head_dim,
                    ..
                }
                | MixerSpec::Gdp {
                    n_qk_heads,
                    n_v_heads,
                    qk_head_dim,
                    v_head_dim,
                    ..
                } => {
                    ensure!(
                        *n_qk_heads > 0 && *n_v_heads > 0 && *qk_head_dim > 0 && *v_head_dim > 0,
                        "layer {idx}: linear attention dimensions must be positive"
                    );
                }
            }
            if let Some(ffn) = &layer.ffn {
                match ffn {
                    FfnSpec::DenseSwiGlu { intermediate_size }
                    | FfnSpec::DenseRelu2 {
                        intermediate_size, ..
                    } => {
                        ensure!(
                            *intermediate_size > 0,
                            "layer {idx}: FFN intermediate_size must be positive"
                        );
                    }
                    FfnSpec::Moe {
                        num_experts,
                        top_k,
                        expert_intermediate_size,
                        ..
                    } => {
                        ensure!(
                            *num_experts > 0 && *top_k > 0 && *top_k <= *num_experts,
                            "layer {idx}: invalid MoE routing num_experts={num_experts} top_k={top_k}"
                        );
                        ensure!(
                            *expert_intermediate_size > 0,
                            "layer {idx}: MoE expert_intermediate_size must be positive"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if any layer uses a non-GQA mixer (sparse attention, GDN, or GDP) or
    /// multiple residual streams.
    #[must_use]
    pub fn is_hybrid(&self) -> bool {
        self.residual_streams > 1
            || self
                .layers
                .iter()
                .any(|l| !matches!(l.mixer, MixerSpec::GqaAttn { .. }))
    }

    /// Returns `true` if any layer uses a Mixture-of-Experts FFN.
    #[must_use]
    pub fn has_moe(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.ffn, Some(FfnSpec::Moe { .. })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mistral5::{
        Mistral5DsaConfig, Mistral5GdpConfig, Mistral5MoeConfig, Mistral5MtpConfig,
        Mistral5ResidualConfig, Mistral5RetentionConfig, Mistral5WideResidualConfig,
    };

    #[test]
    fn builds_muse_glimmer_arch_spec() {
        let cfg = MuseGlimmerConfig::from_json_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let spec = DecoderArchSpec::from_muse_glimmer(&cfg);
        spec.validate().unwrap();

        assert_eq!(spec.arch_name, "muse_glimmer");
        assert_eq!(spec.hidden, 6656);
        assert_eq!(spec.vocab, 202_048);
        assert_eq!(spec.residual_streams, 1);
        assert_eq!(spec.layers.len(), 52);
        assert_eq!(spec.final_norm.kind, NormKind::Standard);
        assert_eq!(spec.embed.norm.unwrap().kind, NormKind::Weightless);
        assert_eq!(spec.lm_head.logit_softcap, Some(20.0));
        assert_eq!(spec.speculator, SpeculatorSpec::None);

        let n_swa = spec
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    MixerSpec::GqaAttn {
                        window: Some(2048),
                        pos_enc: PosEncSpec::Rope { .. },
                        kv_enc: KvCacheEncSpec::Bf16,
                        output_gate: true,
                        ..
                    }
                )
            })
            .count();
        let n_global = spec
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    MixerSpec::GqaAttn {
                        window: None,
                        pos_enc: PosEncSpec::None,
                        kv_enc: KvCacheEncSpec::Nvfp4,
                        output_gate: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(n_swa, 39);
        assert_eq!(n_global, 13);
        assert_eq!(
            spec.layers[0].pre_mixer_norm.unwrap().kind,
            NormKind::OnePlusW
        );
        assert_eq!(
            spec.layers[0].post_mixer_norm.unwrap().kind,
            NormKind::Centered
        );
    }

    #[test]
    fn builds_mistral5_arch_spec() {
        let cfg = Mistral5Config {
            dim: 3072,
            n_layers: 7,
            head_dim: 256,
            hidden_dim: 12_288,
            n_heads: 16,
            n_kv_heads: 1,
            norm_eps: 1e-5,
            vocab_size: 262_144,
            tied_embeddings: false,
            max_position_embeddings: 1_048_576,
            hybrid_layer_pattern: "M-M*EM*".to_owned(),
            squared_relu_tanh_clamp_scale: 16.0,
            dsa: Some(Mistral5DsaConfig {
                topk: 2048,
                n_heads: 32,
                head_dim: 64,
                norm_eps: 1e-6,
                sharing: None,
                fp8_indexer: true,
                fp8_kv_cache: true,
            }),
            moe: Some(Mistral5MoeConfig {
                num_experts: 512,
                num_experts_per_tok: 12,
                routed_scale: 1.0,
                expert_hidden_dim: 512,
                num_shared_experts: 1,
                expert_latent_dim: 1024,
                expert_latent_rms_norm: true,
                shortcut_moe_pos1: true,
                experts_fake_quant: Some("mxfp4".to_owned()),
                use_load_balancing_bias: true,
                router_bias_space: "score".to_owned(),
            }),
            gdp: Some(Mistral5GdpConfig {
                n_qk_heads: 16,
                n_v_heads: 32,
                qk_head_dim: 128,
                v_head_dim: 128,
                conv_kernel_size: 4,
                num_householder: 2,
                decay: None,
            }),
            residual: Some(Mistral5ResidualConfig {
                wide_residual: Some(Mistral5WideResidualConfig {
                    num_residuals: 3,
                    retention: Mistral5RetentionConfig { max_forget: 0.1 },
                }),
            }),
            mtp: Some(Mistral5MtpConfig {
                n_layers: 1,
                depth: 3,
                norm_strategy: "megatron".to_owned(),
                is_moe: true,
                shortcut_moe: true,
                dsa: None,
            }),
        };

        let spec = DecoderArchSpec::from_mistral5(&cfg).unwrap();
        spec.validate().unwrap();

        assert_eq!(spec.arch_name, "mistral5");
        assert_eq!(spec.residual_streams, 3);
        assert_eq!(spec.layers.len(), 5);
        assert!(spec.is_hybrid());
        assert!(spec.has_moe());
        assert!(matches!(spec.layers[0].mixer, MixerSpec::Gdp { .. }));
        assert!(matches!(
            spec.layers[0].ffn,
            Some(FfnSpec::DenseRelu2 { .. })
        ));
        assert!(spec.layers[1].ffn.is_none());
        assert!(matches!(
            spec.layers[2].mixer,
            MixerSpec::SparseAttn {
                kind: SparseAttnKind::Dsa,
                ..
            }
        ));
        assert!(matches!(
            spec.layers[2].ffn,
            Some(FfnSpec::Moe {
                num_experts: 512,
                top_k: 12,
                latent_dim: Some(1024),
                ..
            })
        ));
        assert_eq!(
            spec.speculator,
            SpeculatorSpec::Mtp {
                num_layers: 1,
                depth: 3,
                is_moe: true,
            }
        );
    }

    #[test]
    fn builds_qwen4_arch_spec() {
        let json = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "vocab_size": 248320,
                "eos_token_id": 248044,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "hc_count": 4,
                "hc_lowrank": 256,
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "indexer_budget": 2048,
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "ple_layer_ids": [2],
                "mtp_num_hidden_layers": 1
            }
        }"#;
        let model_cfg = ModelConfig::from_json_str(json).unwrap();
        let ModelConfig::Qwen4Moe(ref q4) = model_cfg else {
            panic!("expected Qwen4Moe");
        };
        let spec = DecoderArchSpec::from_qwen4(q4);
        spec.validate().unwrap();

        assert_eq!(spec.arch_name, "qwen4_moe");
        assert_eq!(spec.residual_streams, 4);
        assert_eq!(spec.layers.len(), 4);
        assert_eq!(spec.embed.per_layer_embed_layers, vec![1]);
        assert_eq!(spec.final_norm.kind, NormKind::OnePlusW);
        assert_eq!(
            spec.layers
                .iter()
                .filter(|l| matches!(l.mixer, MixerSpec::Gdn { .. }))
                .count(),
            3
        );
        assert_eq!(
            spec.layers
                .iter()
                .filter(|l| matches!(
                    l.mixer,
                    MixerSpec::SparseAttn {
                        kind: SparseAttnKind::Qsa,
                        ..
                    }
                ))
                .count(),
            1
        );
        assert_eq!(
            spec.speculator,
            SpeculatorSpec::Mtp {
                num_layers: 1,
                depth: 1,
                is_moe: true,
            }
        );
    }

    #[test]
    fn builds_inkling2_arch_spec() {
        let json = r#"{
            "model_type": "inkling2",
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 8,
                "vocab_size": 131072,
                "unpadded_vocab_size": 131000,
                "num_attention_heads": 18,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "d_rel": 32,
                "rel_extent": 2048,
                "log_scaling_n_floor": 128,
                "log_scaling_alpha": 0.1,
                "qk_l2_clip_threshold": 50.0,
                "rel_l2_clip_threshold": 50.0,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 4,
                "mlp_gate_softcap": 30.0,
                "mlp_up_softcap": 30.0,
                "route_scale": 1.0,
                "rms_norm_eps": 1e-6,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 512,
                "sliding_window_size": 2048,
                "local_layer_ids": [0, 1, 2, 4, 5, 6],
                "final_logit_softcapping": 30.0,
                "loop_config": { "core_start": 2, "core_end": 6, "num_passes": 2, "gate_rank": 64 },
                "model_max_length": 1048576
            }
        }"#;
        let model_cfg = ModelConfig::from_json_str(json).unwrap();
        let spec = DecoderArchSpec::from_inkling2(&model_cfg).unwrap();
        spec.validate().unwrap();

        assert_eq!(spec.arch_name, "inkling2");
        assert_eq!(spec.layers.len(), 8);
        assert_eq!(spec.layer_visits(), 12);
        assert_eq!(spec.final_norm.kind, NormKind::Standard);
        assert_eq!(spec.lm_head.logit_softcap, Some(30.0));
        assert_eq!(spec.speculator, SpeculatorSpec::DSpark { num_layers: 1 });
        assert!(matches!(
            spec.layers[0].mixer,
            MixerSpec::GqaAttn {
                window: Some(2048),
                pos_enc: PosEncSpec::RelativeBias {
                    d_rel: 32,
                    rel_extent: 2048
                },
                ..
            }
        ));
        assert!(matches!(
            spec.layers[3].mixer,
            MixerSpec::GqaAttn { window: None, .. }
        ));
    }

    #[test]
    fn builds_transformer_arch_specs_for_llama_gemma_and_qwen3_moe() {
        let llama = TransformerConfig::from_json_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "vocab_size": 128256,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 14336,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0
            }"#,
        )
        .unwrap();
        let llama_spec = DecoderArchSpec::from_transformer(&llama);
        llama_spec.validate().unwrap();
        assert_eq!(llama_spec.layers.len(), 32);
        assert_eq!(llama_spec.final_norm.kind, NormKind::Standard);
        assert!(!llama_spec.has_moe());
        assert!(!llama_spec.is_hybrid());

        let gemma = TransformerConfig::from_json_str(
            r#"{
                "model_type": "gemma3_text",
                "hidden_size": 3840,
                "num_hidden_layers": 48,
                "vocab_size": 262208,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "intermediate_size": 15360,
                "tie_word_embeddings": true
            }"#,
        )
        .unwrap();
        let gemma_spec = DecoderArchSpec::from_transformer(&gemma);
        gemma_spec.validate().unwrap();
        assert_eq!(gemma_spec.final_norm.kind, NormKind::OnePlusW);
        assert!(gemma_spec.embed.scale.is_some());
        assert!(gemma_spec.lm_head.tied_embeddings);
        assert!(gemma_spec.layers[0].post_mixer_norm.is_some());

        let qwen3_moe = TransformerConfig::from_json_str(
            r#"{
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "num_hidden_layers": 48,
                "vocab_size": 151936,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 768
            }"#,
        )
        .unwrap();
        let q3_spec = DecoderArchSpec::from_transformer(&qwen3_moe);
        q3_spec.validate().unwrap();
        assert!(q3_spec.has_moe());
        assert!(matches!(
            q3_spec.layers[0].mixer,
            MixerSpec::GqaAttn {
                qk_norm: QkNormSpec::RmsNorm {
                    norm_kind: NormKind::Standard,
                    ..
                },
                ..
            }
        ));
    }
}
