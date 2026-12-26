//! Composable, architecture-agnostic decoder descriptors ([`DecoderArchSpec`]).
//!
//! Translates architecture-specific checkpoint configs ([`MuseGlimmerConfig`],
//! [`Mistral5Config`], [`Qwen4Config`], Inkling 2 [`ModelConfig`]/[`TextConfig`], and
//! [`TransformerConfig`]) into one uniform, composable per-layer specification used by
//! kernel planning (`siphon-kernels`), memory budgeting, and generic runtime dispatch.

use std::{fs, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    LoopConfig, Mistral5Config, Mistral5FfnType, Mistral5MixerType, ModelArch, ModelCapabilities,
    ModelConfig, MuseGlimmerConfig, MuseGlimmerDflashConfig, Qwen4Config, Qwen4LayerType,
    TextConfig, TransformerConfig,
};

/// Maximum `n_toks * n_splits` slots allocated in Split-K attention partial buffers.
pub const MAX_ATTN_PART_SLOTS: usize = 1024;

/// Extra SWA ring slots beyond `sliding_window` so speculative verify blocks (up to 16 draft
/// tokens) never overwrite live historical SWA KV entries on rejection.
pub const SWA_RING_EXTRA: usize = 32;

/// Global attention KV cache precision mode for [`DecoderArchSpec`]-driven generic decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecoderKvMode {
    /// Unit-scale NVFP4 (`block_size=16`, `global_scale=1.0`) on compatible global NoPE layers.
    #[default]
    Nvfp4,
    /// Unquantized BF16 KV cache.
    Bf16,
}

/// Tensor-parallel rank and world-size descriptor for sharding a [`DecoderArchSpec`] and its
/// linear projections across `world_size` GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TpShard {
    /// Zero-based rank of this shard (`0..world_size`).
    pub rank: usize,
    /// Total number of tensor-parallel ranks (`>= 1`).
    pub world_size: usize,
}

impl Default for TpShard {
    fn default() -> Self {
        Self::NONE
    }
}

impl TpShard {
    /// Unsharded single-device configuration (`rank = 0`, `world_size = 1`).
    pub const NONE: Self = Self {
        rank: 0,
        world_size: 1,
    };

    /// Returns `true` when tensor parallelism is active (`world_size > 1`).
    #[must_use]
    pub const fn is_sharded(self) -> bool {
        self.world_size > 1
    }

    /// Validates that `world_size >= 1` and `rank < world_size`.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.world_size > 0,
            "TpShard.world_size must be positive (got 0)"
        );
        ensure!(
            self.rank < self.world_size,
            "TpShard.rank ({}) must be < world_size ({})",
            self.rank,
            self.world_size
        );
        Ok(())
    }

    /// Computes the `[start, end)` index range owned by this rank when partitioning `total`
    /// evenly across `world_size` ranks.
    pub fn shard_range(self, total: usize) -> Result<(usize, usize)> {
        self.validate()?;
        if !self.is_sharded() {
            return Ok((0, total));
        }
        ensure!(
            total.is_multiple_of(self.world_size),
            "dimension {total} is not divisible by TP world_size ({})",
            self.world_size
        );
        let chunk = total / self.world_size;
        let start = self.rank * chunk;
        Ok((start, start + chunk))
    }
}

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

/// Frequency scaling scheme for long-context Rotary Position Embeddings (`rope_scaling`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "rope_type", rename_all = "snake_case")]
pub enum RopeScalingSpec {
    /// Linear position interpolation (`inv_freq /= factor`).
    Linear {
        /// Scaling factor (`> 1.0`).
        factor: f64,
    },
    /// Llama 3.1 / 3.2 wavelength-banded frequency scaling.
    Llama3 {
        /// Low-frequency divisor (`factor`).
        factor: f64,
        /// Lower wavelength threshold multiplier.
        low_freq_factor: f64,
        /// Upper wavelength threshold multiplier.
        high_freq_factor: f64,
        /// Pre-scaling training context length.
        original_max_position_embeddings: usize,
    },
    /// YaRN NTK-by-parts frequency ramp.
    Yarn {
        /// Context extension factor.
        factor: f64,
        /// High-frequency rotation threshold (`beta_fast`, default `32.0`).
        beta_fast: f64,
        /// Low-frequency rotation threshold (`beta_slow`, default `1.0`).
        beta_slow: f64,
        /// Pre-scaling training context length.
        original_max_position_embeddings: usize,
    },
}

impl RopeScalingSpec {
    /// Computes the scaled inverse frequency for rotary dimension pair `pair_idx` (`0..rot_dim/2`).
    #[must_use]
    pub fn inv_freq_for_pair(self, pair_idx: usize, rot_dim: usize, theta: f64) -> f64 {
        let base = 1.0 / theta.powf((2 * pair_idx) as f64 / rot_dim as f64);
        match self {
            Self::Linear { factor } => base / factor.max(1e-9),
            Self::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let orig = original_max_position_embeddings.max(1) as f64;
                let wavelen = 2.0 * std::f64::consts::PI / base;
                let low_wavelen = orig / low_freq_factor.max(1e-9);
                let high_wavelen = orig / high_freq_factor.max(1e-9);
                if wavelen < high_wavelen {
                    base
                } else if wavelen > low_wavelen {
                    base / factor.max(1e-9)
                } else {
                    let denom = (high_freq_factor - low_freq_factor).max(1e-9);
                    let smooth = ((orig / wavelen) - low_freq_factor) / denom;
                    (1.0 - smooth) * (base / factor.max(1e-9)) + smooth * base
                }
            }
            Self::Yarn {
                factor,
                beta_fast,
                beta_slow,
                original_max_position_embeddings,
            } => {
                let orig = original_max_position_embeddings.max(1) as f64;
                let find_corr_dim = |num_rot: f64| {
                    (rot_dim as f64 * (orig / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let low = find_corr_dim(beta_fast).floor().max(0.0);
                let high = find_corr_dim(beta_slow)
                    .ceil()
                    .min(rot_dim.saturating_sub(1) as f64);
                let idx = pair_idx as f64;
                let ramp = if (high - low).abs() < 1e-9 {
                    if idx < low { 0.0 } else { 1.0 }
                } else {
                    ((idx - low) / (high - low)).clamp(0.0, 1.0)
                };
                let interp = base / factor.max(1e-9);
                interp * ramp + base * (1.0 - ramp)
            }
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
    /// Scaled 1D Rotary Position Embedding (`llama3`, `linear`, or `yarn` `rope_scaling`).
    ScaledRope {
        /// Base frequency (`rope_theta`).
        theta: f64,
        /// Fraction of `head_dim` rotated (`1.0` for full RoPE).
        partial_rotary_factor: f64,
        /// Frequency scaling parameters from `config.json`.
        scaling: RopeScalingSpec,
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

/// Default inference-time Mamba-2 `dt` clamp `(min, max)` matching Hugging Face
/// `NemotronHConfig.mamba_dt_limit = (0.0, inf)` using a finite JSON-safe upper bound.
#[must_use]
const fn default_time_step_limit() -> (f32, f32) {
    (0.0, 1e30)
}

const fn default_mhc_sinkhorn_iters() -> usize {
    20
}

const fn default_engram_kernel_size() -> usize {
    4
}

/// Residual stream topology for decoder blocks.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResidualSpec {
    /// Standard single residual stream (`1` stream).
    #[default]
    Standard,
    /// Wide parallel residual streams (e.g. Mistral 5, `streams == 3`).
    Wide {
        /// Number of parallel residual streams (`>= 2`).
        streams: usize,
    },
    /// Manifold-constrained Hyper-Connections with Sinkhorn-Knopp doubly stochastic mixing
    /// (e.g. DeepSeek-V4.1, `streams == 4`, `sinkhorn_iters == 20`).
    Mhc {
        /// Number of parallel residual streams (`hc_mult`).
        streams: usize,
        /// Sinkhorn-Knopp projection iterations (`hc_sinkhorn_iters`).
        #[serde(default = "default_mhc_sinkhorn_iters")]
        sinkhorn_iters: usize,
    },
    /// Independent Hyper-Connections without Sinkhorn-Knopp mixing (e.g. Hy4.1-flash, `streams == 4`).
    Ihc {
        /// Number of parallel residual streams (`hc_mult`, e.g. `4`).
        streams: usize,
        /// Additive epsilon on `pre` and `post` sigmoid gates (`hc_eps`, e.g. `1e-6`).
        eps: f32,
        /// Post-branch injection magnitude (`hc_magnitude`, e.g. `2.0`).
        magnitude: f32,
    },
    /// Unconstrained Hyper-Connections (e.g. Qwen 4, `streams == 4`).
    HyperConnections {
        /// Number of parallel residual streams (`hc_count`).
        streams: usize,
    },
}

impl ResidualSpec {
    /// Returns the number of parallel residual streams implied by this topology.
    #[must_use]
    pub const fn streams(self) -> usize {
        match self {
            Self::Standard => 1,
            Self::Wide { streams }
            | Self::Mhc { streams, .. }
            | Self::Ihc { streams, .. }
            | Self::HyperConnections { streams } => streams,
        }
    }

    /// Returns `true` for the default single-stream [`Self::Standard`] topology.
    #[must_use]
    pub const fn is_standard(&self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// N-gram hash-table Engram memory specification (DeepSeek-V4.1 and compatible models).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramSpec {
    /// Zero-indexed decoder layer IDs hosting an Engram module (e.g. `[1, 14]`).
    pub layer_ids: Vec<usize>,
    /// Maximum n-gram order (`4` -> 2-gram, 3-gram, 4-gram).
    pub max_ngram_size: usize,
    /// Target hash table vocabulary modulus per head (`engram_vocab_size`).
    pub vocab_size: u64,
    /// Number of hash heads per n-gram order (`engram_n_heads`, e.g. `8`).
    pub n_heads: usize,
    /// Embedding dimension per retrieved hash row (`engram_head_dim`, e.g. `256`).
    pub head_dim: usize,
    /// Optional per-layer exact table row counts aligned with `layer_ids` (`engram_num_embeddings`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub num_embeddings: Vec<u64>,
    /// Causal depthwise conv kernel size (`engram_kernel_size`, default `4`).
    #[serde(default = "default_engram_kernel_size")]
    pub kernel_size: usize,
}

/// Sequence-mixing operator inside a decoder layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MixerSpec {
    /// No sequence mixer (pure FFN / MoE block, e.g. Nemotron-H `E` / `-` layers).
    None,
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
        /// Optional low-rank query LoRA projection rank (`q_lora_rank`, e.g. `1280` for DeepSeek-V4.1).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q_lora_rank: Option<usize>,
        /// Optional local sliding window combined with sparse/compressed attention (`sliding_window`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
        /// KV temporal compression ratio (`0` = uncompressed, `1` = 1:1 latent, `2` = 2:1 compressed).
        #[serde(default)]
        compress_ratio: usize,
        /// Whether rotary dimensions use interleaved even/odd pairs (`true` for DeepSeek-V4.1/V3).
        #[serde(default)]
        interleaved_rope: bool,
    },
    /// Multi-Head Latent Attention (DeepSeek-V2 / V3 / R1).
    Mla {
        /// Number of query heads.
        n_q: usize,
        /// Optional query LoRA compression rank (`q_lora_rank`; `None` for DeepSeek-V2-Lite).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q_lora_rank: Option<usize>,
        /// KV compression latent rank (`kv_lora_rank`, e.g. `512`).
        kv_lora_rank: usize,
        /// Non-rotary Q/K head dimension (`qk_nope_head_dim`, e.g. `128`).
        qk_nope_head_dim: usize,
        /// Rotary Q/K head dimension (`qk_rope_head_dim`, e.g. `64`).
        qk_rope_head_dim: usize,
        /// Value head dimension (`v_head_dim`, e.g. `128`).
        v_head_dim: usize,
        /// Positional encoding scheme applied to the rotary slice.
        pos_enc: PosEncSpec,
        /// Native compressed KV cache encoding.
        kv_enc: KvCacheEncSpec,
        /// Optional sliding-window length (`Some(512)` for Hy4.1-flash SWA MLA layers).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<usize>,
        /// Whether MLA applies an elementwise sigmoid output gate (`gate_proj`).
        #[serde(default)]
        output_gate: bool,
        /// Whether MLA carries per-head learnable attention sinks (`sinks`).
        #[serde(default)]
        learnable_sink: bool,
        /// Whether rotary dimensions use interleaved even/odd pairs (`true` for Hy4.1-flash).
        #[serde(default)]
        interleaved_rope: bool,
        /// Optional compressed gated sparse indexer (e.g. Hy4.1-flash 4× key pooler + group top-K).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer: Option<crate::CompressedIndexerSpec>,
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
    /// Mamba-2 State Space Model (SSM) mixer (Nemotron-H).
    Mamba2 {
        /// Number of Mamba-2 heads (`mamba_num_heads`).
        num_heads: usize,
        /// Per-head dimension (`mamba_head_dim`).
        head_dim: usize,
        /// SSM state size (`ssm_state_size`).
        ssm_state_size: usize,
        /// Number of B/C projection groups (`n_groups`).
        n_groups: usize,
        /// Causal depthwise conv1d kernel size (`conv_kernel`).
        conv_kernel: usize,
        /// Whether depthwise conv1d has a learned bias (`use_conv_bias`).
        use_conv_bias: bool,
        /// Group size for gated RMSNorm (`d_inner / n_groups`).
        norm_group_size: usize,
        /// Minimum discretization time-step (`time_step_min`).
        time_step_min: f32,
        /// Maximum discretization time-step (`time_step_max`).
        time_step_max: f32,
        /// Lower floor applied to discretization time-step (`time_step_floor`).
        time_step_floor: f32,
        /// Inference-time clamp applied to `softplus(dt + dt_bias)` (`time_step_limit` / `mamba_dt_limit`).
        #[serde(default = "default_time_step_limit")]
        time_step_limit: (f32, f32),
        /// Parallel SSD chunk size (`chunk_size`).
        chunk_size: usize,
    },
}

/// Expert FFN activation inside a Mixture-of-Experts sublayer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MoeActivation {
    /// Standard SwiGLU (`silu(gate) * up`).
    SwiGlu,
    /// Unclamped squared-ReLU (`max(0, x)^2`, Nemotron-H).
    Relu2,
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
    /// Clipped SwiGLU (`silu(min(gate, limit)) * clamp(up, -limit, limit)`, DeepSeek-V4.1).
    ClippedSwiGlu {
        /// Clamp threshold applied symmetrically to up-proj and above to gate-proj.
        limit: f32,
    },
}

/// Router scoring and top-k selection policy for a Mixture-of-Experts sublayer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RouterKind {
    /// Standard softmax routing across all experts.
    #[default]
    Softmax,
    /// Sigmoid scoring with learned bias and optional group-limited top-k selection
    /// (DeepSeek V3, Mistral 5, Nemotron-H).
    SigmoidBias {
        /// Number of expert groups (`n_group`; `1` = ungrouped).
        n_group: usize,
        /// Number of groups selected per token (`topk_group`; `1` = ungrouped).
        topk_group: usize,
    },
    /// `sqrt(softplus(logits))` scoring with learned bias (`noaux_tc`, DeepSeek-V4.1).
    SqrtSoftplusBias,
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
        /// Router scoring and top-k selection policy.
        #[serde(default)]
        router: RouterKind,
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
    /// Optional KV-cache owner layer index (`Some(src)` when this layer consumes/shares `src`'s
    /// compressed KV cache; `None` for self-contained layers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_source_layer: Option<usize>,
    /// Optional sparse-attention candidate-block source layer index (`Some(src)` when this layer
    /// restricts its indexer search to candidate blocks selected by `src`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_source_layer: Option<usize>,
}

/// Token embedding stage configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EmbedSpec {
    /// Optional normalization applied directly to looked-up embeddings (e.g. Muse Glimmer).
    pub norm: Option<NormSpec>,
    /// Optional scalar multiplier applied to embeddings (e.g. Gemma `sqrt(hidden_size)`).
    pub scale: Option<f32>,
    /// Zero-indexed decoder layers that inject a per-layer n-gram embedding (Qwen 4 PLE, DeepSeek-V4.1 Engram).
    pub per_layer_embed_layers: Vec<usize>,
    /// Optional per-layer sparse lookup table byte sizes aligned with `per_layer_embed_layers`
    /// (e.g., disk-offloadable MXFP4 Engram tables).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_layer_table_bytes: Vec<u64>,
    /// Optional full Engram n-gram hash-table geometry (DeepSeek-V4.1 and compatible models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram: Option<EngramSpec>,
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
    /// Bundled DSpark speculative drafter (Inkling 2 Mini, DeepSeek-V4.1 `mtp.*`).
    DSpark {
        /// Draft block length (`dspark_block_size`, e.g. `5`; `0` when unspecified).
        #[serde(default)]
        block_size: usize,
        /// Number of DSpark draft layers (`num_nextn_predict_layers`, e.g. `3`).
        num_layers: usize,
        /// Low-rank Markov head embedding/projection rank (`dspark_markov_rank`, e.g. `256`).
        #[serde(default)]
        markov_rank: usize,
        /// Backbone layer indices tapped as DSpark context (`dspark_target_layer_ids`).
        #[serde(default)]
        target_layer_ids: Vec<usize>,
        /// Number of routed experts inside each DSpark layer (`dspark_n_routed_experts`).
        #[serde(default)]
        n_routed_experts: usize,
        /// Active routed experts per token inside each DSpark layer (`dspark_num_experts_per_tok`).
        #[serde(default)]
        num_experts_per_tok: usize,
        /// Noise token id placed in draft slots `1..block_size` (`dspark_noise_token_id`).
        #[serde(default)]
        noise_token_id: u32,
    },
    /// External parallel block drafter sharing target sparse KV & indexer layers (DFly-2 for DeepSeek-V4.1).
    DFly2 {
        /// Draft block length (`dfly_config.block_size`, e.g. `6`).
        block_size: usize,
        /// Number of draft transformer layers (`num_nextn_predict_layers`, e.g. `3`).
        num_layers: usize,
        /// Target backbone KV source layers tapped by DFly-2 (`target_kv_layers`).
        target_kv_layers: Vec<usize>,
        /// Target backbone indexer layers tapped by DFly-2 (`target_index_layers`).
        target_index_layers: Vec<usize>,
        /// Sparse indexer top-k budget (`dfly_config.index_topk`, e.g. `512`).
        index_topk: usize,
        /// Mask token id placed in draft slots (`dfly_config.mask_token_id`, e.g. `128799`).
        mask_token_id: u32,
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
    /// Structured residual stream topology (`Standard`, `Wide`, `Mhc`, or `HyperConnections`).
    #[serde(default, skip_serializing_if = "ResidualSpec::is_standard")]
    pub residual: ResidualSpec,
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
                kv_source_layer: None,
                candidate_source_layer: None,
            })
            .collect();

        Self {
            arch_name: "muse_glimmer".to_owned(),
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: 1,
            residual: ResidualSpec::Standard,
            loop_config: None,
            embed: EmbedSpec {
                norm: Some(NormSpec::weightless(cfg.rms_norm_eps)),
                scale: None,
                per_layer_embed_layers: Vec::new(),
                per_layer_table_bytes: Vec::new(),
                engram: None,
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
                            q_lora_rank: None,
                            sliding_window: None,
                            compress_ratio: 0,
                            interleaved_rope: false,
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
                        router: RouterKind::SigmoidBias {
                            n_group: 1,
                            topk_group: 1,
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
                kv_source_layer: None,
                candidate_source_layer: None,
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

        let residual_streams = cfg.num_residual_streams();
        let residual = if residual_streams > 1 {
            ResidualSpec::Wide {
                streams: residual_streams,
            }
        } else {
            ResidualSpec::Standard
        };

        Ok(Self {
            arch_name: "mistral5".to_owned(),
            hidden: cfg.dim,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams,
            residual,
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
    #[expect(
        clippy::too_many_lines,
        reason = "maps all Qwen 4 GDN + QSA SparseAttn + MoE + PLE + MTP config fields"
    )]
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
                        q_lora_rank: None,
                        sliding_window: None,
                        compress_ratio: 0,
                        interleaved_rope: cfg.rope_parameters.mrope_interleaved,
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
                        router: RouterKind::Softmax,
                        route_scale: 1.0,
                        norm_topk_prob: cfg.norm_topk_prob,
                    }),
                    kv_source_layer: None,
                    candidate_source_layer: None,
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

        let residual = if cfg.hc_count > 1 {
            ResidualSpec::HyperConnections {
                streams: cfg.hc_count,
            }
        } else {
            ResidualSpec::Standard
        };

        Self {
            arch_name: "qwen4_moe".to_owned(),
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            residual_streams: cfg.hc_count,
            residual,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: None,
                per_layer_embed_layers: ple_layers,
                per_layer_table_bytes: Vec::new(),
                engram: None,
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
                        router: RouterKind::Softmax,
                        route_scale: tc.route_scale,
                        norm_topk_prob: true,
                    }),
                    kv_source_layer: None,
                    candidate_source_layer: None,
                }
            })
            .collect();

        Self {
            arch_name: "inkling2".to_owned(),
            hidden: tc.hidden_size,
            vocab: tc.vocab_size,
            max_position_embeddings: tc.model_max_length,
            residual_streams: 1,
            residual: ResidualSpec::Standard,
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
            speculator: SpeculatorSpec::DSpark {
                block_size: 0,
                num_layers: 1,
                markov_rank: 0,
                target_layer_ids: Vec::new(),
                n_routed_experts: 0,
                num_experts_per_tok: 0,
                noise_token_id: 0,
            },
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
                    router: RouterKind::Softmax,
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
                kv_source_layer: None,
                candidate_source_layer: None,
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
            residual: ResidualSpec::Standard,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: is_gemma.then_some((cfg.hidden_size as f32).sqrt()),
                per_layer_embed_layers: Vec::new(),
                per_layer_table_bytes: Vec::new(),
                engram: None,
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
            ModelConfig::NemotronH(spec) | ModelConfig::GenericDecoder(spec) => {
                Ok((**spec).clone())
            }
            ModelConfig::Transformer(_, tf) => Ok(Self::from_transformer(tf)),
            ModelConfig::Other(g) => bail!(
                "cannot synthesize DecoderArchSpec for unrecognized generic checkpoint `{}`",
                g.model_type.as_deref().unwrap_or("unknown")
            ),
        }
    }

    /// Auto-detects and parses a Hugging Face `config.json` (or Mistral 5 `params.json`)
    /// from either a model directory or a direct config file path into a validated
    /// [`DecoderArchSpec`].
    ///
    /// Supports standard Hugging Face `model_type`s (`llama`, `mistral`, `mixtral`, `qwen2`,
    /// `qwen3`, `qwen3_moe`, `gemma2`, `gemma3`, `gemma3_text`, `deepseek_v2`, `deepseek_v3`)
    /// as well as Siphon flagship models (`muse_glimmer`, `mistral5`, `qwen4_moe`, `inkling2`).
    pub fn from_hf_config_json(path: &Path) -> Result<Self> {
        if let Some(client) = crate::http_client::RemoteHttpClient::from_path(path) {
            let bytes = client
                .get_optional("config.json")?
                .ok_or_else(|| anyhow::anyhow!("remote {} missing config.json", path.display()))?;
            let text = String::from_utf8(bytes).context("decoding remote config.json as UTF-8")?;
            return Self::from_hf_config_str(&text)
                .with_context(|| format!("parsing {}/config.json", path.display()));
        }
        if path.is_dir() {
            if Mistral5Config::is_mistral5_dir(path) {
                let cfg = Mistral5Config::load(path)?;
                let spec = Self::from_mistral5(&cfg)?;
                spec.validate()?;
                return Ok(spec);
            }
            let cfg_path = path.join("config.json");
            let text = fs::read_to_string(&cfg_path)
                .with_context(|| format!("reading {}", cfg_path.display()))?;
            return Self::from_hf_config_str(&text)
                .with_context(|| format!("parsing {}", cfg_path.display()));
        }
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_hf_config_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Auto-detects and parses raw Hugging Face `config.json` (or Mistral 5 `params.json`)
    /// JSON text into a validated [`DecoderArchSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "handles all standard Hugging Face and flagship Siphon config.json schemas"
    )]
    pub fn from_hf_config_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("parsing config JSON")?;
        let inner = root.get("text_config").unwrap_or(&root);

        let raw_model_type = inner
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| root.get("model_type").and_then(Value::as_str))
            .unwrap_or("")
            .to_ascii_lowercase();
        let top_model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let archs: Vec<String> = root
            .get("architectures")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .collect()
            })
            .unwrap_or_default();

        // 1. Flagship Siphon architectures
        if raw_model_type == "muse_glimmer"
            || raw_model_type == "muse_glimmer_text"
            || top_model_type == "muse_glimmer"
            || archs.iter().any(|a| a.starts_with("museglimmer"))
        {
            let cfg = MuseGlimmerConfig::from_json_str(text)?;
            let spec = Self::from_muse_glimmer(&cfg);
            spec.validate()?;
            return Ok(spec);
        }

        if root.get("hybrid_layer_pattern").is_some()
            || raw_model_type == "mistral5"
            || top_model_type == "mistral5"
        {
            let cfg: Mistral5Config = serde_json::from_str(text)?;
            let spec = Self::from_mistral5(&cfg)?;
            spec.validate()?;
            return Ok(spec);
        }

        if raw_model_type == "qwen4_moe"
            || raw_model_type == "qwen4_moe_text"
            || top_model_type == "qwen4_moe"
            || archs.iter().any(|a| a.starts_with("qwen4moe"))
        {
            let mc = ModelConfig::from_json_str(text)?;
            let spec = Self::from_model_config(&mc)?;
            spec.validate()?;
            return Ok(spec);
        }

        if raw_model_type.starts_with("inkling2")
            || top_model_type.starts_with("inkling2")
            || inner.get("loop_config").is_some()
            || archs.iter().any(|a| a.starts_with("inkling2"))
        {
            let mc = ModelConfig::from_json_str(text)?;
            let spec = Self::from_inkling2(&mc)?;
            spec.validate()?;
            return Ok(spec);
        }

        if raw_model_type == "nemotron_h"
            || top_model_type == "nemotron_h"
            || archs.iter().any(|a| a.starts_with("nemotronh"))
        {
            return Self::from_nemotron_h_json(inner, &root);
        }

        if raw_model_type == "deepseek_v41"
            || raw_model_type == "deepseek_v41_text"
            || top_model_type == "deepseek_v41"
            || archs
                .iter()
                .any(|a| a.starts_with("deepseekv41") || a.starts_with("dflydeepseekv41"))
        {
            return Self::from_deepseek_v41_json(inner, &root);
        }

        if raw_model_type == "hy_v4_flash"
            || raw_model_type == "hy_v4_flash_text"
            || top_model_type == "hy_v4_flash"
            || archs.iter().any(|a| a.starts_with("hyv4flash"))
        {
            return Self::from_hy_v4_flash_json(inner, &root);
        }

        // 2. Standard Hugging Face decoder families
        let family = if !raw_model_type.is_empty() {
            raw_model_type.as_str()
        } else if !top_model_type.is_empty() {
            top_model_type.as_str()
        } else if archs.iter().any(|a| a.starts_with("llama")) {
            "llama"
        } else if archs.iter().any(|a| a.starts_with("mixtral")) {
            "mixtral"
        } else if archs.iter().any(|a| a.starts_with("mistral")) {
            "mistral"
        } else if archs.iter().any(|a| a.starts_with("qwen3moe")) {
            "qwen3_moe"
        } else if archs.iter().any(|a| a.starts_with("qwen3")) {
            "qwen3"
        } else if archs.iter().any(|a| a.starts_with("qwen2")) {
            "qwen2"
        } else if archs.iter().any(|a| a.starts_with("gemma3")) {
            "gemma3_text"
        } else if archs.iter().any(|a| a.starts_with("gemma2")) {
            "gemma2"
        } else if archs.iter().any(|a| a.starts_with("deepseekv3")) {
            "deepseek_v3"
        } else if archs.iter().any(|a| a.starts_with("deepseekv2")) {
            "deepseek_v2"
        } else {
            bail!("unrecognized Hugging Face config.json model_type/architectures");
        };

        let hidden = json_req_usize(inner, &root, &["hidden_size"])?;
        let num_layers = json_req_usize(inner, &root, &["num_hidden_layers"])?;
        let vocab = json_req_usize(inner, &root, &["vocab_size"])?;
        let n_q = json_req_usize(inner, &root, &["num_attention_heads"])?;
        let n_kv = json_opt_usize(inner, &root, &["num_key_value_heads"]).unwrap_or(n_q);
        let head_dim = json_opt_usize(inner, &root, &["head_dim"]).unwrap_or(hidden / n_q.max(1));
        let max_pos = json_opt_usize(
            inner,
            &root,
            &["max_position_embeddings", "model_max_length"],
        )
        .unwrap_or(131_072);
        let rms_eps = json_opt_f32(inner, &root, &["rms_norm_eps"]).unwrap_or_else(|| {
            if family.starts_with("llama") || family.starts_with("mistral") || family == "mixtral" {
                1e-5
            } else {
                1e-6
            }
        });
        let rope_theta = inner
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| json_opt_f64(inner, &root, &["rope_theta"]))
            .unwrap_or_else(|| {
                if family.starts_with("gemma3") || family.starts_with("qwen") {
                    1_000_000.0
                } else if family.starts_with("llama") {
                    500_000.0
                } else {
                    10_000.0
                }
            });
        let partial_rotary = inner
            .get("rope_parameters")
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .or_else(|| json_opt_f64(inner, &root, &["partial_rotary_factor"]))
            .unwrap_or(1.0);
        let rope_scaling = parse_rope_scaling(
            inner
                .get("rope_scaling")
                .or_else(|| root.get("rope_scaling"))
                .or_else(|| inner.get("rope_parameters")),
            max_pos,
        );

        let is_gemma2 = family == "gemma2";
        let is_gemma3 = family == "gemma3" || family == "gemma3_text";
        let is_gemma = is_gemma2 || is_gemma3 || family == "gemma";
        let is_qwen3 = family == "qwen3" || family == "qwen3_moe";
        let is_deepseek =
            family == "deepseek_v2" || family == "deepseek_v3" || family == "deepseek_r1";
        let mla_kv_lora_rank = if is_deepseek {
            json_opt_usize(inner, &root, &["kv_lora_rank"]).filter(|&r| r > 0)
        } else {
            None
        };
        let mla_q_lora_rank = json_opt_usize(inner, &root, &["q_lora_rank"]).filter(|&r| r > 0);
        let mla_nonrotary_dim = json_opt_usize(inner, &root, &["qk_nope_head_dim"]).unwrap_or(128);
        let mla_rotary_dim = json_opt_usize(inner, &root, &["qk_rope_head_dim"]).unwrap_or(64);
        let mla_v_head_dim = json_opt_usize(inner, &root, &["v_head_dim"]).unwrap_or(128);

        let tie_default = is_gemma;
        let tied_embeddings =
            json_opt_bool(inner, &root, &["tie_word_embeddings"]).unwrap_or(tie_default);
        let logit_softcap =
            json_opt_f32(inner, &root, &["final_logit_softcapping"]).filter(|&v| v > 0.0);

        let norm_kind = if is_gemma {
            NormKind::OnePlusW
        } else {
            NormKind::Standard
        };
        let norm = NormSpec {
            kind: norm_kind,
            eps: rms_eps,
        };
        let qk_norm = if is_qwen3 {
            QkNormSpec::RmsNorm {
                norm_kind: NormKind::Standard,
                eps: rms_eps,
            }
        } else if is_gemma3 {
            QkNormSpec::RmsNorm {
                norm_kind: NormKind::OnePlusW,
                eps: rms_eps,
            }
        } else {
            QkNormSpec::None
        };

        let sliding_window = json_opt_usize(inner, &root, &["sliding_window"]).filter(|&w| w > 0);
        let use_sliding_window = json_opt_bool(inner, &root, &["use_sliding_window"]);
        let max_window_layers = json_opt_usize(inner, &root, &["max_window_layers"]);
        let sliding_window_pattern =
            json_opt_usize(inner, &root, &["sliding_window_pattern"]).unwrap_or(6);
        let rope_local_theta =
            json_opt_f64(inner, &root, &["rope_local_base_freq"]).unwrap_or(10_000.0);
        let layer_types: Vec<String> = inner
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .collect()
            })
            .unwrap_or_default();

        // FFN / MoE parameters
        let dense_inter =
            json_opt_usize(inner, &root, &["intermediate_size"]).unwrap_or(hidden * 4);
        let num_experts = json_opt_usize(
            inner,
            &root,
            &["num_experts", "num_local_experts", "n_routed_experts"],
        );
        let top_k = json_opt_usize(inner, &root, &["num_experts_per_tok"]);
        let moe_inter =
            json_opt_usize(inner, &root, &["moe_intermediate_size"]).unwrap_or(dense_inter);
        let shared_experts = json_opt_usize(inner, &root, &["n_shared_experts"]).unwrap_or(0);
        let shared_inter = if shared_experts > 0 {
            json_opt_usize(inner, &root, &["shared_expert_intermediate_size"])
                .unwrap_or(moe_inter * shared_experts)
        } else {
            0
        };
        let route_scale = json_opt_f32(inner, &root, &["routed_scaling_factor"]).unwrap_or(1.0);
        let norm_topk_prob = json_opt_bool(inner, &root, &["norm_topk_prob"]).unwrap_or(true);
        let n_group = json_opt_usize(inner, &root, &["n_group"]).unwrap_or(1);
        let topk_group = json_opt_usize(inner, &root, &["topk_group"]).unwrap_or(1);
        let scoring_sigmoid = json_lookup(inner, &root, &["scoring_func"])
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"));
        let router_kind = if scoring_sigmoid || (is_deepseek && n_group > 1) {
            RouterKind::SigmoidBias {
                n_group,
                topk_group,
            }
        } else {
            RouterKind::Softmax
        };
        let first_k_dense = json_opt_usize(inner, &root, &["first_k_dense_replace"]).unwrap_or(0);
        let decoder_sparse_step =
            json_opt_usize(inner, &root, &["decoder_sparse_step"]).unwrap_or(1);
        let mlp_only_layers: Vec<usize> = inner
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let is_swa = if let Some(lt) = layer_types.get(l) {
                lt.contains("sliding")
            } else if is_gemma3 {
                sliding_window.is_some()
                    && sliding_window_pattern > 0
                    && !(l + 1).is_multiple_of(sliding_window_pattern)
            } else if is_gemma2 {
                sliding_window.is_some() && l.is_multiple_of(2)
            } else if family == "qwen2" {
                use_sliding_window.unwrap_or(false)
                    && sliding_window.is_some()
                    && max_window_layers.is_none_or(|mwl| l >= mwl)
            } else if family == "mistral" || family == "mixtral" {
                sliding_window.is_some()
            } else {
                false
            };

            let layer_window = if is_swa { sliding_window } else { None };
            let layer_theta = if is_gemma3 && is_swa {
                rope_local_theta
            } else {
                rope_theta
            };

            let layer_is_moe = match (num_experts, top_k) {
                (Some(ne), Some(tk)) if ne > 0 && tk > 0 => {
                    if is_deepseek {
                        l >= first_k_dense
                    } else if family == "qwen3_moe" {
                        !mlp_only_layers.contains(&l)
                            && decoder_sparse_step > 0
                            && (l + 1).is_multiple_of(decoder_sparse_step)
                    } else {
                        true
                    }
                }
                _ => false,
            };

            let ffn = if layer_is_moe {
                FfnSpec::Moe {
                    num_experts: num_experts.expect("checked"),
                    top_k: top_k.expect("checked"),
                    expert_intermediate_size: moe_inter,
                    shared_experts,
                    shared_intermediate_size: shared_inter,
                    latent_dim: None,
                    activation: MoeActivation::SwiGlu,
                    router: router_kind,
                    route_scale,
                    norm_topk_prob,
                }
            } else {
                FfnSpec::DenseSwiGlu {
                    intermediate_size: dense_inter,
                }
            };

            let mixer = if let Some(kv_lora_rank) = mla_kv_lora_rank {
                let mla_partial =
                    (mla_rotary_dim as f64) / ((mla_nonrotary_dim + mla_rotary_dim).max(1) as f64);
                MixerSpec::Mla {
                    n_q,
                    q_lora_rank: mla_q_lora_rank,
                    kv_lora_rank,
                    qk_nope_head_dim: mla_nonrotary_dim,
                    qk_rope_head_dim: mla_rotary_dim,
                    v_head_dim: mla_v_head_dim,
                    pos_enc: PosEncSpec::Rope {
                        theta: layer_theta,
                        partial_rotary_factor: mla_partial,
                    },
                    kv_enc: KvCacheEncSpec::Bf16,
                    window: None,
                    output_gate: false,
                    learnable_sink: false,
                    interleaved_rope: false,
                    indexer: None,
                }
            } else {
                let pos_enc = match rope_scaling {
                    Some(scaling) => PosEncSpec::ScaledRope {
                        theta: layer_theta,
                        partial_rotary_factor: partial_rotary,
                        scaling,
                    },
                    None => PosEncSpec::Rope {
                        theta: layer_theta,
                        partial_rotary_factor: partial_rotary,
                    },
                };
                MixerSpec::GqaAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    window: layer_window,
                    pos_enc,
                    qk_norm,
                    output_gate: false,
                    kv_enc: KvCacheEncSpec::Bf16,
                }
            };

            layers.push(LayerSpec {
                pre_mixer_norm: Some(norm),
                post_mixer_norm: is_gemma.then_some(norm),
                mixer,
                pre_ffn_norm: Some(norm),
                post_ffn_norm: is_gemma.then_some(norm),
                ffn: Some(ffn),
                kv_source_layer: None,
                candidate_source_layer: None,
            });
        }

        let arch_name = match family {
            "gemma3_text" | "gemma3" => "gemma3".to_owned(),
            "mistral" if num_experts.is_some_and(|e| e > 1) => "mixtral".to_owned(),
            other => other.to_owned(),
        };

        let spec = Self {
            arch_name,
            hidden,
            vocab,
            max_position_embeddings: max_pos,
            residual_streams: 1,
            residual: ResidualSpec::Standard,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: is_gemma.then_some((hidden as f32).sqrt()),
                per_layer_embed_layers: Vec::new(),
                per_layer_table_bytes: Vec::new(),
                engram: None,
            },
            layers,
            final_norm: norm,
            lm_head: LmHeadSpec {
                tied_embeddings,
                output_multiplier: 1.0,
                logit_softcap,
            },
            speculator: SpeculatorSpec::None,
        };
        spec.validate()?;
        Ok(spec)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parses all Nemotron-H hybrid_override_pattern layer types (Mamba2, NoPE Attn, Relu2 MoE, Dense Relu2)"
    )]
    fn from_nemotron_h_json(inner: &Value, root: &Value) -> Result<Self> {
        let hidden = json_req_usize(inner, root, &["hidden_size"])?;
        let vocab = json_req_usize(inner, root, &["vocab_size"])?;
        let pattern = json_lookup(inner, root, &["hybrid_override_pattern"])
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("nemotron_h config.json missing required `hybrid_override_pattern`")
            })?;
        ensure!(
            !pattern.is_empty(),
            "nemotron_h `hybrid_override_pattern` must not be empty"
        );
        if let Some(declared) = json_opt_usize(inner, root, &["num_hidden_layers"]) {
            ensure!(
                declared == pattern.len(),
                "nemotron_h `num_hidden_layers` ({declared}) != `hybrid_override_pattern` length ({})",
                pattern.len()
            );
        }

        let max_pos = json_opt_usize(
            inner,
            root,
            &["max_position_embeddings", "model_max_length"],
        )
        .unwrap_or(131_072);
        let norm_eps =
            json_opt_f32(inner, root, &["layer_norm_epsilon", "rms_norm_eps"]).unwrap_or(1e-5);
        let tied_embeddings = json_opt_bool(inner, root, &["tie_word_embeddings"]).unwrap_or(false);
        let norm = NormSpec::standard(norm_eps);

        let n_q = json_opt_usize(inner, root, &["num_attention_heads"]).unwrap_or(32);
        let n_kv = json_opt_usize(inner, root, &["num_key_value_heads"]).unwrap_or(n_q);
        let head_dim = json_opt_usize(inner, root, &["head_dim"]).unwrap_or(hidden / n_q.max(1));

        let mamba_num_heads = json_opt_usize(inner, root, &["mamba_num_heads"]).unwrap_or(64);
        let mamba_head_dim = json_opt_usize(inner, root, &["mamba_head_dim"]).unwrap_or(64);
        let ssm_state_size = json_opt_usize(inner, root, &["ssm_state_size"]).unwrap_or(128);
        let n_groups = json_opt_usize(inner, root, &["n_groups"]).unwrap_or(8);
        let conv_kernel = json_opt_usize(inner, root, &["conv_kernel"]).unwrap_or(4);
        let use_conv_bias = json_opt_bool(inner, root, &["use_conv_bias"]).unwrap_or(true);
        let d_inner = mamba_num_heads * mamba_head_dim;
        let norm_group_size = json_opt_usize(inner, root, &["mamba_norm_group_size"])
            .unwrap_or_else(|| d_inner / n_groups.max(1));
        let limit_pair = json_lookup(inner, root, &["time_step_limit", "mamba_dt_limit"])
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .map(|a| {
                let lo = a[0].as_f64().map_or(0.0_f32, |v| v as f32);
                let hi = a[1].as_f64().map_or(1e30_f32, |v| (v as f32).min(1e30_f32));
                (lo, hi)
            });
        let time_step_limit = limit_pair.unwrap_or_else(default_time_step_limit);
        let time_step_min = json_opt_f32(inner, root, &["time_step_min", "mamba_dt_min"])
            .or_else(|| limit_pair.map(|(lo, _)| lo))
            .unwrap_or(0.001);
        let time_step_max = json_opt_f32(inner, root, &["time_step_max", "mamba_dt_max"])
            .or_else(|| limit_pair.map(|(_, hi)| hi))
            .unwrap_or(0.1);
        let time_step_floor =
            json_opt_f32(inner, root, &["time_step_floor", "mamba_dt_init_floor"]).unwrap_or(1e-4);
        let chunk_size =
            json_opt_usize(inner, root, &["chunk_size", "mamba_chunk_size"]).unwrap_or(128);

        let dense_inter = json_opt_usize(inner, root, &["intermediate_size"]).unwrap_or(hidden * 4);
        let num_experts = json_opt_usize(inner, root, &["n_routed_experts", "num_experts"]);
        let top_k = json_opt_usize(inner, root, &["num_experts_per_tok"]);
        let moe_inter =
            json_opt_usize(inner, root, &["moe_intermediate_size"]).unwrap_or(dense_inter);
        let shared_inter = json_opt_usize(
            inner,
            root,
            &[
                "moe_shared_expert_intermediate_size",
                "shared_expert_intermediate_size",
            ],
        )
        .unwrap_or(0);
        let shared_experts = json_opt_usize(inner, root, &["n_shared_experts"])
            .unwrap_or_else(|| usize::from(shared_inter > 0));
        let route_scale = json_opt_f32(inner, root, &["routed_scaling_factor"]).unwrap_or(1.0);
        let norm_topk_prob = json_opt_bool(inner, root, &["norm_topk_prob"]).unwrap_or(true);
        let n_group = json_opt_usize(inner, root, &["n_group"]).unwrap_or(1);
        let topk_group = json_opt_usize(inner, root, &["topk_group"]).unwrap_or(1);

        let mut layers = Vec::with_capacity(pattern.len());
        for (idx, sym) in pattern.chars().enumerate() {
            let layer = match sym {
                'M' => LayerSpec {
                    pre_mixer_norm: Some(norm),
                    post_mixer_norm: None,
                    mixer: MixerSpec::Mamba2 {
                        num_heads: mamba_num_heads,
                        head_dim: mamba_head_dim,
                        ssm_state_size,
                        n_groups,
                        conv_kernel,
                        use_conv_bias,
                        norm_group_size,
                        time_step_min,
                        time_step_max,
                        time_step_floor,
                        time_step_limit,
                        chunk_size,
                    },
                    pre_ffn_norm: None,
                    post_ffn_norm: None,
                    ffn: None,
                    kv_source_layer: None,
                    candidate_source_layer: None,
                },
                '*' => LayerSpec {
                    pre_mixer_norm: Some(norm),
                    post_mixer_norm: None,
                    mixer: MixerSpec::GqaAttn {
                        n_q,
                        n_kv,
                        head_dim,
                        window: None,
                        pos_enc: PosEncSpec::None,
                        qk_norm: QkNormSpec::None,
                        output_gate: false,
                        kv_enc: KvCacheEncSpec::Bf16,
                    },
                    pre_ffn_norm: None,
                    post_ffn_norm: None,
                    ffn: None,
                    kv_source_layer: None,
                    candidate_source_layer: None,
                },
                'E' => {
                    let ne = num_experts.ok_or_else(|| {
                        anyhow::anyhow!(
                            "nemotron_h pattern has MoE layer `E` at {idx} without `n_routed_experts`"
                        )
                    })?;
                    let tk = top_k.ok_or_else(|| {
                        anyhow::anyhow!(
                            "nemotron_h pattern has MoE layer `E` at {idx} without `num_experts_per_tok`"
                        )
                    })?;
                    LayerSpec {
                        pre_mixer_norm: None,
                        post_mixer_norm: None,
                        mixer: MixerSpec::None,
                        pre_ffn_norm: Some(norm),
                        post_ffn_norm: None,
                        ffn: Some(FfnSpec::Moe {
                            num_experts: ne,
                            top_k: tk,
                            expert_intermediate_size: moe_inter,
                            shared_experts,
                            shared_intermediate_size: if shared_experts > 0 {
                                shared_inter
                            } else {
                                0
                            },
                            latent_dim: None,
                            activation: MoeActivation::Relu2,
                            router: RouterKind::SigmoidBias {
                                n_group,
                                topk_group,
                            },
                            route_scale,
                            norm_topk_prob,
                        }),
                        kv_source_layer: None,
                        candidate_source_layer: None,
                    }
                }
                '-' => LayerSpec {
                    pre_mixer_norm: None,
                    post_mixer_norm: None,
                    mixer: MixerSpec::None,
                    pre_ffn_norm: Some(norm),
                    post_ffn_norm: None,
                    ffn: Some(FfnSpec::DenseRelu2 {
                        intermediate_size: dense_inter,
                        tanh_clamp: None,
                    }),
                    kv_source_layer: None,
                    candidate_source_layer: None,
                },
                other => {
                    bail!(
                        "unsupported nemotron_h `hybrid_override_pattern` symbol `{other}` at layer {idx}"
                    )
                }
            };
            layers.push(layer);
        }

        let spec = Self {
            arch_name: "nemotron_h".to_owned(),
            hidden,
            vocab,
            max_position_embeddings: max_pos,
            residual_streams: 1,
            residual: ResidualSpec::Standard,
            loop_config: None,
            embed: EmbedSpec::default(),
            layers,
            final_norm: norm,
            lm_head: LmHeadSpec {
                tied_embeddings,
                output_multiplier: 1.0,
                logit_softcap: None,
            },
            speculator: SpeculatorSpec::None,
        };
        spec.validate()?;
        Ok(spec)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parses DeepSeek-V4.1 (SWA + DSA compressed KV + 4-stream mHC + Engram + ClippedSwiGLU MoE + DSpark/DFly-2)"
    )]
    fn from_deepseek_v41_json(inner: &Value, root: &Value) -> Result<Self> {
        let hidden = json_req_usize(inner, root, &["hidden_size"])?;
        let num_layers = json_req_usize(inner, root, &["num_hidden_layers"])?;
        let vocab = json_req_usize(inner, root, &["vocab_size"])?;
        let max_pos = json_opt_usize(
            inner,
            root,
            &["max_position_embeddings", "model_max_length"],
        )
        .unwrap_or(1_048_576);
        let residual_streams = json_opt_usize(inner, root, &["hc_mult"]).unwrap_or(4);
        let hc_sinkhorn_iters = json_opt_usize(inner, root, &["hc_sinkhorn_iters"]).unwrap_or(20);
        let residual = if residual_streams > 1 {
            ResidualSpec::Mhc {
                streams: residual_streams,
                sinkhorn_iters: hc_sinkhorn_iters,
            }
        } else {
            ResidualSpec::Standard
        };
        let rms_eps = json_opt_f32(inner, root, &["rms_norm_eps"]).unwrap_or(1e-20);
        let tied_embeddings = json_opt_bool(inner, root, &["tie_word_embeddings"]).unwrap_or(false);
        let norm = NormSpec::standard(rms_eps);

        let n_q = json_req_usize(inner, root, &["num_attention_heads"])?;
        let n_kv = json_opt_usize(inner, root, &["num_key_value_heads"]).unwrap_or(1);
        let head_dim = json_opt_usize(inner, root, &["head_dim"]).unwrap_or(512);
        let q_lora_rank = json_opt_usize(inner, root, &["q_lora_rank"]).filter(|&r| r > 0);
        let qk_rope_head_dim = json_opt_usize(inner, root, &["qk_rope_head_dim"]).unwrap_or(64);
        let partial_rotary_factor = (qk_rope_head_dim as f64) / (head_dim.max(1) as f64);
        let sliding_window = json_opt_usize(inner, root, &["sliding_window"]).unwrap_or(128);
        let interleaved_rope = json_opt_bool(inner, root, &["interleaved_rope"]).unwrap_or(true);
        let rope_theta = json_opt_f64(inner, root, &["rope_theta"]).unwrap_or(10_000.0);
        let compress_rope_theta =
            json_opt_f64(inner, root, &["compress_rope_theta"]).unwrap_or(160_000.0);
        let index_n_heads = json_opt_usize(inner, root, &["index_n_heads"]).unwrap_or(32);
        let index_head_dim = json_opt_usize(inner, root, &["index_head_dim"]).unwrap_or(128);
        let index_topk = json_opt_usize(inner, root, &["index_topk"]).unwrap_or(512);

        let compress_ratios = json_opt_usize_vec(inner, root, &["compress_ratios"]);
        let kv_source_layer_ids = json_opt_usize_vec(inner, root, &["kv_source_layer_ids"]);
        let index_source_layers = json_opt_usize_vec(inner, root, &["index_source_layer_ids"]);
        let candidate_source_layer_id = json_lookup(inner, root, &["candidate_source_layer_id"])
            .and_then(Value::as_i64)
            .and_then(|v| (v >= 0).then(|| usize::try_from(v).ok()).flatten());
        let engram_layer_ids = json_opt_usize_vec(inner, root, &["engram_layer_ids"]);
        let engram_head_dim = json_opt_usize(inner, root, &["engram_head_dim"]).unwrap_or(256);
        let engram_n_heads = json_opt_usize(inner, root, &["engram_n_heads"]).unwrap_or(8);
        let engram_max_ngram_size =
            json_opt_usize(inner, root, &["engram_max_ngram_size"]).unwrap_or(4);
        let engram_kernel_size = json_opt_usize(inner, root, &["engram_kernel_size"]).unwrap_or(4);
        let engram_vocab_size = json_lookup(inner, root, &["engram_vocab_size"])
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let engram_row_bytes = ((engram_head_dim / 2) + engram_head_dim.div_ceil(32)) as u64;
        let engram_num_embeddings: Vec<u64> = json_lookup(inner, root, &["engram_num_embeddings"])
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        let engram_table_bytes: Vec<u64> = if !engram_num_embeddings.is_empty() {
            engram_num_embeddings
                .iter()
                .map(|&rows| rows.saturating_mul(engram_row_bytes))
                .collect()
        } else if !engram_layer_ids.is_empty() {
            let est_rows = engram_vocab_size
                .saturating_mul(engram_n_heads as u64)
                .saturating_mul((engram_max_ngram_size as u64).saturating_sub(1));
            vec![est_rows.saturating_mul(engram_row_bytes); engram_layer_ids.len()]
        } else {
            Vec::new()
        };
        let engram_spec = if !engram_layer_ids.is_empty() && engram_vocab_size > 1 {
            Some(EngramSpec {
                layer_ids: engram_layer_ids.clone(),
                max_ngram_size: engram_max_ngram_size,
                vocab_size: engram_vocab_size,
                n_heads: engram_n_heads,
                head_dim: engram_head_dim,
                num_embeddings: engram_num_embeddings,
                kernel_size: engram_kernel_size,
            })
        } else {
            None
        };

        let num_experts =
            json_opt_usize(inner, root, &["n_routed_experts", "num_experts"]).unwrap_or(384);
        let top_k = json_opt_usize(inner, root, &["num_experts_per_tok"]).unwrap_or(6);
        let moe_inter = json_opt_usize(inner, root, &["moe_intermediate_size"]).unwrap_or(2304);
        let shared_experts = json_opt_usize(inner, root, &["n_shared_experts"]).unwrap_or(1);
        let shared_inter = if shared_experts > 0 {
            json_opt_usize(inner, root, &["shared_expert_intermediate_size"])
                .unwrap_or(moe_inter * shared_experts)
        } else {
            0
        };
        let swiglu_limit = json_opt_f32(inner, root, &["swiglu_limit"]).unwrap_or(10.0);
        let activation = if swiglu_limit > 0.0 {
            MoeActivation::ClippedSwiGlu {
                limit: swiglu_limit,
            }
        } else {
            MoeActivation::SwiGlu
        };
        let scoring_func = json_lookup(inner, root, &["scoring_func"])
            .and_then(Value::as_str)
            .unwrap_or("sqrtsoftplus");
        let n_group = json_opt_usize(inner, root, &["n_group"]).unwrap_or(1);
        let topk_group = json_opt_usize(inner, root, &["topk_group"]).unwrap_or(1);
        let router = if scoring_func.eq_ignore_ascii_case("sqrtsoftplus") {
            RouterKind::SqrtSoftplusBias
        } else if scoring_func.eq_ignore_ascii_case("sigmoid") {
            RouterKind::SigmoidBias {
                n_group,
                topk_group,
            }
        } else {
            RouterKind::Softmax
        };
        let route_scale = json_opt_f32(inner, root, &["routed_scaling_factor"]).unwrap_or(1.5);
        let norm_topk_prob = json_opt_bool(inner, root, &["norm_topk_prob"]).unwrap_or(true);

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let compress_ratio = compress_ratios.get(l).copied().unwrap_or(0);
            let mixer = if compress_ratio > 0 {
                MixerSpec::SparseAttn {
                    kind: SparseAttnKind::Dsa,
                    n_q,
                    n_kv,
                    head_dim,
                    pos_enc: PosEncSpec::Rope {
                        theta: compress_rope_theta,
                        partial_rotary_factor,
                    },
                    qk_norm: QkNormSpec::None,
                    output_gate: false,
                    kv_enc: KvCacheEncSpec::Nvfp4,
                    top_k: index_topk,
                    indexer_heads: index_n_heads,
                    indexer_head_dim: index_head_dim,
                    has_indexer: index_source_layers.contains(&l),
                    q_lora_rank,
                    sliding_window: (sliding_window > 0).then_some(sliding_window),
                    compress_ratio,
                    interleaved_rope,
                }
            } else {
                MixerSpec::GqaAttn {
                    n_q,
                    n_kv,
                    head_dim,
                    window: Some(sliding_window),
                    pos_enc: PosEncSpec::Rope {
                        theta: rope_theta,
                        partial_rotary_factor,
                    },
                    qk_norm: QkNormSpec::None,
                    output_gate: false,
                    kv_enc: KvCacheEncSpec::Fp8E4m3,
                }
            };
            let kv_source_layer = if compress_ratio > 0 {
                kv_source_layer_ids
                    .iter()
                    .copied()
                    .filter(|&s| s <= l)
                    .max()
                    .filter(|&s| s < l)
            } else {
                None
            };
            let candidate_source_layer = if compress_ratio > 0 {
                candidate_source_layer_id.filter(|&src| src < l)
            } else {
                None
            };
            layers.push(LayerSpec {
                pre_mixer_norm: Some(norm),
                post_mixer_norm: None,
                mixer,
                pre_ffn_norm: Some(norm),
                post_ffn_norm: None,
                ffn: Some(FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size: moe_inter,
                    shared_experts,
                    shared_intermediate_size: shared_inter,
                    latent_dim: None,
                    activation,
                    router,
                    route_scale,
                    norm_topk_prob,
                }),
                kv_source_layer,
                candidate_source_layer,
            });
        }

        let num_mtp = json_opt_usize(inner, root, &["num_nextn_predict_layers"]).unwrap_or(0);
        let speculator = if let Some(dfly) = root.get("dfly_config").filter(|v| v.is_object()) {
            let block_size = json_opt_usize(dfly, root, &["block_size"]).unwrap_or(6);
            let target_kv_layers = json_opt_usize_vec(dfly, root, &["target_kv_layers"]);
            let target_index_layers = json_opt_usize_vec(dfly, root, &["target_index_layers"]);
            let dfly_layers = json_opt_usize(dfly, root, &["num_hidden_layers"])
                .or((num_mtp > 0).then_some(num_mtp))
                .unwrap_or_else(|| target_kv_layers.len().max(1));
            let dfly_topk = json_opt_usize(dfly, root, &["index_topk"]).unwrap_or(index_topk);
            let mask_token_id =
                u32::try_from(json_opt_usize(dfly, root, &["mask_token_id"]).unwrap_or(128_799))
                    .unwrap_or(128_799);
            SpeculatorSpec::DFly2 {
                block_size,
                num_layers: dfly_layers,
                target_kv_layers,
                target_index_layers,
                index_topk: dfly_topk,
                mask_token_id,
            }
        } else if let Some(block_size) =
            json_opt_usize(inner, root, &["dspark_block_size"]).filter(|&b| b > 0)
        {
            let target_layer_ids = json_opt_usize_vec(inner, root, &["dspark_target_layer_ids"]);
            let markov_rank = json_opt_usize(inner, root, &["dspark_markov_rank"]).unwrap_or(256);
            let dspark_experts =
                json_opt_usize(inner, root, &["dspark_n_routed_experts"]).unwrap_or(num_experts);
            let dspark_topk =
                json_opt_usize(inner, root, &["dspark_num_experts_per_tok"]).unwrap_or(top_k);
            let noise_token_id = u32::try_from(
                json_opt_usize(inner, root, &["dspark_noise_token_id"]).unwrap_or(128_799),
            )
            .unwrap_or(128_799);
            SpeculatorSpec::DSpark {
                block_size,
                num_layers: num_mtp.max(1),
                markov_rank,
                target_layer_ids,
                n_routed_experts: dspark_experts,
                num_experts_per_tok: dspark_topk,
                noise_token_id,
            }
        } else {
            SpeculatorSpec::None
        };

        let spec = Self {
            arch_name: "deepseek_v41".to_owned(),
            hidden,
            vocab,
            max_position_embeddings: max_pos,
            residual_streams,
            residual,
            loop_config: None,
            embed: EmbedSpec {
                norm: None,
                scale: None,
                per_layer_embed_layers: engram_layer_ids,
                per_layer_table_bytes: engram_table_bytes,
                engram: engram_spec,
            },
            layers,
            final_norm: norm,
            lm_head: LmHeadSpec {
                tied_embeddings,
                output_multiplier: 1.0,
                logit_softcap: None,
            },
            speculator,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Effective number of parallel residual streams (`residual.streams()` when a non-standard
    /// [`ResidualSpec`] is set, otherwise `self.residual_streams` for backwards compatibility).
    #[must_use]
    pub const fn residual_streams(&self) -> usize {
        if self.residual.is_standard() {
            self.residual_streams
        } else {
            self.residual.streams()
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
    #[expect(
        clippy::too_many_lines,
        reason = "validates all mixer variants (None, GQA, Sparse, GDN, GDP, Mamba2) and FFN variants"
    )]
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden > 0, "DecoderArchSpec.hidden must be positive");
        ensure!(self.vocab > 0, "DecoderArchSpec.vocab must be positive");
        ensure!(
            self.residual_streams > 0 && self.residual.streams() > 0,
            "DecoderArchSpec.residual_streams must be positive"
        );
        ensure!(
            !self.layers.is_empty(),
            "DecoderArchSpec.layers must not be empty"
        );
        for (idx, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                MixerSpec::None => {
                    ensure!(
                        layer.ffn.is_some(),
                        "layer {idx}: MixerSpec::None requires an FFN sublayer"
                    );
                }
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
                MixerSpec::Mla {
                    n_q,
                    q_lora_rank,
                    kv_lora_rank,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                    ..
                } => {
                    ensure!(
                        *n_q > 0
                            && *kv_lora_rank > 0
                            && *qk_nope_head_dim > 0
                            && *qk_rope_head_dim > 0
                            && *v_head_dim > 0,
                        "layer {idx}: MLA dimensions must be positive"
                    );
                    if let Some(qr) = q_lora_rank {
                        ensure!(*qr > 0, "layer {idx}: MLA q_lora_rank must be positive");
                    }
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
                MixerSpec::Mamba2 {
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    n_groups,
                    conv_kernel,
                    norm_group_size,
                    chunk_size,
                    ..
                } => {
                    ensure!(
                        *num_heads > 0
                            && *head_dim > 0
                            && *ssm_state_size > 0
                            && *n_groups > 0
                            && *conv_kernel > 0
                            && *norm_group_size > 0
                            && *chunk_size > 0,
                        "layer {idx}: Mamba-2 dimensions must be positive"
                    );
                    let d_inner = num_heads * head_dim;
                    ensure!(
                        d_inner.is_multiple_of(*n_groups),
                        "layer {idx}: Mamba-2 d_inner ({d_inner}) must be divisible by n_groups ({n_groups})"
                    );
                    ensure!(
                        d_inner.is_multiple_of(*norm_group_size),
                        "layer {idx}: Mamba-2 d_inner ({d_inner}) must be divisible by norm_group_size ({norm_group_size})"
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

    /// Returns a per-rank [`DecoderArchSpec`] with attention heads and FFN intermediate widths
    /// sharded for tensor-parallel configuration `tp`.
    ///
    /// - When `!tp.is_sharded()` (`world_size == 1`), returns an exact clone after validating `tp`.
    /// - For [`MixerSpec::GqaAttn`]: divides `n_q` by `tp.world_size`; divides `n_kv` by
    ///   `tp.world_size` when `n_kv >= tp.world_size`, or keeps `n_kv` replicated when
    ///   `n_kv < tp.world_size`.
    /// - For [`FfnSpec::DenseSwiGlu`] and [`FfnSpec::DenseRelu2`]: divides `intermediate_size`
    ///   by `tp.world_size`.
    /// - For [`FfnSpec::Moe`]: divides `expert_intermediate_size` (and `shared_intermediate_size`
    ///   when non-zero) by `tp.world_size`.
    /// - Rejects [`MixerSpec::Mamba2`] and other non-GQA mixers cleanly for TP v1.
    pub fn shard_for_tp(&self, tp: TpShard) -> Result<Self> {
        tp.validate()?;
        if !tp.is_sharded() {
            return Ok(self.clone());
        }
        let ws = tp.world_size;
        let mut sharded = self.clone();
        for (idx, layer) in sharded.layers.iter_mut().enumerate() {
            match &mut layer.mixer {
                MixerSpec::None => {}
                MixerSpec::GqaAttn { n_q, n_kv, .. } => {
                    ensure!(
                        n_q.is_multiple_of(ws),
                        "layer {idx}: GQA num_q_heads ({n_q}) is not divisible by TP world_size ({ws})"
                    );
                    *n_q /= ws;
                    if *n_kv >= ws {
                        ensure!(
                            n_kv.is_multiple_of(ws),
                            "layer {idx}: GQA num_kv_heads ({n_kv}) is not divisible by TP world_size ({ws})"
                        );
                        *n_kv /= ws;
                    }
                }
                MixerSpec::Mamba2 { .. } => {
                    bail!(
                        "layer {idx}: tensor parallelism (world_size={ws}) is not supported for MixerSpec::Mamba2 in TP v1"
                    );
                }
                other => {
                    bail!(
                        "layer {idx}: tensor parallelism (world_size={ws}) is not supported for mixer {other:?}"
                    );
                }
            }
            if let Some(ffn) = &mut layer.ffn {
                match ffn {
                    FfnSpec::DenseSwiGlu { intermediate_size }
                    | FfnSpec::DenseRelu2 {
                        intermediate_size, ..
                    } => {
                        ensure!(
                            intermediate_size.is_multiple_of(ws),
                            "layer {idx}: FFN intermediate_size ({intermediate_size}) is not divisible by TP world_size ({ws})"
                        );
                        *intermediate_size /= ws;
                    }
                    FfnSpec::Moe {
                        expert_intermediate_size,
                        shared_intermediate_size,
                        ..
                    } => {
                        ensure!(
                            expert_intermediate_size.is_multiple_of(ws),
                            "layer {idx}: MoE expert_intermediate_size ({expert_intermediate_size}) is not divisible by TP world_size ({ws})"
                        );
                        *expert_intermediate_size /= ws;
                        if *shared_intermediate_size > 0 {
                            ensure!(
                                shared_intermediate_size.is_multiple_of(ws),
                                "layer {idx}: MoE shared_intermediate_size ({shared_intermediate_size}) is not divisible by TP world_size ({ws})"
                            );
                            *shared_intermediate_size /= ws;
                        }
                    }
                }
            }
        }
        sharded.validate()?;
        Ok(sharded)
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

    /// Returns `true` if any layer uses a Mamba-2 SSM mixer.
    #[must_use]
    pub fn has_mamba2(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.mixer, MixerSpec::Mamba2 { .. }))
    }

    /// Returns `true` if every layer is a standard dense GQA decoder layer executable by
    /// `GenericDecoderEngine`.
    #[must_use]
    pub fn is_dense_gqa(&self) -> bool {
        self.residual_streams == 1
            && self.loop_config.is_none()
            && !self.layers.is_empty()
            && self.layers.iter().all(|l| {
                matches!(l.mixer, MixerSpec::GqaAttn { .. })
                    && matches!(l.ffn, Some(FfnSpec::DenseSwiGlu { .. }))
            })
    }

    /// Parses a `tencent/Hy4.1-flash-INT4` (`hy_v4_flash` / `HYV4FlashForConditionalGeneration` /
    /// `HYV4FlashForCausalLM`) JSON configuration into a validated [`DecoderArchSpec`].
    pub fn from_hy_v4_flash_json(inner: &Value, root: &Value) -> Result<Self> {
        crate::hy41::parse_hy_v4_flash_json(inner, root)
    }

    /// Returns `true` if this architecture is natively executable by `GenericDecoderEngine`
    /// (standard 1-stream, wide-residual, 4-stream iHC, or 4-stream mHC architectures with any
    /// combination of `GqaAttn | Mla | Mamba2 | Gdp | SparseAttn(Dsa) | None` mixers paired with
    /// `DenseSwiGlu | DenseRelu2 | MoE` FFNs, including `llama`, `qwen2`, `qwen3`, `gemma2`,
    /// `gemma3`, `mistral`, `muse_glimmer`, `nemotron_h`, `mistral5`, `deepseek_v41`, and
    /// `hy_v4_flash`).
    #[must_use]
    pub fn is_generic_decoder_supported(&self) -> bool {
        let residual_ok = match self.residual {
            ResidualSpec::Standard => self.residual_streams == 1,
            ResidualSpec::Wide { streams }
            | ResidualSpec::Mhc { streams, .. }
            | ResidualSpec::Ihc { streams, .. } => {
                (1..=4).contains(&streams) && self.residual_streams == streams
            }
            ResidualSpec::HyperConnections { .. } => false,
        };
        residual_ok
            && self.loop_config.is_none()
            && !self.layers.is_empty()
            && self.layers.iter().all(|l| {
                let mixer_ok = matches!(
                    l.mixer,
                    MixerSpec::None
                        | MixerSpec::GqaAttn { .. }
                        | MixerSpec::Mla { .. }
                        | MixerSpec::Mamba2 { .. }
                        | MixerSpec::Gdp { .. }
                        | MixerSpec::SparseAttn {
                            kind: SparseAttnKind::Dsa,
                            ..
                        }
                );
                let ffn_ok = match &l.ffn {
                    None => !matches!(l.mixer, MixerSpec::None),
                    Some(
                        FfnSpec::DenseSwiGlu { .. }
                        | FfnSpec::DenseRelu2 { .. }
                        | FfnSpec::Moe {
                            activation: MoeActivation::Relu2 | MoeActivation::ClampedRelu2 { .. },
                            router: RouterKind::SigmoidBias { .. },
                            ..
                        },
                    ) => true,
                    Some(FfnSpec::Moe {
                        activation: MoeActivation::ClippedSwiGlu { .. } | MoeActivation::SwiGlu,
                        router:
                            RouterKind::SqrtSoftplusBias
                            | RouterKind::SigmoidBias { .. }
                            | RouterKind::Softmax,
                        ..
                    }) if matches!(self.arch_name.as_str(), "deepseek_v41" | "hy_v4_flash") => true,
                    Some(FfnSpec::Moe { .. }) => false,
                };
                mixer_ok && ffn_ok
            })
    }

    /// Maximum per-step wide-residual forget fraction (`0.1` for Mistral 5 `ResidualSpec::Wide`).
    #[must_use]
    pub const fn wide_residual_max_forget(&self) -> f32 {
        0.1
    }

    /// Maps this specification's normalized `arch_name` back to [`ModelArch`].
    #[must_use]
    pub fn arch(&self) -> ModelArch {
        ModelArch::from_arch_name(&self.arch_name)
    }

    /// Single-source-of-truth runtime capabilities derived from this composable specification.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "flat capability table across flagship and generic decoder architectures"
    )]
    pub fn capabilities(&self) -> ModelCapabilities {
        match self.arch_name.as_str() {
            "inkling2" => ModelCapabilities {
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
            "qwen4_moe" => ModelCapabilities {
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
            "mistral5" => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: false,
                serve_cpu: true,
                serve_mlx: false,
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: true,
                abliterate: false,
                bundled_draft: false,
                dflash2: false,
                max_batch: 16,
            },
            "muse_glimmer" => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: true,
                serve_cpu: true,
                serve_mlx: false,
                plan: false,
                vision: true,
                prefix_cache: true,
                host_cache: true,
                abliterate: false,
                bundled_draft: false,
                dflash2: true,
                max_batch: 16,
            },
            "deepseek_v41" => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: false,
                serve_cpu: true,
                serve_mlx: false,
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: false,
                abliterate: false,
                bundled_draft: true,
                dflash2: true,
                max_batch: 16,
            },
            "hy_v4_flash" => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: true,
                serve_cpu: true,
                serve_mlx: false,
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: false,
                abliterate: false,
                bundled_draft: matches!(self.speculator, SpeculatorSpec::DFly2 { .. }),
                dflash2: true,
                max_batch: 16,
            },
            _ if self.is_generic_decoder_supported() => ModelCapabilities {
                serve_cuda: true,
                serve_metal: true,
                serve_vulkan: true,
                serve_cpu: true,
                serve_mlx: self.is_dense_gqa(),
                plan: false,
                vision: false,
                prefix_cache: true,
                host_cache: true,
                abliterate: false,
                bundled_draft: false,
                dflash2: matches!(self.speculator, SpeculatorSpec::DFlash2 { .. }),
                max_batch: 16,
            },
            _ => ModelCapabilities {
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

    /// Single-line human-readable configuration summary derived from this specification.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let n_mamba = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerSpec::Mamba2 { .. }))
            .count();
        let n_attn = self
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    MixerSpec::GqaAttn { .. }
                        | MixerSpec::SparseAttn { .. }
                        | MixerSpec::Mla { .. }
                )
            })
            .count();
        let n_moe = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Some(FfnSpec::Moe { .. })))
            .count();
        let n_dense_only = self
            .layers
            .iter()
            .filter(|l| {
                matches!(l.mixer, MixerSpec::None)
                    && matches!(
                        l.ffn,
                        Some(FfnSpec::DenseSwiGlu { .. } | FfnSpec::DenseRelu2 { .. })
                    )
            })
            .count();
        let mut parts = vec![
            format!("arch {}", self.arch_name),
            format!("hidden {}", self.hidden),
        ];
        if n_mamba > 0 {
            let mut comps = vec![format!("{n_mamba} Mamba2"), format!("{n_attn} Attn")];
            if n_moe > 0 {
                comps.push(format!("{n_moe} MoE"));
            }
            if n_dense_only > 0 {
                comps.push(format!("{n_dense_only} FFN"));
            }
            parts.push(format!(
                "layers {} ({})",
                self.layers.len(),
                comps.join(" + ")
            ));
        } else {
            parts.push(format!("layers {}", self.layers.len()));
        }
        if let Some(FfnSpec::Moe {
            num_experts,
            top_k,
            expert_intermediate_size,
            ..
        }) = self
            .layers
            .iter()
            .find_map(|l| l.ffn.as_ref().filter(|f| matches!(f, FfnSpec::Moe { .. })))
        {
            parts.push(format!(
                "experts {num_experts} top-{top_k} width {expert_intermediate_size}"
            ));
        }
        parts.push(format!("vocab {}", self.vocab));
        parts.push(format!("max_ctx {}", self.max_position_embeddings));
        parts.join(" | ")
    }
}

fn json_lookup<'a>(inner: &'a Value, root: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    for &k in keys {
        if let Some(v) = inner.get(k).filter(|v| !v.is_null()) {
            return Some(v);
        }
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            return Some(v);
        }
    }
    None
}

fn json_opt_usize(inner: &Value, root: &Value, keys: &[&str]) -> Option<usize> {
    json_lookup(inner, root, keys)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn json_req_usize(inner: &Value, root: &Value, keys: &[&str]) -> Result<usize> {
    json_opt_usize(inner, root, keys).ok_or_else(|| {
        anyhow::anyhow!(
            "missing required integer field `{}` in config.json",
            keys[0]
        )
    })
}

fn json_opt_f32(inner: &Value, root: &Value, keys: &[&str]) -> Option<f32> {
    json_lookup(inner, root, keys)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
}

fn json_opt_f64(inner: &Value, root: &Value, keys: &[&str]) -> Option<f64> {
    json_lookup(inner, root, keys).and_then(Value::as_f64)
}

fn parse_rope_scaling(val: Option<&Value>, max_pos: usize) -> Option<RopeScalingSpec> {
    let obj = val?.as_object()?;
    let kind = obj
        .get("rope_type")
        .or_else(|| obj.get("type"))
        .and_then(Value::as_str)?;
    let factor = obj.get("factor").and_then(Value::as_f64).unwrap_or(1.0);
    if kind == "default" || factor <= 1.0 {
        return None;
    }
    let orig_ctx = obj
        .get("original_max_position_embeddings")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(max_pos.max(1));
    match kind {
        "linear" => Some(RopeScalingSpec::Linear { factor }),
        "llama3" => Some(RopeScalingSpec::Llama3 {
            factor,
            low_freq_factor: obj
                .get("low_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0),
            high_freq_factor: obj
                .get("high_freq_factor")
                .and_then(Value::as_f64)
                .unwrap_or(4.0),
            original_max_position_embeddings: orig_ctx,
        }),
        "yarn" => Some(RopeScalingSpec::Yarn {
            factor,
            beta_fast: obj.get("beta_fast").and_then(Value::as_f64).unwrap_or(32.0),
            beta_slow: obj.get("beta_slow").and_then(Value::as_f64).unwrap_or(1.0),
            original_max_position_embeddings: orig_ctx,
        }),
        _ => None,
    }
}

fn json_opt_bool(inner: &Value, root: &Value, keys: &[&str]) -> Option<bool> {
    json_lookup(inner, root, keys).and_then(Value::as_bool)
}

fn json_opt_usize_vec(inner: &Value, root: &Value, keys: &[&str]) -> Vec<usize> {
    json_lookup(inner, root, keys)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .filter_map(|v| usize::try_from(v).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Declarative checkpoint tensor-name templates for loading weights across Hugging Face and
/// flagship Siphon architectures without per-model boilerplate.
///
/// Template placeholders:
/// - `{prefix}`: top-level model prefix (e.g. `"model."` or `"language_model.model."`)
/// - `{layer}`: zero-based decoder layer index
/// - `{expert}`: zero-based MoE expert index
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightNameScheme {
    /// Leading prefix substituted for `{prefix}` (e.g. `"model."`, `"language_model.model."`).
    pub prefix: String,
    /// Token embedding table base name (without `.weight`).
    pub embed: String,
    /// Final RMSNorm tensor name (with `.weight`).
    pub final_norm: String,
    /// Output LM head base name (without `.weight`).
    pub lm_head: String,
    /// Per-layer pre-attention RMSNorm tensor name.
    pub input_norm: String,
    /// Per-layer post-attention RMSNorm tensor name.
    pub post_attn_norm: String,
    /// Optional per-layer pre-FFN RMSNorm tensor name (Gemma 2/3, Muse Glimmer).
    pub pre_ffn_norm: Option<String>,
    /// Optional per-layer post-FFN RMSNorm tensor name (Gemma 2/3, Muse Glimmer).
    pub post_ffn_norm: Option<String>,
    /// Per-layer query projection base name.
    pub q_proj: String,
    /// Per-layer key projection base name.
    pub k_proj: String,
    /// Per-layer value projection base name.
    pub v_proj: String,
    /// Per-layer output projection base name.
    pub o_proj: String,
    /// Optional per-layer attention sigmoid output gate projection base name (Muse Glimmer).
    pub attn_gate_proj: Option<String>,
    /// Optional per-layer learned query RMSNorm tensor name (Qwen 3, Gemma 3).
    pub q_norm: Option<String>,
    /// Optional per-layer learned key RMSNorm tensor name (Qwen 3, Gemma 3).
    pub k_norm: Option<String>,
    /// Per-layer SwiGLU gate projection base name.
    pub gate_proj: String,
    /// Per-layer SwiGLU up projection base name.
    pub up_proj: String,
    /// Per-layer SwiGLU down projection base name.
    pub down_proj: String,
    /// Optional per-layer MoE router projection base name.
    pub router: Option<String>,
    /// Optional per-layer MoE expert prefix template containing `{expert}`.
    pub experts: Option<String>,
    /// Optional per-layer MoE shared-expert prefix template.
    #[serde(default)]
    pub shared_experts: Option<String>,
    /// Optional per-layer Mamba-2 mixer prefix template.
    #[serde(default)]
    pub mamba_mixer: Option<String>,
    /// Optional per-layer Hyper-Connections prefix template (`{prefix}layers.{layer}`).
    #[serde(default)]
    pub hc_prefix: Option<String>,
    /// Optional per-layer Engram module prefix template (`{prefix}layers.{layer}.engram`).
    #[serde(default)]
    pub engram: Option<String>,
    /// Optional bundled MTP / DSpark layer prefix template (`{prefix}mtp.{layer}`).
    #[serde(default)]
    pub mtp: Option<String>,
}

impl WeightNameScheme {
    /// Standard Hugging Face `Llama` / `Mistral` / `Qwen2` naming convention (`model.layers.{layer}.*`).
    #[must_use]
    pub fn huggingface_standard() -> Self {
        Self {
            prefix: "model.".to_owned(),
            embed: "{prefix}embed_tokens".to_owned(),
            final_norm: "{prefix}norm.weight".to_owned(),
            lm_head: "lm_head".to_owned(),
            input_norm: "{prefix}layers.{layer}.input_layernorm.weight".to_owned(),
            post_attn_norm: "{prefix}layers.{layer}.post_attention_layernorm.weight".to_owned(),
            pre_ffn_norm: None,
            post_ffn_norm: None,
            q_proj: "{prefix}layers.{layer}.self_attn.q_proj".to_owned(),
            k_proj: "{prefix}layers.{layer}.self_attn.k_proj".to_owned(),
            v_proj: "{prefix}layers.{layer}.self_attn.v_proj".to_owned(),
            o_proj: "{prefix}layers.{layer}.self_attn.o_proj".to_owned(),
            attn_gate_proj: None,
            q_norm: None,
            k_norm: None,
            gate_proj: "{prefix}layers.{layer}.mlp.gate_proj".to_owned(),
            up_proj: "{prefix}layers.{layer}.mlp.up_proj".to_owned(),
            down_proj: "{prefix}layers.{layer}.mlp.down_proj".to_owned(),
            router: None,
            experts: None,
            shared_experts: None,
            mamba_mixer: None,
            hc_prefix: None,
            engram: None,
            mtp: None,
        }
    }

    /// Meta Muse Glimmer 1.5 naming convention (4-norm blocks + `self_attn.gate_proj`).
    #[must_use]
    pub fn muse_glimmer() -> Self {
        Self {
            pre_ffn_norm: Some(
                "{prefix}layers.{layer}.pre_feedforward_layernorm.weight".to_owned(),
            ),
            post_ffn_norm: Some(
                "{prefix}layers.{layer}.post_feedforward_layernorm.weight".to_owned(),
            ),
            attn_gate_proj: Some("{prefix}layers.{layer}.self_attn.gate_proj".to_owned()),
            ..Self::huggingface_standard()
        }
    }

    /// Canonicalized Mistral 5 (`NemoChonk`) naming convention.
    #[must_use]
    pub fn mistral5() -> Self {
        Self {
            prefix: String::new(),
            embed: "embed_tokens".to_owned(),
            final_norm: "norm.weight".to_owned(),
            lm_head: "lm_head".to_owned(),
            input_norm: "blocks.{layer}.input_layernorm.weight".to_owned(),
            post_attn_norm: "blocks.{layer}.post_attention_layernorm.weight".to_owned(),
            pre_ffn_norm: Some("blocks.{layer}.post_attention_layernorm.weight".to_owned()),
            post_ffn_norm: None,
            q_proj: "blocks.{layer}.self_attn.wq".to_owned(),
            k_proj: "blocks.{layer}.self_attn.wk".to_owned(),
            v_proj: "blocks.{layer}.self_attn.wv".to_owned(),
            o_proj: "blocks.{layer}.self_attn.o_proj".to_owned(),
            attn_gate_proj: None,
            q_norm: None,
            k_norm: None,
            gate_proj: "blocks.{layer}.mlp.w1".to_owned(),
            up_proj: "blocks.{layer}.mlp.w1".to_owned(),
            down_proj: "blocks.{layer}.mlp.w2".to_owned(),
            router: Some("blocks.{layer}.mlp.gate".to_owned()),
            experts: Some("blocks.{layer}.mlp.experts.{expert}".to_owned()),
            shared_experts: Some("blocks.{layer}.mlp.shared_experts".to_owned()),
            mamba_mixer: None,
            hc_prefix: Some("blocks.{layer}".to_owned()),
            engram: None,
            mtp: None,
        }
    }

    /// DeepSeek-V4.1 (`deepseek_v41` / `DeepseekV41ForCausalLM`) naming convention.
    #[must_use]
    pub fn deepseek_v41() -> Self {
        Self {
            prefix: String::new(),
            embed: "{prefix}embed".to_owned(),
            final_norm: "{prefix}norm.weight".to_owned(),
            lm_head: "{prefix}head".to_owned(),
            input_norm: "{prefix}layers.{layer}.attn_norm.weight".to_owned(),
            post_attn_norm: "{prefix}layers.{layer}.ffn_norm.weight".to_owned(),
            pre_ffn_norm: Some("{prefix}layers.{layer}.ffn_norm.weight".to_owned()),
            post_ffn_norm: None,
            q_proj: "{prefix}layers.{layer}.attn.wq_a".to_owned(),
            k_proj: "{prefix}layers.{layer}.attn.wkv".to_owned(),
            v_proj: "{prefix}layers.{layer}.attn.wkv".to_owned(),
            o_proj: "{prefix}layers.{layer}.attn.wo_b".to_owned(),
            attn_gate_proj: None,
            q_norm: Some("{prefix}layers.{layer}.attn.q_norm.weight".to_owned()),
            k_norm: Some("{prefix}layers.{layer}.attn.kv_norm.weight".to_owned()),
            gate_proj: "{prefix}layers.{layer}.ffn.w1".to_owned(),
            up_proj: "{prefix}layers.{layer}.ffn.w3".to_owned(),
            down_proj: "{prefix}layers.{layer}.ffn.w2".to_owned(),
            router: Some("{prefix}layers.{layer}.ffn.gate".to_owned()),
            experts: Some("{prefix}layers.{layer}.ffn.experts.{expert}".to_owned()),
            shared_experts: Some("{prefix}layers.{layer}.ffn.shared_experts".to_owned()),
            mamba_mixer: None,
            hc_prefix: Some("{prefix}layers.{layer}".to_owned()),
            engram: Some("{prefix}layers.{layer}.engram".to_owned()),
            mtp: Some("{prefix}mtp.{layer}".to_owned()),
        }
    }

    /// NVIDIA Nemotron-H (`nemotron_h`: Mamba-2 + NoPE Attn + Relu2 MoE under `backbone.*`).
    #[must_use]
    pub fn nemotron_h() -> Self {
        Self {
            prefix: "backbone.".to_owned(),
            embed: "{prefix}embeddings".to_owned(),
            final_norm: "{prefix}norm_f.weight".to_owned(),
            lm_head: "lm_head".to_owned(),
            input_norm: "{prefix}layers.{layer}.norm.weight".to_owned(),
            post_attn_norm: "{prefix}layers.{layer}.norm.weight".to_owned(),
            pre_ffn_norm: Some("{prefix}layers.{layer}.norm.weight".to_owned()),
            post_ffn_norm: None,
            q_proj: "{prefix}layers.{layer}.mixer.q_proj".to_owned(),
            k_proj: "{prefix}layers.{layer}.mixer.k_proj".to_owned(),
            v_proj: "{prefix}layers.{layer}.mixer.v_proj".to_owned(),
            o_proj: "{prefix}layers.{layer}.mixer.o_proj".to_owned(),
            attn_gate_proj: None,
            q_norm: None,
            k_norm: None,
            gate_proj: "{prefix}layers.{layer}.mixer.up_proj".to_owned(),
            up_proj: "{prefix}layers.{layer}.mixer.up_proj".to_owned(),
            down_proj: "{prefix}layers.{layer}.mixer.down_proj".to_owned(),
            router: Some("{prefix}layers.{layer}.mixer.gate".to_owned()),
            experts: Some("{prefix}layers.{layer}.mixer.experts.{expert}".to_owned()),
            shared_experts: Some("{prefix}layers.{layer}.mixer.shared_experts".to_owned()),
            mamba_mixer: Some("{prefix}layers.{layer}.mixer".to_owned()),
            hc_prefix: None,
            engram: None,
            mtp: None,
        }
    }

    /// Google Gemma 3 (`gemma3` / `gemma3_text`) naming convention (4-norm blocks + QK-norm).
    #[must_use]
    pub fn gemma3() -> Self {
        Self {
            pre_ffn_norm: Some(
                "{prefix}layers.{layer}.pre_feedforward_layernorm.weight".to_owned(),
            ),
            post_ffn_norm: Some(
                "{prefix}layers.{layer}.post_feedforward_layernorm.weight".to_owned(),
            ),
            q_norm: Some("{prefix}layers.{layer}.self_attn.q_norm.weight".to_owned()),
            k_norm: Some("{prefix}layers.{layer}.self_attn.k_norm.weight".to_owned()),
            ..Self::huggingface_standard()
        }
    }

    /// Alibaba Qwen 3 (`qwen3` / `qwen3_moe`) naming convention (QK-norm + optional MoE experts).
    #[must_use]
    pub fn qwen3() -> Self {
        Self {
            q_norm: Some("{prefix}layers.{layer}.self_attn.q_norm.weight".to_owned()),
            k_norm: Some("{prefix}layers.{layer}.self_attn.k_norm.weight".to_owned()),
            router: Some("{prefix}layers.{layer}.mlp.gate".to_owned()),
            experts: Some("{prefix}layers.{layer}.mlp.experts.{expert}".to_owned()),
            ..Self::huggingface_standard()
        }
    }

    /// Tencent `Hy4.1-flash-INT4` (`hy_v4_flash` / `HYV4FlashForConditionalGeneration`) naming
    /// convention matching official `transformers` PR #50903 + `compressed-tensors` checkpoints.
    #[must_use]
    pub fn hy_v4_flash() -> Self {
        Self {
            prefix: "model.".to_owned(),
            embed: "{prefix}embed_tokens".to_owned(),
            final_norm: "{prefix}norm.weight".to_owned(),
            lm_head: "lm_head".to_owned(),
            input_norm: "{prefix}layers.{layer}.input_layernorm.weight".to_owned(),
            post_attn_norm: "{prefix}layers.{layer}.post_self_attn_layernorm.weight".to_owned(),
            pre_ffn_norm: Some("{prefix}layers.{layer}.post_attention_layernorm.weight".to_owned()),
            post_ffn_norm: Some("{prefix}layers.{layer}.post_mlp_layernorm.weight".to_owned()),
            q_proj: "{prefix}layers.{layer}.self_attn.q_a_proj".to_owned(),
            k_proj: "{prefix}layers.{layer}.self_attn.kv_a_proj_with_mqa".to_owned(),
            v_proj: "{prefix}layers.{layer}.self_attn.kv_b_proj".to_owned(),
            o_proj: "{prefix}layers.{layer}.self_attn.o_proj".to_owned(),
            attn_gate_proj: Some("{prefix}layers.{layer}.self_attn.gate_proj".to_owned()),
            q_norm: Some("{prefix}layers.{layer}.self_attn.q_a_layernorm.weight".to_owned()),
            k_norm: Some("{prefix}layers.{layer}.self_attn.kv_a_layernorm.weight".to_owned()),
            gate_proj: "{prefix}layers.{layer}.mlp.gate_proj".to_owned(),
            up_proj: "{prefix}layers.{layer}.mlp.up_proj".to_owned(),
            down_proj: "{prefix}layers.{layer}.mlp.down_proj".to_owned(),
            router: Some("{prefix}layers.{layer}.mlp.gate".to_owned()),
            experts: Some("{prefix}layers.{layer}.mlp.experts".to_owned()),
            shared_experts: Some("{prefix}layers.{layer}.mlp.shared_experts".to_owned()),
            mamba_mixer: None,
            hc_prefix: Some("{prefix}layers.{layer}".to_owned()),
            engram: Some("{prefix}layers.{layer}.engram_layer".to_owned()),
            mtp: Some("{prefix}mtp_layers.{layer}".to_owned()),
        }
    }

    /// Selects the canonical [`WeightNameScheme`] for a parsed [`DecoderArchSpec`].
    #[must_use]
    pub fn for_arch(spec: &DecoderArchSpec) -> Self {
        let mut scheme = match spec.arch_name.as_str() {
            "muse_glimmer" => Self::muse_glimmer(),
            "mistral5" => Self::mistral5(),
            "nemotron_h" => Self::nemotron_h(),
            "hy_v4_flash" | "hy_v4_flash_text" => Self::hy_v4_flash(),
            "gemma3" | "gemma3_text" | "gemma2" => {
                let mut s = Self::gemma3();
                if spec.arch_name == "gemma2" {
                    s.q_norm = None;
                    s.k_norm = None;
                }
                s
            }
            "qwen3" | "qwen3_moe" => {
                let mut s = Self::qwen3();
                if !spec.has_moe() {
                    s.router = None;
                    s.experts = None;
                }
                s
            }
            "mixtral" => Self {
                router: Some("{prefix}layers.{layer}.block_sparse_moe.gate".to_owned()),
                experts: Some(
                    "{prefix}layers.{layer}.block_sparse_moe.experts.{expert}".to_owned(),
                ),
                ..Self::huggingface_standard()
            },
            "deepseek_v2" | "deepseek_v3" => Self {
                router: Some("{prefix}layers.{layer}.mlp.gate".to_owned()),
                experts: Some("{prefix}layers.{layer}.mlp.experts.{expert}".to_owned()),
                ..Self::huggingface_standard()
            },
            "deepseek_v41" | "deepseek_v41_text" => Self::deepseek_v41(),
            _ => Self::huggingface_standard(),
        };

        // Ensure layer-level features present on custom DecoderArchSpecs are reflected.
        if spec.layers.iter().any(|l| l.post_mixer_norm.is_some()) && scheme.pre_ffn_norm.is_none()
        {
            scheme.pre_ffn_norm =
                Some("{prefix}layers.{layer}.pre_feedforward_layernorm.weight".to_owned());
        }
        if spec.layers.iter().any(|l| l.post_ffn_norm.is_some()) && scheme.post_ffn_norm.is_none() {
            scheme.post_ffn_norm =
                Some("{prefix}layers.{layer}.post_feedforward_layernorm.weight".to_owned());
        }
        if spec.layers.iter().any(|l| {
            matches!(
                l.mixer,
                MixerSpec::GqaAttn {
                    output_gate: true,
                    ..
                }
            )
        }) && scheme.attn_gate_proj.is_none()
        {
            scheme.attn_gate_proj = Some("{prefix}layers.{layer}.self_attn.gate_proj".to_owned());
        }
        if spec.layers.iter().any(|l| {
            matches!(
                l.mixer,
                MixerSpec::GqaAttn {
                    qk_norm: QkNormSpec::RmsNorm { .. },
                    ..
                }
            )
        }) {
            if scheme.q_norm.is_none() {
                scheme.q_norm = Some("{prefix}layers.{layer}.self_attn.q_norm.weight".to_owned());
            }
            if scheme.k_norm.is_none() {
                scheme.k_norm = Some("{prefix}layers.{layer}.self_attn.k_norm.weight".to_owned());
            }
        }
        scheme
    }

    /// Overrides the `{prefix}` string (e.g. `"language_model.model."` for multimodal checkpoints).
    #[must_use]
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Resolves `{prefix}` inside a global tensor template.
    #[must_use]
    pub fn resolve_global(&self, template: &str) -> String {
        template.replace("{prefix}", &self.prefix)
    }

    /// Resolves `{prefix}` and `{layer}` inside a per-layer tensor template.
    #[must_use]
    pub fn resolve_layer(&self, template: &str, layer: usize) -> String {
        template
            .replace("{prefix}", &self.prefix)
            .replace("{layer}", &layer.to_string())
    }

    /// Resolves `{prefix}`, `{layer}`, and `{expert}` inside a per-expert tensor template.
    #[must_use]
    pub fn resolve_expert(&self, template: &str, layer: usize, expert: usize) -> String {
        template
            .replace("{prefix}", &self.prefix)
            .replace("{layer}", &layer.to_string())
            .replace("{expert}", &expert.to_string())
    }

    /// Resolved token embedding base name.
    #[must_use]
    pub fn embed_name(&self) -> String {
        self.resolve_global(&self.embed)
    }

    /// Resolved final RMSNorm tensor name.
    #[must_use]
    pub fn final_norm_name(&self) -> String {
        self.resolve_global(&self.final_norm)
    }

    /// Resolved LM head base name.
    #[must_use]
    pub fn lm_head_name(&self) -> String {
        self.resolve_global(&self.lm_head)
    }

    /// Resolved per-layer input norm name.
    #[must_use]
    pub fn input_norm_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.input_norm, layer)
    }

    /// Resolved per-layer post-attention norm name.
    #[must_use]
    pub fn post_attn_norm_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.post_attn_norm, layer)
    }

    /// Resolved optional per-layer pre-FFN norm name.
    #[must_use]
    pub fn pre_ffn_norm_name(&self, layer: usize) -> Option<String> {
        self.pre_ffn_norm
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer post-FFN norm name.
    #[must_use]
    pub fn post_ffn_norm_name(&self, layer: usize) -> Option<String> {
        self.post_ffn_norm
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved per-layer Q projection base name.
    #[must_use]
    pub fn q_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.q_proj, layer)
    }

    /// Resolved per-layer K projection base name.
    #[must_use]
    pub fn k_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.k_proj, layer)
    }

    /// Resolved per-layer V projection base name.
    #[must_use]
    pub fn v_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.v_proj, layer)
    }

    /// Resolved per-layer O projection base name.
    #[must_use]
    pub fn o_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.o_proj, layer)
    }

    /// Resolved optional per-layer attention output gate base name.
    #[must_use]
    pub fn attn_gate_proj_name(&self, layer: usize) -> Option<String> {
        self.attn_gate_proj
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer Q-norm tensor name.
    #[must_use]
    pub fn q_norm_name(&self, layer: usize) -> Option<String> {
        self.q_norm.as_deref().map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer K-norm tensor name.
    #[must_use]
    pub fn k_norm_name(&self, layer: usize) -> Option<String> {
        self.k_norm.as_deref().map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved per-layer SwiGLU gate projection base name.
    #[must_use]
    pub fn gate_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.gate_proj, layer)
    }

    /// Resolved per-layer SwiGLU up projection base name.
    #[must_use]
    pub fn up_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.up_proj, layer)
    }

    /// Resolved per-layer SwiGLU down projection base name.
    #[must_use]
    pub fn down_proj_name(&self, layer: usize) -> String {
        self.resolve_layer(&self.down_proj, layer)
    }

    /// Resolved optional per-layer MoE router base name.
    #[must_use]
    pub fn router_name(&self, layer: usize) -> Option<String> {
        self.router.as_deref().map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer MoE expert prefix.
    #[must_use]
    pub fn expert_prefix(&self, layer: usize, expert: usize) -> Option<String> {
        self.experts
            .as_deref()
            .map(|t| self.resolve_expert(t, layer, expert))
    }

    /// Resolved optional per-layer MoE shared-expert prefix (e.g. `backbone.layers.1.mixer.shared_experts`).
    #[must_use]
    pub fn shared_expert_prefix(&self, layer: usize) -> Option<String> {
        self.shared_experts
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer Mamba-2 mixer prefix (e.g. `backbone.layers.0.mixer`).
    #[must_use]
    pub fn mamba_mixer_prefix(&self, layer: usize) -> Option<String> {
        self.mamba_mixer
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer Mamba-2 input projection base name (`{mixer}.in_proj`).
    #[must_use]
    pub fn mamba_in_proj_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer)
            .map(|m| format!("{m}.in_proj"))
    }

    /// Resolved optional per-layer Mamba-2 output projection base name (`{mixer}.out_proj`).
    #[must_use]
    pub fn mamba_out_proj_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer)
            .map(|m| format!("{m}.out_proj"))
    }

    /// Resolved optional per-layer Mamba-2 depthwise conv1d base name (`{mixer}.conv1d`).
    #[must_use]
    pub fn mamba_conv1d_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer)
            .map(|m| format!("{m}.conv1d"))
    }

    /// Resolved optional per-layer Mamba-2 gated RMSNorm weight name (`{mixer}.norm.weight`).
    #[must_use]
    pub fn mamba_norm_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer)
            .map(|m| format!("{m}.norm.weight"))
    }

    /// Resolved optional per-layer Mamba-2 `dt_bias` tensor name (`{mixer}.dt_bias`).
    #[must_use]
    pub fn mamba_dt_bias_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer)
            .map(|m| format!("{m}.dt_bias"))
    }

    /// Resolved optional per-layer Mamba-2 `A_log` tensor name (`{mixer}.A_log`).
    #[must_use]
    pub fn mamba_a_log_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer).map(|m| format!("{m}.A_log"))
    }

    /// Resolved optional per-layer Mamba-2 skip-connection `D` tensor name (`{mixer}.D`).
    #[must_use]
    pub fn mamba_d_name(&self, layer: usize) -> Option<String> {
        self.mamba_mixer_prefix(layer).map(|m| format!("{m}.D"))
    }

    /// Resolved optional per-layer Hyper-Connections prefix (e.g. `layers.0`).
    #[must_use]
    pub fn hc_layer_prefix(&self, layer: usize) -> Option<String> {
        self.hc_prefix
            .as_deref()
            .map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional per-layer `hc_attn_base` tensor name.
    #[must_use]
    pub fn hc_attn_base_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_attn_base"))
    }

    /// Resolved optional per-layer `hc_attn_fn` tensor name.
    #[must_use]
    pub fn hc_attn_fn_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_attn_fn"))
    }

    /// Resolved optional per-layer `hc_attn_scale` tensor name.
    #[must_use]
    pub fn hc_attn_scale_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_attn_scale"))
    }

    /// Resolved optional per-layer `hc_ffn_base` tensor name.
    #[must_use]
    pub fn hc_ffn_base_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_ffn_base"))
    }

    /// Resolved optional per-layer `hc_ffn_fn` tensor name.
    #[must_use]
    pub fn hc_ffn_fn_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_ffn_fn"))
    }

    /// Resolved optional per-layer `hc_ffn_scale` tensor name.
    #[must_use]
    pub fn hc_ffn_scale_name(&self, layer: usize) -> Option<String> {
        self.hc_layer_prefix(layer)
            .map(|p| format!("{p}.hc_ffn_scale"))
    }

    /// Resolved optional per-layer Engram module prefix (e.g. `layers.1.engram`).
    #[must_use]
    pub fn engram_prefix(&self, layer: usize) -> Option<String> {
        self.engram.as_deref().map(|t| self.resolve_layer(t, layer))
    }

    /// Resolved optional bundled MTP / DSpark layer prefix (e.g. `mtp.0`).
    #[must_use]
    pub fn mtp_prefix(&self, layer: usize) -> Option<String> {
        self.mtp.as_deref().map(|t| self.resolve_layer(t, layer))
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
        assert_eq!(
            spec.speculator,
            SpeculatorSpec::DSpark {
                block_size: 0,
                num_layers: 1,
                markov_rank: 0,
                target_layer_ids: Vec::new(),
                n_routed_experts: 0,
                num_experts_per_tok: 0,
                noise_token_id: 0,
            }
        );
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers Llama 3, Qwen 3, Qwen 3 MoE, Gemma 3, Mistral, Mixtral, DeepSeek, and Muse Glimmer in one suite"
    )]
    fn from_hf_config_str_parses_llama3_qwen3_qwen3_moe_gemma3_mistral_deepseek_and_muse_glimmer() {
        // 1. Llama 3.1 8B
        let llama3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 131072,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap();
        assert_eq!(llama3.arch_name, "llama");
        assert!(llama3.is_dense_gqa());
        assert_eq!(llama3.layers.len(), 32);
        assert_eq!(llama3.final_norm.kind, NormKind::Standard);
        assert!(llama3.layers[0].post_mixer_norm.is_none());
        assert!(matches!(
            llama3.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 32,
                n_kv: 8,
                head_dim: 128,
                window: None,
                pos_enc: PosEncSpec::Rope { theta, .. },
                qk_norm: QkNormSpec::None,
                ..
            } if (theta - 500_000.0).abs() < 1e-3
        ));
        let llama_scheme = WeightNameScheme::for_arch(&llama3);
        assert_eq!(llama_scheme.embed_name(), "model.embed_tokens");
        assert_eq!(
            llama_scheme.q_proj_name(3),
            "model.layers.3.self_attn.q_proj"
        );
        assert!(llama_scheme.q_norm_name(0).is_none());

        // 2. Qwen 3 8B dense (Standard QK-norm)
        let qwen3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0
            }"#,
        )
        .unwrap();
        assert_eq!(qwen3.arch_name, "qwen3");
        assert!(qwen3.is_dense_gqa());
        assert!(matches!(
            qwen3.layers[0].mixer,
            MixerSpec::GqaAttn {
                qk_norm: QkNormSpec::RmsNorm {
                    norm_kind: NormKind::Standard,
                    ..
                },
                ..
            }
        ));
        let q3_scheme = WeightNameScheme::for_arch(&qwen3);
        assert_eq!(
            q3_scheme.q_norm_name(1).as_deref(),
            Some("model.layers.1.self_attn.q_norm.weight")
        );
        assert!(q3_scheme.router_name(0).is_none());

        // 3. Qwen 3 MoE (with mlp_only_layers)
        let qwen3_moe = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "moe_intermediate_size": 768,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "vocab_size": 151936,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "mlp_only_layers": [0],
                "norm_topk_prob": true
            }"#,
        )
        .unwrap();
        assert_eq!(qwen3_moe.arch_name, "qwen3_moe");
        assert!(qwen3_moe.has_moe());
        assert!(!qwen3_moe.is_dense_gqa());
        assert!(matches!(
            qwen3_moe.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 6144
            })
        ));
        assert!(matches!(
            qwen3_moe.layers[1].ffn,
            Some(FfnSpec::Moe {
                num_experts: 128,
                top_k: 8,
                expert_intermediate_size: 768,
                ..
            })
        ));
        let moe_scheme = WeightNameScheme::for_arch(&qwen3_moe);
        assert_eq!(
            moe_scheme.expert_prefix(1, 7).as_deref(),
            Some("model.layers.1.mlp.experts.7")
        );

        // 4. Gemma 3 27B (SWA+Global 5:1 hybrid, OnePlusW, dual RoPE theta, softcap)
        let gemma3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "gemma3",
                "text_config": {
                    "model_type": "gemma3_text",
                    "hidden_size": 5376,
                    "intermediate_size": 21504,
                    "num_hidden_layers": 12,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 16,
                    "head_dim": 128,
                    "vocab_size": 262208,
                    "sliding_window": 1024,
                    "sliding_window_pattern": 6,
                    "rope_theta": 1000000.0,
                    "rope_local_base_freq": 10000.0,
                    "final_logit_softcapping": 30.0,
                    "tie_word_embeddings": true
                }
            }"#,
        )
        .unwrap();
        assert_eq!(gemma3.arch_name, "gemma3");
        assert!(gemma3.is_dense_gqa());
        assert_eq!(gemma3.final_norm.kind, NormKind::OnePlusW);
        assert!(gemma3.embed.scale.is_some());
        assert!(gemma3.lm_head.tied_embeddings);
        assert_eq!(gemma3.lm_head.logit_softcap, Some(30.0));
        // Layers 0..5 SWA (theta=10_000), layer 5 global (theta=1_000_000), layer 11 global.
        assert!(matches!(
            gemma3.layers[0].mixer,
            MixerSpec::GqaAttn {
                window: Some(1024),
                pos_enc: PosEncSpec::Rope { theta, .. },
                qk_norm: QkNormSpec::RmsNorm {
                    norm_kind: NormKind::OnePlusW,
                    ..
                },
                ..
            } if (theta - 10_000.0).abs() < 1e-3
        ));
        assert!(matches!(
            gemma3.layers[5].mixer,
            MixerSpec::GqaAttn {
                window: None,
                pos_enc: PosEncSpec::Rope { theta, .. },
                ..
            } if (theta - 1_000_000.0).abs() < 1e-3
        ));
        let g3_scheme = WeightNameScheme::for_arch(&gemma3);
        assert_eq!(
            g3_scheme.pre_ffn_norm_name(0).as_deref(),
            Some("model.layers.0.pre_feedforward_layernorm.weight")
        );
        assert_eq!(
            g3_scheme.post_ffn_norm_name(0).as_deref(),
            Some("model.layers.0.post_feedforward_layernorm.weight")
        );

        // 5. Mistral Dense (with SWA) & Mixtral MoE
        let mistral_dense = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "mistral",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32768,
                "sliding_window": 4096
            }"#,
        )
        .unwrap();
        assert_eq!(mistral_dense.arch_name, "mistral");
        assert!(mistral_dense.is_dense_gqa());
        assert!(matches!(
            mistral_dense.layers[0].mixer,
            MixerSpec::GqaAttn {
                window: Some(4096),
                ..
            }
        ));

        let mixtral = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "mixtral",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32000,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }"#,
        )
        .unwrap();
        assert_eq!(mixtral.arch_name, "mixtral");
        assert!(mixtral.has_moe());
        assert_eq!(
            WeightNameScheme::for_arch(&mixtral)
                .router_name(2)
                .as_deref(),
            Some("model.layers.2.block_sparse_moe.gate")
        );

        // 6. DeepSeek V3 (dense prefix + routed & shared MoE)
        let deepseek = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "deepseek_v3",
                "hidden_size": 7168,
                "intermediate_size": 18432,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 6,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "vocab_size": 129280,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "first_k_dense_replace": 3,
                "routed_scaling_factor": 2.5
            }"#,
        )
        .unwrap();
        assert_eq!(deepseek.arch_name, "deepseek_v3");
        assert!(matches!(
            deepseek.layers[2].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 18432
            })
        ));
        assert!(matches!(
            deepseek.layers[3].ffn,
            Some(FfnSpec::Moe {
                num_experts: 256,
                top_k: 8,
                shared_experts: 1,
                route_scale,
                ..
            }) if (route_scale - 2.5).abs() < 1e-6
        ));

        // 7. Muse Glimmer via from_hf_config_str + from_hf_config_json file round-trip
        let mg = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        assert_eq!(mg.arch_name, "muse_glimmer");
        assert!(mg.is_dense_gqa());
        assert_eq!(mg.layers.len(), 52);
        let mg_scheme = WeightNameScheme::for_arch(&mg).with_prefix("language_model.model.");
        assert_eq!(
            mg_scheme.attn_gate_proj_name(0).as_deref(),
            Some("language_model.model.layers.0.self_attn.gate_proj")
        );

        let tmp =
            std::env::temp_dir().join(format!("siphon-arch-spec-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let cfg_file = tmp.join("config.json");
        fs::write(&cfg_file, r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let from_dir = DecoderArchSpec::from_hf_config_json(&tmp).unwrap();
        let from_file = DecoderArchSpec::from_hf_config_json(&cfg_file).unwrap();
        assert_eq!(from_dir, mg);
        assert_eq!(from_file, mg);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies full 52-layer Nemotron-Labs-Cascade-3-30B-A3B config.json, WeightNameScheme, and dense `-` layers"
    )]
    fn from_hf_config_str_parses_nemotron_h_cascade_30b_a3b() {
        let nemotron_h_json = r#"{
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "vocab_size": 131072,
            "max_position_embeddings": 262144,
            "layer_norm_epsilon": 1e-5,
            "tie_word_embeddings": false,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEMEME",
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "use_conv_bias": true,
            "chunk_size": 128,
            "time_step_min": 0.001,
            "time_step_max": 0.1,
            "time_step_floor": 0.0001,
            "intermediate_size": 1856,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_shared_experts": 1,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1
        }"#;

        let spec = DecoderArchSpec::from_hf_config_str(nemotron_h_json).unwrap();
        assert_eq!(spec.arch_name, "nemotron_h");
        assert_eq!(spec.arch(), ModelArch::NemotronH);
        assert_eq!(spec.hidden, 2688);
        assert_eq!(spec.vocab, 131_072);
        assert_eq!(spec.max_position_embeddings, 262_144);
        assert_eq!(spec.layers.len(), 52);
        assert!(spec.is_hybrid());
        assert!(spec.has_moe());
        assert!(!spec.is_dense_gqa());
        assert_eq!(spec.final_norm, NormSpec::standard(1e-5));
        assert!(!spec.lm_head.tied_embeddings);

        let n_mamba = spec
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerSpec::Mamba2 { .. }) && l.ffn.is_none())
            .count();
        let n_moe = spec
            .layers
            .iter()
            .filter(|l| {
                matches!(l.mixer, MixerSpec::None) && matches!(l.ffn, Some(FfnSpec::Moe { .. }))
            })
            .count();
        let n_attn = spec
            .layers
            .iter()
            .filter(|l| {
                matches!(
                    l.mixer,
                    MixerSpec::GqaAttn {
                        n_q: 32,
                        n_kv: 2,
                        head_dim: 128,
                        window: None,
                        pos_enc: PosEncSpec::None,
                        qk_norm: QkNormSpec::None,
                        ..
                    }
                ) && l.ffn.is_none()
            })
            .count();
        assert_eq!(n_mamba, 23);
        assert_eq!(n_moe, 23);
        assert_eq!(n_attn, 6);

        // Layer 0 is Mamba-2
        assert!(matches!(
            spec.layers[0].mixer,
            MixerSpec::Mamba2 {
                num_heads: 64,
                head_dim: 64,
                ssm_state_size: 128,
                n_groups: 8,
                conv_kernel: 4,
                use_conv_bias: true,
                norm_group_size: 512,
                chunk_size: 128,
                ..
            }
        ));
        assert_eq!(
            spec.layers[0].pre_mixer_norm,
            Some(NormSpec::standard(1e-5))
        );
        assert!(spec.layers[0].ffn.is_none());

        // Layer 1 is Relu2 + SigmoidBias MoE
        assert_eq!(spec.layers[1].mixer, MixerSpec::None);
        assert_eq!(spec.layers[1].pre_ffn_norm, Some(NormSpec::standard(1e-5)));
        assert!(matches!(
            spec.layers[1].ffn,
            Some(FfnSpec::Moe {
                num_experts: 128,
                top_k: 6,
                expert_intermediate_size: 1856,
                shared_experts: 1,
                shared_intermediate_size: 3712,
                latent_dim: None,
                activation: MoeActivation::Relu2,
                router: RouterKind::SigmoidBias {
                    n_group: 1,
                    topk_group: 1
                },
                route_scale,
                norm_topk_prob: true,
            }) if (route_scale - 2.5).abs() < 1e-6
        ));

        // WeightNameScheme::nemotron_h()
        let scheme = WeightNameScheme::for_arch(&spec);
        assert_eq!(scheme.prefix, "backbone.");
        assert_eq!(scheme.embed_name(), "backbone.embeddings");
        assert_eq!(scheme.final_norm_name(), "backbone.norm_f.weight");
        assert_eq!(scheme.lm_head_name(), "lm_head");
        assert_eq!(scheme.input_norm_name(0), "backbone.layers.0.norm.weight");
        assert_eq!(
            scheme.pre_ffn_norm_name(1).as_deref(),
            Some("backbone.layers.1.norm.weight")
        );
        assert_eq!(scheme.q_proj_name(5), "backbone.layers.5.mixer.q_proj");
        assert_eq!(scheme.k_proj_name(5), "backbone.layers.5.mixer.k_proj");
        assert_eq!(scheme.v_proj_name(5), "backbone.layers.5.mixer.v_proj");
        assert_eq!(scheme.o_proj_name(5), "backbone.layers.5.mixer.o_proj");
        assert_eq!(
            scheme.router_name(1).as_deref(),
            Some("backbone.layers.1.mixer.gate")
        );
        assert_eq!(
            scheme.expert_prefix(1, 42).as_deref(),
            Some("backbone.layers.1.mixer.experts.42")
        );
        assert_eq!(
            scheme.shared_expert_prefix(1).as_deref(),
            Some("backbone.layers.1.mixer.shared_experts")
        );
        assert_eq!(
            scheme.mamba_in_proj_name(0).as_deref(),
            Some("backbone.layers.0.mixer.in_proj")
        );
        assert_eq!(
            scheme.mamba_out_proj_name(0).as_deref(),
            Some("backbone.layers.0.mixer.out_proj")
        );
        assert_eq!(
            scheme.mamba_conv1d_name(0).as_deref(),
            Some("backbone.layers.0.mixer.conv1d")
        );
        assert_eq!(
            scheme.mamba_norm_name(0).as_deref(),
            Some("backbone.layers.0.mixer.norm.weight")
        );
        assert_eq!(
            scheme.mamba_dt_bias_name(0).as_deref(),
            Some("backbone.layers.0.mixer.dt_bias")
        );
        assert_eq!(
            scheme.mamba_a_log_name(0).as_deref(),
            Some("backbone.layers.0.mixer.A_log")
        );
        assert_eq!(
            scheme.mamba_d_name(0).as_deref(),
            Some("backbone.layers.0.mixer.D")
        );

        // Dense `-` layer check
        let dense_nh = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "nemotron_h",
                "hidden_size": 512,
                "vocab_size": 1024,
                "hybrid_override_pattern": "M-*",
                "intermediate_size": 2048,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "mamba_num_heads": 8,
                "mamba_head_dim": 64,
                "ssm_state_size": 64,
                "n_groups": 4
            }"#,
        )
        .unwrap();
        assert_eq!(dense_nh.layers[1].mixer, MixerSpec::None);
        assert_eq!(
            dense_nh.layers[1].ffn,
            Some(FfnSpec::DenseRelu2 {
                intermediate_size: 2048,
                tanh_clamp: None
            })
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies TpShard validation and DecoderArchSpec::shard_for_tp across Llama 3, Qwen 3, Gemma 3, Muse Glimmer, MoE, and error cases"
    )]
    fn shard_for_tp_shards_llama3_qwen3_gemma3_muse_glimmer_and_rejects_invalid_configs() {
        // TpShard validation & helpers
        assert!(!TpShard::NONE.is_sharded());
        TpShard::NONE.validate().unwrap();
        assert_eq!(TpShard::NONE.shard_range(128).unwrap(), (0, 128));
        assert!(
            TpShard {
                rank: 0,
                world_size: 0
            }
            .validate()
            .is_err()
        );
        assert!(
            TpShard {
                rank: 2,
                world_size: 2
            }
            .validate()
            .is_err()
        );
        let tp2_r1 = TpShard {
            rank: 1,
            world_size: 2,
        };
        assert!(tp2_r1.is_sharded());
        assert_eq!(tp2_r1.shard_range(128).unwrap(), (64, 128));
        assert!(tp2_r1.shard_range(127).is_err());

        // 1. Llama 3.1 8B (n_q=32, n_kv=8, inter=14336) at TP=1, TP=4, TP=8
        let llama3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128256
            }"#,
        )
        .unwrap();
        assert_eq!(llama3.shard_for_tp(TpShard::NONE).unwrap(), llama3);
        let llama_tp4 = llama3
            .shard_for_tp(TpShard {
                rank: 2,
                world_size: 4,
            })
            .unwrap();
        assert_eq!(llama_tp4.hidden, 4096);
        assert!(matches!(
            llama_tp4.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 8,
                n_kv: 2,
                head_dim: 128,
                ..
            }
        ));
        assert_eq!(
            llama_tp4.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 3584
            })
        );

        // 2. Qwen 3 dense & Qwen 3 MoE (including shared experts)
        let qwen3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936
            }"#,
        )
        .unwrap();
        let qwen3_tp2 = qwen3
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 2,
            })
            .unwrap();
        assert!(matches!(
            qwen3_tp2.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 16,
                n_kv: 4,
                ..
            }
        ));
        assert_eq!(
            qwen3_tp2.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 6144
            })
        );

        let deepseek_moe = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "deepseek_v3",
                "hidden_size": 2048,
                "intermediate_size": 4096,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 32000,
                "n_routed_experts": 16,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1
            }"#,
        )
        .unwrap();
        let moe_tp4 = deepseek_moe
            .shard_for_tp(TpShard {
                rank: 3,
                world_size: 4,
            })
            .unwrap();
        assert_eq!(
            moe_tp4.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 1024
            })
        );
        assert!(matches!(
            moe_tp4.layers[1].ffn,
            Some(FfnSpec::Moe {
                num_experts: 16,
                top_k: 2,
                expert_intermediate_size: 256,
                shared_experts: 1,
                shared_intermediate_size: 256,
                ..
            })
        ));

        // 3. Gemma 3 (n_q=32, n_kv=16, inter=21504)
        let gemma3 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "gemma3",
                "text_config": {
                    "model_type": "gemma3_text",
                    "hidden_size": 5376,
                    "intermediate_size": 21504,
                    "num_hidden_layers": 6,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 16,
                    "head_dim": 128,
                    "vocab_size": 262208,
                    "sliding_window": 1024,
                    "sliding_window_pattern": 6
                }
            }"#,
        )
        .unwrap();
        let gemma3_tp4 = gemma3
            .shard_for_tp(TpShard {
                rank: 1,
                world_size: 4,
            })
            .unwrap();
        assert!(matches!(
            gemma3_tp4.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 8,
                n_kv: 4,
                window: Some(1024),
                ..
            }
        ));
        assert_eq!(
            gemma3_tp4.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 5376
            })
        );

        // 4. Muse Glimmer (n_q=32, n_kv=2, inter=19968):
        //    - TP=2 shards KV heads (2 -> 1)
        //    - TP=4 replicates KV heads (2 < 4 => stays 2!)
        let mg = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mg_tp2 = mg
            .shard_for_tp(TpShard {
                rank: 1,
                world_size: 2,
            })
            .unwrap();
        assert!(matches!(
            mg_tp2.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 16,
                n_kv: 1,
                ..
            }
        ));
        assert_eq!(
            mg_tp2.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 9984
            })
        );
        let mg_tp4 = mg
            .shard_for_tp(TpShard {
                rank: 3,
                world_size: 4,
            })
            .unwrap();
        assert!(matches!(
            mg_tp4.layers[0].mixer,
            MixerSpec::GqaAttn {
                n_q: 8,
                n_kv: 2,
                ..
            }
        ));
        assert_eq!(
            mg_tp4.layers[0].ffn,
            Some(FfnSpec::DenseSwiGlu {
                intermediate_size: 4992
            })
        );

        // 5. Error cases: indivisible n_q, indivisible n_kv, indivisible intermediate, and Mamba2
        let err_nq = llama3
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 3,
            })
            .unwrap_err();
        assert!(err_nq.to_string().contains("num_q_heads"));

        let odd_kv = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 1536,
                "intermediate_size": 3072,
                "num_hidden_layers": 1,
                "num_attention_heads": 12,
                "num_key_value_heads": 6,
                "vocab_size": 1000
            }"#,
        )
        .unwrap();
        let err_nkv = odd_kv
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 4,
            })
            .unwrap_err();
        assert!(err_nkv.to_string().contains("num_kv_heads"));

        let bad_inter = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 512,
                "intermediate_size": 1000,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "vocab_size": 1000
            }"#,
        )
        .unwrap();
        let err_inter = bad_inter
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 3,
            })
            .unwrap_err();
        assert!(err_inter.to_string().contains("num_q_heads"));
        // Make n_q divisible by 3, intermediate not divisible by 3:
        let bad_inter2 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 768,
                "intermediate_size": 1000,
                "num_hidden_layers": 1,
                "num_attention_heads": 6,
                "num_key_value_heads": 6,
                "vocab_size": 1000
            }"#,
        )
        .unwrap();
        let err_inter2 = bad_inter2
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 3,
            })
            .unwrap_err();
        assert!(err_inter2.to_string().contains("intermediate_size"));

        // Mamba2 rejected cleanly
        let mamba_spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "nemotron_h",
                "hidden_size": 512,
                "vocab_size": 1024,
                "hybrid_override_pattern": "M*",
                "intermediate_size": 2048,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "mamba_num_heads": 8,
                "mamba_head_dim": 64,
                "ssm_state_size": 64,
                "n_groups": 4
            }"#,
        )
        .unwrap();
        let err_mamba = mamba_spec
            .shard_for_tp(TpShard {
                rank: 0,
                world_size: 2,
            })
            .unwrap_err();
        assert!(err_mamba.to_string().contains("Mamba2"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "inlines real DeepSeek-V4.1 and DFly-2 config.json fixtures and verifies all parsed fields and WeightNameScheme keys"
    )]
    fn from_hf_config_str_parses_deepseek_v41_and_dfly2_draft() {
        // Inlined fixture matching DeepSeek-V4.1-Flash `config.json`
        let ds41_json = r#"{
          "architectures": ["DeepseekV41ForCausalLM"],
          "bos_token_id": 0,
          "dtype": "bfloat16",
          "eos_token_id": 1,
          "image_token_id": 129264,
          "model_type": "deepseek_v41",
          "pad_token_id": 2,
          "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "candidate_block_size": 8,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "compress_ratios": [
              0, 0,
              2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              0, 0, 0
            ],
            "compress_rope_theta": 160000,
            "dspark_block_size": 5,
            "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128,
            "dspark_noise_token_id": 128799,
            "dspark_num_experts_per_tok": 3,
            "dspark_target_layer_ids": [37, 38, 39],
            "engram_compressed_vocab_size": 99092,
            "engram_head_dim": 256,
            "engram_layer_ids": [1, 14],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 8,
            "engram_num_embeddings": [384006168, 384016682],
            "engram_pad_token_id": 2,
            "engram_vocab_size": 16000000,
            "hc_eps": 1e-06,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "head_dim": 512,
            "hidden_act": "silu",
            "hidden_size": 5120,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_topk": 512,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "max_position_embeddings": 1048576,
            "model_type": "deepseek_v41_text",
            "moe_intermediate_size": 2304,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "norm_topk_prob": true,
            "num_attention_heads": 64,
            "num_experts_per_tok": 6,
            "num_hidden_layers": 40,
            "num_key_value_heads": 1,
            "num_nextn_predict_layers": 3,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "q_lora_rank": 1280,
            "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-20,
            "rope_scaling": {
              "beta_fast": 32,
              "beta_slow": 1,
              "factor": 16,
              "original_max_position_embeddings": 65536,
              "rope_type": "yarn"
            },
            "rope_theta": 10000,
            "routed_scaling_factor": 1.5,
            "scoring_func": "sqrtsoftplus",
            "sliding_window": 128,
            "swiglu_limit": 10.0,
            "tie_word_embeddings": false,
            "topk_method": "noaux_tc",
            "use_cache": true,
            "vocab_size": 129280
          }
        }"#;

        let spec = DecoderArchSpec::from_hf_config_str(ds41_json).unwrap();
        assert_eq!(spec.arch_name, "deepseek_v41");
        assert_eq!(spec.arch(), ModelArch::DeepSeek);
        assert_eq!(spec.hidden, 5120);
        assert_eq!(spec.vocab, 129_280);
        assert_eq!(spec.max_position_embeddings, 1_048_576);
        assert_eq!(spec.residual_streams, 4);
        assert_eq!(spec.layers.len(), 40);
        assert_eq!(spec.embed.per_layer_embed_layers, vec![1, 14]);
        assert!(spec.is_hybrid());
        assert!(spec.has_moe());
        assert!(!spec.lm_head.tied_embeddings);
        assert_eq!(spec.final_norm, NormSpec::standard(1e-20));

        // Layers 0 and 1 are pure SWA (compress_ratio == 0)
        for l in [0, 1] {
            assert!(matches!(
                spec.layers[l].mixer,
                MixerSpec::GqaAttn {
                    n_q: 64,
                    n_kv: 1,
                    head_dim: 512,
                    window: Some(128),
                    pos_enc: PosEncSpec::Rope { theta, partial_rotary_factor },
                    kv_enc: KvCacheEncSpec::Fp8E4m3,
                    ..
                } if (theta - 10_000.0).abs() < 1e-6 && (partial_rotary_factor - 0.125).abs() < 1e-9
            ));
        }

        // Layers 2..40 are DSA sparse attention, with indexers on [2, 8, 14, 20, 24, 28, 32, 36]
        let expected_indexers = [2usize, 8, 14, 20, 24, 28, 32, 36];
        for (l, layer) in spec.layers.iter().enumerate().skip(2) {
            let want_idx = expected_indexers.contains(&l);
            assert!(matches!(
                layer.mixer,
                MixerSpec::SparseAttn {
                    kind: SparseAttnKind::Dsa,
                    n_q: 64,
                    n_kv: 1,
                    head_dim: 512,
                    pos_enc: PosEncSpec::Rope { theta, partial_rotary_factor },
                    kv_enc: KvCacheEncSpec::Nvfp4,
                    top_k: 512,
                    indexer_heads: 32,
                    indexer_head_dim: 128,
                    has_indexer,
                    ..
                } if has_indexer == want_idx
                    && (theta - 160_000.0).abs() < 1e-6
                    && (partial_rotary_factor - 0.125).abs() < 1e-9
            ));
        }

        // All layers have ClippedSwiGlu { limit: 10.0 } + SqrtSoftplusBias MoE
        assert!(matches!(
            spec.layers[0].ffn,
            Some(FfnSpec::Moe {
                num_experts: 384,
                top_k: 6,
                expert_intermediate_size: 2304,
                shared_experts: 1,
                shared_intermediate_size: 2304,
                latent_dim: None,
                activation: MoeActivation::ClippedSwiGlu { limit },
                router: RouterKind::SqrtSoftplusBias,
                route_scale,
                norm_topk_prob: true,
            }) if (limit - 10.0).abs() < 1e-6 && (route_scale - 1.5).abs() < 1e-6
        ));

        // DSpark speculator metadata
        assert_eq!(
            spec.speculator,
            SpeculatorSpec::DSpark {
                block_size: 5,
                num_layers: 3,
                markov_rank: 256,
                target_layer_ids: vec![37, 38, 39],
                n_routed_experts: 128,
                num_experts_per_tok: 3,
                noise_token_id: 128_799,
            }
        );

        // WeightNameScheme::for_arch("deepseek_v41") exact checkpoint keys
        let scheme = WeightNameScheme::for_arch(&spec);
        assert_eq!(scheme.prefix, "");
        assert_eq!(scheme.embed_name(), "embed");
        assert_eq!(scheme.lm_head_name(), "head");
        assert_eq!(scheme.final_norm_name(), "norm.weight");
        assert_eq!(scheme.input_norm_name(0), "layers.0.attn_norm.weight");
        assert_eq!(scheme.post_attn_norm_name(0), "layers.0.ffn_norm.weight");
        assert_eq!(scheme.q_proj_name(2), "layers.2.attn.wq_a");
        assert_eq!(scheme.k_proj_name(2), "layers.2.attn.wkv");
        assert_eq!(scheme.o_proj_name(2), "layers.2.attn.wo_b");
        assert_eq!(
            scheme.q_norm_name(2).as_deref(),
            Some("layers.2.attn.q_norm.weight")
        );
        assert_eq!(
            scheme.k_norm_name(2).as_deref(),
            Some("layers.2.attn.kv_norm.weight")
        );
        assert_eq!(scheme.router_name(0).as_deref(), Some("layers.0.ffn.gate"));
        assert_eq!(
            scheme.expert_prefix(0, 7).as_deref(),
            Some("layers.0.ffn.experts.7")
        );
        assert_eq!(
            scheme.shared_expert_prefix(0).as_deref(),
            Some("layers.0.ffn.shared_experts")
        );
        assert_eq!(
            scheme.hc_attn_base_name(3).as_deref(),
            Some("layers.3.hc_attn_base")
        );
        assert_eq!(
            scheme.hc_attn_fn_name(3).as_deref(),
            Some("layers.3.hc_attn_fn")
        );
        assert_eq!(
            scheme.hc_attn_scale_name(3).as_deref(),
            Some("layers.3.hc_attn_scale")
        );
        assert_eq!(
            scheme.hc_ffn_base_name(3).as_deref(),
            Some("layers.3.hc_ffn_base")
        );
        assert_eq!(
            scheme.hc_ffn_fn_name(3).as_deref(),
            Some("layers.3.hc_ffn_fn")
        );
        assert_eq!(
            scheme.hc_ffn_scale_name(3).as_deref(),
            Some("layers.3.hc_ffn_scale")
        );
        assert_eq!(scheme.engram_prefix(1).as_deref(), Some("layers.1.engram"));
        assert_eq!(
            scheme.engram_prefix(14).as_deref(),
            Some("layers.14.engram")
        );
        assert_eq!(scheme.mtp_prefix(0).as_deref(), Some("mtp.0"));

        // Inlined fixture matching DFly-2 draft model `dfly2/config.json`
        let dfly2_json = r#"{
          "architectures": ["DFlyDeepseekV41DraftModel"],
          "model_type": "deepseek_v41",
          "dtype": "bfloat16",
          "bos_token_id": 0,
          "eos_token_id": 1,
          "pad_token_id": 2,
          "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "tie_word_embeddings": false,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "compress_ratios": [
              0, 0,
              2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
              1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              0, 0, 0
            ],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "hc_mult": 4,
            "engram_layer_ids": [1, 14],
            "num_nextn_predict_layers": 3
          },
          "dfly_config": {
            "block_size": 6,
            "causal_block": false,
            "target_kv_layers": [28, 32, 36],
            "target_index_layers": [28, 32, 36],
            "index_topk": 512,
            "mask_token_id": 128799,
            "dense_dtype": "bfloat16"
          }
        }"#;

        let dfly_spec = DecoderArchSpec::from_hf_config_str(dfly2_json).unwrap();
        assert_eq!(dfly_spec.arch_name, "deepseek_v41");
        assert_eq!(dfly_spec.residual_streams, 4);
        assert_eq!(dfly_spec.layers.len(), 40);
        assert_eq!(
            dfly_spec.speculator,
            SpeculatorSpec::DFly2 {
                block_size: 6,
                num_layers: 3,
                target_kv_layers: vec![28, 32, 36],
                target_index_layers: vec![28, 32, 36],
                index_topk: 512,
                mask_token_id: 128_799,
            }
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies MLA, SparseAttn/NSA, mHC ResidualSpec, EngramSpec, and legacy JSON roundtrips"
    )]
    fn decoder_arch_spec_mla_nsa_mhc_engram_serde_roundtrip() {
        // 1. DeepSeek-V3 / R1 MLA parsing + JSON serde round-trip
        let mla_json = r#"{
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "vocab_size": 129280,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "first_k_dense_replace": 2,
            "rope_theta": 10000.0
        }"#;
        let mla_spec = DecoderArchSpec::from_hf_config_str(mla_json).unwrap();
        assert_eq!(mla_spec.residual, ResidualSpec::Standard);
        assert_eq!(mla_spec.residual_streams(), 1);
        assert!(matches!(
            mla_spec.layers[0].mixer,
            MixerSpec::Mla {
                n_q: 128,
                q_lora_rank: Some(1536),
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                ..
            }
        ));
        let ser_mla = serde_json::to_string(&mla_spec).unwrap();
        let de_mla: DecoderArchSpec = serde_json::from_str(&ser_mla).unwrap();
        assert_eq!(de_mla, mla_spec);

        // 2. DeepSeek-V4.1 SparseAttn (q_lora_rank, sliding_window, compress_ratio, interleaved_rope)
        //    + mHC ResidualSpec + EngramSpec serde round-trip
        let ds41_json = r#"{
            "model_type": "deepseek_v41",
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 4,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "q_lora_rank": 1280,
            "qk_rope_head_dim": 64,
            "sliding_window": 128,
            "interleaved_rope": true,
            "compress_ratios": [0, 0, 2, 1],
            "kv_source_layer_ids": [2],
            "index_source_layer_ids": [2],
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "engram_layer_ids": [1, 3],
            "engram_vocab_size": 257,
            "engram_max_ngram_size": 4,
            "engram_n_heads": 4,
            "engram_head_dim": 64,
            "engram_kernel_size": 4,
            "vocab_size": 129280
        }"#;
        let ds41_spec = DecoderArchSpec::from_hf_config_str(ds41_json).unwrap();
        assert_eq!(
            ds41_spec.residual,
            ResidualSpec::Mhc {
                streams: 4,
                sinkhorn_iters: 20,
            }
        );
        assert_eq!(ds41_spec.residual_streams(), 4);
        assert!(matches!(
            ds41_spec.layers[2].mixer,
            MixerSpec::SparseAttn {
                q_lora_rank: Some(1280),
                sliding_window: Some(128),
                compress_ratio: 2,
                interleaved_rope: true,
                ..
            }
        ));
        let eng = ds41_spec
            .embed
            .engram
            .as_ref()
            .expect("engram spec populated");
        assert_eq!(eng.layer_ids, vec![1, 3]);
        assert_eq!(eng.vocab_size, 257);
        assert_eq!(eng.max_ngram_size, 4);
        assert_eq!(eng.n_heads, 4);
        assert_eq!(eng.head_dim, 64);
        assert_eq!(eng.kernel_size, 4);

        let ser_ds = serde_json::to_string(&ds41_spec).unwrap();
        let de_ds: DecoderArchSpec = serde_json::from_str(&ser_ds).unwrap();
        assert_eq!(de_ds, ds41_spec);

        // 3. Backwards-compatible legacy JSON without `residual` / `engram` / new SparseAttn fields
        let mut legacy_val: Value = serde_json::from_str(&ser_ds).unwrap();
        legacy_val.as_object_mut().unwrap().remove("residual");
        legacy_val["embed"]
            .as_object_mut()
            .unwrap()
            .remove("engram");
        for key in [
            "q_lora_rank",
            "sliding_window",
            "compress_ratio",
            "interleaved_rope",
        ] {
            legacy_val["layers"][2]["mixer"]
                .as_object_mut()
                .unwrap()
                .remove(key);
        }
        let legacy: DecoderArchSpec = serde_json::from_value(legacy_val).unwrap();
        assert_eq!(legacy.residual, ResidualSpec::Standard);
        assert_eq!(legacy.residual_streams(), 4);
        assert!(legacy.embed.engram.is_none());
        assert!(matches!(
            legacy.layers[2].mixer,
            MixerSpec::SparseAttn {
                q_lora_rank: None,
                sliding_window: None,
                compress_ratio: 0,
                interleaved_rope: false,
                ..
            }
        ));
    }

    #[test]
    fn parses_rope_scaling_variants_and_computes_inv_freqs() {
        let llama32 = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 3072,
                "intermediate_size": 8192,
                "num_hidden_layers": 2,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 32.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192
                }
            }"#,
        )
        .expect("parse Llama 3.2 rope_scaling");
        let MixerSpec::GqaAttn {
            pos_enc:
                PosEncSpec::ScaledRope {
                    theta,
                    partial_rotary_factor,
                    scaling,
                },
            ..
        } = &llama32.layers[0].mixer
        else {
            panic!("expected ScaledRope for Llama 3.2");
        };
        assert!((*theta - 500_000.0).abs() < 1e-6);
        assert!((*partial_rotary_factor - 1.0).abs() < 1e-6);
        // High-frequency pair (i = 0, wavelength = 2*pi << 8192/4) is unscaled.
        let f0 = scaling.inv_freq_for_pair(0, 128, 500_000.0);
        assert!((f0 - 1.0).abs() < 1e-9);
        // Low-frequency pair (i = 63, wavelength >> 8192) is divided by factor=32.
        let base_last = 500_000.0_f64.powf(-(126.0 / 128.0));
        let f_last = scaling.inv_freq_for_pair(63, 128, 500_000.0);
        assert!((f_last - base_last / 32.0).abs() < 1e-12);

        // `rope_type: "default"` stays ordinary `PosEncSpec::Rope`.
        let default_rope = DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1024,
                "rope_scaling": {"rope_type": "default"}
            }"#,
        )
        .expect("parse default rope_scaling");
        assert!(matches!(
            default_rope.layers[0].mixer,
            MixerSpec::GqaAttn {
                pos_enc: PosEncSpec::Rope { .. },
                ..
            }
        ));

        // Linear scaling divides every frequency by `factor`.
        let linear = RopeScalingSpec::Linear { factor: 4.0 };
        assert!((linear.inv_freq_for_pair(0, 64, 10_000.0) - 0.25).abs() < 1e-12);
    }
}
