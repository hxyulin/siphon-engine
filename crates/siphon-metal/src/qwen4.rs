//! Native Apple Silicon Metal runner for Hybrid Qwen architectures in `FP16` and `Q4G64` (`4.5 bpw`):
//! - **Qwen 4 35B-A3B MoE** (40 layers: 30 GDN linear attention + 10 QSA full attention +
//!   256-expert top-8 routed MoE + gated shared expert)
//! - **Qwen 27B Dense Hybrid (`Qwen3.5/3.8-27B`)** (64 layers: 48 GDN linear attention with 3:1
//!   V:K ratio + 16 Gated GQA-6 full attention + dense SwiGLU `I=17408`)
//!
//! Encodes an entire decode step (`embed -> [GDN + FullAttn] with MoE or Dense SwiGLU ->
//! final_norm -> lm_head -> argmax`) into a single `MTLCommandBuffer` +
//! `MTLComputeCommandEncoder` over Apple Silicon unified memory.

#[cfg(target_os = "macos")]
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use siphon::{Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList};

use crate::loader::MetalWeightFormat;

/// Options controlling unified-memory allocation and weight precision for [`MetalQwen4Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4MetalLoadOptions {
    /// Maximum context length for the FullAttention FP16 KV cache (`>= 1`).
    pub capacity: usize,
    /// Weight storage precision for projections and MoE experts (`Fp16` or `Q4G64`).
    pub weight_format: MetalWeightFormat,
}

impl Default for Qwen4MetalLoadOptions {
    fn default() -> Self {
        Self {
            capacity: 8704,
            weight_format: MetalWeightFormat::Q4G64,
        }
    }
}

/// Memory footprint and per-token traffic summary for a loaded [`MetalQwen4Model`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4MetalSummary {
    /// Total decoder layers (`40` for Qwen 4 35B-A3B).
    pub num_layers: usize,
    /// Number of Gated DeltaNet linear-attention layers (`30`).
    pub num_gdn_layers: usize,
    /// Number of QSA full-attention layers (`10`).
    pub num_full_layers: usize,
    /// Active weight storage precision (`Fp16` or `Q4G64`).
    pub format: MetalWeightFormat,
    /// Total unified-memory bytes allocated for model weights (all 256 experts + dense + embed + lm_head).
    pub weight_bytes: usize,
    /// Unified-memory bytes allocated for the FullAttention FP16 KV cache.
    pub kv_cache_bytes: usize,
    /// Unified-memory bytes allocated for GDN FP16 recurrent states + F32 conv1d states.
    pub gdn_state_bytes: usize,
    /// Total unified-memory footprint (`weights + kv_cache + gdn_state + scratch`).
    pub total_gpu_bytes: usize,
    /// Active weight bytes read per single-token decode step (only active top-k experts + dense + lm_head).
    pub active_weight_bytes_per_tok: usize,
    /// GDN recurrent + conv state bytes read + written per decode token.
    pub gdn_state_rw_bytes_per_tok: usize,
    /// FullAttention FP16 K+V bytes read per cached context token across all full-attention layers.
    pub kv_bytes_per_ctx_tok: usize,
}

/// Per-stage GPU timing breakdown for a Qwen 4 decode step on Apple Silicon Metal.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Qwen4StageTimings {
    /// End-to-end single-command-buffer GPU latency (seconds).
    pub e2e_single_cb_secs: f64,
    /// Embedding lookup + all `1 + weight` RMSNorms (seconds).
    pub embed_and_norm_secs: f64,
    /// All Gated DeltaNet linear-attention layers (`in_proj_*`, `conv1d_silu`, `gdn_step_f16`, `out_proj`).
    pub gdn_secs: f64,
    /// All FullAttention layers (`q/k/v_proj`, `rope_kv_write`, GQA / Split-KV, sigmoid gate, `o_proj`).
    pub full_attn_secs: f64,
    /// All MoE router projections + softmax top-k selection.
    pub router_secs: f64,
    /// All active top-k routed MoE expert FFNs (`gate_up_swiglu` + `down_combine`).
    pub routed_moe_secs: f64,
    /// All shared expert FFNs (`shared_gate_dot` + `gate_up_swiglu` + gated `down`).
    pub shared_expert_secs: f64,
    /// All dense SwiGLU FFN layers (`gate_up_silu` + `down_proj`, `0.0` for MoE models).
    pub dense_ffn_secs: f64,
    /// Language-model head projection + GPU argmax.
    pub lm_head_secs: f64,
}

impl Qwen4StageTimings {
    /// Sum of individual isolated GPU stage timings (seconds).
    #[must_use]
    pub fn stage_sum_secs(&self) -> f64 {
        self.embed_and_norm_secs
            + self.gdn_secs
            + self.full_attn_secs
            + self.router_secs
            + self.routed_moe_secs
            + self.shared_expert_secs
            + self.dense_ffn_secs
            + self.lm_head_secs
    }
}

/// Returns the canonical 40-layer Qwen 4 35B-A3B [`Qwen4Config`] (`30` GDN + `10` FullAttn in a
/// 3:1 hybrid ratio, `hidden_size=2048`, `256` experts `top-8`, `moe_intermediate_size=512`,
/// `shared_expert_intermediate_size=512`, `vocab_size=248320`).
#[must_use]
pub fn qwen4_35b_a3b_config() -> Qwen4Config {
    let mut layer_types = Vec::with_capacity(40);
    for i in 0..40 {
        if (i + 1) % 4 == 0 {
            layer_types.push(Qwen4LayerType::FullAttention);
        } else {
            layer_types.push(Qwen4LayerType::LinearAttention);
        }
    }
    Qwen4Config {
        hidden_size: 2048,
        num_hidden_layers: 40,
        vocab_size: 248_320,
        eos_token_id: TokenIdOrList::Single(248_044),
        bos_token_id: Some(248_044),
        layer_types,
        hc_count: 4,
        hc_lowrank: 256,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 1_048_576,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        indexer_n_heads: 4,
        indexer_kv_heads: 1,
        indexer_head_dim: 128,
        indexer_compress_ratio: 4,
        indexer_budget: 2048,
        partial_rotary_factor: 0.25,
        rope_parameters: Qwen4RopeParameters {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
        },
        linear_conv_kernel_dim: 4,
        linear_num_key_heads: 16,
        linear_key_head_dim: 128,
        linear_num_value_heads: 32,
        linear_value_head_dim: 128,
        output_gate_type: Some("silu".to_owned()),
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        shared_expert_intermediate_size: 512,
        norm_topk_prob: true,
        ple_layer_ids: vec![2],
        ple_embed_dim: Some(2048),
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 8,
        ngram_vocab_size_base: 10_000_000,
        split_ngram_parts: 128,
        make_ngram_vocab_size_divisible_by: 512,
        seed: 1234,
        mtp_num_hidden_layers: 1,
    }
}

/// Hyperparameters for **Qwen 27B Dense Hybrid** (`Qwen3.5/3.8-27B`: 64 layers = 48 GDN
/// linear-attention + 16 Gated GQA-6 full-attention + dense SwiGLU `I=17408`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen27bConfig {
    /// Decoder hidden width (`5120`).
    pub hidden_size: usize,
    /// Dense SwiGLU intermediate width (`17408`).
    pub intermediate_size: usize,
    /// Total decoder layers (`64`: 48 GDN + 16 FullAttn).
    pub num_hidden_layers: usize,
    /// Every N-th layer (1-indexed) uses Gated GQA full attention (`4` -> 3:1 GDN:FullAttn).
    pub full_attention_interval: usize,
    /// Vocabulary size (`248320`).
    pub vocab_size: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Full-attention query head count (`24`).
    pub num_attention_heads: usize,
    /// Full-attention KV head count (`4`, GQA ratio = `6`).
    pub num_key_value_heads: usize,
    /// Full-attention head dimension (`256`).
    pub head_dim: usize,
    /// Partial rotary factor (`0.25` -> `rot_dim = 64`).
    pub partial_rotary_factor: f64,
    /// RoPE base frequency (`10_000_000.0`).
    pub rope_theta: f64,
    /// GDN causal depthwise conv1d kernel size (`4`).
    pub linear_conv_kernel_dim: usize,
    /// GDN key/query head count (`16`).
    pub linear_num_key_heads: usize,
    /// GDN value head count (`48`, 3:1 V:K ratio).
    pub linear_num_value_heads: usize,
    /// GDN key head dimension (`128`).
    pub linear_key_head_dim: usize,
    /// GDN value head dimension (`128`).
    pub linear_value_head_dim: usize,
    /// GDN output gate activation (`"silu"` or `"sigmoid"`).
    pub output_gate_type: String,
}

impl Default for Qwen27bConfig {
    fn default() -> Self {
        Self {
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_hidden_layers: 64,
            full_attention_interval: 4,
            vocab_size: 248_320,
            rms_norm_eps: 1e-6,
            num_attention_heads: 24,
            num_key_value_heads: 4,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 16,
            linear_num_value_heads: 48,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            output_gate_type: "silu".to_owned(),
        }
    }
}

impl Qwen27bConfig {
    /// Converts this dense-hybrid configuration into a [`Qwen4Config`] (`num_experts == 0`,
    /// `moe_intermediate_size == intermediate_size`) accepted directly by [`MetalQwen4Model`].
    #[must_use]
    pub fn to_qwen4_config(&self) -> Qwen4Config {
        let interval = self.full_attention_interval.max(1);
        let mut layer_types = Vec::with_capacity(self.num_hidden_layers);
        for i in 0..self.num_hidden_layers {
            if (i + 1) % interval == 0 {
                layer_types.push(Qwen4LayerType::FullAttention);
            } else {
                layer_types.push(Qwen4LayerType::LinearAttention);
            }
        }
        Qwen4Config {
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            vocab_size: self.vocab_size,
            eos_token_id: TokenIdOrList::Single(248_044),
            bos_token_id: Some(248_044),
            layer_types,
            hc_count: 4,
            hc_lowrank: 256,
            rms_norm_eps: self.rms_norm_eps,
            max_position_embeddings: 262_144,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_budget: 2048,
            partial_rotary_factor: self.partial_rotary_factor,
            rope_parameters: Qwen4RopeParameters {
                rope_theta: self.rope_theta,
                partial_rotary_factor: self.partial_rotary_factor,
                mrope_section: [11, 11, 10],
                mrope_interleaved: true,
            },
            linear_conv_kernel_dim: self.linear_conv_kernel_dim,
            linear_num_key_heads: self.linear_num_key_heads,
            linear_key_head_dim: self.linear_key_head_dim,
            linear_num_value_heads: self.linear_num_value_heads,
            linear_value_head_dim: self.linear_value_head_dim,
            output_gate_type: Some(self.output_gate_type.clone()),
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: self.intermediate_size,
            shared_expert_intermediate_size: 0,
            norm_topk_prob: true,
            ple_layer_ids: vec![],
            ple_embed_dim: None,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 10_000_000,
            split_ngram_parts: 128,
            make_ngram_vocab_size_divisible_by: 512,
            seed: 1234,
            mtp_num_hidden_layers: 0,
        }
    }
}

/// Returns the canonical 64-layer **Qwen 27B Dense Hybrid** [`Qwen4Config`] (`48` GDN linear
/// attention with `16K / 48V` + `16` Gated GQA-6 full attention `24Q / 4KV, head_dim=256` +
/// dense SwiGLU `intermediate_size=17408`, `hidden_size=5120`, `vocab_size=248320`).
#[must_use]
pub fn qwen27b_config() -> Qwen4Config {
    Qwen27bConfig::default().to_qwen4_config()
}

/// Returns `true` when `cfg` uses dense SwiGLU FFN layers (`num_experts == 0`) rather than MoE.
#[must_use]
pub const fn is_dense_hybrid(cfg: &Qwen4Config) -> bool {
    cfg.num_experts == 0
}

/// Returns the dense SwiGLU intermediate width for a dense-hybrid [`Qwen4Config`].
#[must_use]
pub const fn dense_intermediate_size(cfg: &Qwen4Config) -> usize {
    if cfg.moe_intermediate_size > 0 {
        cfg.moe_intermediate_size
    } else {
        cfg.shared_expert_intermediate_size
    }
}

// =============================================================================
// Pure-Rust F32 Qwen4 Model & Reference Forward Pass (for exact parity testing)
// =============================================================================

/// Pure-`f32` Gated DeltaNet weights for one linear-attention layer.
#[derive(Debug, Clone)]
pub struct Qwen4F32GdnWeights {
    /// `[conv_dim, hidden]`.
    pub in_proj_qkv: Vec<f32>,
    /// `[value_dim, hidden]`.
    pub in_proj_z: Vec<f32>,
    /// `[num_v_heads, hidden]`.
    pub in_proj_a: Vec<f32>,
    /// `[num_v_heads, hidden]`.
    pub in_proj_b: Vec<f32>,
    /// `[conv_dim, 4]`.
    pub conv1d: Vec<f32>,
    /// `[num_v_heads]`.
    pub a_log: Vec<f32>,
    /// `[num_v_heads]`.
    pub dt_bias: Vec<f32>,
    /// `[head_v_dim]` (direct weight, NOT `1 + w`).
    pub norm: Vec<f32>,
    /// `[hidden, value_dim]`.
    pub out_proj: Vec<f32>,
}

/// Pure-`f32` QSA full-attention weights for one full-attention layer.
#[derive(Debug, Clone)]
pub struct Qwen4F32FullAttnWeights {
    /// `[num_q_heads * head_dim * 2, hidden]` (interleaved per-head `[q, gate]`).
    pub q_proj: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden]`.
    pub k_proj: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden]`.
    pub v_proj: Vec<f32>,
    /// `[hidden, num_q_heads * head_dim]`.
    pub o_proj: Vec<f32>,
    /// `[head_dim]` (`1 + weight` RMSNorm).
    pub q_norm: Vec<f32>,
    /// `[head_dim]` (`1 + weight` RMSNorm).
    pub k_norm: Vec<f32>,
}

/// Attention block weights for one Qwen 4 layer in `f32`.
#[derive(Debug, Clone)]
pub enum Qwen4F32AttnWeights {
    /// Gated DeltaNet linear attention.
    Linear(Qwen4F32GdnWeights),
    /// QSA full attention.
    Full(Qwen4F32FullAttnWeights),
}

/// Pure-`f32` MoE block weights (256-expert routed MoE + gated shared expert).
#[derive(Debug, Clone)]
pub struct Qwen4F32MoeWeights {
    /// `[num_experts, hidden]`.
    pub router: Vec<f32>,
    /// `[num_experts, moe_inter, hidden]`.
    pub expert_gate: Vec<f32>,
    /// `[num_experts, moe_inter, hidden]`.
    pub expert_up: Vec<f32>,
    /// `[num_experts, hidden, moe_inter]`.
    pub expert_down: Vec<f32>,
    /// `[shared_inter, hidden]`.
    pub shared_gate: Vec<f32>,
    /// `[shared_inter, hidden]`.
    pub shared_up: Vec<f32>,
    /// `[hidden, shared_inter]`.
    pub shared_down: Vec<f32>,
    /// `[1, hidden]`.
    pub shared_expert_gate: Vec<f32>,
}

/// Pure-`f32` dense SwiGLU FFN block weights (used by Qwen 27B Dense Hybrid, `num_experts == 0`).
#[derive(Debug, Clone)]
pub struct Qwen4F32DenseFfnWeights {
    /// `[intermediate_size, hidden]`.
    pub gate: Vec<f32>,
    /// `[intermediate_size, hidden]`.
    pub up: Vec<f32>,
    /// `[hidden, intermediate_size]`.
    pub down: Vec<f32>,
}

/// FFN block weights for one hybrid Qwen layer in `f32` (either Routed+Shared MoE or Dense SwiGLU).
#[derive(Debug, Clone)]
pub enum Qwen4F32FfnWeights {
    /// Routed + gated shared MoE block (Qwen 4 35B-A3B).
    Moe(Qwen4F32MoeWeights),
    /// Dense SwiGLU FFN block (Qwen 27B Dense Hybrid).
    Dense(Qwen4F32DenseFfnWeights),
}

/// Pure-`f32` weights for one hybrid Qwen decoder layer.
#[derive(Debug, Clone)]
pub struct Qwen4F32LayerWeights {
    /// `[hidden]` (`1 + weight` RMSNorm).
    pub input_norm: Vec<f32>,
    /// Attention block (GDN or FullAttn).
    pub attn: Qwen4F32AttnWeights,
    /// `[hidden]` (`1 + weight` RMSNorm).
    pub post_attn_norm: Vec<f32>,
    /// Feed-forward block (MoE or Dense SwiGLU).
    pub ffn: Qwen4F32FfnWeights,
}

/// Full pure-`f32` weight set for a Qwen 4 model (used for exact CPU-vs-Metal parity tests).
#[derive(Debug, Clone)]
pub struct Qwen4F32Weights {
    /// `[vocab_size, hidden]`.
    pub embed_tokens: Vec<f32>,
    /// Per-layer weights (`len == config.num_hidden_layers`).
    pub layers: Vec<Qwen4F32LayerWeights>,
    /// `[hidden]` (`1 + weight` RMSNorm).
    pub final_norm: Vec<f32>,
    /// `[vocab_size, hidden]`.
    pub lm_head: Vec<f32>,
}

fn det_weight(seed: u64, idx: usize, scale: f32) -> f32 {
    let mut x = seed
        .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
    unit * scale
}

fn make_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len).map(|i| det_weight(seed, i, scale)).collect()
}

impl Qwen4F32Weights {
    /// Generates deterministic, well-conditioned synthetic `f32` weights for any [`Qwen4Config`].
    #[must_use]
    pub fn new_synthetic(cfg: &Qwen4Config, seed: u64) -> Self {
        let h = cfg.hidden_size;
        let inv_h = (h as f32).sqrt().recip();
        let embed_tokens = make_vec(cfg.vocab_size * h, seed ^ 0x101, 0.25);
        let final_norm = make_vec(h, seed ^ 0x202, 0.05);
        let lm_head = make_vec(cfg.vocab_size * h, seed ^ 0x303, 0.4 * inv_h);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, &ltype) in cfg.layer_types.iter().enumerate() {
            let ls = seed ^ ((l as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
            let input_norm = make_vec(h, ls ^ 0x11, 0.05);
            let post_attn_norm = make_vec(h, ls ^ 0x12, 0.05);

            let attn = match ltype {
                Qwen4LayerType::LinearAttention => {
                    let conv_dim = cfg.linear_conv_dim();
                    let v_dim = cfg.linear_value_dim();
                    let nv = cfg.linear_num_value_heads;
                    let hv = cfg.linear_value_head_dim;
                    let inv_v = (v_dim as f32).sqrt().recip();
                    let a_log = (0..nv)
                        .map(|i| -1.2 + det_weight(ls ^ 0x25, i, 0.4))
                        .collect();
                    let dt_bias = make_vec(nv, ls ^ 0x26, 0.3);
                    let norm = (0..hv)
                        .map(|i| 1.0 + det_weight(ls ^ 0x27, i, 0.05))
                        .collect();
                    Qwen4F32AttnWeights::Linear(Qwen4F32GdnWeights {
                        in_proj_qkv: make_vec(conv_dim * h, ls ^ 0x21, 0.45 * inv_h),
                        in_proj_z: make_vec(v_dim * h, ls ^ 0x22, 0.45 * inv_h),
                        in_proj_a: make_vec(nv * h, ls ^ 0x23, 0.4 * inv_h),
                        in_proj_b: make_vec(nv * h, ls ^ 0x24, 0.4 * inv_h),
                        conv1d: make_vec(conv_dim * cfg.linear_conv_kernel_dim, ls ^ 0x28, 0.35),
                        a_log,
                        dt_bias,
                        norm,
                        out_proj: make_vec(h * v_dim, ls ^ 0x29, 0.4 * inv_v),
                    })
                }
                Qwen4LayerType::FullAttention => {
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    let inv_q = (q_dim as f32).sqrt().recip();
                    Qwen4F32AttnWeights::Full(Qwen4F32FullAttnWeights {
                        q_proj: make_vec(q_dim * 2 * h, ls ^ 0x31, 0.45 * inv_h),
                        k_proj: make_vec(kv_dim * h, ls ^ 0x32, 0.45 * inv_h),
                        v_proj: make_vec(kv_dim * h, ls ^ 0x33, 0.45 * inv_h),
                        o_proj: make_vec(h * q_dim, ls ^ 0x34, 0.4 * inv_q),
                        q_norm: make_vec(cfg.head_dim, ls ^ 0x35, 0.05),
                        k_norm: make_vec(cfg.head_dim, ls ^ 0x36, 0.05),
                    })
                }
            };

            let ffn = if is_dense_hybrid(cfg) {
                let d_inter = dense_intermediate_size(cfg);
                let inv_d = (d_inter as f32).sqrt().recip();
                Qwen4F32FfnWeights::Dense(Qwen4F32DenseFfnWeights {
                    gate: make_vec(d_inter * h, ls ^ 0x45, 0.45 * inv_h),
                    up: make_vec(d_inter * h, ls ^ 0x46, 0.45 * inv_h),
                    down: make_vec(h * d_inter, ls ^ 0x47, 0.4 * inv_d),
                })
            } else {
                let ne = cfg.num_experts;
                let inter = cfg.moe_intermediate_size;
                let s_inter = cfg.shared_expert_intermediate_size;
                let inv_moe = (inter as f32).sqrt().recip();
                let inv_shared = (s_inter as f32).sqrt().recip();
                Qwen4F32FfnWeights::Moe(Qwen4F32MoeWeights {
                    router: make_vec(ne * h, ls ^ 0x41, 0.9 * inv_h),
                    expert_gate: make_vec(ne * inter * h, ls ^ 0x42, 0.45 * inv_h),
                    expert_up: make_vec(ne * inter * h, ls ^ 0x43, 0.45 * inv_h),
                    expert_down: make_vec(ne * h * inter, ls ^ 0x44, 0.4 * inv_moe),
                    shared_gate: make_vec(s_inter * h, ls ^ 0x45, 0.45 * inv_h),
                    shared_up: make_vec(s_inter * h, ls ^ 0x46, 0.45 * inv_h),
                    shared_down: make_vec(h * s_inter, ls ^ 0x47, 0.4 * inv_shared),
                    shared_expert_gate: make_vec(h, ls ^ 0x48, 0.5 * inv_h),
                })
            };

            layers.push(Qwen4F32LayerWeights {
                input_norm,
                attn,
                post_attn_norm,
                ffn,
            });
        }

        Self {
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        }
    }
}

/// Pure-Rust `f32` reference executor for [`Qwen4F32Weights`] with stateful GDN conv/recurrent
/// caches and FullAttention KV caches.
pub struct Qwen4F32Reference {
    cfg: Qwen4Config,
    weights: Qwen4F32Weights,
    gdn_conv_states: Vec<Vec<f32>>,
    gdn_rec_states: Vec<Vec<f32>>,
    full_k_caches: Vec<Vec<f32>>,
    full_v_caches: Vec<Vec<f32>>,
    pos: usize,
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn rms_norm_1p(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| xv * inv_rms * (1.0 + wv))
        .collect()
}

fn linear_f32(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    for (o, dst) in out.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0_f32;
        for (&xv, &wv) in x.iter().zip(row.iter()) {
            acc += xv * wv;
        }
        *dst = acc;
    }
    out
}

fn apply_partial_neox_rope(vec: &mut [f32], rot_dim: usize, pos: usize, rope_theta: f32) {
    let half = rot_dim / 2;
    let log_theta = rope_theta.ln();
    for i in 0..half {
        let freq = (-log_theta * (2.0 * i as f32) / (rot_dim as f32)).exp();
        let angle = (pos as f32) * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_a - x1 * sin_a;
        vec[i + half] = x0 * sin_a + x1 * cos_a;
    }
}

impl Qwen4F32Reference {
    /// Constructs a new stateful pure-`f32` Qwen 4 reference runner.
    #[must_use]
    pub fn new(cfg: Qwen4Config, weights: Qwen4F32Weights) -> Self {
        let mut gdn_conv_states = Vec::new();
        let mut gdn_rec_states = Vec::new();
        let mut full_key_caches = Vec::new();
        let mut full_val_caches = Vec::new();
        for &ltype in &cfg.layer_types {
            match ltype {
                Qwen4LayerType::LinearAttention => {
                    gdn_conv_states.push(vec![0.0_f32; 3 * cfg.linear_conv_dim()]);
                    gdn_rec_states.push(vec![
                        0.0_f32;
                        cfg.linear_num_value_heads
                            * cfg.linear_value_head_dim
                            * cfg.linear_key_head_dim
                    ]);
                }
                Qwen4LayerType::FullAttention => {
                    full_key_caches.push(Vec::new());
                    full_val_caches.push(Vec::new());
                }
            }
        }
        Self {
            cfg,
            weights,
            gdn_conv_states,
            gdn_rec_states,
            full_k_caches: full_key_caches,
            full_v_caches: full_val_caches,
            pos: 0,
        }
    }

    /// Runs one autoregressive decode step for `token` and returns `[vocab_size]` `f32` logits.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "complete pure-f32 Qwen 4 hybrid GDN + FullAttn + MoE reference forward pass"
    )]
    pub fn forward_token(&mut self, token: u32) -> Vec<f32> {
        let h_dim = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let tok = usize::try_from(token).unwrap_or(0);
        let mut h = if tok < self.cfg.vocab_size {
            self.weights.embed_tokens[tok * h_dim..(tok + 1) * h_dim].to_vec()
        } else {
            vec![0.0_f32; h_dim]
        };

        let mut gdn_idx = 0usize;
        let mut full_idx = 0usize;
        let gate_is_sigmoid = self.cfg.linear_gate_is_sigmoid();
        let rot_dim = self.cfg.rotary_dim();
        let rope_theta = self.cfg.rope_parameters.rope_theta as f32;

        for layer in &self.weights.layers {
            let norm_h = rms_norm_1p(&h, &layer.input_norm, eps);
            let attn_delta = match &layer.attn {
                Qwen4F32AttnWeights::Linear(gdn) => {
                    let conv_dim = self.cfg.linear_conv_dim();
                    let nk = self.cfg.linear_num_key_heads;
                    let dk = self.cfg.linear_key_head_dim;
                    let nv = self.cfg.linear_num_value_heads;
                    let dv = self.cfg.linear_value_head_dim;
                    let key_dim = nk * dk;
                    let v_dim = nv * dv;

                    let raw_qkv = linear_f32(&norm_h, &gdn.in_proj_qkv, conv_dim, h_dim);
                    let z = linear_f32(&norm_h, &gdn.in_proj_z, v_dim, h_dim);
                    let a = linear_f32(&norm_h, &gdn.in_proj_a, nv, h_dim);
                    let b = linear_f32(&norm_h, &gdn.in_proj_b, nv, h_dim);

                    // Causal depthwise conv1d (k=4) + SiLU
                    let conv_state = &mut self.gdn_conv_states[gdn_idx];
                    let mut conv_qkv = vec![0.0_f32; conv_dim];
                    for c in 0..conv_dim {
                        let w = &gdn.conv1d[c * 4..(c + 1) * 4];
                        let s0 = conv_state[c];
                        let s1 = conv_state[conv_dim + c];
                        let s2 = conv_state[2 * conv_dim + c];
                        let xc = raw_qkv[c];
                        conv_qkv[c] = silu_f32(w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * xc);
                        conv_state[c] = s1;
                        conv_state[conv_dim + c] = s2;
                        conv_state[2 * conv_dim + c] = xc;
                    }

                    // GDN delta-rule recurrence + gated RMSNorm
                    let rec_state = &mut self.gdn_rec_states[gdn_idx];
                    let mut gdn_out = vec![0.0_f32; v_dim];
                    let group = nv / nk;
                    let q_scale = 1.0 / (dk as f32).sqrt();
                    for vh in 0..nv {
                        let kh = vh / group;
                        let q_raw = &conv_qkv[kh * dk..(kh + 1) * dk];
                        let k_raw = &conv_qkv[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                        let v_raw = &conv_qkv[2 * key_dim + vh * dv..2 * key_dim + (vh + 1) * dv];

                        let q_sq: f32 = q_raw.iter().map(|&x| x * x).sum();
                        let k_sq: f32 = k_raw.iter().map(|&x| x * x).sum();
                        let q_inv = q_scale / (q_sq + 1e-6).sqrt();
                        let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                        let q_normed: Vec<f32> = q_raw.iter().map(|&x| x * q_inv).collect();
                        let k_normed: Vec<f32> = k_raw.iter().map(|&x| x * k_inv).collect();

                        let beta = sigmoid_f32(b[vh]);
                        let decay =
                            (-gdn.a_log[vh].exp() * softplus_f32(a[vh] + gdn.dt_bias[vh])).exp();

                        let s_head = &mut rec_state[vh * dv * dk..(vh + 1) * dv * dk];
                        let mut o_head = vec![0.0_f32; dv];
                        for vc in 0..dv {
                            let s_row = &mut s_head[vc * dk..(vc + 1) * dk];
                            let mut kv_mem = 0.0_f32;
                            for d in 0..dk {
                                s_row[d] *= decay;
                                kv_mem += s_row[d] * k_normed[d];
                            }
                            let delta = (v_raw[vc] - kv_mem) * beta;
                            let mut o_val = 0.0_f32;
                            for d in 0..dk {
                                s_row[d] += k_normed[d] * delta;
                                o_val += s_row[d] * q_normed[d];
                            }
                            o_head[vc] = o_val;
                        }

                        // Gated RMSNorm (direct norm weight, NOT 1 + w)
                        let mean_sq = o_head.iter().map(|&x| x * x).sum::<f32>() / (dv as f32);
                        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
                        for d in 0..dv {
                            let zv = z[vh * dv + d];
                            let gate = if gate_is_sigmoid {
                                sigmoid_f32(zv)
                            } else {
                                silu_f32(zv)
                            };
                            gdn_out[vh * dv + d] = o_head[d] * inv_rms * gdn.norm[d] * gate;
                        }
                    }

                    gdn_idx += 1;
                    linear_f32(&gdn_out, &gdn.out_proj, h_dim, v_dim)
                }
                Qwen4F32AttnWeights::Full(fa) => {
                    let nq = self.cfg.num_attention_heads;
                    let nkv = self.cfg.num_key_value_heads;
                    let hd = self.cfg.head_dim;
                    let q_dim = nq * hd;
                    let kv_dim = nkv * hd;

                    let q_gate = linear_f32(&norm_h, &fa.q_proj, q_dim * 2, h_dim);
                    let k_raw = linear_f32(&norm_h, &fa.k_proj, kv_dim, h_dim);
                    let v_raw = linear_f32(&norm_h, &fa.v_proj, kv_dim, h_dim);

                    let mut q_rot = vec![0.0_f32; q_dim];
                    let mut gate_buf = vec![0.0_f32; q_dim];
                    for qh in 0..nq {
                        let base = qh * hd * 2;
                        let mut q_h = rms_norm_1p(&q_gate[base..base + hd], &fa.q_norm, eps);
                        apply_partial_neox_rope(&mut q_h, rot_dim, self.pos, rope_theta);
                        q_rot[qh * hd..(qh + 1) * hd].copy_from_slice(&q_h);
                        gate_buf[qh * hd..(qh + 1) * hd]
                            .copy_from_slice(&q_gate[base + hd..base + 2 * hd]);
                    }

                    let mut k_rot = vec![0.0_f32; kv_dim];
                    for kvh in 0..nkv {
                        let mut k_h =
                            rms_norm_1p(&k_raw[kvh * hd..(kvh + 1) * hd], &fa.k_norm, eps);
                        apply_partial_neox_rope(&mut k_h, rot_dim, self.pos, rope_theta);
                        k_rot[kvh * hd..(kvh + 1) * hd].copy_from_slice(&k_h);
                    }

                    self.full_k_caches[full_idx].extend_from_slice(&k_rot);
                    self.full_v_caches[full_idx].extend_from_slice(&v_raw);

                    let kv_len = self.pos + 1;
                    let group = nq / nkv;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut attn_out = vec![0.0_f32; q_dim];
                    for qh in 0..nq {
                        let kvh = qh / group;
                        let q_vec = &q_rot[qh * hd..(qh + 1) * hd];
                        let mut scores = Vec::with_capacity(kv_len);
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..kv_len {
                            let k_off = t * kv_dim + kvh * hd;
                            let k_vec = &self.full_k_caches[full_idx][k_off..k_off + hd];
                            let s: f32 = q_vec.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
                            let scaled = s * scale;
                            max_s = max_s.max(scaled);
                            scores.push(scaled);
                        }
                        let mut probs = Vec::with_capacity(kv_len);
                        let mut denom = 0.0_f32;
                        for s in scores {
                            let p = (s - max_s).exp();
                            denom += p;
                            probs.push(p);
                        }
                        let inv_d = 1.0 / denom;
                        for d in 0..hd {
                            let mut acc = 0.0_f32;
                            for (t, &p) in probs.iter().enumerate() {
                                let v_off = t * kv_dim + kvh * hd + d;
                                acc += (p * inv_d) * self.full_v_caches[full_idx][v_off];
                            }
                            attn_out[qh * hd + d] = acc * sigmoid_f32(gate_buf[qh * hd + d]);
                        }
                    }

                    full_idx += 1;
                    linear_f32(&attn_out, &fa.o_proj, h_dim, q_dim)
                }
            };

            for (dst, &d) in h.iter_mut().zip(attn_delta.iter()) {
                *dst += d;
            }
            let norm_h = rms_norm_1p(&h, &layer.post_attn_norm, eps);

            let ffn_out = match &layer.ffn {
                Qwen4F32FfnWeights::Dense(dense) => {
                    let d_inter = dense_intermediate_size(&self.cfg);
                    let g = linear_f32(&norm_h, &dense.gate, d_inter, h_dim);
                    let u = linear_f32(&norm_h, &dense.up, d_inter, h_dim);
                    let act: Vec<f32> = g
                        .iter()
                        .zip(u.iter())
                        .map(|(&gv, &uv)| silu_f32(gv) * uv)
                        .collect();
                    linear_f32(&act, &dense.down, h_dim, d_inter)
                }
                Qwen4F32FfnWeights::Moe(moe) => {
                    // MoE router -> softmax -> top-k + renorm
                    let ne = self.cfg.num_experts;
                    let top_k = self.cfg.num_experts_per_tok;
                    let inter = self.cfg.moe_intermediate_size;
                    let s_inter = self.cfg.shared_expert_intermediate_size;
                    let router_logits = linear_f32(&norm_h, &moe.router, ne, h_dim);
                    let max_l = router_logits
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f32> =
                        router_logits.iter().map(|&v| (v - max_l).exp()).collect();
                    let p_sum: f32 = probs.iter().sum();
                    for p in &mut probs {
                        *p /= p_sum;
                    }
                    let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    ranked.truncate(top_k);
                    if self.cfg.norm_topk_prob {
                        let w_sum: f32 = ranked.iter().map(|&(_, w)| w).sum();
                        if w_sum > 0.0 {
                            for &mut (_, ref mut w) in &mut ranked {
                                *w /= w_sum;
                            }
                        }
                    }

                    // Routed experts
                    let mut moe_out = vec![0.0_f32; h_dim];
                    for &(eid, rw) in &ranked {
                        let g_off = eid * inter * h_dim;
                        let g = linear_f32(
                            &norm_h,
                            &moe.expert_gate[g_off..g_off + inter * h_dim],
                            inter,
                            h_dim,
                        );
                        let u = linear_f32(
                            &norm_h,
                            &moe.expert_up[g_off..g_off + inter * h_dim],
                            inter,
                            h_dim,
                        );
                        let act: Vec<f32> = g
                            .iter()
                            .zip(u.iter())
                            .map(|(&gv, &uv)| silu_f32(gv) * uv)
                            .collect();
                        let d_off = eid * h_dim * inter;
                        let d_out = linear_f32(
                            &act,
                            &moe.expert_down[d_off..d_off + h_dim * inter],
                            h_dim,
                            inter,
                        );
                        for (dst, &dv) in moe_out.iter_mut().zip(d_out.iter()) {
                            *dst += rw * dv;
                        }
                    }

                    // Shared expert + sigmoid gate
                    let s_g = linear_f32(&norm_h, &moe.shared_gate, s_inter, h_dim);
                    let s_u = linear_f32(&norm_h, &moe.shared_up, s_inter, h_dim);
                    let s_act: Vec<f32> = s_g
                        .iter()
                        .zip(s_u.iter())
                        .map(|(&gv, &uv)| silu_f32(gv) * uv)
                        .collect();
                    let s_down = linear_f32(&s_act, &moe.shared_down, h_dim, s_inter);
                    let s_gate_logit: f32 = norm_h
                        .iter()
                        .zip(moe.shared_expert_gate.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let s_scale = sigmoid_f32(s_gate_logit);
                    for (dst, &sv) in moe_out.iter_mut().zip(s_down.iter()) {
                        *dst += s_scale * sv;
                    }
                    moe_out
                }
            };

            for (dst, &mv) in h.iter_mut().zip(ffn_out.iter()) {
                *dst += mv;
            }
        }

        let norm_h = rms_norm_1p(&h, &self.weights.final_norm, eps);
        let logits = linear_f32(
            &norm_h,
            &self.weights.lm_head,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
        );
        self.pos += 1;
        logits
    }
}

/// Validates that `cfg` and `opts` satisfy the Metal Qwen 4 kernel invariants.
#[cfg(target_os = "macos")]
fn validate_qwen4_metal_config(
    cfg: &Qwen4Config,
    opts: Qwen4MetalLoadOptions,
) -> anyhow::Result<()> {
    cfg.validate()?;
    ensure!(opts.capacity > 0, "KV cache capacity must be positive");
    ensure!(
        matches!(
            opts.weight_format,
            MetalWeightFormat::Fp16 | MetalWeightFormat::Q4G64
        ),
        "MetalQwen4Model supports Fp16 or Q4G64 weight_format (got {})",
        opts.weight_format
    );
    ensure!(
        cfg.linear_conv_kernel_dim == 4,
        "Metal Qwen4 conv1d kernel requires linear_conv_kernel_dim == 4 (got {})",
        cfg.linear_conv_kernel_dim
    );
    ensure!(
        cfg.linear_key_head_dim <= 128 && cfg.linear_value_head_dim <= 128,
        "Metal Qwen4 GDN kernel requires linear head dims <= 128"
    );
    ensure!(
        cfg.head_dim <= 256,
        "Metal Qwen4 FullAttention kernel requires head_dim <= 256"
    );
    if is_dense_hybrid(cfg) {
        let d_inter = dense_intermediate_size(cfg);
        ensure!(
            d_inter > 0,
            "Metal Qwen dense hybrid requires positive intermediate_size"
        );
        if opts.weight_format == MetalWeightFormat::Q4G64 {
            ensure!(
                d_inter.is_multiple_of(64),
                "Q4G64 requires dense intermediate_size ({d_inter}) divisible by 64"
            );
        }
    } else {
        ensure!(
            cfg.num_experts <= 1024 && cfg.num_experts_per_tok > 0 && cfg.num_experts_per_tok <= 16,
            "Metal Qwen4 router supports num_experts <= 1024 and 1 <= top_k <= 16"
        );
        if opts.weight_format == MetalWeightFormat::Q4G64 {
            ensure!(
                cfg.moe_intermediate_size.is_multiple_of(64),
                "Q4G64 requires moe_intermediate_size ({}) divisible by 64",
                cfg.moe_intermediate_size
            );
            ensure!(
                cfg.shared_expert_intermediate_size.is_multiple_of(64),
                "Q4G64 requires shared_expert_intermediate_size ({}) divisible by 64",
                cfg.shared_expert_intermediate_size
            );
        }
    }
    if opts.weight_format == MetalWeightFormat::Q4G64 {
        ensure!(
            cfg.hidden_size.is_multiple_of(64),
            "Q4G64 requires hidden_size ({}) divisible by 64",
            cfg.hidden_size
        );
        ensure!(
            cfg.linear_value_dim().is_multiple_of(64),
            "Q4G64 requires linear_value_dim ({}) divisible by 64",
            cfg.linear_value_dim()
        );
        ensure!(
            (cfg.num_attention_heads * cfg.head_dim).is_multiple_of(64),
            "Q4G64 requires q_dim divisible by 64"
        );
    }
    Ok(())
}

/// Computes `argmax` of a slice of `f32` logits, ignoring NaNs.
#[must_use]
pub fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    u32::try_from(best_i).unwrap_or(0)
}

/// Computes cosine similarity and max absolute difference between two equal-length `f32` vectors.
#[must_use]
pub fn compare_f32_vectors(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut max_diff = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        max_diff = max_diff.max((x - y).abs());
    }
    let denom = (na * nb).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 0.0 };
    (cos, max_diff)
}

/// Quantizes `f32` weights `[out_features, in_features]` into parallel `Q4G64` `(qs, sb)`.
#[cfg(target_os = "macos")]
fn quantize_f32_to_q4g64_par(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
) -> (Vec<u32>, Vec<crate::Q4G64ScaleBias>) {
    use rayon::prelude::*;

    assert_eq!(weights.len(), out_features * in_features);
    assert!(in_features.is_multiple_of(crate::Q4_G64_BLOCK_SIZE));
    let groups_per_row = in_features / crate::Q4_G64_BLOCK_SIZE;
    let total_groups = out_features * groups_per_row;
    let blocks: Vec<crate::Q4G64Block> = weights
        .par_chunks_exact(crate::Q4_G64_BLOCK_SIZE)
        .map(|chunk| {
            let arr: &[f32; crate::Q4_G64_BLOCK_SIZE] = chunk.try_into().expect("chunk len 64");
            crate::Q4G64Block::quantize(arr)
        })
        .collect();
    let mut qs = Vec::with_capacity(total_groups * 8);
    let mut sb = Vec::with_capacity(total_groups);
    for blk in blocks {
        qs.extend_from_slice(&blk.qs);
        sb.push(blk.scale_bias());
    }
    (qs, sb)
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::collections::HashMap;

    use anyhow::{Context as _, ensure};
    use half::f16;
    use rayon::prelude::*;
    use siphon::{Qwen4Config, Qwen4LayerType};

    use super::{
        Qwen4F32AttnWeights, Qwen4F32FfnWeights, Qwen4F32Weights, Qwen4MetalLoadOptions,
        Qwen4MetalSummary, Qwen4StageTimings, dense_intermediate_size, is_dense_hybrid,
        quantize_f32_to_q4g64_par, validate_qwen4_metal_config,
    };
    use crate::{
        MetalDeviceInfo, Q4_G64_BLOCK_SIZE, Q4G64ScaleBias,
        ffi::{
            MetalBuffer, MetalCommandBatch, MetalCommandQueue, MetalDevice, MetalLibrary,
            MetalPipeline,
        },
        kv::{KvCacheLayout, MetalKvCache},
        loader::MetalWeightFormat,
    };

    const EMBEDDED_MSL: &str = include_str!("kernels.metal");
    const MAX_KV_SPLITS: usize = 64;
    const SPLIT_KV_MIN_SEQ: usize = 256;
    const ARGMAX_PARTS: usize = 128;

    const QWEN4_KERNELS: &[&str] = &[
        "siphon_embed_f16_to_f32",
        "siphon_linear_f16_f32",
        "siphon_linear_q4_g64_ext_f32",
        "siphon_linear_q4_g64_1row_f32",
        "siphon_linear_q4_g64_2row_u4_f32",
        "siphon_fused_gate_up_silu_f16",
        "siphon_fused_gate_up_silu_q4_g64",
        "siphon_gqa_decode_attn_f16",
        "siphon_gqa_decode_splitkv_part_f16",
        "siphon_gqa_decode_splitkv_reduce_f32",
        "siphon_sample_argmax_f32",
        "siphon_argmax_part_f32",
        "siphon_argmax_reduce_f32",
        "siphon_qwen4_rmsnorm_1p_f32",
        "siphon_qwen4_fused_add_rmsnorm_1p_f32",
        "siphon_qwen4_conv1d_silu_f32",
        "siphon_qwen4_gdn_step_f16",
        "siphon_qwen4_gdn_in_proj_qkvz_ab_q4g64",
        "siphon_qwen4_gdn_in_proj_qkvz_ab_f16",
        "siphon_qwen4_gdn_conv_step_split_f16",
        "siphon_qwen4_gdn_out_proj_rmsnorm_q4g64",
        "siphon_qwen4_gdn_out_proj_rmsnorm_128_q4g64",
        "siphon_qwen4_gdn_out_proj_rmsnorm_f16",
        "siphon_qwen4_rope_kv_write_f16",
        "siphon_qwen4_rope_kv_write_256_f16",
        "siphon_qwen4_mul_sigmoid_f32",
        "siphon_qwen4_gqa_decode_attn_gated_f16",
        "siphon_qwen4_gqa_splitkv_reduce_gated_f32",
        "siphon_qwen4_moe_router_top8_f32",
        "siphon_qwen4_moe_router_top8_256_f32",
        "siphon_qwen4_moe_gate_up_swiglu_q4g64",
        "siphon_qwen4_moe_gate_up_swiglu_f16",
        "siphon_qwen4_moe_routed_and_shared_gu_256_q4g64",
        "siphon_qwen4_moe_routed_and_shared_gu_256_f16",
        "siphon_qwen4_moe_down_combine_q4g64",
        "siphon_qwen4_moe_down_combine_f16",
        "siphon_qwen4_moe_down_combine_fused_shared_q4g64",
        "siphon_qwen4_moe_down_combine_fused_shared_512_q4g64",
        "siphon_qwen4_moe_down_combine_fused_shared_f16",
        "siphon_qwen4_shared_down_gated_q4g64",
        "siphon_qwen4_shared_down_gated_f16",
        "siphon_qwen4_linear_f16_1row_f32",
        "siphon_qwen4_gqa4_hd256_splitkv_part_f16",
        "siphon_qwen4_gqa_hd256_splitkv_part_f16",
    ];

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedF16Params {
        rows: u32,
        vocab_size: u32,
        hidden_size: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        rows: u32,
        cols: u32,
        eps: f32,
        one_plus_weight: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinearF16Params {
        rows: u32,
        in_features: u32,
        out_features: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4G64LinearExtParams {
        rows: u32,
        in_features: u32,
        out_features: u32,
        groups_per_row: u32,
        flags: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpParams {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpQ4G64Params {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        groups_per_row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4RopeKvParams {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rot_dim: u32,
        num_full_layers: u32,
        full_layer_idx: u32,
        capacity: u32,
        pos: u32,
        rope_theta: f32,
        rms_eps: f32,
        has_q_gate: u32,
        slot: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaSplitKvParams {
        rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
        layer_idx: u32,
        capacity: u32,
        num_splits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4MoeRouterParams {
        num_experts: u32,
        top_k: u32,
        norm_topk_prob: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4MoeGateUpParams {
        in_features: u32,
        intermediate_size: u32,
        groups_per_row: u32,
        top_k: u32,
        expert_stride_u32: u32,
        up_qs_off: u32,
        gate_sb_off: u32,
        up_sb_off: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4MoeDownParams {
        intermediate_size: u32,
        hidden_size: u32,
        groups_per_row: u32,
        top_k: u32,
        has_add: u32,
        expert_stride_u32: u32,
        down_qs_off: u32,
        down_sb_off: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SampleParams {
        rows: u32,
        vocab_size: u32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxPartParams {
        rows: u32,
        vocab_size: u32,
        num_parts: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4GdnSplitParams {
        num_k_heads: u32,
        num_v_heads: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        eps: f32,
        gate_is_sigmoid: u32,
        conv_ring: u32,
        splits_per_head: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4GdnOutProjParams {
        in_features: u32,
        out_features: u32,
        groups_per_row: u32,
        head_v_dim: u32,
        num_v_heads: u32,
        splits_per_head: u32,
        eps: f32,
        u2_head_shift: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4GdnInProjFusedParams {
        in_features: u32,
        qkvz_out: u32,
        ab_out: u32,
        qkvz_groups_per_row: u32,
        ab_tgs: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4MoeRoutedGateUpParams {
        in_features: u32,
        intermediate_size: u32,
        groups_per_row: u32,
        num_experts: u32,
        top_k: u32,
        norm_topk_prob: u32,
        expert_stride_u32: u32,
        up_qs_off: u32,
        gate_sb_off: u32,
        up_sb_off: u32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Qwen4MoeDownFusedParams {
        intermediate_size: u32,
        shared_intermediate_size: u32,
        hidden_size: u32,
        groups_per_row: u32,
        shared_groups_per_row: u32,
        top_k: u32,
        expert_stride_u32: u32,
        down_qs_off: u32,
        down_sb_off: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    enum LinearMat {
        Fp16 {
            w: MetalBuffer,
            out_features: usize,
            in_features: usize,
        },
        Q4G64 {
            qs: MetalBuffer,
            sb: MetalBuffer,
            out_features: usize,
            in_features: usize,
            groups_per_row: usize,
        },
    }

    impl LinearMat {
        const fn byte_len(&self) -> usize {
            match self {
                Self::Fp16 { w, .. } => w.byte_len(),
                Self::Q4G64 { qs, sb, .. } => qs.byte_len() + sb.byte_len(),
            }
        }

        fn from_f32(
            device: &MetalDevice,
            data: &[f32],
            out_features: usize,
            in_features: usize,
            fmt: MetalWeightFormat,
        ) -> anyhow::Result<Self> {
            match fmt {
                MetalWeightFormat::Fp16 => {
                    let bits: Vec<u16> = data
                        .par_iter()
                        .map(|&v| f16::from_f32(v).to_bits())
                        .collect();
                    let mut w = device.new_shared_buffer(bits.len() * 2)?;
                    w.write_slice(&bits)?;
                    Ok(Self::Fp16 {
                        w,
                        out_features,
                        in_features,
                    })
                }
                MetalWeightFormat::Q4G64 => {
                    let (qs_v, sb_v) = quantize_f32_to_q4g64_par(data, out_features, in_features);
                    let mut qs = device.new_shared_buffer(qs_v.len() * 4)?;
                    qs.write_slice(&qs_v)?;
                    let mut sb = device.new_shared_buffer(sb_v.len() * 4)?;
                    sb.write_slice(&sb_v)?;
                    Ok(Self::Q4G64 {
                        qs,
                        sb,
                        out_features,
                        in_features,
                        groups_per_row: in_features / Q4_G64_BLOCK_SIZE,
                    })
                }
                MetalWeightFormat::Q4 => {
                    anyhow::bail!("LinearMat supports Fp16 or Q4G64")
                }
            }
        }

        /// Allocates and fills a synthetic weight matrix directly inside unified memory with zero
        /// intermediate host `Vec<f32>`.
        fn new_synthetic_direct(
            device: &MetalDevice,
            out_features: usize,
            in_features: usize,
            fmt: MetalWeightFormat,
            seed: u64,
            scale: f32,
        ) -> anyhow::Result<Self> {
            match fmt {
                MetalWeightFormat::Fp16 => {
                    let total = out_features * in_features;
                    let mut w = device.new_shared_buffer(total * 2)?;
                    fill_f16_buf_synthetic(&mut w, seed, scale);
                    Ok(Self::Fp16 {
                        w,
                        out_features,
                        in_features,
                    })
                }
                MetalWeightFormat::Q4G64 => {
                    let groups_per_row = in_features / Q4_G64_BLOCK_SIZE;
                    let total_groups = out_features * groups_per_row;
                    let mut qs = device.new_shared_buffer(total_groups * 8 * 4)?;
                    let mut sb = device.new_shared_buffer(total_groups * 4)?;
                    fill_q4g64_bufs_synthetic(&mut qs, &mut sb, seed, scale);
                    Ok(Self::Q4G64 {
                        qs,
                        sb,
                        out_features,
                        in_features,
                        groups_per_row,
                    })
                }
                MetalWeightFormat::Q4 => {
                    anyhow::bail!("LinearMat supports Fp16 or Q4G64")
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    struct PackedExpertLayout {
        expert_stride_u32: u32,
        up_qs_off: u32,
        gate_sb_off: u32,
        up_sb_off: u32,
        down_qs_off: u32,
        down_sb_off: u32,
        gu_qs_u32: usize,
        gu_sb_u32: usize,
        dn_qs_u32: usize,
        dn_sb_u32: usize,
    }

    impl PackedExpertLayout {
        fn new(hidden: usize, inter: usize) -> anyhow::Result<Self> {
            let align4 = |n: usize| (n + 3) & !3;
            let gu_groups = inter * (hidden / Q4_G64_BLOCK_SIZE);
            let dn_groups = hidden * (inter / Q4_G64_BLOCK_SIZE);
            let gu_qs_u32 = gu_groups * 8;
            let gu_sb_u32 = gu_groups;
            let dn_qs_u32 = dn_groups * 8;
            let dn_sb_u32 = dn_groups;
            let up_qs_off = align4(gu_qs_u32);
            let gate_sb_off = up_qs_off + align4(gu_qs_u32);
            let up_sb_off = gate_sb_off + align4(gu_sb_u32);
            let down_qs_off = up_sb_off + align4(gu_sb_u32);
            let down_sb_off = down_qs_off + align4(dn_qs_u32);
            let expert_stride_u32 = down_sb_off + align4(dn_sb_u32);
            Ok(Self {
                expert_stride_u32: u32::try_from(expert_stride_u32)?,
                up_qs_off: u32::try_from(up_qs_off)?,
                gate_sb_off: u32::try_from(gate_sb_off)?,
                up_sb_off: u32::try_from(up_sb_off)?,
                down_qs_off: u32::try_from(down_qs_off)?,
                down_sb_off: u32::try_from(down_sb_off)?,
                gu_qs_u32,
                gu_sb_u32,
                dn_qs_u32,
                dn_sb_u32,
            })
        }
    }

    enum ExpertStack {
        Fp16 {
            gate: MetalBuffer,
            up: MetalBuffer,
            down: MetalBuffer,
        },
        /// Single contiguous per-expert packed Q4G64 slab (`[gate_qs | up_qs | gate_sb | up_sb | down_qs | down_sb]`
        /// per expert `e` -> 1.6875 MiB per expert fits inside a single 2 MiB Apple Silicon superpage,
        /// cutting TLB walks by 6x and Metal buffer bindings across all 40 MoE layers!).
        Q4G64 {
            packed: MetalBuffer,
            layout: PackedExpertLayout,
        },
    }

    impl ExpertStack {
        const fn byte_len(&self) -> usize {
            match self {
                Self::Fp16 { gate, up, down } => gate.byte_len() + up.byte_len() + down.byte_len(),
                Self::Q4G64 { packed, .. } => packed.byte_len(),
            }
        }
    }

    struct GdnLayerWeights {
        /// Horizontally fused `[conv_dim + value_dim, hidden]` (`qkv_raw || z`).
        in_proj_qkvz: LinearMat,
        /// Horizontally fused FP16 `[2 * num_v_heads, hidden]` (`a || b`).
        in_proj_ab: MetalBuffer,
        conv1d: MetalBuffer,  // F32 [conv_dim, 4]
        a_log: MetalBuffer,   // F32 [nv]
        dt_bias: MetalBuffer, // F32 [nv]
        norm: MetalBuffer,    // F32 [dv]
        out_proj: LinearMat,
    }

    impl GdnLayerWeights {
        const fn byte_len(&self) -> usize {
            self.in_proj_qkvz.byte_len()
                + self.in_proj_ab.byte_len()
                + self.conv1d.byte_len()
                + self.a_log.byte_len()
                + self.dt_bias.byte_len()
                + self.norm.byte_len()
                + self.out_proj.byte_len()
        }
    }

    struct FullAttnLayerWeights {
        full_layer_idx: usize,
        /// Horizontally fused `[q_dim*2 + kv_dim*2, hidden]` (`q_gate || k || v`).
        qkv_proj: LinearMat,
        o_proj: LinearMat,
        q_norm: MetalBuffer, // F32 [head_dim]
        k_norm: MetalBuffer, // F32 [head_dim]
    }

    impl FullAttnLayerWeights {
        const fn byte_len(&self) -> usize {
            self.qkv_proj.byte_len()
                + self.o_proj.byte_len()
                + self.q_norm.byte_len()
                + self.k_norm.byte_len()
        }
    }

    enum LayerAttn {
        Linear(GdnLayerWeights),
        Full(FullAttnLayerWeights),
    }

    struct MoeLayerWeights {
        /// Horizontally fused FP16 `[num_experts + 1, hidden]` (`router || shared_expert_gate`).
        router_and_sg: MetalBuffer,
        experts: ExpertStack,
        shared_gate: LinearMat,
        shared_up: LinearMat,
        shared_down: LinearMat,
    }

    impl MoeLayerWeights {
        const fn byte_len(&self) -> usize {
            self.router_and_sg.byte_len()
                + self.experts.byte_len()
                + self.shared_gate.byte_len()
                + self.shared_up.byte_len()
                + self.shared_down.byte_len()
        }

        fn active_byte_len(&self, num_experts: usize, top_k: usize) -> usize {
            let active_experts = (self.experts.byte_len() / num_experts) * top_k;
            self.router_and_sg.byte_len()
                + active_experts
                + self.shared_gate.byte_len()
                + self.shared_up.byte_len()
                + self.shared_down.byte_len()
        }
    }

    struct DenseFfnLayerWeights {
        gate: LinearMat,
        up: LinearMat,
        down: LinearMat,
    }

    impl DenseFfnLayerWeights {
        const fn byte_len(&self) -> usize {
            self.gate.byte_len() + self.up.byte_len() + self.down.byte_len()
        }
    }

    enum LayerFfn {
        Moe(MoeLayerWeights),
        Dense(DenseFfnLayerWeights),
    }

    impl LayerFfn {
        const fn byte_len(&self) -> usize {
            match self {
                Self::Moe(m) => m.byte_len(),
                Self::Dense(d) => d.byte_len(),
            }
        }

        fn active_byte_len(&self, num_experts: usize, top_k: usize) -> usize {
            match self {
                Self::Moe(m) => m.active_byte_len(num_experts, top_k),
                Self::Dense(d) => d.byte_len(),
            }
        }
    }

    struct DecoderLayer {
        input_norm: MetalBuffer, // F32 [hidden]
        attn: LayerAttn,
        gdn_state_idx: Option<usize>,
        post_attn_norm: MetalBuffer, // F32 [hidden]
        ffn: LayerFfn,
    }

    struct GdnLayerState {
        conv_state: MetalBuffer, // F32 [4, conv_dim] ring buffer
        rec_state: MetalBuffer,  // F16 [num_v_heads, head_v_dim, head_k_dim]
    }

    struct Qwen4Scratch {
        token: MetalBuffer,
        slot_pos: MetalBuffer,
        h: MetalBuffer,
        norm_h: MetalBuffer,
        attn_delta: MetalBuffer,
        // GDN scratch (fused buffers: gdn_qkvz = [conv_dim + v_dim], gdn_ab = [2 * nv])
        gdn_qkvz: MetalBuffer,
        gdn_ab: MetalBuffer,
        gdn_out: MetalBuffer,
        gdn_part_sq: MetalBuffer,
        // FullAttn scratch (fused buffer: full_qkv = [q_dim*2 + kv_dim*2])
        full_qkv: MetalBuffer,
        q_rot: MetalBuffer,
        q_gate: MetalBuffer,
        full_attn_out: MetalBuffer,
        splitkv_out: MetalBuffer,
        splitkv_lse: MetalBuffer,
        // MoE scratch (fused buffer: router_and_sg = [num_experts + 1])
        router_and_sg: MetalBuffer,
        topk_ids: MetalBuffer,
        topk_weights: MetalBuffer,
        expert_act: MetalBuffer,
        shared_act: MetalBuffer,
        shared_out: MetalBuffer,
        moe_delta: MetalBuffer,
        // Output
        logits: MetalBuffer,
        argmax: MetalBuffer,
        argmax_vals: MetalBuffer,
        argmax_idxs: MetalBuffer,
        dummy: MetalBuffer,
    }

    impl Qwen4Scratch {
        fn new(device: &MetalDevice, cfg: &Qwen4Config) -> anyhow::Result<Self> {
            let h = cfg.hidden_size;
            let conv_dim = cfg.linear_conv_dim().max(4);
            let v_dim = cfg.linear_value_dim().max(4);
            let nv = cfg.linear_num_value_heads.max(1);
            let q_dim = (cfg.num_attention_heads * cfg.head_dim).max(4);
            let kv_dim = (cfg.num_key_value_heads * cfg.head_dim).max(4);
            let splitkv_heads = cfg.num_attention_heads.max(1) * MAX_KV_SPLITS;
            let dense = is_dense_hybrid(cfg);
            let ne = if dense { 1 } else { cfg.num_experts.max(1) };
            let top_k = if dense {
                1
            } else {
                cfg.num_experts_per_tok.max(1)
            };
            let inter = if dense {
                4
            } else {
                cfg.moe_intermediate_size.max(4)
            };
            let dense_inter = if dense {
                dense_intermediate_size(cfg)
            } else {
                0
            };
            let s_inter = cfg.shared_expert_intermediate_size.max(dense_inter).max(4);

            Ok(Self {
                token: device.new_shared_buffer(4)?,
                slot_pos: device.new_shared_buffer(8)?,
                h: device.new_shared_buffer(h * 4)?,
                norm_h: device.new_shared_buffer(h * 4)?,
                attn_delta: device.new_shared_buffer(h * 4)?,
                gdn_qkvz: device.new_shared_buffer((conv_dim + v_dim) * 4)?,
                gdn_ab: device.new_shared_buffer(2 * nv * 4)?,
                gdn_out: device.new_shared_buffer(v_dim * 4)?,
                gdn_part_sq: device.new_shared_buffer(nv * 4 * 4)?,
                full_qkv: device.new_shared_buffer((q_dim * 2 + kv_dim * 2) * 4)?,
                q_rot: device.new_shared_buffer(q_dim * 4)?,
                q_gate: device.new_shared_buffer(q_dim * 4)?,
                full_attn_out: device.new_shared_buffer(q_dim * 4)?,
                splitkv_out: device.new_shared_buffer(splitkv_heads * cfg.head_dim.max(4) * 4)?,
                splitkv_lse: device.new_shared_buffer(splitkv_heads * 8)?,
                router_and_sg: device.new_shared_buffer((ne + 1) * 4)?,
                topk_ids: device.new_shared_buffer(top_k * 4)?,
                topk_weights: device.new_shared_buffer(top_k * 4)?,
                expert_act: device.new_shared_buffer(top_k * inter * 4)?,
                shared_act: device.new_shared_buffer(s_inter * 4)?,
                shared_out: device.new_shared_buffer(h * 4)?,
                moe_delta: device.new_shared_buffer(h * 4)?,
                logits: device.new_shared_buffer(cfg.vocab_size * 4)?,
                argmax: device.new_shared_buffer(4)?,
                argmax_vals: device.new_shared_buffer(ARGMAX_PARTS * 4)?,
                argmax_idxs: device.new_shared_buffer(ARGMAX_PARTS * 4)?,
                dummy: device.new_shared_buffer(64)?,
            })
        }

        const fn total_bytes(&self) -> usize {
            self.token.byte_len()
                + self.slot_pos.byte_len()
                + self.h.byte_len()
                + self.norm_h.byte_len()
                + self.attn_delta.byte_len()
                + self.gdn_qkvz.byte_len()
                + self.gdn_ab.byte_len()
                + self.gdn_out.byte_len()
                + self.gdn_part_sq.byte_len()
                + self.full_qkv.byte_len()
                + self.q_rot.byte_len()
                + self.q_gate.byte_len()
                + self.full_attn_out.byte_len()
                + self.splitkv_out.byte_len()
                + self.splitkv_lse.byte_len()
                + self.router_and_sg.byte_len()
                + self.topk_ids.byte_len()
                + self.topk_weights.byte_len()
                + self.expert_act.byte_len()
                + self.shared_act.byte_len()
                + self.shared_out.byte_len()
                + self.moe_delta.byte_len()
                + self.logits.byte_len()
                + self.argmax.byte_len()
                + self.argmax_vals.byte_len()
                + self.argmax_idxs.byte_len()
                + self.dummy.byte_len()
        }
    }

    fn upload_f32_buf(device: &MetalDevice, data: &[f32]) -> anyhow::Result<MetalBuffer> {
        let mut buf = device.new_shared_buffer(data.len() * 4)?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn upload_f16_from_f32(device: &MetalDevice, data: &[f32]) -> anyhow::Result<MetalBuffer> {
        let bits: Vec<u16> = data
            .par_iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        let mut buf = device.new_shared_buffer(bits.len() * 2)?;
        buf.write_slice(&bits)?;
        Ok(buf)
    }

    fn fill_f16_buf_synthetic(buf: &mut MetalBuffer, seed: u64, scale: f32) {
        // Precompute a 1024-entry table of realistic small f16 bit patterns for fast parallel fill.
        let mut lut = [0u16; 1024];
        for (i, slot) in lut.iter_mut().enumerate() {
            let mut x = seed
                .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            *slot = f16::from_f32(u * scale).to_bits();
        }
        let bytes = buf.as_mut_bytes();
        bytes
            .par_chunks_mut(1 << 20)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let mut h = seed
                    .wrapping_add((chunk_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
                    .wrapping_mul(0x94D0_49BB_1331_11EB);
                for pair in chunk.as_chunks_mut::<2>().0 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let bits = lut[((h >> 54) as usize) & 1023];
                    *pair = bits.to_le_bytes();
                }
            });
    }

    fn fill_q4g64_bufs_synthetic(
        qs: &mut MetalBuffer,
        sb: &mut MetalBuffer,
        seed: u64,
        scale: f32,
    ) {
        // Fill packed 4-bit nibbles directly in parallel (varied non-degenerate nibble patterns).
        qs.as_mut_bytes()
            .par_chunks_mut(1 << 20)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let mut st = seed
                    ^ ((chunk_idx as u64)
                        .wrapping_add(1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15));
                for word in chunk.as_chunks_mut::<8>().0 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *word = st.to_le_bytes();
                }
            });

        // Fill FP16 (scale, bias) pairs so dequantized values are centered around 0 with std ~ scale.
        let mut sb_lut = [0u32; 256];
        for (i, slot) in sb_lut.iter_mut().enumerate() {
            let jitter = 0.75 + 0.5 * ((i as f32) / 255.0);
            let s_val = (scale * 2.0 / 15.0) * jitter;
            let b_val = -7.5 * s_val;
            let pair = Q4G64ScaleBias {
                scale_bits: f16::from_f32(s_val).to_bits(),
                bias_bits: f16::from_f32(b_val).to_bits(),
            };
            *slot = u32::from(pair.scale_bits) | (u32::from(pair.bias_bits) << 16);
        }
        sb.as_mut_bytes()
            .par_chunks_mut(1 << 20)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let mut idx = chunk_idx.wrapping_mul(17);
                for elem in chunk.as_chunks_mut::<4>().0 {
                    let v = sb_lut[idx & 255];
                    *elem = v.to_le_bytes();
                    idx = idx.wrapping_add(1);
                }
            });
    }

    /// Native Apple Silicon Metal runner for Qwen 4 35B-A3B (`GDN + QSA FullAttn + 256-Expert MoE`).
    pub struct MetalQwen4Model {
        _device: MetalDevice,
        info: MetalDeviceInfo,
        queue: MetalCommandQueue,
        _library: MetalLibrary,
        pipelines: HashMap<&'static str, MetalPipeline>,
        cfg: Qwen4Config,
        opts: Qwen4MetalLoadOptions,
        embed_tokens: MetalBuffer, // FP16 [vocab, hidden]
        layers: Vec<DecoderLayer>,
        final_norm: MetalBuffer, // F32 [hidden]
        lm_head: LinearMat,
        gdn_states: Vec<GdnLayerState>,
        kv_cache: Option<MetalKvCache>,
        scratch: Qwen4Scratch,
        summary: Qwen4MetalSummary,
        pos: usize,
        conv_ring_pos: usize,
        last_gpu_time_secs: f64,
    }

    impl MetalQwen4Model {
        /// Builds a [`MetalQwen4Model`] from exact pure-`f32` [`Qwen4F32Weights`] (for exact
        /// parity testing in `Fp16` or `Q4G64`).
        #[expect(
            clippy::too_many_lines,
            reason = "uploads and quantizes all Qwen 4 hybrid GDN, FullAttn, and MoE layer weights"
        )]
        pub fn from_f32_weights(
            cfg: Qwen4Config,
            weights: &Qwen4F32Weights,
            opts: Qwen4MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            validate_qwen4_metal_config(&cfg, opts)?;
            let device = MetalDevice::system_default()?;
            let info = device.info()?;
            let queue = device.new_command_queue()?;
            let library = device.compile_library(EMBEDDED_MSL)?;
            let mut pipelines = HashMap::with_capacity(QWEN4_KERNELS.len());
            for &name in QWEN4_KERNELS {
                pipelines.insert(name, device.new_pipeline(&library, name)?);
            }

            let h = cfg.hidden_size;
            let embed_tokens = upload_f16_from_f32(&device, &weights.embed_tokens)?;
            let final_norm = upload_f32_buf(&device, &weights.final_norm)?;
            let lm_head = LinearMat::from_f32(
                &device,
                &weights.lm_head,
                cfg.vocab_size,
                h,
                opts.weight_format,
            )?;

            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            let mut gdn_states = Vec::new();
            let mut full_layer_count = 0usize;

            for src_layer in &weights.layers {
                let input_norm = upload_f32_buf(&device, &src_layer.input_norm)?;
                let post_attn_norm = upload_f32_buf(&device, &src_layer.post_attn_norm)?;

                let (attn, gdn_state_idx) = match &src_layer.attn {
                    Qwen4F32AttnWeights::Linear(gdn) => {
                        let conv_dim = cfg.linear_conv_dim();
                        let v_dim = cfg.linear_value_dim();
                        let nv = cfg.linear_num_value_heads;
                        let mut qkvz = Vec::with_capacity((conv_dim + v_dim) * h);
                        qkvz.extend_from_slice(&gdn.in_proj_qkv);
                        qkvz.extend_from_slice(&gdn.in_proj_z);
                        let mut ab = Vec::with_capacity(2 * nv * h);
                        ab.extend_from_slice(&gdn.in_proj_a);
                        ab.extend_from_slice(&gdn.in_proj_b);
                        let gdn_w = GdnLayerWeights {
                            in_proj_qkvz: LinearMat::from_f32(
                                &device,
                                &qkvz,
                                conv_dim + v_dim,
                                h,
                                opts.weight_format,
                            )?,
                            in_proj_ab: upload_f16_from_f32(&device, &ab)?,
                            conv1d: upload_f32_buf(&device, &gdn.conv1d)?,
                            a_log: upload_f32_buf(&device, &gdn.a_log)?,
                            dt_bias: upload_f32_buf(&device, &gdn.dt_bias)?,
                            norm: upload_f32_buf(&device, &gdn.norm)?,
                            out_proj: LinearMat::from_f32(
                                &device,
                                &gdn.out_proj,
                                h,
                                v_dim,
                                opts.weight_format,
                            )?,
                        };
                        let idx = gdn_states.len();
                        let mut conv_state = device.new_shared_buffer(4 * conv_dim * 4)?;
                        conv_state.zero_fill();
                        let mut rec_state = device.new_shared_buffer(
                            nv * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 2,
                        )?;
                        rec_state.zero_fill();
                        gdn_states.push(GdnLayerState {
                            conv_state,
                            rec_state,
                        });
                        (LayerAttn::Linear(gdn_w), Some(idx))
                    }
                    Qwen4F32AttnWeights::Full(fa) => {
                        let q_dim = cfg.num_attention_heads * cfg.head_dim;
                        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                        let mut qkv = Vec::with_capacity((q_dim * 2 + kv_dim * 2) * h);
                        qkv.extend_from_slice(&fa.q_proj);
                        qkv.extend_from_slice(&fa.k_proj);
                        qkv.extend_from_slice(&fa.v_proj);
                        let fa_w = FullAttnLayerWeights {
                            full_layer_idx: full_layer_count,
                            qkv_proj: LinearMat::from_f32(
                                &device,
                                &qkv,
                                q_dim * 2 + kv_dim * 2,
                                h,
                                opts.weight_format,
                            )?,
                            o_proj: LinearMat::from_f32(
                                &device,
                                &fa.o_proj,
                                h,
                                q_dim,
                                opts.weight_format,
                            )?,
                            q_norm: upload_f32_buf(&device, &fa.q_norm)?,
                            k_norm: upload_f32_buf(&device, &fa.k_norm)?,
                        };
                        full_layer_count += 1;
                        (LayerAttn::Full(fa_w), None)
                    }
                };

                let ffn = match &src_layer.ffn {
                    Qwen4F32FfnWeights::Dense(dense) => {
                        let d_inter = dense_intermediate_size(&cfg);
                        LayerFfn::Dense(DenseFfnLayerWeights {
                            gate: LinearMat::from_f32(
                                &device,
                                &dense.gate,
                                d_inter,
                                h,
                                opts.weight_format,
                            )?,
                            up: LinearMat::from_f32(
                                &device,
                                &dense.up,
                                d_inter,
                                h,
                                opts.weight_format,
                            )?,
                            down: LinearMat::from_f32(
                                &device,
                                &dense.down,
                                h,
                                d_inter,
                                opts.weight_format,
                            )?,
                        })
                    }
                    Qwen4F32FfnWeights::Moe(src_moe) => {
                        let ne = cfg.num_experts;
                        let inter = cfg.moe_intermediate_size;
                        let s_inter = cfg.shared_expert_intermediate_size;
                        let experts = match opts.weight_format {
                            MetalWeightFormat::Fp16 => ExpertStack::Fp16 {
                                gate: upload_f16_from_f32(&device, &src_moe.expert_gate)?,
                                up: upload_f16_from_f32(&device, &src_moe.expert_up)?,
                                down: upload_f16_from_f32(&device, &src_moe.expert_down)?,
                            },
                            MetalWeightFormat::Q4G64 => {
                                let layout = PackedExpertLayout::new(h, inter)?;
                                let (g_qs_v, g_sb_v) =
                                    quantize_f32_to_q4g64_par(&src_moe.expert_gate, ne * inter, h);
                                let (u_qs_v, u_sb_v) =
                                    quantize_f32_to_q4g64_par(&src_moe.expert_up, ne * inter, h);
                                let (d_qs_v, d_sb_v) =
                                    quantize_f32_to_q4g64_par(&src_moe.expert_down, ne * h, inter);
                                let stride = layout.expert_stride_u32 as usize;
                                let mut packed = device.new_shared_buffer(ne * stride * 4)?;
                                packed.zero_fill();
                                let packed_bytes = packed.as_mut_bytes();
                                packed_bytes
                                    .par_chunks_mut(stride * 4)
                                    .enumerate()
                                    .for_each(|(e, slab)| {
                                        let write_u32s =
                                            |dst_bytes: &mut [u8], off_u32: usize, src: &[u32]| {
                                                let dst = &mut dst_bytes
                                                    [off_u32 * 4..(off_u32 + src.len()) * 4];
                                                for (d, &w) in
                                                    dst.as_chunks_mut::<4>().0.iter_mut().zip(src)
                                                {
                                                    *d = w.to_le_bytes();
                                                }
                                            };
                                        let write_sbs = |dst_bytes: &mut [u8],
                                                         off_u32: usize,
                                                         src: &[Q4G64ScaleBias]| {
                                            let dst = &mut dst_bytes
                                                [off_u32 * 4..(off_u32 + src.len()) * 4];
                                            for (d, sb) in
                                                dst.as_chunks_mut::<4>().0.iter_mut().zip(src)
                                            {
                                                let w = u32::from(sb.scale_bits)
                                                    | (u32::from(sb.bias_bits) << 16);
                                                *d = w.to_le_bytes();
                                            }
                                        };
                                        write_u32s(
                                            slab,
                                            0,
                                            &g_qs_v
                                                [e * layout.gu_qs_u32..(e + 1) * layout.gu_qs_u32],
                                        );
                                        write_u32s(
                                            slab,
                                            layout.up_qs_off as usize,
                                            &u_qs_v
                                                [e * layout.gu_qs_u32..(e + 1) * layout.gu_qs_u32],
                                        );
                                        write_sbs(
                                            slab,
                                            layout.gate_sb_off as usize,
                                            &g_sb_v
                                                [e * layout.gu_sb_u32..(e + 1) * layout.gu_sb_u32],
                                        );
                                        write_sbs(
                                            slab,
                                            layout.up_sb_off as usize,
                                            &u_sb_v
                                                [e * layout.gu_sb_u32..(e + 1) * layout.gu_sb_u32],
                                        );
                                        write_u32s(
                                            slab,
                                            layout.down_qs_off as usize,
                                            &d_qs_v
                                                [e * layout.dn_qs_u32..(e + 1) * layout.dn_qs_u32],
                                        );
                                        write_sbs(
                                            slab,
                                            layout.down_sb_off as usize,
                                            &d_sb_v
                                                [e * layout.dn_sb_u32..(e + 1) * layout.dn_sb_u32],
                                        );
                                    });
                                ExpertStack::Q4G64 { packed, layout }
                            }
                            MetalWeightFormat::Q4 => anyhow::bail!("unsupported Q4"),
                        };

                        let mut router_sg = Vec::with_capacity((ne + 1) * h);
                        router_sg.extend_from_slice(&src_moe.router);
                        router_sg.extend_from_slice(&src_moe.shared_expert_gate);
                        LayerFfn::Moe(MoeLayerWeights {
                            router_and_sg: upload_f16_from_f32(&device, &router_sg)?,
                            experts,
                            shared_gate: LinearMat::from_f32(
                                &device,
                                &src_moe.shared_gate,
                                s_inter,
                                h,
                                opts.weight_format,
                            )?,
                            shared_up: LinearMat::from_f32(
                                &device,
                                &src_moe.shared_up,
                                s_inter,
                                h,
                                opts.weight_format,
                            )?,
                            shared_down: LinearMat::from_f32(
                                &device,
                                &src_moe.shared_down,
                                h,
                                s_inter,
                                opts.weight_format,
                            )?,
                        })
                    }
                };

                layers.push(DecoderLayer {
                    input_norm,
                    attn,
                    gdn_state_idx,
                    post_attn_norm,
                    ffn,
                });
            }

            Self::finish_init(
                device,
                info,
                queue,
                library,
                pipelines,
                cfg,
                opts,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                gdn_states,
                full_layer_count,
            )
        }

        /// Builds a [`MetalQwen4Model`] with realistic synthetic weights directly in unified
        /// memory (supports full 40-layer Qwen 4 35B-A3B in `Q4G64` ~19 GiB with sub-second init!).
        #[expect(
            clippy::too_many_lines,
            reason = "constructs synthetic unified-memory weights for all 40 Qwen 4 hybrid layers"
        )]
        pub fn new_synthetic(
            cfg: Qwen4Config,
            opts: Qwen4MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            validate_qwen4_metal_config(&cfg, opts)?;
            let device = MetalDevice::system_default()?;
            let info = device.info()?;
            let queue = device.new_command_queue()?;
            let library = device.compile_library(EMBEDDED_MSL)?;
            let mut pipelines = HashMap::with_capacity(QWEN4_KERNELS.len());
            for &name in QWEN4_KERNELS {
                pipelines.insert(name, device.new_pipeline(&library, name)?);
            }

            let h = cfg.hidden_size;
            let inv_h = (h as f32).sqrt().recip();
            let mut embed_tokens = device.new_shared_buffer(cfg.vocab_size * h * 2)?;
            fill_f16_buf_synthetic(&mut embed_tokens, 0x101, 0.25);

            let final_norm = upload_f32_buf(&device, &vec![0.0_f32; h])?;
            let lm_head = LinearMat::new_synthetic_direct(
                &device,
                cfg.vocab_size,
                h,
                opts.weight_format,
                0x303,
                0.3 * inv_h,
            )?;

            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            let mut gdn_states = Vec::new();
            let mut full_layer_count = 0usize;

            let dense = is_dense_hybrid(&cfg);
            let dense_inter = dense_intermediate_size(&cfg);
            let inv_dense = (dense_inter.max(1) as f32).sqrt().recip();
            let ne = cfg.num_experts;
            let inter = cfg.moe_intermediate_size;
            let s_inter = cfg.shared_expert_intermediate_size;
            let inv_moe = (inter.max(1) as f32).sqrt().recip();
            let inv_shared = (s_inter.max(1) as f32).sqrt().recip();

            for (l, &ltype) in cfg.layer_types.iter().enumerate() {
                let ls = (l as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
                let input_norm = upload_f32_buf(&device, &vec![0.0_f32; h])?;
                let post_attn_norm = upload_f32_buf(&device, &vec![0.0_f32; h])?;

                let (attn, gdn_state_idx) = match ltype {
                    Qwen4LayerType::LinearAttention => {
                        let conv_dim = cfg.linear_conv_dim();
                        let v_dim = cfg.linear_value_dim();
                        let nv = cfg.linear_num_value_heads;
                        let hv = cfg.linear_value_head_dim;
                        let inv_v = (v_dim as f32).sqrt().recip();

                        let mut in_proj_ab = device.new_shared_buffer(2 * nv * h * 2)?;
                        fill_f16_buf_synthetic(&mut in_proj_ab, ls ^ 0x23, 0.3 * inv_h);

                        let conv_vec = vec![0.25_f32; conv_dim * 4];
                        let a_log_vec = vec![-1.0_f32; nv];
                        let dt_bias_vec = vec![0.1_f32; nv];
                        let norm_vec = vec![1.0_f32; hv];

                        let gdn_w = GdnLayerWeights {
                            in_proj_qkvz: LinearMat::new_synthetic_direct(
                                &device,
                                conv_dim + v_dim,
                                h,
                                opts.weight_format,
                                ls ^ 0x21,
                                0.35 * inv_h,
                            )?,
                            in_proj_ab,
                            conv1d: upload_f32_buf(&device, &conv_vec)?,
                            a_log: upload_f32_buf(&device, &a_log_vec)?,
                            dt_bias: upload_f32_buf(&device, &dt_bias_vec)?,
                            norm: upload_f32_buf(&device, &norm_vec)?,
                            out_proj: LinearMat::new_synthetic_direct(
                                &device,
                                h,
                                v_dim,
                                opts.weight_format,
                                ls ^ 0x29,
                                0.35 * inv_v,
                            )?,
                        };
                        let idx = gdn_states.len();
                        let mut conv_state = device.new_shared_buffer(4 * conv_dim * 4)?;
                        conv_state.zero_fill();
                        let mut rec_state = device.new_shared_buffer(
                            nv * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 2,
                        )?;
                        rec_state.zero_fill();
                        gdn_states.push(GdnLayerState {
                            conv_state,
                            rec_state,
                        });
                        (LayerAttn::Linear(gdn_w), Some(idx))
                    }
                    Qwen4LayerType::FullAttention => {
                        let q_dim = cfg.num_attention_heads * cfg.head_dim;
                        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                        let inv_q = (q_dim as f32).sqrt().recip();
                        let fa_w = FullAttnLayerWeights {
                            full_layer_idx: full_layer_count,
                            qkv_proj: LinearMat::new_synthetic_direct(
                                &device,
                                q_dim * 2 + kv_dim * 2,
                                h,
                                opts.weight_format,
                                ls ^ 0x31,
                                0.35 * inv_h,
                            )?,
                            o_proj: LinearMat::new_synthetic_direct(
                                &device,
                                h,
                                q_dim,
                                opts.weight_format,
                                ls ^ 0x34,
                                0.35 * inv_q,
                            )?,
                            q_norm: upload_f32_buf(&device, &vec![0.0_f32; cfg.head_dim])?,
                            k_norm: upload_f32_buf(&device, &vec![0.0_f32; cfg.head_dim])?,
                        };
                        full_layer_count += 1;
                        (LayerAttn::Full(fa_w), None)
                    }
                };

                let ffn = if dense {
                    LayerFfn::Dense(DenseFfnLayerWeights {
                        gate: LinearMat::new_synthetic_direct(
                            &device,
                            dense_inter,
                            h,
                            opts.weight_format,
                            ls ^ 0x45,
                            0.35 * inv_h,
                        )?,
                        up: LinearMat::new_synthetic_direct(
                            &device,
                            dense_inter,
                            h,
                            opts.weight_format,
                            ls ^ 0x46,
                            0.35 * inv_h,
                        )?,
                        down: LinearMat::new_synthetic_direct(
                            &device,
                            h,
                            dense_inter,
                            opts.weight_format,
                            ls ^ 0x47,
                            0.35 * inv_dense,
                        )?,
                    })
                } else {
                    let mut router_and_sg = device.new_shared_buffer((ne + 1) * h * 2)?;
                    fill_f16_buf_synthetic(&mut router_and_sg, ls ^ 0x41, 0.8 * inv_h);

                    let experts = match opts.weight_format {
                        MetalWeightFormat::Fp16 => {
                            let mut gate = device.new_shared_buffer(ne * inter * h * 2)?;
                            fill_f16_buf_synthetic(&mut gate, ls ^ 0x42, 0.35 * inv_h);
                            let mut up = device.new_shared_buffer(ne * inter * h * 2)?;
                            fill_f16_buf_synthetic(&mut up, ls ^ 0x43, 0.35 * inv_h);
                            let mut down = device.new_shared_buffer(ne * h * inter * 2)?;
                            fill_f16_buf_synthetic(&mut down, ls ^ 0x44, 0.35 * inv_moe);
                            ExpertStack::Fp16 { gate, up, down }
                        }
                        MetalWeightFormat::Q4G64 => {
                            let layout = PackedExpertLayout::new(h, inter)?;
                            let stride = layout.expert_stride_u32 as usize;
                            let mut packed = device.new_shared_buffer(ne * stride * 4)?;

                            let make_sb_lut = |scale: f32| -> [u32; 256] {
                                let mut lut = [0u32; 256];
                                for (i, slot) in lut.iter_mut().enumerate() {
                                    let jitter = 0.75 + 0.5 * ((i as f32) / 255.0);
                                    let s_val = (scale * 2.0 / 15.0) * jitter;
                                    let b_val = -7.5 * s_val;
                                    let pair = Q4G64ScaleBias {
                                        scale_bits: f16::from_f32(s_val).to_bits(),
                                        bias_bits: f16::from_f32(b_val).to_bits(),
                                    };
                                    *slot = u32::from(pair.scale_bits)
                                        | (u32::from(pair.bias_bits) << 16);
                                }
                                lut
                            };
                            let gu_lut = make_sb_lut(0.35 * inv_h);
                            let dn_lut = make_sb_lut(0.35 * inv_moe);

                            packed
                                .as_mut_bytes()
                                .par_chunks_mut(stride * 4)
                                .enumerate()
                                .for_each(|(e, slab)| {
                                    let fill_qs = |dst: &mut [u8], seed: u64| {
                                        let mut st = seed
                                            ^ ((e as u64)
                                                .wrapping_add(1)
                                                .wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                        for word in dst.as_chunks_mut::<8>().0 {
                                            st ^= st << 13;
                                            st ^= st >> 7;
                                            st ^= st << 17;
                                            *word = st.to_le_bytes();
                                        }
                                    };
                                    let fill_sb =
                                        |dst: &mut [u8], lut: &[u32; 256], seed_idx: usize| {
                                            let mut idx = seed_idx;
                                            for elem in dst.as_chunks_mut::<4>().0 {
                                                *elem = lut[idx & 255].to_le_bytes();
                                                idx = idx.wrapping_add(1);
                                            }
                                        };
                                    fill_qs(&mut slab[0..layout.gu_qs_u32 * 4], ls ^ 0x42);
                                    let up_b = (layout.up_qs_off as usize) * 4;
                                    fill_qs(
                                        &mut slab[up_b..up_b + layout.gu_qs_u32 * 4],
                                        ls ^ 0x43,
                                    );
                                    let gsb_b = (layout.gate_sb_off as usize) * 4;
                                    fill_sb(
                                        &mut slab[gsb_b..gsb_b + layout.gu_sb_u32 * 4],
                                        &gu_lut,
                                        e.wrapping_mul(17),
                                    );
                                    let usb_b = (layout.up_sb_off as usize) * 4;
                                    fill_sb(
                                        &mut slab[usb_b..usb_b + layout.gu_sb_u32 * 4],
                                        &gu_lut,
                                        e.wrapping_mul(23),
                                    );
                                    let dqs_b = (layout.down_qs_off as usize) * 4;
                                    fill_qs(
                                        &mut slab[dqs_b..dqs_b + layout.dn_qs_u32 * 4],
                                        ls ^ 0x44,
                                    );
                                    let dsb_b = (layout.down_sb_off as usize) * 4;
                                    fill_sb(
                                        &mut slab[dsb_b..dsb_b + layout.dn_sb_u32 * 4],
                                        &dn_lut,
                                        e.wrapping_mul(31),
                                    );
                                });

                            ExpertStack::Q4G64 { packed, layout }
                        }
                        MetalWeightFormat::Q4 => anyhow::bail!("unsupported Q4"),
                    };

                    LayerFfn::Moe(MoeLayerWeights {
                        router_and_sg,
                        experts,
                        shared_gate: LinearMat::new_synthetic_direct(
                            &device,
                            s_inter,
                            h,
                            opts.weight_format,
                            ls ^ 0x45,
                            0.35 * inv_h,
                        )?,
                        shared_up: LinearMat::new_synthetic_direct(
                            &device,
                            s_inter,
                            h,
                            opts.weight_format,
                            ls ^ 0x46,
                            0.35 * inv_h,
                        )?,
                        shared_down: LinearMat::new_synthetic_direct(
                            &device,
                            h,
                            s_inter,
                            opts.weight_format,
                            ls ^ 0x47,
                            0.35 * inv_shared,
                        )?,
                    })
                };

                layers.push(DecoderLayer {
                    input_norm,
                    attn,
                    gdn_state_idx,
                    post_attn_norm,
                    ffn,
                });
            }

            Self::finish_init(
                device,
                info,
                queue,
                library,
                pipelines,
                cfg,
                opts,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                gdn_states,
                full_layer_count,
            )
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "internal constructor finishing KV cache, scratch, and memory summary accounting"
        )]
        fn finish_init(
            device: MetalDevice,
            info: MetalDeviceInfo,
            queue: MetalCommandQueue,
            library: MetalLibrary,
            pipelines: HashMap<&'static str, MetalPipeline>,
            cfg: Qwen4Config,
            opts: Qwen4MetalLoadOptions,
            embed_tokens: MetalBuffer,
            layers: Vec<DecoderLayer>,
            final_norm: MetalBuffer,
            lm_head: LinearMat,
            gdn_states: Vec<GdnLayerState>,
            full_layer_count: usize,
        ) -> anyhow::Result<Self> {
            let kv_cache = if full_layer_count > 0 {
                let layout = KvCacheLayout::new(
                    1,
                    full_layer_count,
                    opts.capacity,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                )?;
                Some(MetalKvCache::new(&device, layout)?)
            } else {
                None
            };
            let scratch = Qwen4Scratch::new(&device, &cfg)?;

            let mut weight_bytes =
                embed_tokens.byte_len() + final_norm.byte_len() + lm_head.byte_len();
            // Active decode weight bytes: 1 embedding row + final_norm + lm_head + per-layer active
            let mut active_weight_bytes_per_tok =
                cfg.hidden_size * 2 + final_norm.byte_len() + lm_head.byte_len();
            for layer in &layers {
                let attn_bytes = match &layer.attn {
                    LayerAttn::Linear(g) => g.byte_len(),
                    LayerAttn::Full(f) => f.byte_len(),
                };
                let norm_bytes = layer.input_norm.byte_len() + layer.post_attn_norm.byte_len();
                weight_bytes += norm_bytes + attn_bytes + layer.ffn.byte_len();
                active_weight_bytes_per_tok += norm_bytes
                    + attn_bytes
                    + layer
                        .ffn
                        .active_byte_len(cfg.num_experts, cfg.num_experts_per_tok);
            }

            let logical_conv_bytes = 3 * cfg.linear_conv_dim() * 4;
            let gdn_state_bytes: usize = gdn_states
                .iter()
                .map(|s| logical_conv_bytes + s.rec_state.byte_len())
                .sum();
            // Each decode step reads and writes the logical conv_state + rec_state once per GDN layer.
            let gdn_state_rw_bytes_per_tok = gdn_state_bytes * 2;
            let kv_cache_bytes = kv_cache.as_ref().map_or(0, MetalKvCache::total_bytes);
            let kv_bytes_per_ctx_tok =
                full_layer_count * cfg.num_key_value_heads * cfg.head_dim * 2 * 2;
            let total_gpu_bytes =
                weight_bytes + kv_cache_bytes + gdn_state_bytes + scratch.total_bytes();

            let summary = Qwen4MetalSummary {
                num_layers: cfg.num_hidden_layers,
                num_gdn_layers: gdn_states.len(),
                num_full_layers: full_layer_count,
                format: opts.weight_format,
                weight_bytes,
                kv_cache_bytes,
                gdn_state_bytes,
                total_gpu_bytes,
                active_weight_bytes_per_tok,
                gdn_state_rw_bytes_per_tok,
                kv_bytes_per_ctx_tok,
            };

            Ok(Self {
                _device: device,
                info,
                queue,
                _library: library,
                pipelines,
                cfg,
                opts,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                gdn_states,
                kv_cache,
                scratch,
                summary,
                pos: 0,
                conv_ring_pos: 0,
                last_gpu_time_secs: 0.0,
            })
        }

        /// Active Metal device info.
        #[must_use]
        pub const fn device_info(&self) -> &MetalDeviceInfo {
            &self.info
        }

        /// Model hyperparameter configuration.
        #[must_use]
        pub const fn config(&self) -> &Qwen4Config {
            &self.cfg
        }

        /// Unified-memory and active-traffic summary.
        #[must_use]
        pub const fn summary(&self) -> &Qwen4MetalSummary {
            &self.summary
        }

        /// Hardware GPU execution time (seconds) of the most recent decode step.
        #[must_use]
        pub const fn last_gpu_time_secs(&self) -> f64 {
            self.last_gpu_time_secs
        }

        /// Current decode sequence position.
        #[must_use]
        pub const fn position(&self) -> usize {
            self.pos
        }

        /// Resets all GDN conv/recurrent states and sequence position back to 0.
        pub fn reset(&mut self) {
            for st in &mut self.gdn_states {
                st.conv_state.zero_fill();
                st.rec_state.zero_fill();
            }
            if let Some(kv) = &mut self.kv_cache {
                kv.reset_slot(0);
            }
            self.pos = 0;
            self.conv_ring_pos = 0;
        }

        /// Sets the logical decode position for long-context KV benchmarking (`0..capacity`).
        pub fn set_position_for_bench(&mut self, pos: usize) -> anyhow::Result<()> {
            ensure!(
                pos < self.opts.capacity,
                "position {pos} >= KV capacity {}",
                self.opts.capacity
            );
            self.pos = pos;
            if let Some(kv) = &mut self.kv_cache {
                kv.set_position(0, pos);
            }
            Ok(())
        }

        fn pso(&self, name: &'static str) -> anyhow::Result<&MetalPipeline> {
            self.pipelines
                .get(name)
                .with_context(|| format!("missing Metal pipeline '{name}'"))
        }

        fn encode_linear(
            &self,
            batch: &mut MetalCommandBatch,
            x: &MetalBuffer,
            mat: &LinearMat,
            out: &MetalBuffer,
        ) -> anyhow::Result<()> {
            self.encode_linear_sg(batch, x, mat, out, 8)
        }

        fn encode_linear_sg(
            &self,
            batch: &mut MetalCommandBatch,
            x: &MetalBuffer,
            mat: &LinearMat,
            out: &MetalBuffer,
            sg_per_tg: usize,
        ) -> anyhow::Result<()> {
            let rows_per_tg = sg_per_tg * 2;
            match mat {
                LinearMat::Fp16 {
                    w,
                    out_features,
                    in_features,
                } => {
                    let params = LinearF16Params {
                        rows: 1,
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        flags: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_linear_f16_f32")?,
                        &[
                            (x.raw_handle(), 0),
                            (w.raw_handle(), 0),
                            (self.scratch.dummy.raw_handle(), 0),
                            (self.scratch.dummy.raw_handle(), 0),
                            (out.raw_handle(), 0),
                        ],
                        &params,
                        (u32::try_from(out_features.div_ceil(rows_per_tg))?, 1, 1),
                        (32, u32::try_from(sg_per_tg)?, 1),
                    )
                }
                LinearMat::Q4G64 {
                    qs,
                    sb,
                    out_features,
                    in_features,
                    groups_per_row,
                } => {
                    let params = Q4G64LinearExtParams {
                        rows: 1,
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        groups_per_row: u32::try_from(*groups_per_row)?,
                        flags: 0,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    if *out_features <= 2048 {
                        batch.dispatch(
                            self.pso("siphon_linear_q4_g64_2row_u4_f32")?,
                            &[
                                (x.raw_handle(), 0),
                                (qs.raw_handle(), 0),
                                (sb.raw_handle(), 0),
                                (self.scratch.dummy.raw_handle(), 0),
                                (self.scratch.dummy.raw_handle(), 0),
                                (out.raw_handle(), 0),
                            ],
                            &params,
                            (u32::try_from(out_features.div_ceil(4))?, 1, 1),
                            (32, 2, 1),
                        )
                    } else {
                        batch.dispatch(
                            self.pso("siphon_linear_q4_g64_ext_f32")?,
                            &[
                                (x.raw_handle(), 0),
                                (qs.raw_handle(), 0),
                                (sb.raw_handle(), 0),
                                (self.scratch.dummy.raw_handle(), 0),
                                (self.scratch.dummy.raw_handle(), 0),
                                (out.raw_handle(), 0),
                            ],
                            &params,
                            (u32::try_from(out_features.div_ceil(rows_per_tg))?, 1, 1),
                            (32, u32::try_from(sg_per_tg)?, 1),
                        )
                    }
                }
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "internal helper dispatching 1-row FP16 GEMV with explicit dims and SG count"
        )]
        fn encode_fp16_1row_linear(
            &self,
            batch: &mut MetalCommandBatch,
            x: &MetalBuffer,
            w: &MetalBuffer,
            in_features: usize,
            out_features: usize,
            out: &MetalBuffer,
            sg_per_tg: usize,
        ) -> anyhow::Result<()> {
            let params = LinearF16Params {
                rows: 1,
                in_features: u32::try_from(in_features)?,
                out_features: u32::try_from(out_features)?,
                flags: 0,
            };
            batch.dispatch(
                self.pso("siphon_qwen4_linear_f16_1row_f32")?,
                &[
                    (x.raw_handle(), 0),
                    (w.raw_handle(), 0),
                    (out.raw_handle(), 0),
                ],
                &params,
                (u32::try_from(out_features.div_ceil(sg_per_tg))?, 1, 1),
                (32, u32::try_from(sg_per_tg)?, 1),
            )
        }

        fn begin_cmd(&self) -> anyhow::Result<MetalCommandBatch> {
            self.queue.begin_batch()
        }

        #[expect(
            clippy::too_many_lines,
            reason = "encodes concurrent in_proj_ab/qkvz, fused ring-conv+GDN, and out_proj"
        )]
        fn encode_gdn_layer(
            &self,
            batch: &mut MetalCommandBatch,
            gdn: &GdnLayerWeights,
            st: &GdnLayerState,
            conv_ring: u32,
        ) -> anyhow::Result<()> {
            let h = self.cfg.hidden_size;
            let nv = self.cfg.linear_num_value_heads;
            let dv = self.cfg.linear_value_head_dim;
            let dk = self.cfg.linear_key_head_dim;
            let v_dim = self.cfg.linear_value_dim();

            // Wave 1: Single mega-kernel fusing FP16 `in_proj_ab` + Q4G64/FP16 `in_proj_qkvz`!
            // Runs `in_proj_ab` on the first `ab_tgs` TGs alongside `in_proj_qkvz` (zero tail,
            // zero extra dispatch, 100% overlap inside tracked `MTLDispatchTypeSerial`!).
            let ab_out = 2 * nv;
            let sgs_in = 8usize;
            let ab_tgs = ab_out.div_ceil(sgs_in);
            match &gdn.in_proj_qkvz {
                LinearMat::Q4G64 {
                    qs,
                    sb,
                    out_features,
                    groups_per_row,
                    ..
                } => {
                    let qkvz_tgs = out_features.div_ceil(sgs_in * 2);
                    let fp = Qwen4GdnInProjFusedParams {
                        in_features: u32::try_from(h)?,
                        qkvz_out: u32::try_from(*out_features)?,
                        ab_out: u32::try_from(ab_out)?,
                        qkvz_groups_per_row: u32::try_from(*groups_per_row)?,
                        ab_tgs: u32::try_from(ab_tgs)?,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_gdn_in_proj_qkvz_ab_q4g64")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (qs.raw_handle(), 0),
                            (sb.raw_handle(), 0),
                            (gdn.in_proj_ab.raw_handle(), 0),
                            (self.scratch.gdn_qkvz.raw_handle(), 0),
                            (self.scratch.gdn_ab.raw_handle(), 0),
                        ],
                        &fp,
                        (u32::try_from(ab_tgs + qkvz_tgs)?, 1, 1),
                        (32, u32::try_from(sgs_in)?, 1),
                    )?;
                }
                LinearMat::Fp16 {
                    w, out_features, ..
                } => {
                    let qkvz_tgs = out_features.div_ceil(sgs_in * 2);
                    let fp = Qwen4GdnInProjFusedParams {
                        in_features: u32::try_from(h)?,
                        qkvz_out: u32::try_from(*out_features)?,
                        ab_out: u32::try_from(ab_out)?,
                        qkvz_groups_per_row: 0,
                        ab_tgs: u32::try_from(ab_tgs)?,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_gdn_in_proj_qkvz_ab_f16")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (w.raw_handle(), 0),
                            (gdn.in_proj_ab.raw_handle(), 0),
                            (self.scratch.gdn_qkvz.raw_handle(), 0),
                            (self.scratch.gdn_ab.raw_handle(), 0),
                        ],
                        &fp,
                        (u32::try_from(ab_tgs + qkvz_tgs)?, 1, 1),
                        (32, u32::try_from(sgs_in)?, 1),
                    )?;
                }
            }
            batch.barrier()?;

            // Wave 2: Fused ring-buffered conv1d_silu + split-V-head F16 GDN recurrence
            let splits_per_head = if dv >= 128 && dv.is_multiple_of(4) {
                4usize
            } else if dv >= 32 && dv.is_multiple_of(2) {
                2usize
            } else {
                1usize
            };
            let gdn_sgs = if splits_per_head <= 2 { 8u32 } else { 4u32 };
            let gdn_p = Qwen4GdnSplitParams {
                num_k_heads: u32::try_from(self.cfg.linear_num_key_heads)?,
                num_v_heads: u32::try_from(nv)?,
                head_k_dim: u32::try_from(dk)?,
                head_v_dim: u32::try_from(dv)?,
                eps: self.cfg.rms_norm_eps,
                gate_is_sigmoid: u32::from(self.cfg.linear_gate_is_sigmoid()),
                conv_ring,
                splits_per_head: u32::try_from(splits_per_head)?,
            };
            batch.dispatch(
                self.pso("siphon_qwen4_gdn_conv_step_split_f16")?,
                &[
                    (self.scratch.gdn_qkvz.raw_handle(), 0),
                    (gdn.conv1d.raw_handle(), 0),
                    (st.conv_state.raw_handle(), 0),
                    (self.scratch.gdn_ab.raw_handle(), 0),
                    (self.scratch.gdn_ab.raw_handle(), nv * 4),
                    (gdn.a_log.raw_handle(), 0),
                    (gdn.dt_bias.raw_handle(), 0),
                    (gdn.norm.raw_handle(), 0),
                    (st.rec_state.raw_handle(), 0),
                    (self.scratch.gdn_out.raw_handle(), 0),
                    (self.scratch.gdn_part_sq.raw_handle(), 0),
                ],
                &gdn_p,
                (u32::try_from(nv * splits_per_head)?, 1, 1),
                (32, gdn_sgs, 1),
            )?;
            batch.barrier()?;

            // Wave 3: ZERO-TG-MEM, ZERO-BARRIER 1-row/SG uint4 out_proj with inline inv_rms!
            // Launches 512 TGs on M=2048 (SG=4) -> 98.5% 40-core M5 Max wave efficiency!
            let u4_per_head = dv >> 5;
            let u4_head_shift = if u4_per_head.is_power_of_two() && u4_per_head > 1 {
                u4_per_head.trailing_zeros()
            } else {
                0
            };
            match &gdn.out_proj {
                LinearMat::Fp16 {
                    w,
                    out_features,
                    in_features,
                } => {
                    let sg_out = 8usize;
                    let op = Qwen4GdnOutProjParams {
                        in_features: u32::try_from(*in_features)?,
                        out_features: u32::try_from(*out_features)?,
                        groups_per_row: 0,
                        head_v_dim: u32::try_from(dv)?,
                        num_v_heads: u32::try_from(nv)?,
                        splits_per_head: u32::try_from(splits_per_head)?,
                        eps: self.cfg.rms_norm_eps,
                        u2_head_shift: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_gdn_out_proj_rmsnorm_f16")?,
                        &[
                            (self.scratch.gdn_out.raw_handle(), 0),
                            (w.raw_handle(), 0),
                            (self.scratch.gdn_part_sq.raw_handle(), 0),
                            (self.scratch.attn_delta.raw_handle(), 0),
                        ],
                        &op,
                        (u32::try_from(out_features.div_ceil(sg_out * 2))?, 1, 1),
                        (32, u32::try_from(sg_out)?, 1),
                    )
                }
                LinearMat::Q4G64 {
                    qs,
                    sb,
                    out_features,
                    groups_per_row,
                    ..
                } => {
                    let op = Qwen4GdnOutProjParams {
                        in_features: u32::try_from(v_dim)?,
                        out_features: u32::try_from(*out_features)?,
                        groups_per_row: u32::try_from(*groups_per_row)?,
                        head_v_dim: u32::try_from(dv)?,
                        num_v_heads: u32::try_from(nv)?,
                        splits_per_head: u32::try_from(splits_per_head)?,
                        eps: self.cfg.rms_norm_eps,
                        u2_head_shift: u4_head_shift,
                    };
                    if dv == 128 && nv == 32 && splits_per_head == 4 && *groups_per_row == 64 {
                        batch.dispatch(
                            self.pso("siphon_qwen4_gdn_out_proj_rmsnorm_128_q4g64")?,
                            &[
                                (self.scratch.gdn_out.raw_handle(), 0),
                                (qs.raw_handle(), 0),
                                (sb.raw_handle(), 0),
                                (self.scratch.gdn_part_sq.raw_handle(), 0),
                                (self.scratch.attn_delta.raw_handle(), 0),
                            ],
                            &op,
                            (u32::try_from(out_features.div_ceil(4))?, 1, 1),
                            (32, 2, 1),
                        )
                    } else {
                        let sg_out = 4usize;
                        batch.dispatch(
                            self.pso("siphon_qwen4_gdn_out_proj_rmsnorm_q4g64")?,
                            &[
                                (self.scratch.gdn_out.raw_handle(), 0),
                                (qs.raw_handle(), 0),
                                (sb.raw_handle(), 0),
                                (self.scratch.gdn_part_sq.raw_handle(), 0),
                                (self.scratch.attn_delta.raw_handle(), 0),
                            ],
                            &op,
                            (u32::try_from(out_features.div_ceil(sg_out))?, 1, 1),
                            (32, u32::try_from(sg_out)?, 1),
                        )
                    }
                }
            }
        }

        #[expect(
            clippy::too_many_lines,
            reason = "encodes fused QKV projection, partial RoPE + KV write, GQA/Split-KV, sigmoid gate, and o_proj"
        )]
        fn encode_full_attn_layer(
            &self,
            batch: &mut MetalCommandBatch,
            fa: &FullAttnLayerWeights,
            pos: usize,
        ) -> anyhow::Result<()> {
            let kv = self
                .kv_cache
                .as_ref()
                .context("missing KV cache for FullAttention layer")?;
            let nq = self.cfg.num_attention_heads;
            let nkv = self.cfg.num_key_value_heads;
            let hd = self.cfg.head_dim;
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let num_full = self.summary.num_full_layers;

            // Horizontally fused Q(+gate) || K || V projection (SG=8)
            self.encode_linear_sg(
                batch,
                &self.scratch.norm_h,
                &fa.qkv_proj,
                &self.scratch.full_qkv,
                8,
            )?;
            batch.barrier()?;

            // 1+w QK-RMSNorm + Partial NeoX RoPE + F16 KV cache write (`has_q_gate=2` skips
            // copying `q_gate` because gated GQA reads it directly from `full_qkv`!)
            let rope_p = Qwen4RopeKvParams {
                num_q_heads: u32::try_from(nq)?,
                num_kv_heads: u32::try_from(nkv)?,
                head_dim: u32::try_from(hd)?,
                rot_dim: u32::try_from(self.cfg.rotary_dim())?,
                num_full_layers: u32::try_from(num_full)?,
                full_layer_idx: u32::try_from(fa.full_layer_idx)?,
                capacity: u32::try_from(self.opts.capacity)?,
                pos: u32::try_from(pos)?,
                rope_theta: self.cfg.rope_parameters.rope_theta as f32,
                rms_eps: self.cfg.rms_norm_eps,
                has_q_gate: 2,
                slot: 0,
            };
            let rope_kernel = if hd == 256 && self.cfg.rotary_dim() == 64 {
                "siphon_qwen4_rope_kv_write_256_f16"
            } else {
                "siphon_qwen4_rope_kv_write_f16"
            };
            batch.dispatch(
                self.pso(rope_kernel)?,
                &[
                    (self.scratch.full_qkv.raw_handle(), 0),
                    (self.scratch.full_qkv.raw_handle(), q_dim * 2 * 4),
                    (self.scratch.full_qkv.raw_handle(), (q_dim * 2 + kv_dim) * 4),
                    (fa.q_norm.raw_handle(), 0),
                    (fa.k_norm.raw_handle(), 0),
                    (self.scratch.q_rot.raw_handle(), 0),
                    (self.scratch.q_gate.raw_handle(), 0),
                    (kv.k_handle(), 0),
                    (kv.v_handle(), 0),
                ],
                &rope_p,
                (u32::try_from(nq + nkv)?, 1, 1),
                (32, 1, 1),
            )?;
            batch.barrier()?;

            // Gated GQA decode attention (fuses `*= sigmoid(q_gate)` directly into attention output,
            // eliminating standalone `mul_sigmoid` dispatch + barrier; 1-SG zero-TG-barrier fast path
            // for `kv_len < 32`, 8-SG for `32..255`, 2-stage FlashDecoding Split-KV for `>= 256`!)
            let kv_len = pos + 1;
            if kv_len >= SPLIT_KV_MIN_SEQ {
                let num_splits = (kv_len / 64).clamp(2, MAX_KV_SPLITS);
                let sp = GqaSplitKvParams {
                    rows: 1,
                    num_q_heads: u32::try_from(nq)?,
                    num_kv_heads: u32::try_from(nkv)?,
                    head_dim: u32::try_from(hd)?,
                    num_layers: u32::try_from(num_full)?,
                    layer_idx: u32::try_from(fa.full_layer_idx)?,
                    capacity: u32::try_from(self.opts.capacity)?,
                    num_splits: u32::try_from(num_splits)?,
                };
                if hd == 256 && (nq / nkv).is_multiple_of(4) {
                    batch.dispatch(
                        self.pso("siphon_qwen4_gqa4_hd256_splitkv_part_f16")?,
                        &[
                            (self.scratch.q_rot.raw_handle(), 0),
                            (kv.k_handle(), 0),
                            (kv.v_handle(), 0),
                            (self.scratch.slot_pos.raw_handle(), 0),
                            (self.scratch.splitkv_out.raw_handle(), 0),
                            (self.scratch.splitkv_lse.raw_handle(), 0),
                        ],
                        &sp,
                        (u32::try_from(nq / 4)?, u32::try_from(num_splits)?, 1),
                        (32, 1, 1),
                    )?;
                } else if hd == 256 {
                    let group_size = nq / nkv;
                    let q_per_sg = if group_size.is_multiple_of(3) && !group_size.is_multiple_of(4)
                    {
                        3
                    } else {
                        group_size.min(4)
                    };
                    let total_sgs_per_kv = group_size.div_ceil(q_per_sg);
                    let sgs_per_tg = total_sgs_per_kv.min(4);
                    let chunks_per_kv = total_sgs_per_kv.div_ceil(sgs_per_tg);
                    batch.dispatch(
                        self.pso("siphon_qwen4_gqa_hd256_splitkv_part_f16")?,
                        &[
                            (self.scratch.q_rot.raw_handle(), 0),
                            (kv.k_handle(), 0),
                            (kv.v_handle(), 0),
                            (self.scratch.slot_pos.raw_handle(), 0),
                            (self.scratch.splitkv_out.raw_handle(), 0),
                            (self.scratch.splitkv_lse.raw_handle(), 0),
                        ],
                        &sp,
                        (
                            u32::try_from(nkv * chunks_per_kv)?,
                            u32::try_from(num_splits)?,
                            1,
                        ),
                        (32, u32::try_from(sgs_per_tg)?, 1),
                    )?;
                } else {
                    batch.dispatch(
                        self.pso("siphon_gqa_decode_splitkv_part_f16")?,
                        &[
                            (self.scratch.q_rot.raw_handle(), 0),
                            (kv.k_handle(), 0),
                            (kv.v_handle(), 0),
                            (self.scratch.slot_pos.raw_handle(), 0),
                            (self.scratch.splitkv_out.raw_handle(), 0),
                            (self.scratch.splitkv_lse.raw_handle(), 0),
                        ],
                        &sp,
                        (u32::try_from(nq)?, u32::try_from(num_splits)?, 1),
                        (32, 1, 1),
                    )?;
                }
                batch.barrier()?;
                batch.dispatch(
                    self.pso("siphon_qwen4_gqa_splitkv_reduce_gated_f32")?,
                    &[
                        (self.scratch.splitkv_out.raw_handle(), 0),
                        (self.scratch.splitkv_lse.raw_handle(), 0),
                        (self.scratch.full_qkv.raw_handle(), 0),
                        (self.scratch.full_attn_out.raw_handle(), 0),
                    ],
                    &sp,
                    (u32::try_from(nq)?, 1, 1),
                    (32, 1, 1),
                )?;
            } else {
                let dp = GqaDecodeParams {
                    rows: 1,
                    num_q_heads: u32::try_from(nq)?,
                    num_kv_heads: u32::try_from(nkv)?,
                    head_dim: u32::try_from(hd)?,
                    num_layers: u32::try_from(num_full)?,
                    layer_idx: u32::try_from(fa.full_layer_idx)?,
                    capacity: u32::try_from(self.opts.capacity)?,
                    _pad: 0,
                };
                let attn_sgs = if kv_len < 32 { 1u32 } else { 8u32 };
                batch.dispatch(
                    self.pso("siphon_qwen4_gqa_decode_attn_gated_f16")?,
                    &[
                        (self.scratch.q_rot.raw_handle(), 0),
                        (kv.k_handle(), 0),
                        (kv.v_handle(), 0),
                        (self.scratch.slot_pos.raw_handle(), 0),
                        (self.scratch.full_qkv.raw_handle(), 0),
                        (self.scratch.full_attn_out.raw_handle(), 0),
                    ],
                    &dp,
                    (u32::try_from(nq)?, 1, 1),
                    (32, attn_sgs, 1),
                )?;
            }
            batch.barrier()?;

            // Output projection -> `attn_delta` (SG=8)
            self.encode_linear_sg(
                batch,
                &self.scratch.full_attn_out,
                &fa.o_proj,
                &self.scratch.attn_delta,
                8,
            )
        }

        fn encode_gate_up_silu(
            &self,
            batch: &mut MetalCommandBatch,
            gate: &LinearMat,
            up: &LinearMat,
            intermediate_size: usize,
            sg_per_tg: usize,
        ) -> anyhow::Result<()> {
            let h = self.cfg.hidden_size;
            match (gate, up) {
                (LinearMat::Fp16 { w: gw, .. }, LinearMat::Fp16 { w: uw, .. }) => {
                    let p = GateUpParams {
                        rows: 1,
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(intermediate_size)?,
                        _pad: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_fused_gate_up_silu_f16")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (gw.raw_handle(), 0),
                            (uw.raw_handle(), 0),
                            (self.scratch.shared_act.raw_handle(), 0),
                        ],
                        &p,
                        (u32::try_from(intermediate_size.div_ceil(sg_per_tg))?, 1, 1),
                        (32, u32::try_from(sg_per_tg)?, 1),
                    )
                }
                (
                    LinearMat::Q4G64 {
                        qs: gqs,
                        sb: gsb,
                        groups_per_row,
                        ..
                    },
                    LinearMat::Q4G64 {
                        qs: uqs, sb: usb, ..
                    },
                ) => {
                    let p = GateUpQ4G64Params {
                        rows: 1,
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(intermediate_size)?,
                        groups_per_row: u32::try_from(*groups_per_row)?,
                    };
                    batch.dispatch(
                        self.pso("siphon_fused_gate_up_silu_q4_g64")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (gqs.raw_handle(), 0),
                            (gsb.raw_handle(), 0),
                            (uqs.raw_handle(), 0),
                            (usb.raw_handle(), 0),
                            (self.scratch.shared_act.raw_handle(), 0),
                        ],
                        &p,
                        (u32::try_from(intermediate_size.div_ceil(sg_per_tg))?, 1, 1),
                        (32, u32::try_from(sg_per_tg)?, 1),
                    )
                }
                _ => anyhow::bail!("mismatched gate/up weight formats"),
            }
        }

        fn encode_shared_gate_up(
            &self,
            batch: &mut MetalCommandBatch,
            moe: &MoeLayerWeights,
        ) -> anyhow::Result<()> {
            self.encode_gate_up_silu(
                batch,
                &moe.shared_gate,
                &moe.shared_up,
                self.cfg.shared_expert_intermediate_size,
                8,
            )
        }

        fn encode_dense_ffn_block(
            &self,
            batch: &mut MetalCommandBatch,
            dense: &DenseFfnLayerWeights,
        ) -> anyhow::Result<()> {
            let d_inter = dense_intermediate_size(&self.cfg);
            self.encode_gate_up_silu(batch, &dense.gate, &dense.up, d_inter, 8)?;
            batch.barrier()?;
            self.encode_linear(
                batch,
                &self.scratch.shared_act,
                &dense.down,
                &self.scratch.moe_delta,
            )
        }

        #[expect(
            clippy::too_many_lines,
            reason = "dispatches both Fp16 and Q4G64 active top-k expert gate_up_swiglu and down_combine kernels"
        )]
        fn encode_routed_moe_experts(
            &self,
            batch: &mut MetalCommandBatch,
            moe: &MoeLayerWeights,
            add_shared: bool,
        ) -> anyhow::Result<()> {
            let h = self.cfg.hidden_size;
            let inter = self.cfg.moe_intermediate_size;
            let top_k = self.cfg.num_experts_per_tok;

            match &moe.experts {
                ExpertStack::Fp16 { gate, up, down } => {
                    let gu_p = Qwen4MoeGateUpParams {
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(inter)?,
                        groups_per_row: 0,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: 0,
                        up_qs_off: 0,
                        gate_sb_off: 0,
                        up_sb_off: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_gate_up_swiglu_f16")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (gate.raw_handle(), 0),
                            (up.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.expert_act.raw_handle(), 0),
                        ],
                        &gu_p,
                        (u32::try_from(inter.div_ceil(8))?, u32::try_from(top_k)?, 1),
                        (32, 8, 1),
                    )?;
                    batch.barrier()?;
                    let dn_p = Qwen4MoeDownParams {
                        intermediate_size: u32::try_from(inter)?,
                        hidden_size: u32::try_from(h)?,
                        groups_per_row: 0,
                        top_k: u32::try_from(top_k)?,
                        has_add: u32::from(add_shared),
                        expert_stride_u32: 0,
                        down_qs_off: 0,
                        down_sb_off: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_down_combine_f16")?,
                        &[
                            (self.scratch.expert_act.raw_handle(), 0),
                            (down.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.topk_weights.raw_handle(), 0),
                            (self.scratch.shared_out.raw_handle(), 0),
                            (self.scratch.moe_delta.raw_handle(), 0),
                        ],
                        &dn_p,
                        (u32::try_from(h.div_ceil(16))?, 1, 1),
                        (32, 8, 1),
                    )
                }
                ExpertStack::Q4G64 { packed, layout } => {
                    let gu_p = Qwen4MoeGateUpParams {
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(inter)?,
                        groups_per_row: u32::try_from(h / Q4_G64_BLOCK_SIZE)?,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: layout.expert_stride_u32,
                        up_qs_off: layout.up_qs_off,
                        gate_sb_off: layout.gate_sb_off,
                        up_sb_off: layout.up_sb_off,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_gate_up_swiglu_q4g64")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (packed.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.expert_act.raw_handle(), 0),
                        ],
                        &gu_p,
                        (u32::try_from(inter.div_ceil(8))?, u32::try_from(top_k)?, 1),
                        (32, 8, 1),
                    )?;
                    batch.barrier()?;
                    let dn_p = Qwen4MoeDownParams {
                        intermediate_size: u32::try_from(inter)?,
                        hidden_size: u32::try_from(h)?,
                        groups_per_row: u32::try_from(inter / Q4_G64_BLOCK_SIZE)?,
                        top_k: u32::try_from(top_k)?,
                        has_add: u32::from(add_shared),
                        expert_stride_u32: layout.expert_stride_u32,
                        down_qs_off: layout.down_qs_off,
                        down_sb_off: layout.down_sb_off,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_down_combine_q4g64")?,
                        &[
                            (self.scratch.expert_act.raw_handle(), 0),
                            (packed.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.topk_weights.raw_handle(), 0),
                            (self.scratch.shared_out.raw_handle(), 0),
                            (self.scratch.moe_delta.raw_handle(), 0),
                        ],
                        &dn_p,
                        (u32::try_from(h.div_ceil(16))?, 1, 1),
                        (32, 8, 1),
                    )
                }
            }
        }

        #[expect(
            clippy::too_many_lines,
            reason = "encodes router, overlapped top-k + shared_gate_up, zero-TG-mem routed gate_up, and fused-shared down_combine"
        )]
        fn encode_moe_block(
            &self,
            batch: &mut MetalCommandBatch,
            moe: &MoeLayerWeights,
        ) -> anyhow::Result<()> {
            let h = self.cfg.hidden_size;
            let ne = self.cfg.num_experts;
            let top_k = self.cfg.num_experts_per_tok;
            let inter = self.cfg.moe_intermediate_size;
            let s_inter = self.cfg.shared_expert_intermediate_size;
            let sg_byte_off = ne * 4;

            // Wave 1: High-occupancy router+shared_gate ([257, 2048], SG=1 -> 257 TGs = 91.8% 40-core wave eff!)
            self.encode_fp16_1row_linear(
                batch,
                &self.scratch.norm_h,
                &moe.router_and_sg,
                h,
                ne + 1,
                &self.scratch.router_and_sg,
                1,
            )?;
            batch.barrier()?;

            // Fast path for 256-expert Qwen4 35B-A3B where `inter == s_inter`:
            // ONLY 2 more dispatches!
            //   Wave 2: ZERO-TG-MEM mega-kernel `routed_and_shared_gu_256` (inline no-exp top-k +
            //           routed gate_up + shared gate_up on `tgid.y == top_k` -> kills 80 dispatches!)
            //   Wave 3: `down_combine_fused_shared_512` (uint4 half-SG pairs, SG=2 -> 512 TGs!)
            if ne == 256 && inter == s_inter {
                match (
                    &moe.experts,
                    &moe.shared_gate,
                    &moe.shared_up,
                    &moe.shared_down,
                ) {
                    (
                        ExpertStack::Q4G64 { packed, layout },
                        LinearMat::Q4G64 {
                            qs: shared_gate_qs,
                            sb: shared_gate_sb,
                            ..
                        },
                        LinearMat::Q4G64 {
                            qs: shared_up_qs,
                            sb: shared_up_sb,
                            ..
                        },
                        LinearMat::Q4G64 {
                            qs: shared_down_qs,
                            sb: shared_down_sb,
                            groups_per_row: shared_down_gpr,
                            ..
                        },
                    ) => {
                        let gu_p = Qwen4MoeRoutedGateUpParams {
                            in_features: u32::try_from(h)?,
                            intermediate_size: u32::try_from(inter)?,
                            groups_per_row: u32::try_from(h / Q4_G64_BLOCK_SIZE)?,
                            num_experts: 256,
                            top_k: u32::try_from(top_k)?,
                            norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
                            expert_stride_u32: layout.expert_stride_u32,
                            up_qs_off: layout.up_qs_off,
                            gate_sb_off: layout.gate_sb_off,
                            up_sb_off: layout.up_sb_off,
                            _p0: 0,
                            _p1: 0,
                        };
                        let gu_sgs = if inter >= 256 { 2usize } else { 4usize };
                        batch.dispatch(
                            self.pso("siphon_qwen4_moe_routed_and_shared_gu_256_q4g64")?,
                            &[
                                (self.scratch.norm_h.raw_handle(), 0),
                                (packed.raw_handle(), 0),
                                (shared_gate_qs.raw_handle(), 0),
                                (shared_gate_sb.raw_handle(), 0),
                                (shared_up_qs.raw_handle(), 0),
                                (shared_up_sb.raw_handle(), 0),
                                (self.scratch.router_and_sg.raw_handle(), 0),
                                (self.scratch.topk_ids.raw_handle(), 0),
                                (self.scratch.topk_weights.raw_handle(), 0),
                                (self.scratch.expert_act.raw_handle(), 0),
                                (self.scratch.shared_act.raw_handle(), 0),
                            ],
                            &gu_p,
                            (
                                u32::try_from(inter.div_ceil(gu_sgs))?,
                                u32::try_from(top_k + 1)?,
                                1,
                            ),
                            (32, u32::try_from(gu_sgs)?, 1),
                        )?;
                        batch.barrier()?;

                        let dn_p = Qwen4MoeDownFusedParams {
                            intermediate_size: u32::try_from(inter)?,
                            shared_intermediate_size: u32::try_from(s_inter)?,
                            hidden_size: u32::try_from(h)?,
                            groups_per_row: u32::try_from(inter / Q4_G64_BLOCK_SIZE)?,
                            shared_groups_per_row: u32::try_from(*shared_down_gpr)?,
                            top_k: u32::try_from(top_k)?,
                            expert_stride_u32: layout.expert_stride_u32,
                            down_qs_off: layout.down_qs_off,
                            down_sb_off: layout.down_sb_off,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        if inter == 512 && s_inter == 512 && top_k.is_multiple_of(2) {
                            let dn_sgs = if h <= 2560 { 2usize } else { 8usize };
                            return batch.dispatch(
                                self.pso("siphon_qwen4_moe_down_combine_fused_shared_512_q4g64")?,
                                &[
                                    (self.scratch.expert_act.raw_handle(), 0),
                                    (packed.raw_handle(), 0),
                                    (self.scratch.topk_ids.raw_handle(), 0),
                                    (self.scratch.topk_weights.raw_handle(), 0),
                                    (self.scratch.shared_act.raw_handle(), 0),
                                    (shared_down_qs.raw_handle(), 0),
                                    (shared_down_sb.raw_handle(), 0),
                                    (self.scratch.router_and_sg.raw_handle(), sg_byte_off),
                                    (self.scratch.moe_delta.raw_handle(), 0),
                                ],
                                &dn_p,
                                (u32::try_from(h.div_ceil(dn_sgs * 2))?, 1, 1),
                                (32, u32::try_from(dn_sgs)?, 1),
                            );
                        }
                        return batch.dispatch(
                            self.pso("siphon_qwen4_moe_down_combine_fused_shared_q4g64")?,
                            &[
                                (self.scratch.expert_act.raw_handle(), 0),
                                (packed.raw_handle(), 0),
                                (self.scratch.topk_ids.raw_handle(), 0),
                                (self.scratch.topk_weights.raw_handle(), 0),
                                (self.scratch.shared_act.raw_handle(), 0),
                                (shared_down_qs.raw_handle(), 0),
                                (shared_down_sb.raw_handle(), 0),
                                (self.scratch.router_and_sg.raw_handle(), sg_byte_off),
                                (self.scratch.moe_delta.raw_handle(), 0),
                            ],
                            &dn_p,
                            (u32::try_from(h.div_ceil(16))?, 1, 1),
                            (32, 8, 1),
                        );
                    }
                    (
                        ExpertStack::Fp16 { gate, up, down },
                        LinearMat::Fp16 {
                            w: shared_gate_w, ..
                        },
                        LinearMat::Fp16 { w: shared_up_w, .. },
                        LinearMat::Fp16 {
                            w: shared_down_w, ..
                        },
                    ) => {
                        let gu_p = Qwen4MoeRoutedGateUpParams {
                            in_features: u32::try_from(h)?,
                            intermediate_size: u32::try_from(inter)?,
                            groups_per_row: 0,
                            num_experts: 256,
                            top_k: u32::try_from(top_k)?,
                            norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
                            expert_stride_u32: 0,
                            up_qs_off: 0,
                            gate_sb_off: 0,
                            up_sb_off: 0,
                            _p0: 0,
                            _p1: 0,
                        };
                        batch.dispatch(
                            self.pso("siphon_qwen4_moe_routed_and_shared_gu_256_f16")?,
                            &[
                                (self.scratch.norm_h.raw_handle(), 0),
                                (gate.raw_handle(), 0),
                                (up.raw_handle(), 0),
                                (shared_gate_w.raw_handle(), 0),
                                (shared_up_w.raw_handle(), 0),
                                (self.scratch.router_and_sg.raw_handle(), 0),
                                (self.scratch.topk_ids.raw_handle(), 0),
                                (self.scratch.topk_weights.raw_handle(), 0),
                                (self.scratch.expert_act.raw_handle(), 0),
                                (self.scratch.shared_act.raw_handle(), 0),
                            ],
                            &gu_p,
                            (
                                u32::try_from(inter.div_ceil(8))?,
                                u32::try_from(top_k + 1)?,
                                1,
                            ),
                            (32, 8, 1),
                        )?;
                        batch.barrier()?;

                        let dn_p = Qwen4MoeDownFusedParams {
                            intermediate_size: u32::try_from(inter)?,
                            shared_intermediate_size: u32::try_from(s_inter)?,
                            hidden_size: u32::try_from(h)?,
                            groups_per_row: 0,
                            shared_groups_per_row: 0,
                            top_k: u32::try_from(top_k)?,
                            expert_stride_u32: 0,
                            down_qs_off: 0,
                            down_sb_off: 0,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        return batch.dispatch(
                            self.pso("siphon_qwen4_moe_down_combine_fused_shared_f16")?,
                            &[
                                (self.scratch.expert_act.raw_handle(), 0),
                                (down.raw_handle(), 0),
                                (self.scratch.topk_ids.raw_handle(), 0),
                                (self.scratch.topk_weights.raw_handle(), 0),
                                (self.scratch.shared_act.raw_handle(), 0),
                                (shared_down_w.raw_handle(), 0),
                                (self.scratch.router_and_sg.raw_handle(), sg_byte_off),
                                (self.scratch.moe_delta.raw_handle(), 0),
                            ],
                            &dn_p,
                            (u32::try_from(h.div_ceil(16))?, 1, 1),
                            (32, 8, 1),
                        );
                    }
                    _ => anyhow::bail!("mismatched MoE expert / shared weight formats"),
                }
            }

            // General fallback for arbitrary `num_experts` / `s_inter != inter` (e.g., mini unit tests):
            let rt_p = Qwen4MoeRouterParams {
                num_experts: u32::try_from(ne)?,
                top_k: u32::try_from(top_k)?,
                norm_topk_prob: u32::from(self.cfg.norm_topk_prob),
                _pad: 0,
            };
            let rt_kernel = if ne == 256 {
                "siphon_qwen4_moe_router_top8_256_f32"
            } else {
                "siphon_qwen4_moe_router_top8_f32"
            };
            batch.dispatch(
                self.pso(rt_kernel)?,
                &[
                    (self.scratch.router_and_sg.raw_handle(), 0),
                    (self.scratch.topk_ids.raw_handle(), 0),
                    (self.scratch.topk_weights.raw_handle(), 0),
                ],
                &rt_p,
                (1, 1, 1),
                (32, 1, 1),
            )?;
            self.encode_shared_gate_up(batch, moe)?;
            batch.barrier()?;

            // Wave 3: Zero-TG-memory active top-k gate_up_swiglu -> Wave 4: fused routed+shared down_combine (SG=8)
            match &moe.experts {
                ExpertStack::Fp16 { gate, up, down } => {
                    let gu_p = Qwen4MoeGateUpParams {
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(inter)?,
                        groups_per_row: 0,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: 0,
                        up_qs_off: 0,
                        gate_sb_off: 0,
                        up_sb_off: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_gate_up_swiglu_f16")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (gate.raw_handle(), 0),
                            (up.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.expert_act.raw_handle(), 0),
                        ],
                        &gu_p,
                        (u32::try_from(inter.div_ceil(8))?, u32::try_from(top_k)?, 1),
                        (32, 8, 1),
                    )?;
                    batch.barrier()?;

                    let LinearMat::Fp16 { w: shared_w, .. } = &moe.shared_down else {
                        anyhow::bail!("mismatched shared_down format");
                    };
                    let dn_p = Qwen4MoeDownFusedParams {
                        intermediate_size: u32::try_from(inter)?,
                        shared_intermediate_size: u32::try_from(s_inter)?,
                        hidden_size: u32::try_from(h)?,
                        groups_per_row: 0,
                        shared_groups_per_row: 0,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: 0,
                        down_qs_off: 0,
                        down_sb_off: 0,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_down_combine_fused_shared_f16")?,
                        &[
                            (self.scratch.expert_act.raw_handle(), 0),
                            (down.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.topk_weights.raw_handle(), 0),
                            (self.scratch.shared_act.raw_handle(), 0),
                            (shared_w.raw_handle(), 0),
                            (self.scratch.router_and_sg.raw_handle(), sg_byte_off),
                            (self.scratch.moe_delta.raw_handle(), 0),
                        ],
                        &dn_p,
                        (u32::try_from(h.div_ceil(16))?, 1, 1),
                        (32, 8, 1),
                    )
                }
                ExpertStack::Q4G64 { packed, layout } => {
                    let gu_p = Qwen4MoeGateUpParams {
                        in_features: u32::try_from(h)?,
                        intermediate_size: u32::try_from(inter)?,
                        groups_per_row: u32::try_from(h / Q4_G64_BLOCK_SIZE)?,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: layout.expert_stride_u32,
                        up_qs_off: layout.up_qs_off,
                        gate_sb_off: layout.gate_sb_off,
                        up_sb_off: layout.up_sb_off,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_gate_up_swiglu_q4g64")?,
                        &[
                            (self.scratch.norm_h.raw_handle(), 0),
                            (packed.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.expert_act.raw_handle(), 0),
                        ],
                        &gu_p,
                        (u32::try_from(inter.div_ceil(8))?, u32::try_from(top_k)?, 1),
                        (32, 8, 1),
                    )?;
                    batch.barrier()?;

                    let LinearMat::Q4G64 {
                        qs: shared_qs,
                        sb: shared_sb,
                        groups_per_row: shared_gpr,
                        ..
                    } = &moe.shared_down
                    else {
                        anyhow::bail!("mismatched shared_down format");
                    };
                    let dn_p = Qwen4MoeDownFusedParams {
                        intermediate_size: u32::try_from(inter)?,
                        shared_intermediate_size: u32::try_from(s_inter)?,
                        hidden_size: u32::try_from(h)?,
                        groups_per_row: u32::try_from(inter / Q4_G64_BLOCK_SIZE)?,
                        shared_groups_per_row: u32::try_from(*shared_gpr)?,
                        top_k: u32::try_from(top_k)?,
                        expert_stride_u32: layout.expert_stride_u32,
                        down_qs_off: layout.down_qs_off,
                        down_sb_off: layout.down_sb_off,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    batch.dispatch(
                        self.pso("siphon_qwen4_moe_down_combine_fused_shared_q4g64")?,
                        &[
                            (self.scratch.expert_act.raw_handle(), 0),
                            (packed.raw_handle(), 0),
                            (self.scratch.topk_ids.raw_handle(), 0),
                            (self.scratch.topk_weights.raw_handle(), 0),
                            (self.scratch.shared_act.raw_handle(), 0),
                            (shared_qs.raw_handle(), 0),
                            (shared_sb.raw_handle(), 0),
                            (self.scratch.router_and_sg.raw_handle(), sg_byte_off),
                            (self.scratch.moe_delta.raw_handle(), 0),
                        ],
                        &dn_p,
                        (u32::try_from(h.div_ceil(16))?, 1, 1),
                        (32, 8, 1),
                    )
                }
            }
        }

        fn encode_argmax(&self, batch: &mut MetalCommandBatch) -> anyhow::Result<()> {
            if self.cfg.vocab_size > 4096 {
                let ap = ArgmaxPartParams {
                    rows: 1,
                    vocab_size: u32::try_from(self.cfg.vocab_size)?,
                    num_parts: u32::try_from(ARGMAX_PARTS)?,
                    _pad: 0,
                };
                batch.dispatch(
                    self.pso("siphon_argmax_part_f32")?,
                    &[
                        (self.scratch.logits.raw_handle(), 0),
                        (self.scratch.argmax_vals.raw_handle(), 0),
                        (self.scratch.argmax_idxs.raw_handle(), 0),
                    ],
                    &ap,
                    (u32::try_from(ARGMAX_PARTS)?, 1, 1),
                    (256, 1, 1),
                )?;
                batch.barrier()?;
                batch.dispatch(
                    self.pso("siphon_argmax_reduce_f32")?,
                    &[
                        (self.scratch.argmax_vals.raw_handle(), 0),
                        (self.scratch.argmax_idxs.raw_handle(), 0),
                        (self.scratch.argmax.raw_handle(), 0),
                    ],
                    &ap,
                    (1, 1, 1),
                    (128, 1, 1),
                )
            } else {
                let sp = SampleParams {
                    rows: 1,
                    vocab_size: u32::try_from(self.cfg.vocab_size)?,
                    _p0: 0,
                    _p1: 0,
                };
                batch.dispatch(
                    self.pso("siphon_sample_argmax_f32")?,
                    &[
                        (self.scratch.logits.raw_handle(), 0),
                        (self.scratch.argmax.raw_handle(), 0),
                    ],
                    &sp,
                    (1, 1, 1),
                    (256, 1, 1),
                )
            }
        }

        #[expect(
            clippy::too_many_lines,
            reason = "encodes full 40-layer Qwen 4 decode step into a single MTLCommandBuffer"
        )]
        fn run_single_cb_decode(
            &mut self,
            token: u32,
            include_argmax: bool,
        ) -> anyhow::Result<f64> {
            ensure!(
                self.pos < self.opts.capacity,
                "position {} exceeds KV capacity {}",
                self.pos,
                self.opts.capacity
            );
            let pos = self.pos;
            self.scratch.token.write_slice(&[token])?;
            self.scratch
                .slot_pos
                .write_slice(&[0u32, u32::try_from(pos)?])?;

            let h = self.cfg.hidden_size;
            let rms_p = RmsNormParams {
                rows: 1,
                cols: u32::try_from(h)?,
                eps: self.cfg.rms_norm_eps,
                one_plus_weight: 1,
            };

            let conv_ring = u32::try_from(self.conv_ring_pos & 3)?;
            let mut batch = self.begin_cmd()?;

            // 1. Token embedding lookup (FP16 -> F32)
            let emb_p = EmbedF16Params {
                rows: 1,
                vocab_size: u32::try_from(self.cfg.vocab_size)?,
                hidden_size: u32::try_from(h)?,
                scale: 1.0,
            };
            batch.dispatch(
                self.pso("siphon_embed_f16_to_f32")?,
                &[
                    (self.scratch.token.raw_handle(), 0),
                    (self.embed_tokens.raw_handle(), 0),
                    (self.scratch.h.raw_handle(), 0),
                ],
                &emb_p,
                (u32::try_from(h.div_ceil(256))?, 1, 1),
                (256, 1, 1),
            )?;
            batch.barrier()?;

            // Initial input_norm for layer 0 (or final_norm if 0 layers)
            let first_norm = self
                .layers
                .first()
                .map_or(&self.final_norm, |l| &l.input_norm);
            batch.dispatch(
                self.pso("siphon_qwen4_rmsnorm_1p_f32")?,
                &[
                    (self.scratch.h.raw_handle(), 0),
                    (first_norm.raw_handle(), 0),
                    (self.scratch.norm_h.raw_handle(), 0),
                ],
                &rms_p,
                (1, 1, 1),
                (256, 1, 1),
            )?;
            batch.barrier()?;

            // 2. All 40 hybrid decoder layers (30 GDN + 10 FullAttn, each with 256-expert MoE + shared)
            for (l_idx, layer) in self.layers.iter().enumerate() {
                match &layer.attn {
                    LayerAttn::Linear(gdn) => {
                        let st_idx = layer.gdn_state_idx.context("missing GDN state index")?;
                        self.encode_gdn_layer(
                            &mut batch,
                            gdn,
                            &self.gdn_states[st_idx],
                            conv_ring,
                        )?;
                    }
                    LayerAttn::Full(fa) => {
                        self.encode_full_attn_layer(&mut batch, fa, pos)?;
                    }
                }
                batch.barrier()?;

                // Fused residual add (h += attn_delta) + post_attention_layernorm (1 + w)
                batch.dispatch(
                    self.pso("siphon_qwen4_fused_add_rmsnorm_1p_f32")?,
                    &[
                        (self.scratch.h.raw_handle(), 0),
                        (self.scratch.attn_delta.raw_handle(), 0),
                        (layer.post_attn_norm.raw_handle(), 0),
                        (self.scratch.norm_h.raw_handle(), 0),
                    ],
                    &rms_p,
                    (1, 1, 1),
                    (256, 1, 1),
                )?;
                batch.barrier()?;

                // Feed-forward block (Routed+Shared MoE or Dense SwiGLU) -> `moe_delta`
                match &layer.ffn {
                    LayerFfn::Moe(moe) => self.encode_moe_block(&mut batch, moe)?,
                    LayerFfn::Dense(dense) => self.encode_dense_ffn_block(&mut batch, dense)?,
                }
                batch.barrier()?;

                // Fused residual add (h += moe_delta) + next layer input_norm (or final_norm)
                let next_norm = self
                    .layers
                    .get(l_idx + 1)
                    .map_or(&self.final_norm, |nl| &nl.input_norm);
                batch.dispatch(
                    self.pso("siphon_qwen4_fused_add_rmsnorm_1p_f32")?,
                    &[
                        (self.scratch.h.raw_handle(), 0),
                        (self.scratch.moe_delta.raw_handle(), 0),
                        (next_norm.raw_handle(), 0),
                        (self.scratch.norm_h.raw_handle(), 0),
                    ],
                    &rms_p,
                    (1, 1, 1),
                    (256, 1, 1),
                )?;
                batch.barrier()?;
            }

            // 3. Language-model head -> `logits [vocab_size]`
            self.encode_linear(
                &mut batch,
                &self.scratch.norm_h,
                &self.lm_head,
                &self.scratch.logits,
            )?;

            if include_argmax {
                batch.barrier()?;
                self.encode_argmax(&mut batch)?;
            }

            let secs = batch.commit_and_wait()?;
            self.last_gpu_time_secs = secs;
            self.pos += 1;
            self.conv_ring_pos = self.conv_ring_pos.wrapping_add(1);
            if let Some(kv) = &mut self.kv_cache {
                kv.set_position(0, self.pos);
            }
            Ok(secs)
        }

        /// Executes one autoregressive decode step in a single `MTLCommandBuffer` and returns the
        /// full `[vocab_size]` `f32` logit vector.
        pub fn forward_logits(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
            let _ = self.run_single_cb_decode(token, false)?;
            self.scratch.logits.read_f32_at(0, self.cfg.vocab_size)
        }

        /// Executes one autoregressive decode step + GPU argmax in a single `MTLCommandBuffer`
        /// and returns the greedy next token ID (reads back only 4 bytes from unified memory).
        pub fn step_greedy(&mut self, token: u32) -> anyhow::Result<u32> {
            let _ = self.run_single_cb_decode(token, true)?;
            Ok(self.scratch.argmax.read_u32_at(0, 1)?[0])
        }

        /// Measures hardware GPU per-stage execution timings at the current decode position by
        /// executing each stage category across all layers in dedicated batched command buffers
        /// (plus an end-to-end single-CB reference run).
        #[expect(
            clippy::too_many_lines,
            reason = "benchmarks each of the 7 Qwen 4 GPU stage categories in isolated batched command buffers"
        )]
        pub fn profile_decode_stages(
            &mut self,
            token: u32,
            repeats: usize,
        ) -> anyhow::Result<Qwen4StageTimings> {
            let reps = repeats.max(1);
            let pos = self.pos;

            // Prime scratch buffers (especially valid topk_ids / topk_weights / norm_h) with one
            // real decode pass and restore position to `pos`.
            let _ = self.step_greedy(token)?;
            self.set_position_for_bench(pos)?;

            // Measure E2E single command buffer (averaged over `reps`)
            let mut e2e_sum = 0.0_f64;
            for _ in 0..reps {
                self.set_position_for_bench(pos)?;
                let _ = self.step_greedy(token)?;
                e2e_sum += self.last_gpu_time_secs;
            }
            self.set_position_for_bench(pos)?;
            self.scratch.token.write_slice(&[token])?;
            self.scratch
                .slot_pos
                .write_slice(&[0u32, u32::try_from(pos)?])?;

            let h = self.cfg.hidden_size;
            let rms_p = RmsNormParams {
                rows: 1,
                cols: u32::try_from(h)?,
                eps: self.cfg.rms_norm_eps,
                one_plus_weight: 1,
            };
            let emb_p = EmbedF16Params {
                rows: 1,
                vocab_size: u32::try_from(self.cfg.vocab_size)?,
                hidden_size: u32::try_from(h)?,
                scale: 1.0,
            };

            // Stage 1: Embed + all 81 RMSNorms
            let conv_ring = u32::try_from(self.conv_ring_pos & 3)?;
            let mut embed_norm_total = 0.0_f64;
            for _ in 0..reps {
                let mut batch = self.begin_cmd()?;
                batch.dispatch(
                    self.pso("siphon_embed_f16_to_f32")?,
                    &[
                        (self.scratch.token.raw_handle(), 0),
                        (self.embed_tokens.raw_handle(), 0),
                        (self.scratch.h.raw_handle(), 0),
                    ],
                    &emb_p,
                    (u32::try_from(h.div_ceil(256))?, 1, 1),
                    (256, 1, 1),
                )?;
                batch.barrier()?;
                if let Some(first) = self.layers.first() {
                    batch.dispatch(
                        self.pso("siphon_qwen4_rmsnorm_1p_f32")?,
                        &[
                            (self.scratch.h.raw_handle(), 0),
                            (first.input_norm.raw_handle(), 0),
                            (self.scratch.norm_h.raw_handle(), 0),
                        ],
                        &rms_p,
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
                for (i, layer) in self.layers.iter().enumerate() {
                    batch.barrier()?;
                    batch.dispatch(
                        self.pso("siphon_qwen4_fused_add_rmsnorm_1p_f32")?,
                        &[
                            (self.scratch.h.raw_handle(), 0),
                            (self.scratch.attn_delta.raw_handle(), 0),
                            (layer.post_attn_norm.raw_handle(), 0),
                            (self.scratch.norm_h.raw_handle(), 0),
                        ],
                        &rms_p,
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                    batch.barrier()?;
                    let next_norm = self
                        .layers
                        .get(i + 1)
                        .map_or(&self.final_norm, |nl| &nl.input_norm);
                    batch.dispatch(
                        self.pso("siphon_qwen4_fused_add_rmsnorm_1p_f32")?,
                        &[
                            (self.scratch.h.raw_handle(), 0),
                            (self.scratch.moe_delta.raw_handle(), 0),
                            (next_norm.raw_handle(), 0),
                            (self.scratch.norm_h.raw_handle(), 0),
                        ],
                        &rms_p,
                        (1, 1, 1),
                        (256, 1, 1),
                    )?;
                }
                embed_norm_total += batch.commit_and_wait()?;
            }

            // Stage 2: All GDN layers (30L)
            let mut gdn_total = 0.0_f64;
            if self.summary.num_gdn_layers > 0 {
                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerAttn::Linear(gdn) = &layer.attn {
                            let st_idx = layer.gdn_state_idx.context("missing GDN state")?;
                            self.encode_gdn_layer(
                                &mut batch,
                                gdn,
                                &self.gdn_states[st_idx],
                                conv_ring,
                            )?;
                            batch.barrier()?;
                        }
                    }
                    gdn_total += batch.commit_and_wait()?;
                }
            }

            // Stage 3: All FullAttn layers (10L)
            let mut full_total = 0.0_f64;
            if self.summary.num_full_layers > 0 {
                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerAttn::Full(fa) = &layer.attn {
                            self.encode_full_attn_layer(&mut batch, fa, pos)?;
                            batch.barrier()?;
                        }
                    }
                    full_total += batch.commit_and_wait()?;
                }
            }

            // Stage 4-6: FFN stages (MoE Router + Routed + Shared, or Dense SwiGLU)
            let mut router_total = 0.0_f64;
            let mut expert_total = 0.0_f64;
            let mut shared_total = 0.0_f64;
            let mut dense_ffn_total = 0.0_f64;

            if is_dense_hybrid(&self.cfg) {
                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerFfn::Dense(dense) = &layer.ffn {
                            self.encode_dense_ffn_block(&mut batch, dense)?;
                            batch.barrier()?;
                        }
                    }
                    dense_ffn_total += batch.commit_and_wait()?;
                }
            } else {
                let ne = self.cfg.num_experts;
                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerFfn::Moe(moe) = &layer.ffn {
                            self.encode_fp16_1row_linear(
                                &mut batch,
                                &self.scratch.norm_h,
                                &moe.router_and_sg,
                                h,
                                ne + 1,
                                &self.scratch.router_and_sg,
                                1,
                            )?;
                            batch.barrier()?;
                        }
                    }
                    router_total += batch.commit_and_wait()?;
                }

                let mut moe_full_total = 0.0_f64;
                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerFfn::Moe(moe) = &layer.ffn {
                            self.encode_moe_block(&mut batch, moe)?;
                            batch.barrier()?;
                        }
                    }
                    moe_full_total += batch.commit_and_wait()?;
                }

                for _ in 0..reps {
                    let mut batch = self.begin_cmd()?;
                    for layer in &self.layers {
                        if let LayerFfn::Moe(moe) = &layer.ffn {
                            self.encode_routed_moe_experts(&mut batch, moe, true)?;
                            batch.barrier()?;
                        }
                    }
                    expert_total += batch.commit_and_wait()?;
                }

                let fused_experts_total = (moe_full_total - router_total).max(0.0);
                if fused_experts_total >= expert_total {
                    shared_total = fused_experts_total - expert_total;
                } else {
                    expert_total = fused_experts_total;
                    shared_total = 0.0;
                }
            }

            // Stage 7: LM Head + Argmax
            let mut lm_head_total = 0.0_f64;
            for _ in 0..reps {
                let mut batch = self.begin_cmd()?;
                self.encode_linear(
                    &mut batch,
                    &self.scratch.norm_h,
                    &self.lm_head,
                    &self.scratch.logits,
                )?;
                batch.barrier()?;
                self.encode_argmax(&mut batch)?;
                lm_head_total += batch.commit_and_wait()?;
            }

            let d = reps as f64;
            Ok(Qwen4StageTimings {
                e2e_single_cb_secs: e2e_sum / d,
                embed_and_norm_secs: embed_norm_total / d,
                gdn_secs: gdn_total / d,
                full_attn_secs: full_total / d,
                router_secs: router_total / d,
                routed_moe_secs: expert_total / d,
                shared_expert_secs: shared_total / d,
                dense_ffn_secs: dense_ffn_total / d,
                lm_head_secs: lm_head_total / d,
            })
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod stub_impl {
    use anyhow::bail;
    use siphon::Qwen4Config;

    use super::{Qwen4F32Weights, Qwen4MetalLoadOptions, Qwen4MetalSummary, Qwen4StageTimings};

    /// Portable non-macOS stub for [`MetalQwen4Model`].
    pub struct MetalQwen4Model;

    impl MetalQwen4Model {
        /// Returns an informative error on non-macOS hosts.
        pub fn from_f32_weights(
            _cfg: Qwen4Config,
            _weights: &Qwen4F32Weights,
            _opts: Qwen4MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            bail!("Metal backend is only available on macOS")
        }

        /// Returns an informative error on non-macOS hosts.
        pub fn new_synthetic(
            _cfg: Qwen4Config,
            _opts: Qwen4MetalLoadOptions,
        ) -> anyhow::Result<Self> {
            bail!("Metal backend is only available on macOS")
        }

        /// Unreachable stub.
        #[must_use]
        pub fn summary(&self) -> &Qwen4MetalSummary {
            unreachable!("MetalQwen4Model cannot be constructed on non-macOS")
        }

        /// Unreachable stub.
        pub fn forward_logits(&mut self, _token: u32) -> anyhow::Result<Vec<f32>> {
            bail!("Metal backend is only available on macOS")
        }

        /// Unreachable stub.
        pub fn step_greedy(&mut self, _token: u32) -> anyhow::Result<u32> {
            bail!("Metal backend is only available on macOS")
        }

        /// Unreachable stub.
        pub fn profile_decode_stages(
            &mut self,
            _token: u32,
            _repeats: usize,
        ) -> anyhow::Result<Qwen4StageTimings> {
            bail!("Metal backend is only available on macOS")
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::MetalQwen4Model;
#[cfg(not(target_os = "macos"))]
pub use stub_impl::MetalQwen4Model;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    fn mini_qwen4_config(gate_type: &str) -> Qwen4Config {
        Qwen4Config {
            hidden_size: 128,
            num_hidden_layers: 2,
            vocab_size: 128,
            eos_token_id: TokenIdOrList::Single(1),
            bos_token_id: Some(0),
            layer_types: vec![
                Qwen4LayerType::LinearAttention,
                Qwen4LayerType::FullAttention,
            ],
            hc_count: 4,
            hc_lowrank: 32,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 2048,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 32,
            indexer_compress_ratio: 4,
            indexer_budget: 256,
            partial_rotary_factor: 0.5,
            rope_parameters: Qwen4RopeParameters {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.5,
                mrope_section: [6, 5, 5],
                mrope_interleaved: true,
            },
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 4,
            linear_key_head_dim: 32,
            linear_num_value_heads: 8,
            linear_value_head_dim: 32,
            output_gate_type: Some(gate_type.to_owned()),
            num_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: 64,
            norm_topk_prob: true,
            ple_layer_ids: vec![],
            ple_embed_dim: None,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 4,
            ngram_vocab_size_base: 1000,
            split_ngram_parts: 1,
            make_ngram_vocab_size_divisible_by: 64,
            seed: 42,
            mtp_num_hidden_layers: 0,
        }
    }

    #[test]
    fn canonical_qwen4_35b_a3b_config_is_valid() {
        let cfg = qwen4_35b_a3b_config();
        cfg.validate()
            .expect("canonical Qwen4 35B-A3B config valid");
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.num_linear_attention_layers(), 30);
        assert_eq!(cfg.num_full_attention_layers(), 10);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert_eq!(cfg.linear_conv_dim(), 8192);
        assert_eq!(cfg.rotary_dim(), 64);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen4_fp16_matches_f32_reference_exact_multistep() {
        for gate_type in ["silu", "sigmoid"] {
            let cfg = mini_qwen4_config(gate_type);
            let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xCAFE_BABE_1234);
            let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
            let mut gpu = MetalQwen4Model::from_f32_weights(
                cfg,
                &weights,
                Qwen4MetalLoadOptions {
                    capacity: 64,
                    weight_format: MetalWeightFormat::Fp16,
                },
            )
            .expect("init MetalQwen4Model FP16");

            let mut tok = 7u32;
            let mut worst_diff = 0.0_f32;
            let mut min_cos = 1.0_f64;
            for step in 0..6 {
                let ref_logits = cpu_ref.forward_token(tok);
                let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
                let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
                worst_diff = worst_diff.max(max_diff);
                min_cos = min_cos.min(cos);
                let ref_tok = argmax_f32(&ref_logits);
                let gpu_tok = argmax_f32(&gpu_logits);
                assert!(
                    max_diff < 2e-3,
                    "FP16 ({gate_type}) step {step}: max_diff {max_diff:.6} >= 2e-3 (cos={cos:.6})"
                );
                assert!(
                    cos > 0.9999,
                    "FP16 ({gate_type}) step {step}: cos_sim {cos:.6} <= 0.9999 (max_diff={max_diff:.6})"
                );
                assert_eq!(
                    ref_tok, gpu_tok,
                    "FP16 ({gate_type}) step {step}: greedy token mismatch (ref={ref_tok}, gpu={gpu_tok})"
                );
                tok = ref_tok;
            }
            println!(
                "Metal Qwen4 FP16 ({gate_type}) 6-step parity: worst_max_diff={worst_diff:.6}, min_cos_sim={min_cos:.6}"
            );

            // Also verify `step_greedy` (GPU argmax) matches `forward_logits` after reset.
            gpu.reset();
            let mut cpu_ref2 = Qwen4F32Reference::new(gpu.config().clone(), weights);
            let mut tok2 = 7u32;
            for step in 0..4 {
                let ref_tok = argmax_f32(&cpu_ref2.forward_token(tok2));
                let gpu_tok = gpu.step_greedy(tok2).expect("gpu step_greedy");
                assert_eq!(
                    ref_tok, gpu_tok,
                    "FP16 ({gate_type}) step_greedy {step}: mismatch ref={ref_tok} vs gpu={gpu_tok}"
                );
                tok2 = ref_tok;
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen4_q4g64_matches_f32_reference_multistep() {
        let cfg = mini_qwen4_config("silu");
        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xDEAD_BEEF_5678);
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 64,
                weight_format: MetalWeightFormat::Q4G64,
            },
        )
        .expect("init MetalQwen4Model Q4G64");

        let mut tok = 11u32;
        let mut worst_diff = 0.0_f32;
        let mut min_cos = 1.0_f64;
        for step in 0..5 {
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
            worst_diff = worst_diff.max(max_diff);
            min_cos = min_cos.min(cos);
            let ref_tok = argmax_f32(&ref_logits);
            let gpu_tok = argmax_f32(&gpu_logits);
            assert!(
                cos > 0.995,
                "Q4G64 step {step}: cos_sim {cos:.6} <= 0.995 (max_diff={max_diff:.6})"
            );
            assert_eq!(
                ref_tok, gpu_tok,
                "Q4G64 step {step}: greedy token mismatch (ref={ref_tok}, gpu={gpu_tok}, cos={cos:.6})"
            );
            tok = ref_tok;
        }
        println!(
            "Metal Qwen4 Q4G64 5-step parity: min_cos_sim={min_cos:.6}, worst_max_diff={worst_diff:.6}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen4_q4g64_inter512_fastpath_matches_f32_reference() {
        // Specifically exercises the `moe_intermediate_size == 512` (u2_per_row == 32)
        // 2x expert-unrolled fast path in `siphon_qwen4_moe_down_combine_q4g64`
        // AND `head_dim == 128` GDN + `head_dim == 256` FullAttn fast paths!
        let mut cfg = mini_qwen4_config("silu");
        cfg.hidden_size = 256;
        cfg.head_dim = 256;
        cfg.partial_rotary_factor = 0.25;
        cfg.rope_parameters.partial_rotary_factor = 0.25;
        cfg.linear_num_key_heads = 2;
        cfg.linear_key_head_dim = 128;
        cfg.linear_num_value_heads = 4;
        cfg.linear_value_head_dim = 128;
        cfg.num_experts = 16;
        cfg.num_experts_per_tok = 8;
        cfg.moe_intermediate_size = 512;
        cfg.shared_expert_intermediate_size = 512;

        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xFACE_FEED_4242);

        // First verify exact FP16 parity on the production head_dim=128/256 & inter=512 geometry.
        {
            let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
            let mut gpu_fp16 = MetalQwen4Model::from_f32_weights(
                cfg.clone(),
                &weights,
                Qwen4MetalLoadOptions {
                    capacity: 64,
                    weight_format: MetalWeightFormat::Fp16,
                },
            )
            .expect("init MetalQwen4Model FP16 inter512");
            let mut tok = 5u32;
            let mut worst_diff = 0.0_f32;
            let mut min_cos = 1.0_f64;
            for step in 0..3 {
                let ref_logits = cpu_ref.forward_token(tok);
                let gpu_logits = gpu_fp16.forward_logits(tok).expect("gpu fp16 logits");
                let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
                worst_diff = worst_diff.max(max_diff);
                min_cos = min_cos.min(cos);
                let ref_tok = argmax_f32(&ref_logits);
                let gpu_tok = argmax_f32(&gpu_logits);
                assert!(
                    max_diff < 2e-3 && cos > 0.9999 && ref_tok == gpu_tok,
                    "FP16 inter512 step {step}: max_diff={max_diff:.6}, cos={cos:.6}, ref={ref_tok}, gpu={gpu_tok}"
                );
                tok = ref_tok;
            }
            println!(
                "Metal Qwen4 FP16 (hd128/256, inter512) 3-step parity: worst_max_diff={worst_diff:.6}, min_cos_sim={min_cos:.6}"
            );
        }

        // Now verify Q4G64 `u2_per_row == 32` 2x-expert-unrolled fast path cosine similarity > 0.996.
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 64,
                weight_format: MetalWeightFormat::Q4G64,
            },
        )
        .expect("init MetalQwen4Model Q4G64 inter512");

        let mut tok = 5u32;
        let mut min_cos = 1.0_f64;
        for step in 0..3 {
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
            min_cos = min_cos.min(cos);
            assert!(
                cos > 0.996,
                "Q4G64 inter512 step {step}: cos_sim {cos:.6} <= 0.996 (max_diff={max_diff:.6})"
            );
            tok = argmax_f32(&ref_logits);
        }
        println!("Metal Qwen4 Q4G64 (hd128/256, inter512) 3-step parity: min_cos_sim={min_cos:.6}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen4_gqa4_hd256_splitkv_exact_parity() {
        // Exercises `siphon_qwen4_gqa4_hd256_splitkv_part_f16` across `pos = 256..260`
        // (head_dim=256, GQA-8 = 8 Q / 1 KV, partial_rotary_factor=0.25 -> rot_dim=64).
        let mut cfg = mini_qwen4_config("silu");
        cfg.hidden_size = 64;
        cfg.num_hidden_layers = 1;
        cfg.layer_types = vec![Qwen4LayerType::FullAttention];
        cfg.vocab_size = 64;
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 256;
        cfg.partial_rotary_factor = 0.25;
        cfg.rope_parameters.partial_rotary_factor = 0.25;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.moe_intermediate_size = 64;
        cfg.shared_expert_intermediate_size = 64;

        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xABCD_1234_9876);
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 300,
                weight_format: MetalWeightFormat::Fp16,
            },
        )
        .expect("init MetalQwen4Model split-KV hd256");

        let mut worst_diff = 0.0_f32;
        let mut min_cos = 1.0_f64;
        for step in 0..260u32 {
            let tok = (step * 7 + 3) % 64;
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            if step >= 255 {
                let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
                worst_diff = worst_diff.max(max_diff);
                min_cos = min_cos.min(cos);
                assert!(
                    max_diff < 2e-3 && cos > 0.9999,
                    "Split-KV hd256 step {step}: max_diff={max_diff:.6}, cos={cos:.6}"
                );
                assert_eq!(
                    argmax_f32(&ref_logits),
                    argmax_f32(&gpu_logits),
                    "Split-KV hd256 step {step}: token mismatch"
                );
            }
        }
        println!(
            "Metal Qwen4 GQA-8 hd256 Split-KV (pos=255..260) parity: worst_max_diff={worst_diff:.6}, min_cos_sim={min_cos:.6}"
        );
    }

    #[test]
    fn canonical_qwen27b_config_is_valid() {
        let cfg = qwen27b_config();
        cfg.validate().expect("canonical Qwen 27B config valid");
        assert!(is_dense_hybrid(&cfg));
        assert_eq!(cfg.num_hidden_layers, 64);
        assert_eq!(cfg.num_linear_attention_layers(), 48);
        assert_eq!(cfg.num_full_attention_layers(), 16);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(dense_intermediate_size(&cfg), 17_408);
        assert_eq!(cfg.num_experts, 0);
        assert_eq!(cfg.num_experts_per_tok, 0);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 4);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rotary_dim(), 64);
        assert_eq!(cfg.linear_num_key_heads, 16);
        assert_eq!(cfg.linear_num_value_heads, 48);
        assert_eq!(cfg.linear_key_head_dim, 128);
        assert_eq!(cfg.linear_value_head_dim, 128);
        assert_eq!(cfg.linear_conv_dim(), 10_240);
        assert_eq!(cfg.linear_value_dim(), 6144);
        assert_eq!(cfg.vocab_size, 248_320);
    }

    #[cfg(target_os = "macos")]
    fn mini_qwen27b_dense_config() -> Qwen4Config {
        Qwen27bConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            full_attention_interval: 2,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            num_attention_heads: 6,
            num_key_value_heads: 1,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 6,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            output_gate_type: "silu".to_owned(),
        }
        .to_qwen4_config()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen27b_dense_fp16_matches_f32_reference_exact_multistep() {
        // 2-layer dense-hybrid Qwen 27B geometry:
        // L0: GDN with 3:1 V:K ratio (2K/6V, dk=128, dv=128) + dense SwiGLU
        // L1: Gated GQA-6 (6Q/1KV, hd=256, partial RoPE 0.25 -> rot_dim=64) + dense SwiGLU
        let cfg = mini_qwen27b_dense_config();
        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0x27B0_F160_1234);
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 64,
                weight_format: MetalWeightFormat::Fp16,
            },
        )
        .expect("init MetalQwen4Model Qwen27B dense FP16");

        let mut tok = 9u32;
        let mut worst_diff = 0.0_f32;
        let mut min_cos = 1.0_f64;
        for step in 0..5 {
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
            worst_diff = worst_diff.max(max_diff);
            min_cos = min_cos.min(cos);
            let ref_tok = argmax_f32(&ref_logits);
            let gpu_tok = argmax_f32(&gpu_logits);
            assert!(
                max_diff < 2e-3,
                "Qwen27B FP16 step {step}: max_diff {max_diff:.6} >= 2e-3 (cos={cos:.6})"
            );
            assert!(
                cos >= 0.9999,
                "Qwen27B FP16 step {step}: cos_sim {cos:.6} < 0.9999 (max_diff={max_diff:.6})"
            );
            assert_eq!(
                ref_tok, gpu_tok,
                "Qwen27B FP16 step {step}: greedy token mismatch (ref={ref_tok}, gpu={gpu_tok})"
            );
            tok = ref_tok;
        }
        println!(
            "Metal Qwen27B Dense FP16 5-step parity: worst_max_diff={worst_diff:.6}, min_cos_sim={min_cos:.6}"
        );

        // Also verify GPU argmax `step_greedy` matches after reset.
        gpu.reset();
        let mut cpu_ref2 = Qwen4F32Reference::new(gpu.config().clone(), weights);
        let mut tok2 = 9u32;
        for step in 0..5 {
            let ref_tok = argmax_f32(&cpu_ref2.forward_token(tok2));
            let gpu_tok = gpu.step_greedy(tok2).expect("gpu step_greedy");
            assert_eq!(
                ref_tok, gpu_tok,
                "Qwen27B FP16 step_greedy {step}: mismatch ref={ref_tok} vs gpu={gpu_tok}"
            );
            tok2 = ref_tok;
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen27b_dense_q4g64_matches_f32_reference_multistep() {
        let cfg = mini_qwen27b_dense_config();
        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xDEAD_BEEF_27B0);
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 64,
                weight_format: MetalWeightFormat::Q4G64,
            },
        )
        .expect("init MetalQwen4Model Qwen27B dense Q4G64");

        let mut tok = 13u32;
        let mut worst_diff = 0.0_f32;
        let mut min_cos = 1.0_f64;
        for step in 0..5 {
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
            worst_diff = worst_diff.max(max_diff);
            min_cos = min_cos.min(cos);
            let ref_tok = argmax_f32(&ref_logits);
            let gpu_tok = argmax_f32(&gpu_logits);
            assert!(
                cos >= 0.995,
                "Qwen27B Q4G64 step {step}: cos_sim {cos:.6} < 0.995 (max_diff={max_diff:.6})"
            );
            assert_eq!(
                ref_tok, gpu_tok,
                "Qwen27B Q4G64 step {step}: greedy token mismatch (ref={ref_tok}, gpu={gpu_tok}, cos={cos:.6})"
            );
            tok = ref_tok;
        }
        println!(
            "Metal Qwen27B Dense Q4G64 5-step parity: min_cos_sim={min_cos:.6}, worst_max_diff={worst_diff:.6}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen27b_gqa6_hd256_splitkv_exact_parity() {
        // Exercises `siphon_qwen4_gqa_hd256_splitkv_part_f16` (GQA-6 = 6 Q / 1 KV,
        // head_dim=256, partial_rotary_factor=0.25 -> rot_dim=64, dense SwiGLU)
        // across `pos = 256..=260` (kv_len = 257..=261 >= SPLIT_KV_MIN_SEQ).
        let cfg = Qwen27bConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 1,
            full_attention_interval: 1,
            vocab_size: 64,
            rms_norm_eps: 1e-6,
            num_attention_heads: 6,
            num_key_value_heads: 1,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_conv_kernel_dim: 4,
            linear_num_key_heads: 2,
            linear_num_value_heads: 6,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            output_gate_type: "silu".to_owned(),
        }
        .to_qwen4_config();

        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0x27B6_60A6_9876);
        let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
        let mut gpu = MetalQwen4Model::from_f32_weights(
            cfg,
            &weights,
            Qwen4MetalLoadOptions {
                capacity: 300,
                weight_format: MetalWeightFormat::Fp16,
            },
        )
        .expect("init MetalQwen4Model Qwen27B GQA-6 split-KV hd256");

        let mut worst_diff = 0.0_f32;
        let mut min_cos = 1.0_f64;
        for pos in 0..=260u32 {
            let tok = (pos * 11 + 5) % 64;
            let ref_logits = cpu_ref.forward_token(tok);
            let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
            if pos >= 256 {
                let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
                worst_diff = worst_diff.max(max_diff);
                min_cos = min_cos.min(cos);
                assert!(
                    max_diff < 1e-3 && cos > 0.9999,
                    "Qwen27B GQA-6 Split-KV hd256 pos={pos}: max_diff={max_diff:.6}, cos={cos:.6}"
                );
                assert_eq!(
                    argmax_f32(&ref_logits),
                    argmax_f32(&gpu_logits),
                    "Qwen27B GQA-6 Split-KV hd256 pos={pos}: token mismatch"
                );
            }
        }
        println!(
            "Metal Qwen27B GQA-6 hd256 Split-KV (pos=256..260) parity: worst_max_diff={worst_diff:.6}, min_cos_sim={min_cos:.6}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_qwen4_256e_and_2stage_argmax_exact_parity() {
        // Exercises EVERY Qwen 4 35B-A3B production fast-path kernel in both FP16 & Q4G64:
        // - `siphon_qwen4_gdn_in_proj_qkvz_ab_{q4g64,f16}`
        // - `siphon_qwen4_gdn_conv_step_split_f16` (nv=32, dv=128, splits=4)
        // - `siphon_qwen4_gdn_out_proj_rmsnorm_128_q4g64` (dv=128, nv=32, splits=4, gpr=64)
        // - `siphon_qwen4_rope_kv_write_256_f16` (hd=256, rot_dim=64)
        // - `siphon_qwen4_moe_routed_and_shared_gu_256_{q4g64,f16}` (256-expert packed slab + inline router)
        // - `siphon_qwen4_moe_down_combine_fused_shared_512_q4g64` (inter=512, s_inter=512, top_k=8)
        // - 2-stage parallel GPU argmax (`vocab_size = 8192 > 4096`)
        let mut cfg = qwen4_35b_a3b_config();
        cfg.hidden_size = 64;
        cfg.num_hidden_layers = 2;
        cfg.layer_types = vec![
            Qwen4LayerType::LinearAttention,
            Qwen4LayerType::FullAttention,
        ];
        cfg.vocab_size = 8192;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 256;
        cfg.linear_num_key_heads = 16;
        cfg.linear_num_value_heads = 32;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.num_experts = 256;
        cfg.num_experts_per_tok = 8;
        cfg.moe_intermediate_size = 512;
        cfg.shared_expert_intermediate_size = 512;
        cfg.norm_topk_prob = true;
        let weights = Qwen4F32Weights::new_synthetic(&cfg, 0xA3B0_256E_5120);

        for (fmt, min_cos_req, max_diff_opt) in [
            (MetalWeightFormat::Fp16, 0.9999_f64, Some(2e-3_f32)),
            (MetalWeightFormat::Q4G64, 0.990_f64, None),
        ] {
            let mut cpu_ref = Qwen4F32Reference::new(cfg.clone(), weights.clone());
            let mut gpu = MetalQwen4Model::from_f32_weights(
                cfg.clone(),
                &weights,
                Qwen4MetalLoadOptions {
                    capacity: 32,
                    weight_format: fmt,
                },
            )
            .expect("init MetalQwen4Model 256E");

            let mut tok = 42u32;
            for step in 0..3 {
                let ref_logits = cpu_ref.forward_token(tok);
                let gpu_logits = gpu.forward_logits(tok).expect("gpu forward_logits");
                let (cos, max_diff) = compare_f32_vectors(&ref_logits, &gpu_logits);
                assert!(
                    cos >= min_cos_req,
                    "Qwen4 256E {fmt:?} step {step}: cos_sim {cos:.6} < {min_cos_req} (max_diff={max_diff:.6})"
                );
                if let Some(lim) = max_diff_opt {
                    assert!(
                        max_diff < lim,
                        "Qwen4 256E {fmt:?} step {step}: max_diff {max_diff:.6} >= {lim}"
                    );
                }
                tok = argmax_f32(&ref_logits);
            }

            // Verify 2-stage parallel GPU argmax matches exact logits argmax after reset.
            gpu.reset();
            let logits0 = gpu.forward_logits(42).expect("gpu forward_logits reset");
            let expected_tok = argmax_f32(&logits0);
            gpu.reset();
            let greedy_tok = gpu.step_greedy(42).expect("gpu step_greedy 2-stage argmax");
            assert_eq!(
                expected_tok, greedy_tok,
                "Qwen4 256E {fmt:?} 2-stage GPU argmax mismatch: expected {expected_tok}, got {greedy_tok}"
            );
        }
    }
}
