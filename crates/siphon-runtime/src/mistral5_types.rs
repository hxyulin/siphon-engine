//! Backend-generic Mistral 5 (`NemoChonk`) weight containers and MTP step result types.
//!
//! Shared across both CUDA (`CudaSlice<u8>`) and Apple Silicon Metal (`MetalBuffer`) runtimes.

use siphon::Mistral5DsaConfig;

use crate::{
    absvq::MoeMatrixFormat,
    linear_weights::{DeviceBuffer, WeightMatrix},
};

/// Dense projection + `lm_head` weight precision for Mistral 5 across CUDA and Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mistral5DensePrecision {
    /// Exact checkpoint BF16 for all dense linear projections and `lm_head`.
    #[cfg_attr(target_os = "macos", default)]
    Bf16,
    /// OCP MXFP8 (`e4m3fn` + block-32 `ue8m0` scales) for large dense linear projections
    /// and `lm_head`.
    #[cfg_attr(not(target_os = "macos"), default)]
    Mxfp8,
    /// Per-row symmetric INT8 (`i8` + `f32` row scale, `8.0 bpw`).
    Int8,
}

/// Output of one lossless speculative MTP decode round.
#[derive(Debug, Clone)]
pub struct MtpStepResult {
    /// Verified accepted tokens emitted this round (`1..=draft_steps + 1`).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed this round.
    pub drafted: usize,
    /// Number of proposed draft tokens accepted (`0..=drafted`).
    pub accepted: usize,
}

/// Forward-pass output selection mode shared by Mistral 5 CUDA and Metal runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    LastOnly,
    TargetHiddenOnly,
    TargetHiddenAndLast,
    TargetHiddenAndAll,
}

/// 4-stream wide residual connection logits for a single Mistral 5 sub-block.
#[derive(Clone, Copy)]
pub(crate) struct WideConnLogits {
    pub read: [f32; 4],
    pub write: [f32; 4],
    pub retention: [f32; 4],
}

/// Gated Delta Product (GDP) recurrent mixer weights parameterized over device buffer type.
pub(crate) struct GdpWeights<B> {
    pub wqkv_gate: WeightMatrix<B>,
    pub w_decay_beta: B,
    pub conv_w: B,
    pub a_log: B,
    pub dt_bias: B,
    pub o_norm_w: B,
    pub o_proj: WeightMatrix<B>,
}

/// DeepSeek Sparse Attention (DSA) compressed indexer weights parameterized over buffer type.
pub(crate) struct DsaIndexerWeights<B> {
    pub q_input_norm_w: B,
    pub q_input_norm_b: B,
    pub wq_b: WeightMatrix<B>,
    pub wk_weights_proj: B,
    pub k_norm_w: B,
    pub k_norm_b: B,
}

/// DSA multi-query attention weights parameterized over device buffer type.
pub(crate) struct DsaWeights<B> {
    pub wqkv: WeightMatrix<B>,
    pub o_proj: WeightMatrix<B>,
    pub indexer: Option<DsaIndexerWeights<B>>,
}

/// Per-layer mixer weights (`GDP` or `DSA`).
pub(crate) enum MixerWeights<B> {
    Gdp(GdpWeights<B>),
    Dsa(DsaWeights<B>),
}

/// Dense FFN weights (`w1` + `w2`).
pub(crate) struct DenseFfnWeights<B> {
    pub w1: WeightMatrix<B>,
    pub w2: WeightMatrix<B>,
}

/// Device-resident AbsVQ vector-quantization codebooks (`4D×256`, `8D×256`, `8D×16`, `8D×4096`).
pub(crate) struct AbsVqCodebooks<B> {
    pub k4d_256: B,
    pub k8d_256: B,
    pub k8d_16: B,
    pub k8d_4096: B,
}

impl<B: DeviceBuffer> AbsVqCodebooks<B> {
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.k4d_256.byte_len()
            + self.k8d_256.byte_len()
            + self.k8d_16.byte_len()
            + self.k8d_4096.byte_len()
    }
}

/// 512-expert routed + shared MoE FFN weights parameterized over device buffer type.
pub(crate) struct MoeFfnWeights<B> {
    pub shortcut_read: [f32; 4],
    pub shortcut_norm_w: B,
    pub gate: B,
    pub router_biases: B,
    pub down_proj: WeightMatrix<B>,
    pub latent_norm_w: B,
    pub up_proj: WeightMatrix<B>,
    pub shared_w1: WeightMatrix<B>,
    pub shared_w2: WeightMatrix<B>,
    pub w1_fmt: MoeMatrixFormat,
    pub w2_fmt: MoeMatrixFormat,
    pub group_shift: u32,
    pub w1_global_scale: f32,
    pub w2_global_scale: f32,
    pub w1_q: B,
    pub w1_s: B,
    pub w2_q: B,
    pub w2_s: B,
}

/// Per-layer FFN weights (`None`, `Dense`, or `Moe`).
pub(crate) enum FfnWeights<B> {
    None,
    Dense {
        conn: WideConnLogits,
        norm_w: B,
        dense: Box<DenseFfnWeights<B>>,
    },
    Moe {
        conn: WideConnLogits,
        norm_w: B,
        moe: Box<MoeFfnWeights<B>>,
    },
}

/// Single Mistral 5 decoder block weights.
pub(crate) struct BlockWeights<B> {
    pub attn_conn: WideConnLogits,
    pub attn_norm_w: B,
    pub mixer: MixerWeights<B>,
    pub ffn: FfnWeights<B>,
}

/// Bundled sequential Multi-Token Prediction (MTP) drafter weights.
pub(crate) struct Mistral5MtpWeights<B> {
    pub depth: usize,
    pub apply_norms: bool,
    pub has_shortcut: bool,
    pub dsa_cfg: Mistral5DsaConfig,
    pub norm_e_w: Option<B>,
    pub norm_h_w: Option<B>,
    pub linear: WeightMatrix<B>,
    pub final_norm_w: B,
    pub attn_norm_w: B,
    pub ffn_norm_w: B,
    pub dsa: DsaWeights<B>,
    pub moe: Option<Box<MoeFfnWeights<B>>>,
    pub dense: Option<DenseFfnWeights<B>>,
}
