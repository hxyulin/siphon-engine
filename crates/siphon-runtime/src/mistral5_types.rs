//! Backend-generic Mistral 5 (`NemoChonk`) weight containers and MTP step result types.
//!
//! Shared across both CUDA (`CudaSlice<u8>`) and Apple Silicon Metal (`MetalBuffer`) runtimes.

use anyhow::Result;
use siphon::{Mistral5Config, Mistral5DsaConfig, Mistral5GdpConfig};

use crate::{
    absvq::MoeMatrixFormat,
    linear_weights::{DeviceBuffer, WeightMatrix},
    weight_loader::DeviceAllocator,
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

/// Precomputed runtime geometry, strides, and scratch dimensions derived from [`Mistral5Config`].
pub(crate) struct Mistral5RuntimeDims {
    pub dim: usize,
    pub vocab_size: usize,
    pub num_streams: usize,
    pub gdp_conv_dim: usize,
    pub gdp_db_stride: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub topk_dsa: usize,
    pub num_experts: usize,
    pub moe_topk: usize,
    pub moe_latent: usize,
    pub moe_hidden: usize,
    pub max_ffn_hidden: usize,
    pub max_verify: usize,
    pub max_qkv_stride: usize,
    pub max_mixer_tmp: usize,
}

impl Mistral5RuntimeDims {
    #[must_use]
    pub(crate) fn from_config(cfg: &Mistral5Config, mtp_depth: usize) -> Self {
        let dim = cfg.dim;
        let num_streams = cfg.num_residual_streams();

        let gdp_cfg = cfg.gdp.as_ref();
        let dsa_cfg = cfg.dsa.as_ref();
        let moe_cfg = cfg.moe.as_ref();

        let gdp_conv_dim = gdp_cfg.map_or(0, |g| {
            g.n_qk_heads * g.qk_head_dim
                + g.n_qk_heads * g.num_householder * g.qk_head_dim
                + g.n_v_heads * g.num_householder * g.v_head_dim
        });
        let gdp_out_dim = gdp_cfg.map_or(0, |g| g.n_v_heads * g.v_head_dim);
        let gdp_qkv_stride = gdp_conv_dim + gdp_out_dim;
        let gdp_db_stride = gdp_cfg.map_or(0, |g| g.n_v_heads * (1 + g.num_householder));

        let dsa_qkv_stride = (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim;
        let dsa_out_dim = cfg.n_heads * cfg.head_dim;
        let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads);
        let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim);
        let topk_dsa = dsa_cfg.map_or(2048, |d| d.topk);

        let num_experts = moe_cfg.map_or(1, |m| m.num_experts);
        let moe_topk = moe_cfg.map_or(1, |m| m.num_experts_per_tok);
        let moe_latent = moe_cfg.map_or(dim, |m| m.expert_latent_dim);
        let moe_hidden = moe_cfg.map_or(cfg.hidden_dim, |m| m.expert_hidden_dim);
        let max_ffn_hidden = cfg.hidden_dim.max(moe_hidden);

        let max_verify = (mtp_depth + 1).clamp(1, 8);
        let max_qkv_stride = gdp_qkv_stride.max(dsa_qkv_stride).max(dim);
        let max_mixer_tmp = gdp_out_dim.max(dsa_out_dim).max(dim);

        Self {
            dim,
            vocab_size: cfg.vocab_size,
            num_streams,
            gdp_conv_dim,
            gdp_db_stride,
            idx_heads,
            idx_dim,
            topk_dsa,
            num_experts,
            moe_topk,
            moe_latent,
            moe_hidden,
            max_ffn_hidden,
            max_verify,
            max_qkv_stride,
            max_mixer_tmp,
        }
    }
}

/// Per-block Gated Delta Product (GDP) recurrent and causal-conv state buffers.
pub(crate) struct GdpState<B> {
    /// `[conv_dim * (conv_kernel_size - 1)]` F32 causal conv state.
    pub conv_state: B,
    /// `[n_v_heads * v_head_dim * qk_head_dim]` F32 recurrent state.
    pub ssm_state: B,
    /// `[max_verify, conv_elems]` F32 speculative rollback snapshots.
    pub conv_snapshots: B,
    /// `[max_verify, ssm_elems]` F32 speculative rollback snapshots.
    pub ssm_snapshots: B,
    pub conv_elems: usize,
    pub ssm_elems: usize,
}

impl<B> GdpState<B> {
    pub(crate) fn alloc<A: DeviceAllocator<Buf = B>>(
        alloc: &A,
        gdp_cfg: &Mistral5GdpConfig,
        dims: &Mistral5RuntimeDims,
    ) -> Result<Self> {
        let conv_elems = dims.gdp_conv_dim * (gdp_cfg.conv_kernel_size - 1);
        let ssm_elems = gdp_cfg.n_v_heads * gdp_cfg.v_head_dim * gdp_cfg.qk_head_dim;
        Ok(Self {
            conv_state: alloc.alloc_zeros(conv_elems * 4)?,
            ssm_state: alloc.alloc_zeros(ssm_elems * 4)?,
            conv_snapshots: alloc.alloc_zeros(dims.max_verify * conv_elems * 4)?,
            ssm_snapshots: alloc.alloc_zeros(dims.max_verify * ssm_elems * 4)?,
            conv_elems,
            ssm_elems,
        })
    }
}

/// Shared forward-pass scratch buffers parameterized over device buffer type (`MetalBuffer` or `CudaSlice<u8>`).
pub(crate) struct ScratchBuffers<B> {
    pub token_ids: B,
    pub streams: B,
    pub normed1: B,
    pub normed2: B,
    pub qkv_buf: B,
    pub decay_beta: B,
    pub mixer_tmp: B,
    pub mixer_out: B,
    pub idx_q_norm: B,
    pub idx_q: B,
    pub idx_kw: B,
    pub idx_scores: B,
    pub topk_indices: B,
    pub ffn_hidden: B,
    pub ffn_out: B,
    pub router_logits: B,
    pub moe_topk_ids: B,
    pub moe_topk_weights: B,
    pub moe_latent_in: B,
    pub moe_rot_buf: B,
    pub moe_expert_hidden: B,
    pub moe_latent_out: B,
    pub moe_routed_out: B,
    pub target_h: B,
    pub logits: B,
}

impl<B> ScratchBuffers<B> {
    pub(crate) fn alloc<A: DeviceAllocator<Buf = B>>(
        alloc: &A,
        dims: &Mistral5RuntimeDims,
        max_chunk: usize,
        capacity: usize,
        idx_score_rows: usize,
    ) -> Result<Self> {
        let dim = dims.dim;
        Ok(Self {
            token_ids: alloc.alloc_zeros(max_chunk * 4)?,
            streams: alloc.alloc_zeros(max_chunk * dims.num_streams * dim * 4)?,
            normed1: alloc.alloc_zeros(max_chunk * dim * 2)?,
            normed2: alloc.alloc_zeros(max_chunk * dim * 2)?,
            qkv_buf: alloc.alloc_zeros(max_chunk * dims.max_qkv_stride * 2)?,
            decay_beta: alloc.alloc_zeros(max_chunk * dims.gdp_db_stride.max(1) * 2)?,
            mixer_tmp: alloc.alloc_zeros(max_chunk * dims.max_mixer_tmp * 2)?,
            mixer_out: alloc.alloc_zeros(max_chunk * dim * 2)?,
            idx_q_norm: alloc.alloc_zeros(max_chunk * dim * 2)?,
            idx_q: alloc.alloc_zeros(max_chunk * dims.idx_heads * dims.idx_dim * 2)?,
            idx_kw: alloc.alloc_zeros(max_chunk * (dims.idx_dim + dims.idx_heads) * 2)?,
            idx_scores: alloc.alloc_zeros(idx_score_rows * capacity * 4)?,
            topk_indices: alloc.alloc_zeros(max_chunk * dims.topk_dsa * 4)?,
            ffn_hidden: alloc.alloc_zeros(max_chunk * dims.max_ffn_hidden * 2)?,
            ffn_out: alloc.alloc_zeros(max_chunk * dim * 2)?,
            router_logits: alloc.alloc_zeros(max_chunk * dims.num_experts * 4)?,
            moe_topk_ids: alloc.alloc_zeros(max_chunk * dims.moe_topk * 4)?,
            moe_topk_weights: alloc.alloc_zeros(max_chunk * dims.moe_topk * 4)?,
            moe_latent_in: alloc.alloc_zeros(max_chunk * dims.moe_latent * 2)?,
            moe_rot_buf: alloc.alloc_zeros(
                max_chunk * (dims.moe_topk * dims.moe_hidden).max(dims.moe_latent) * 4,
            )?,
            moe_expert_hidden: alloc
                .alloc_zeros(max_chunk * dims.moe_topk * dims.moe_hidden * 2)?,
            moe_latent_out: alloc.alloc_zeros(max_chunk * dims.moe_latent * 2)?,
            moe_routed_out: alloc.alloc_zeros(max_chunk * dim * 2)?,
            target_h: alloc.alloc_zeros(max_chunk * dim * 2)?,
            logits: alloc.alloc_zeros(dims.max_verify * dims.vocab_size * 4)?,
        })
    }
}

/// Shared scratch buffers for the sequential Multi-Token Prediction (MTP) drafter.
pub(crate) struct Mistral5MtpScratch<B> {
    pub concat_buf: B,
    pub residual_buf: B,
    pub h_in_buf: B,
    pub h_out_buf: B,
    pub draft_logits: B,
}

impl<B> Mistral5MtpScratch<B> {
    pub(crate) fn alloc<A: DeviceAllocator<Buf = B>>(
        alloc: &A,
        dims: &Mistral5RuntimeDims,
        max_chunk: usize,
        mtp_depth: usize,
    ) -> Result<Self> {
        let dim = dims.dim;
        Ok(Self {
            concat_buf: alloc.alloc_zeros(max_chunk * 2 * dim * 2)?,
            residual_buf: alloc.alloc_zeros(max_chunk * dim * 2)?,
            h_in_buf: alloc.alloc_zeros(max_chunk * dim * 2)?,
            h_out_buf: alloc.alloc_zeros(max_chunk * dim * 2)?,
            draft_logits: alloc.alloc_zeros(mtp_depth.max(1) * dims.vocab_size * 4)?,
        })
    }
}
