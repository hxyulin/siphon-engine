//! Apple Silicon Metal pipelines and dispatchers for Mistral 5 frontier operators inside
//! [`super::MetalDecoderBackend`], compiled lazily from Laminar's `stdlib/mistral5.lam`.

use anyhow::Result;

use crate::metal::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};

#[repr(C)]
#[derive(Clone, Copy)]
struct WideOpsParams {
    num_tokens: u32,
    dim: u32,
    num_streams: u32,
    flags: u32,
    eps: f32,
    max_forget: f32,
    write_logit: [f32; 4],
    retention_logit: [f32; 4],
    read1_logit: [f32; 4],
    read2_logit: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    num_tokens: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpConvParams {
    num_tokens: u32,
    conv_dim: u32,
    qkv_stride: u32,
    save_snapshots: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpRecurrenceParams {
    num_tokens: u32,
    n_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    num_householder: u32,
    qkv_stride: u32,
    decay_beta_stride: u32,
    q_scale: f32,
    save_snapshots: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdpGatedNormParams {
    num_tokens: u32,
    n_heads: u32,
    head_v_dim: u32,
    gate_stride: u32,
    gate_offset: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaCacheAppendParams {
    num_tokens: u32,
    start_pos: u32,
    head_dim: u32,
    qkv_stride: u32,
    k_offset: u32,
    v_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaIdxAppendParams {
    num_tokens: u32,
    start_pos: u32,
    idx_dim: u32,
    kw_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaIndexerScoreParams {
    num_tokens: u32,
    start_pos: u32,
    idx_heads: u32,
    idx_dim: u32,
    kw_stride: u32,
    score_stride: u32,
    weights_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaTopkParams {
    num_tokens: u32,
    start_pos: u32,
    topk: u32,
    score_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DsaAttnParams {
    num_tokens: u32,
    start_pos: u32,
    n_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    topk: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ClampedRelu2Params {
    num_elements: u32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeNvfp4W1ActParams {
    num_tokens: u32,
    topk: u32,
    latent_dim: u32,
    hidden_dim: u32,
    global_scale: f32,
    clamp_scale: f32,
    inv_clamp_scale: f32,
}

/// Lazily compiled Metal pipelines for Mistral 5 frontier ops (`Wide`, `Gdp`, `Dsa`, `ClampedRelu2`).
pub(super) struct Mistral5MetalOps {
    _lib: MetalLibrary,
    wide_residual_op: MetalPipeline,
    layernorm_bf16: MetalPipeline,
    gdp_conv1d_silu: MetalPipeline,
    gdp_delta_h3: MetalPipeline,
    gdp_mamba2_norm: MetalPipeline,
    dsa_kv_append: MetalPipeline,
    dsa_idx_k_norm_append: MetalPipeline,
    dsa_indexer_scores: MetalPipeline,
    dsa_indexer_topk: MetalPipeline,
    dsa_mqa_attention: MetalPipeline,
    clamped_relu2_inplace: MetalPipeline,
    moe_nvfp4_w1_act: MetalPipeline,
}

impl Mistral5MetalOps {
    /// Compiles the Mistral 5 Laminar Metal library (`stdlib/mistral5.lam`) on `dev`.
    pub(super) fn compile(dev: &MetalDevice) -> Result<Self> {
        let src = siphon_kernels::emit_mistral5_metal_source()?;
        let lib = dev.compile_source(&src)?;
        Ok(Self {
            wide_residual_op: dev.create_pipeline(&lib, "ml5_wide_residual_op")?,
            layernorm_bf16: dev.create_pipeline(&lib, "ml5_layernorm_bf16")?,
            gdp_conv1d_silu: dev.create_pipeline(&lib, "ml5_gdp_conv1d_silu")?,
            gdp_delta_h3: dev.create_pipeline(&lib, "ml5_gdp_delta_householder3")?,
            gdp_mamba2_norm: dev.create_pipeline(&lib, "ml5_gdp_mamba2_gated_rmsnorm")?,
            dsa_kv_append: dev.create_pipeline(&lib, "ml5_dsa_kv_append")?,
            dsa_idx_k_norm_append: dev.create_pipeline(&lib, "ml5_dsa_idx_k_norm_append")?,
            dsa_indexer_scores: dev.create_pipeline(&lib, "ml5_dsa_indexer_scores")?,
            dsa_indexer_topk: dev.create_pipeline(&lib, "ml5_dsa_indexer_topk")?,
            dsa_mqa_attention: dev.create_pipeline(&lib, "ml5_dsa_mqa_attention")?,
            clamped_relu2_inplace: dev.create_pipeline(&lib, "ml5_clamped_relu2_inplace")?,
            moe_nvfp4_w1_act: dev.create_pipeline(&lib, "laminar_moe_nvfp4_w1_act")?,
            _lib: lib,
        })
    }

    /// Encodes `ml5_wide_residual_op`.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches ml5_wide_residual_op ABI"
    )]
    pub(super) fn encode_wide_residual(
        &self,
        cmd: &mut MetalCmdEncoder,
        streams: &MetalBuffer,
        streams_offset: u64,
        update1: &MetalBuffer,
        update2: &MetalBuffer,
        norm1_w: &MetalBuffer,
        out1: &MetalBuffer,
        norm2_w: &MetalBuffer,
        out2: &MetalBuffer,
        num_tokens: u32,
        dim: u32,
        num_streams: u32,
        flags: u32,
        eps: f32,
        max_forget: f32,
        write_logit: [f32; 4],
        retention_logit: [f32; 4],
        read1_logit: [f32; 4],
        read2_logit: [f32; 4],
    ) {
        let params = WideOpsParams {
            num_tokens,
            dim,
            num_streams,
            flags,
            eps,
            max_forget,
            write_logit,
            retention_logit,
            read1_logit,
            read2_logit,
        };
        cmd.dispatch(
            &self.wide_residual_op,
            (num_tokens, 1, 1),
            (768, 1, 1),
            &[
                (streams, streams_offset),
                (update1, 0),
                (update2, 0),
                (norm1_w, 0),
                (out1, 0),
                (norm2_w, 0),
                (out2, 0),
            ],
            Some(&params),
        );
    }

    /// Encodes `ml5_gdp_conv1d_silu` + `ml5_gdp_delta_householder3` + `ml5_gdp_mamba2_gated_rmsnorm`
    /// for one contiguous slot slice.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_gdp_* ABI"
    )]
    pub(super) fn encode_gdp_slice(
        &self,
        cmd: &mut MetalCmdEncoder,
        qkv_buf: &MetalBuffer,
        qkv_off: u64,
        db_buf: &MetalBuffer,
        db_off: u64,
        conv_w: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        o_norm_w: &MetalBuffer,
        conv_state: &MetalBuffer,
        conv_state_off: u64,
        ssm_state: &MetalBuffer,
        ssm_state_off: u64,
        out_buf: &MetalBuffer,
        out_off: u64,
        rows: u32,
        n_v_heads: u32,
        qk_head_dim: u32,
        v_head_dim: u32,
        num_householder: u32,
        conv_dim: u32,
        qkv_stride: u32,
        db_stride: u32,
        eps: f32,
    ) {
        let conv_p = GdpConvParams {
            num_tokens: rows,
            conv_dim,
            qkv_stride,
            save_snapshots: 0,
        };
        cmd.dispatch(
            &self.gdp_conv1d_silu,
            (conv_dim.div_ceil(256), 1, 1),
            (256, 1, 1),
            &[
                (qkv_buf, qkv_off),
                (conv_state, conv_state_off),
                (conv_w, 0),
                (conv_state, conv_state_off),
            ],
            Some(&conv_p),
        );
        cmd.memory_barrier();
        let rec_p = GdpRecurrenceParams {
            num_tokens: rows,
            n_heads: n_v_heads,
            qk_head_dim,
            v_head_dim,
            num_householder,
            qkv_stride,
            decay_beta_stride: db_stride,
            q_scale: (qk_head_dim as f32).sqrt().recip(),
            save_snapshots: 0,
        };
        cmd.dispatch(
            &self.gdp_delta_h3,
            (n_v_heads, 1, 1),
            (128, 1, 1),
            &[
                (qkv_buf, qkv_off),
                (db_buf, db_off),
                (a_log, 0),
                (dt_bias, 0),
                (ssm_state, ssm_state_off),
                (out_buf, out_off),
                (ssm_state, ssm_state_off),
            ],
            Some(&rec_p),
        );
        cmd.memory_barrier();
        let gn_p = GdpGatedNormParams {
            num_tokens: rows,
            n_heads: n_v_heads,
            head_v_dim: v_head_dim,
            gate_stride: qkv_stride,
            gate_offset: conv_dim,
            eps,
        };
        cmd.dispatch(
            &self.gdp_mamba2_norm,
            (n_v_heads, rows, 1),
            (32, 1, 1),
            &[(out_buf, out_off), (qkv_buf, qkv_off), (o_norm_w, 0)],
            Some(&gn_p),
        );
    }

    /// Encodes `ml5_layernorm_bf16`.
    #[expect(clippy::too_many_arguments, reason = "matches ml5_layernorm_bf16 ABI")]
    pub(super) fn encode_layernorm(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: &MetalBuffer,
        x_off: u64,
        w: &MetalBuffer,
        b: &MetalBuffer,
        out: &MetalBuffer,
        out_off: u64,
        num_tokens: u32,
        dim: u32,
        eps: f32,
    ) {
        let p = NormParams {
            num_tokens,
            dim,
            eps,
        };
        cmd.dispatch(
            &self.layernorm_bf16,
            (num_tokens, 1, 1),
            (256, 1, 1),
            &[(x, x_off), (w, 0), (b, 0), (out, out_off)],
            Some(&p),
        );
    }

    /// Encodes `ml5_dsa_kv_append`.
    #[expect(clippy::too_many_arguments, reason = "matches ml5_dsa_kv_append ABI")]
    pub(super) fn encode_dsa_kv_append(
        &self,
        cmd: &mut MetalCmdEncoder,
        qkv_buf: &MetalBuffer,
        qkv_off: u64,
        k_cache: &MetalBuffer,
        k_off: u64,
        v_cache: &MetalBuffer,
        v_off: u64,
        rows: u32,
        start_pos: u32,
        head_dim: u32,
        qkv_stride: u32,
        k_col_offset: u32,
        v_col_offset: u32,
    ) {
        let p = DsaCacheAppendParams {
            num_tokens: rows,
            start_pos,
            head_dim,
            qkv_stride,
            k_offset: k_col_offset,
            v_offset: v_col_offset,
        };
        cmd.dispatch(
            &self.dsa_kv_append,
            (head_dim.div_ceil(256), rows, 1),
            (256, 1, 1),
            &[(qkv_buf, qkv_off), (k_cache, k_off), (v_cache, v_off)],
            Some(&p),
        );
    }

    /// Encodes `ml5_dsa_idx_k_norm_append`.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches ml5_dsa_idx_k_norm_append ABI"
    )]
    pub(super) fn encode_dsa_idx_k_append(
        &self,
        cmd: &mut MetalCmdEncoder,
        idx_kw: &MetalBuffer,
        idx_kw_off: u64,
        k_norm_w: &MetalBuffer,
        k_norm_b: &MetalBuffer,
        idx_k_cache: &MetalBuffer,
        k_cache_off: u64,
        rows: u32,
        start_pos: u32,
        idx_dim: u32,
        kw_stride: u32,
        eps: f32,
    ) {
        let p = DsaIdxAppendParams {
            num_tokens: rows,
            start_pos,
            idx_dim,
            kw_stride,
            eps,
        };
        cmd.dispatch(
            &self.dsa_idx_k_norm_append,
            (rows, 1, 1),
            (128, 1, 1),
            &[
                (idx_kw, idx_kw_off),
                (k_norm_w, 0),
                (k_norm_b, 0),
                (idx_k_cache, k_cache_off),
            ],
            Some(&p),
        );
    }

    /// Encodes `ml5_dsa_indexer_scores` + `ml5_dsa_indexer_topk`.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_dsa_indexer_scores and ml5_dsa_indexer_topk ABI"
    )]
    pub(super) fn encode_dsa_indexer_topk(
        &self,
        cmd: &mut MetalCmdEncoder,
        idx_q: &MetalBuffer,
        idx_q_off: u64,
        idx_kw: &MetalBuffer,
        idx_kw_off: u64,
        idx_k_cache: &MetalBuffer,
        k_cache_off: u64,
        scores: &MetalBuffer,
        topk_indices: &MetalBuffer,
        topk_off: u64,
        rows: u32,
        start_pos: u32,
        idx_heads: u32,
        idx_dim: u32,
        topk: u32,
        score_stride: u32,
    ) {
        let max_k_len = start_pos + rows;
        let kw_stride = idx_dim + idx_heads;
        let weights_scale = ((idx_dim as f32) * (idx_heads as f32)).sqrt().recip();
        let sc_p = DsaIndexerScoreParams {
            num_tokens: rows,
            start_pos,
            idx_heads,
            idx_dim,
            kw_stride,
            score_stride,
            weights_scale,
        };
        cmd.dispatch(
            &self.dsa_indexer_scores,
            (max_k_len.div_ceil(4), rows, 1),
            (128, 1, 1),
            &[
                (idx_q, idx_q_off),
                (idx_kw, idx_kw_off),
                (idx_k_cache, k_cache_off),
                (scores, 0),
            ],
            Some(&sc_p),
        );
        cmd.memory_barrier();
        let tk_p = DsaTopkParams {
            num_tokens: rows,
            start_pos,
            topk,
            score_stride,
        };
        cmd.dispatch(
            &self.dsa_indexer_topk,
            (rows, 1, 1),
            (256, 1, 1),
            &[(scores, 0), (topk_indices, topk_off)],
            Some(&tk_p),
        );
    }

    /// Encodes `ml5_dsa_mqa_attention`.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_dsa_mqa_attention ABI"
    )]
    pub(super) fn encode_dsa_mqa_attention(
        &self,
        cmd: &mut MetalCmdEncoder,
        qkv_buf: &MetalBuffer,
        qkv_off: u64,
        k_cache: &MetalBuffer,
        k_off: u64,
        v_cache: &MetalBuffer,
        v_off: u64,
        topk_indices: &MetalBuffer,
        topk_off: u64,
        out_buf: &MetalBuffer,
        out_off: u64,
        rows: u32,
        start_pos: u32,
        n_heads: u32,
        head_dim: u32,
        qkv_stride: u32,
        topk: u32,
    ) {
        let p = DsaAttnParams {
            num_tokens: rows,
            start_pos,
            n_heads,
            head_dim,
            qkv_stride,
            topk,
            scale: (head_dim as f32).sqrt().recip(),
        };
        cmd.dispatch(
            &self.dsa_mqa_attention,
            (n_heads, rows, 1),
            (128, 1, 1),
            &[
                (qkv_buf, qkv_off),
                (k_cache, k_off),
                (v_cache, v_off),
                (topk_indices, topk_off),
                (out_buf, out_off),
            ],
            Some(&p),
        );
    }

    /// Encodes `ml5_clamped_relu2_inplace`.
    pub(super) fn encode_clamped_relu2_inplace(
        &self,
        cmd: &mut MetalCmdEncoder,
        buf: &MetalBuffer,
        num_elements: u32,
        clamp_scale: f32,
    ) {
        let p = ClampedRelu2Params {
            num_elements,
            clamp_scale,
            inv_clamp_scale: 1.0_f32 / clamp_scale,
        };
        cmd.dispatch(
            &self.clamped_relu2_inplace,
            (num_elements.div_ceil(256), 1, 1),
            (256, 1, 1),
            &[(buf, 0)],
            Some(&p),
        );
    }

    /// Encodes `laminar_moe_nvfp4_w1_act` (`ClampedRelu2` activation).
    #[expect(
        clippy::too_many_arguments,
        reason = "matches laminar_moe_nvfp4_w1_act ABI"
    )]
    pub(super) fn encode_moe_nvfp4_w1_clamped(
        &self,
        cmd: &mut MetalCmdEncoder,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        w_u8: &MetalBuffer,
        sc_u8: &MetalBuffer,
        out: &MetalBuffer,
        num_tokens: u32,
        topk: u32,
        in_dim: u32,
        hidden_dim: u32,
        global_scale: f32,
        clamp_scale: f32,
    ) {
        let p = MoeNvfp4W1ActParams {
            num_tokens,
            topk,
            latent_dim: in_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
            inv_clamp_scale: 1.0_f32 / clamp_scale,
        };
        cmd.dispatch(
            &self.moe_nvfp4_w1_act,
            (hidden_dim.div_ceil(4), topk, num_tokens),
            (128, 1, 1),
            &[(x, 0), (topk_ids, 0), (w_u8, 0), (sc_u8, 0), (out, 0)],
            Some(&p),
        );
    }
}
