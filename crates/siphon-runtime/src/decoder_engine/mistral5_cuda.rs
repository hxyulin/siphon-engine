//! NVIDIA CUDA kernels and launchers for Mistral 5 frontier operators inside
//! [`super::CudaDecoderBackend`], loaded lazily from Laminar's `"mistral5"` module
//! (`stdlib/mistral5.lam`).

use std::sync::Arc;

use anyhow::{Context as _, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr, LaunchConfig};
use siphon_kernels::{EngineTarget, KernelJitCache, Mistral5Profile, ModelKernelProfile};

use crate::gpu::{KernelArgs, load_module};

#[inline]
const fn cfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

#[inline]
fn ptr_at(buf: &impl DevicePtr<u8>, stream: &CudaStream, byte_offset: u64) -> u64 {
    buf.device_ptr(stream).0 + byte_offset
}

/// Lazily loaded CUDA kernels for Mistral 5 frontier ops (`Wide`, `Gdp`, `Dsa`, `ClampedRelu2`).
pub(super) struct Mistral5CudaOps {
    _module: Arc<CudaModule>,
    wide_residual_op: CudaFunction,
    layernorm_bf16: CudaFunction,
    gdp_conv1d_silu: CudaFunction,
    gdp_delta_h3: CudaFunction,
    gdp_mamba2_norm: CudaFunction,
    dsa_kv_append: CudaFunction,
    dsa_idx_k_norm_append: CudaFunction,
    dsa_indexer_scores: CudaFunction,
    dsa_indexer_topk: CudaFunction,
    dsa_mqa_attention: CudaFunction,
    clamped_relu2_inplace: CudaFunction,
    moe_nvfp4_w1_act: CudaFunction,
}

impl Mistral5CudaOps {
    /// Compiles/caches and loads the `"mistral5"` Laminar module on `ctx`.
    pub(super) fn load(ctx: &Arc<CudaContext>, target: &EngineTarget) -> Result<Self> {
        let cache = KernelJitCache::default_root();
        let report = cache.build_for_profile(
            target,
            &ModelKernelProfile::Mistral5(Mistral5Profile::default()),
            true,
        )?;
        let artifact = report
            .artifacts
            .first()
            .context("Mistral 5 CUDA JIT build returned no artifact")?;
        let cubin_bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading Mistral 5 CUDA cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(ctx, "mistral5", &cubin_bytes)?;
        let f = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading Mistral 5 CUDA kernel `{name}`"))
        };
        Ok(Self {
            wide_residual_op: f("ml5_wide_residual_op")?,
            layernorm_bf16: f("ml5_layernorm_bf16")?,
            gdp_conv1d_silu: f("ml5_gdp_conv1d_silu")?,
            gdp_delta_h3: f("ml5_gdp_delta_householder3")?,
            gdp_mamba2_norm: f("ml5_gdp_mamba2_gated_rmsnorm")?,
            dsa_kv_append: f("ml5_dsa_kv_append")?,
            dsa_idx_k_norm_append: f("ml5_dsa_idx_k_norm_append")?,
            dsa_indexer_scores: f("ml5_dsa_indexer_scores")?,
            dsa_indexer_topk: f("ml5_dsa_indexer_topk")?,
            dsa_mqa_attention: f("ml5_dsa_mqa_attention")?,
            clamped_relu2_inplace: f("ml5_clamped_relu2_inplace")?,
            moe_nvfp4_w1_act: f("laminar_moe_nvfp4_w1_act")?,
            _module: module,
        })
    }

    /// Launches `ml5_wide_residual_op`.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches ml5_wide_residual_op CUDA ABI"
    )]
    pub(super) fn launch_wide_residual(
        &self,
        stream: &CudaStream,
        streams: &impl DevicePtr<u8>,
        streams_offset: u64,
        update1: &impl DevicePtr<u8>,
        update2: &impl DevicePtr<u8>,
        norm1_w: &impl DevicePtr<u8>,
        out1: &impl DevicePtr<u8>,
        norm2_w: &impl DevicePtr<u8>,
        out2: &impl DevicePtr<u8>,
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
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(streams, stream, streams_offset))
            .u64(ptr_at(update1, stream, 0))
            .u64(ptr_at(update2, stream, 0))
            .u64(ptr_at(norm1_w, stream, 0))
            .u64(ptr_at(out1, stream, 0))
            .u64(ptr_at(norm2_w, stream, 0))
            .u64(ptr_at(out2, stream, 0))
            .u32(num_tokens)
            .u32(dim)
            .u32(num_streams)
            .u32(flags)
            .f32(eps)
            .f32(max_forget)
            .f32(write_logit[0])
            .f32(write_logit[1])
            .f32(write_logit[2])
            .f32(write_logit[3])
            .f32(retention_logit[0])
            .f32(retention_logit[1])
            .f32(retention_logit[2])
            .f32(retention_logit[3])
            .f32(read1_logit[0])
            .f32(read1_logit[1])
            .f32(read1_logit[2])
            .f32(read1_logit[3])
            .f32(read2_logit[0])
            .f32(read2_logit[1])
            .f32(read2_logit[2])
            .f32(read2_logit[3]);
        // SAFETY: arguments match `ml5_wide_residual_op` ABI in `stdlib/mistral5.lam`.
        unsafe {
            args.launch(
                stream,
                &self.wide_residual_op,
                cfg((num_tokens, 1, 1), (768, 1, 1)),
            )
        }
    }

    /// Launches `ml5_gdp_conv1d_silu` + `ml5_gdp_delta_householder3` + `ml5_gdp_mamba2_gated_rmsnorm`.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_gdp_* CUDA ABI"
    )]
    pub(super) fn launch_gdp_slice(
        &self,
        stream: &CudaStream,
        qkv_buf: &impl DevicePtr<u8>,
        qkv_off: u64,
        db_buf: &impl DevicePtr<u8>,
        db_off: u64,
        conv_w: &impl DevicePtr<u8>,
        a_log: &impl DevicePtr<u8>,
        dt_bias: &impl DevicePtr<u8>,
        o_norm_w: &impl DevicePtr<u8>,
        conv_state: &impl DevicePtr<u8>,
        conv_state_off: u64,
        ssm_state: &impl DevicePtr<u8>,
        ssm_state_off: u64,
        out_buf: &impl DevicePtr<u8>,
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
    ) -> Result<()> {
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, qkv_off))
                .u64(ptr_at(conv_state, stream, conv_state_off))
                .u64(ptr_at(conv_w, stream, 0))
                .u64(ptr_at(conv_state, stream, conv_state_off))
                .u32(rows)
                .u32(conv_dim)
                .u32(qkv_stride)
                .u32(0);
            // SAFETY: arguments match `ml5_gdp_conv1d_silu` ABI.
            unsafe {
                args.launch(
                    stream,
                    &self.gdp_conv1d_silu,
                    cfg((conv_dim.div_ceil(256), 1, 1), (256, 1, 1)),
                )?;
            }
        }
        {
            let q_scale = (qk_head_dim as f32).sqrt().recip();
            let mut args = KernelArgs::default();
            args.u64(ptr_at(qkv_buf, stream, qkv_off))
                .u64(ptr_at(db_buf, stream, db_off))
                .u64(ptr_at(a_log, stream, 0))
                .u64(ptr_at(dt_bias, stream, 0))
                .u64(ptr_at(ssm_state, stream, ssm_state_off))
                .u64(ptr_at(out_buf, stream, out_off))
                .u64(ptr_at(ssm_state, stream, ssm_state_off))
                .u32(rows)
                .u32(n_v_heads)
                .u32(qk_head_dim)
                .u32(v_head_dim)
                .u32(num_householder)
                .u32(qkv_stride)
                .u32(db_stride)
                .f32(q_scale)
                .u32(0);
            // SAFETY: arguments match `ml5_gdp_delta_householder3` ABI.
            unsafe {
                args.launch(
                    stream,
                    &self.gdp_delta_h3,
                    cfg((n_v_heads, 1, 1), (128, 1, 1)),
                )?;
            }
        }
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(out_buf, stream, out_off))
                .u64(ptr_at(qkv_buf, stream, qkv_off))
                .u64(ptr_at(o_norm_w, stream, 0))
                .u32(rows)
                .u32(n_v_heads)
                .u32(v_head_dim)
                .u32(qkv_stride)
                .u32(conv_dim)
                .f32(eps);
            // SAFETY: arguments match `ml5_gdp_mamba2_gated_rmsnorm` ABI.
            unsafe {
                args.launch(
                    stream,
                    &self.gdp_mamba2_norm,
                    cfg((n_v_heads, rows, 1), (32, 1, 1)),
                )
            }
        }
    }

    /// Launches `ml5_layernorm_bf16`.
    #[expect(clippy::too_many_arguments, reason = "matches ml5_layernorm_bf16 ABI")]
    pub(super) fn launch_layernorm(
        &self,
        stream: &CudaStream,
        x: &impl DevicePtr<u8>,
        x_off: u64,
        w: &impl DevicePtr<u8>,
        b: &impl DevicePtr<u8>,
        out: &impl DevicePtr<u8>,
        out_off: u64,
        num_tokens: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(x, stream, x_off))
            .u64(ptr_at(w, stream, 0))
            .u64(ptr_at(b, stream, 0))
            .u64(ptr_at(out, stream, out_off))
            .u32(num_tokens)
            .u32(dim)
            .f32(eps);
        // SAFETY: arguments match `ml5_layernorm_bf16` ABI.
        unsafe {
            args.launch(
                stream,
                &self.layernorm_bf16,
                cfg((num_tokens, 1, 1), (256, 1, 1)),
            )
        }
    }

    /// Launches `ml5_dsa_kv_append`.
    #[expect(clippy::too_many_arguments, reason = "matches ml5_dsa_kv_append ABI")]
    pub(super) fn launch_dsa_kv_append(
        &self,
        stream: &CudaStream,
        qkv_buf: &impl DevicePtr<u8>,
        qkv_off: u64,
        k_cache: &impl DevicePtr<u8>,
        k_off: u64,
        v_cache: &impl DevicePtr<u8>,
        v_off: u64,
        rows: u32,
        start_pos: u32,
        head_dim: u32,
        qkv_stride: u32,
        k_col_offset: u32,
        v_col_offset: u32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(qkv_buf, stream, qkv_off))
            .u64(ptr_at(k_cache, stream, k_off))
            .u64(ptr_at(v_cache, stream, v_off))
            .u32(rows)
            .u32(start_pos)
            .u32(head_dim)
            .u32(qkv_stride)
            .u32(k_col_offset)
            .u32(v_col_offset);
        // SAFETY: arguments match `ml5_dsa_kv_append` ABI.
        unsafe {
            args.launch(
                stream,
                &self.dsa_kv_append,
                cfg((head_dim.div_ceil(256), rows, 1), (256, 1, 1)),
            )
        }
    }

    /// Launches `ml5_dsa_idx_k_norm_append`.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches ml5_dsa_idx_k_norm_append ABI"
    )]
    pub(super) fn launch_dsa_idx_k_append(
        &self,
        stream: &CudaStream,
        idx_kw: &impl DevicePtr<u8>,
        idx_kw_off: u64,
        k_norm_w: &impl DevicePtr<u8>,
        k_norm_b: &impl DevicePtr<u8>,
        idx_k_cache: &impl DevicePtr<u8>,
        k_cache_off: u64,
        rows: u32,
        start_pos: u32,
        idx_dim: u32,
        kw_stride: u32,
        eps: f32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(idx_kw, stream, idx_kw_off))
            .u64(ptr_at(k_norm_w, stream, 0))
            .u64(ptr_at(k_norm_b, stream, 0))
            .u64(ptr_at(idx_k_cache, stream, k_cache_off))
            .u32(rows)
            .u32(start_pos)
            .u32(idx_dim)
            .u32(kw_stride)
            .f32(eps);
        // SAFETY: arguments match `ml5_dsa_idx_k_norm_append` ABI.
        unsafe {
            args.launch(
                stream,
                &self.dsa_idx_k_norm_append,
                cfg((rows, 1, 1), (128, 1, 1)),
            )
        }
    }

    /// Launches `ml5_dsa_indexer_scores` + `ml5_dsa_indexer_topk`.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_dsa_indexer_scores and ml5_dsa_indexer_topk ABI"
    )]
    pub(super) fn launch_dsa_indexer_topk(
        &self,
        stream: &CudaStream,
        idx_q: &impl DevicePtr<u8>,
        idx_q_off: u64,
        idx_kw: &impl DevicePtr<u8>,
        idx_kw_off: u64,
        idx_k_cache: &impl DevicePtr<u8>,
        k_cache_off: u64,
        scores: &impl DevicePtr<u8>,
        topk_indices: &impl DevicePtr<u8>,
        topk_off: u64,
        rows: u32,
        start_pos: u32,
        idx_heads: u32,
        idx_dim: u32,
        topk: u32,
        score_stride: u32,
    ) -> Result<()> {
        let max_k_len = start_pos + rows;
        let kw_stride = idx_dim + idx_heads;
        let weights_scale = ((idx_dim as f32) * (idx_heads as f32)).sqrt().recip();
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(idx_q, stream, idx_q_off))
                .u64(ptr_at(idx_kw, stream, idx_kw_off))
                .u64(ptr_at(idx_k_cache, stream, k_cache_off))
                .u64(ptr_at(scores, stream, 0))
                .u32(rows)
                .u32(start_pos)
                .u32(idx_heads)
                .u32(idx_dim)
                .u32(kw_stride)
                .u32(score_stride)
                .f32(weights_scale);
            // SAFETY: arguments match `ml5_dsa_indexer_scores` ABI.
            unsafe {
                args.launch(
                    stream,
                    &self.dsa_indexer_scores,
                    cfg((max_k_len.div_ceil(4), rows, 1), (128, 1, 1)),
                )?;
            }
        }
        {
            let mut args = KernelArgs::default();
            args.u64(ptr_at(scores, stream, 0))
                .u64(ptr_at(topk_indices, stream, topk_off))
                .u32(rows)
                .u32(start_pos)
                .u32(topk)
                .u32(score_stride);
            // SAFETY: arguments match `ml5_dsa_indexer_topk` ABI.
            unsafe {
                args.launch(
                    stream,
                    &self.dsa_indexer_topk,
                    cfg((rows, 1, 1), (256, 1, 1)),
                )
            }
        }
    }

    /// Launches `ml5_dsa_mqa_attention`.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        reason = "matches ml5_dsa_mqa_attention ABI"
    )]
    pub(super) fn launch_dsa_mqa_attention(
        &self,
        stream: &CudaStream,
        qkv_buf: &impl DevicePtr<u8>,
        qkv_off: u64,
        k_cache: &impl DevicePtr<u8>,
        k_off: u64,
        v_cache: &impl DevicePtr<u8>,
        v_off: u64,
        topk_indices: &impl DevicePtr<u8>,
        topk_off: u64,
        out_buf: &impl DevicePtr<u8>,
        out_off: u64,
        rows: u32,
        start_pos: u32,
        n_heads: u32,
        head_dim: u32,
        qkv_stride: u32,
        topk: u32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(qkv_buf, stream, qkv_off))
            .u64(ptr_at(k_cache, stream, k_off))
            .u64(ptr_at(v_cache, stream, v_off))
            .u64(ptr_at(topk_indices, stream, topk_off))
            .u64(ptr_at(out_buf, stream, out_off))
            .u32(rows)
            .u32(start_pos)
            .u32(n_heads)
            .u32(head_dim)
            .u32(qkv_stride)
            .u32(topk)
            .f32((head_dim as f32).sqrt().recip());
        // SAFETY: arguments match `ml5_dsa_mqa_attention` ABI.
        unsafe {
            args.launch(
                stream,
                &self.dsa_mqa_attention,
                cfg((n_heads, rows, 1), (128, 1, 1)),
            )
        }
    }

    /// Launches `ml5_clamped_relu2_inplace`.
    pub(super) fn launch_clamped_relu2_inplace(
        &self,
        stream: &CudaStream,
        buf: &impl DevicePtr<u8>,
        num_elements: u32,
        clamp_scale: f32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(buf, stream, 0))
            .u32(num_elements)
            .f32(clamp_scale)
            .f32(1.0_f32 / clamp_scale);
        // SAFETY: arguments match `ml5_clamped_relu2_inplace` ABI.
        unsafe {
            args.launch(
                stream,
                &self.clamped_relu2_inplace,
                cfg((num_elements.div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    /// Launches `laminar_moe_nvfp4_w1_act` (`ClampedRelu2`).
    #[expect(
        clippy::too_many_arguments,
        reason = "matches laminar_moe_nvfp4_w1_act ABI"
    )]
    pub(super) fn launch_moe_nvfp4_w1_clamped(
        &self,
        stream: &CudaStream,
        x: &impl DevicePtr<u8>,
        topk_ids: &impl DevicePtr<u8>,
        w_u8: &impl DevicePtr<u8>,
        sc_u8: &impl DevicePtr<u8>,
        out: &impl DevicePtr<u8>,
        num_tokens: u32,
        topk: u32,
        in_dim: u32,
        hidden_dim: u32,
        global_scale: f32,
        clamp_scale: f32,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        args.u64(ptr_at(x, stream, 0))
            .u64(ptr_at(topk_ids, stream, 0))
            .u64(ptr_at(w_u8, stream, 0))
            .u64(ptr_at(sc_u8, stream, 0))
            .u64(ptr_at(out, stream, 0))
            .u32(num_tokens)
            .u32(topk)
            .u32(in_dim)
            .u32(hidden_dim)
            .f32(global_scale)
            .f32(clamp_scale)
            .f32(1.0_f32 / clamp_scale);
        // SAFETY: arguments match `laminar_moe_nvfp4_w1_act` ABI.
        unsafe {
            args.launch(
                stream,
                &self.moe_nvfp4_w1_act,
                cfg((hidden_dim.div_ceil(4), topk, num_tokens), (128, 1, 1)),
            )
        }
    }
}
