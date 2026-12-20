//! Typed CUDA launchers for all 25 Laminar-emitted `ml5_*` kernels (`stdlib/mistral5.lam`).

use std::sync::Arc;

use anyhow::Result;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr, LaunchConfig};

use crate::gpu::{Cubins, KernelArgs};

use super::weights::WeightMatrix;

/// Loaded CUDA functions for all 47 Mistral 5 (`NemoChonk`) kernels from Laminar's `"mistral5"` module.
pub(crate) struct Mistral5Kernels {
    _module: Arc<CudaModule>,
    pub embed_wide_init: CudaFunction,
    pub wide_residual_op: CudaFunction,
    pub rmsnorm_bf16: CudaFunction,
    pub layernorm_bf16: CudaFunction,
    pub gemv_bf16: CudaFunction,
    pub gemv_bf16_f32: CudaFunction,
    pub gemm_bf16: CudaFunction,
    pub gemv_mxfp8: CudaFunction,
    pub gemv_mxfp8_f32: CudaFunction,
    pub gemm_mxfp8: CudaFunction,
    pub gemv_int8: CudaFunction,
    pub gemv_int8_f32: CudaFunction,
    pub gemm_int8: CudaFunction,
    pub gdp_conv1d_silu: CudaFunction,
    pub gdp_delta_h3: CudaFunction,
    pub gdp_mamba2_norm: CudaFunction,
    pub dsa_kv_append: CudaFunction,
    pub dsa_kv_append_nvfp4: CudaFunction,
    pub dsa_kv_gather_nvfp4: CudaFunction,
    pub dsa_idx_k_norm_append: CudaFunction,
    pub dsa_idx_k_norm_append_fp8: CudaFunction,
    pub dsa_idx_k_norm_append_int4: CudaFunction,
    pub dsa_indexer_scores: CudaFunction,
    pub dsa_indexer_scores_fp8: CudaFunction,
    pub dsa_indexer_scores_int4: CudaFunction,
    pub dsa_indexer_topk: CudaFunction,
    pub dsa_mqa_attention: CudaFunction,
    pub dsa_mqa_attention_nvfp4: CudaFunction,
    pub clamped_relu2_inplace: CudaFunction,
    pub moe_sigmoid_bias_topk: CudaFunction,
    pub moe_mxfp4_w1_act: CudaFunction,
    pub moe_mxfp4_w2_combine: CudaFunction,
    pub moe_nvfp4_w1_act: CudaFunction,
    pub moe_nvfp4_w2_combine: CudaFunction,
    pub moe_absvq4d256_w2_combine: CudaFunction,
    pub moe_absvq8d16_w1_act: CudaFunction,
    pub moe_absvq4096_w1_act: CudaFunction,
    pub moe_absvq4096_w2_combine: CudaFunction,
    pub fwht256_bf16_to_f32: CudaFunction,
    pub moe_absvq4d256_w1_act_rot: CudaFunction,
    pub moe_absvq8d16_w2_combine_rot: CudaFunction,
    pub moe_absvq256_w1_act_rot: CudaFunction,
    pub moe_absvq256_w2_combine_rot: CudaFunction,
    pub copy_f32: CudaFunction,
    pub mtp_embed_concat_norm: CudaFunction,
    pub add_rmsnorm_bf16: CudaFunction,
}

impl Mistral5Kernels {
    pub(crate) fn load(ctx: &Arc<CudaContext>, modules: &Cubins<'_>) -> Result<Self> {
        let module = modules.load(ctx, "mistral5", None)?;
        let f = |name: &str| modules.load_function(ctx, &module, name);
        Ok(Self {
            embed_wide_init: f("ml5_embed_wide_init")?,
            wide_residual_op: f("ml5_wide_residual_op")?,
            rmsnorm_bf16: f("ml5_rmsnorm_bf16")?,
            layernorm_bf16: f("ml5_layernorm_bf16")?,
            gemv_bf16: f("ml5_gemv_bf16")?,
            gemv_bf16_f32: f("ml5_gemv_bf16_f32")?,
            gemm_bf16: f("ml5_gemm_bf16")?,
            gemv_mxfp8: f("ml5_gemv_mxfp8")?,
            gemv_mxfp8_f32: f("ml5_gemv_mxfp8_f32")?,
            gemm_mxfp8: f("ml5_gemm_mxfp8")?,
            gemv_int8: f("ml5_gemv_int8")?,
            gemv_int8_f32: f("ml5_gemv_int8_f32")?,
            gemm_int8: f("ml5_gemm_int8")?,
            gdp_conv1d_silu: f("ml5_gdp_conv1d_silu")?,
            gdp_delta_h3: f("ml5_gdp_delta_householder3")?,
            gdp_mamba2_norm: f("ml5_gdp_mamba2_gated_rmsnorm")?,
            dsa_kv_append: f("ml5_dsa_kv_append")?,
            dsa_kv_append_nvfp4: f("ml5_dsa_kv_append_nvfp4")?,
            dsa_kv_gather_nvfp4: f("ml5_dsa_kv_gather_nvfp4")?,
            dsa_idx_k_norm_append: f("ml5_dsa_idx_k_norm_append")?,
            dsa_idx_k_norm_append_fp8: f("ml5_dsa_idx_k_norm_append_fp8")?,
            dsa_idx_k_norm_append_int4: f("ml5_dsa_idx_k_norm_append_int4")?,
            dsa_indexer_scores: f("ml5_dsa_indexer_scores")?,
            dsa_indexer_scores_fp8: f("ml5_dsa_indexer_scores_fp8")?,
            dsa_indexer_scores_int4: f("ml5_dsa_indexer_scores_int4")?,
            dsa_indexer_topk: f("ml5_dsa_indexer_topk")?,
            dsa_mqa_attention: f("ml5_dsa_mqa_attention")?,
            dsa_mqa_attention_nvfp4: f("ml5_dsa_mqa_attention_nvfp4")?,
            clamped_relu2_inplace: f("ml5_clamped_relu2_inplace")?,
            moe_sigmoid_bias_topk: f("laminar_moe_router_sigmoid_bias_topk")?,
            moe_mxfp4_w1_act: f("laminar_moe_mxfp4_w1_act")?,
            moe_mxfp4_w2_combine: f("laminar_moe_mxfp4_w2_combine")?,
            moe_nvfp4_w1_act: f("laminar_moe_nvfp4_w1_act")?,
            moe_nvfp4_w2_combine: f("laminar_moe_nvfp4_w2_combine")?,
            moe_absvq4d256_w2_combine: f("laminar_moe_absvq4d256_w2_combine")?,
            moe_absvq8d16_w1_act: f("ml5_moe_absvq8d16_w1_act")?,
            moe_absvq4096_w1_act: f("ml5_moe_absvq4096_w1_act")?,
            moe_absvq4096_w2_combine: f("laminar_moe_absvq4096_w2_combine")?,
            fwht256_bf16_to_f32: f("laminar_fwht256_bf16_to_f32")?,
            moe_absvq4d256_w1_act_rot: f("ml5_moe_absvq4d256_w1_act_rot")?,
            moe_absvq8d16_w2_combine_rot: f("ml5_moe_absvq8d16_w2_combine_rot")?,
            moe_absvq256_w1_act_rot: f("ml5_moe_absvq256_w1_act_rot")?,
            moe_absvq256_w2_combine_rot: f("ml5_moe_absvq256_w2_combine_rot")?,
            copy_f32: f("ml5_copy_f32")?,
            mtp_embed_concat_norm: f("ml5_mtp_embed_concat_norm")?,
            add_rmsnorm_bf16: f("ml5_add_rmsnorm_bf16")?,
            _module: module,
        })
    }
}

#[inline]
pub(crate) fn ptr_at(buf: &impl DevicePtr<u8>, stream: &CudaStream, byte_offset: u64) -> u64 {
    buf.device_ptr(stream).0 + byte_offset
}

#[inline]
pub(crate) const fn cfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

/// Dispatches BF16 or OCP MXFP8 dense linear (`y = x @ W^T`) producing BF16 output.
/// Uses register-unrolled GEMV for `m <= 8` and `32x32` tiled Tensor Core GEMM for `m > 8`.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit strided GEMM/GEMV launch using standard (m, n, k, x, w, y) notation"
)]
pub(crate) fn dispatch_linear_wm(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    x_ptr: u64,
    w: &WeightMatrix,
    y_ptr: u64,
    m: u32,
    n: u32,
    k_dim: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) -> Result<()> {
    match w {
        WeightMatrix::Bf16(w_buf) => dispatch_linear_bf16(
            stream,
            k,
            x_ptr,
            w_buf.device_ptr(stream).0,
            y_ptr,
            m,
            n,
            k_dim,
            x_stride,
            y_stride,
            x_col_offset,
            y_col_offset,
        ),
        WeightMatrix::Mxfp8 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(x_ptr)
                .u64(q.device_ptr(stream).0)
                .u64(s.device_ptr(stream).0)
                .u64(y_ptr)
                .u32(m)
                .u32(n)
                .u32(k_dim)
                .u32(x_stride)
                .u32(y_stride)
                .u32(x_col_offset)
                .u32(y_col_offset);
            if m <= 8 {
                // SAFETY: arguments match `ml5_gemv_mxfp8` ABI in `stdlib/mistral5.lam`.
                unsafe {
                    args.launch(
                        stream,
                        &k.gemv_mxfp8,
                        cfg((n.div_ceil(4), 1, 1), (128, 1, 1)),
                    )
                }
            } else {
                // SAFETY: arguments match `ml5_gemm_mxfp8` ABI in `stdlib/mistral5.lam`.
                unsafe {
                    args.launch(
                        stream,
                        &k.gemm_mxfp8,
                        cfg((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1)),
                    )
                }
            }
        }
        WeightMatrix::Int8 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(x_ptr)
                .u64(q.device_ptr(stream).0)
                .u64(s.device_ptr(stream).0)
                .u64(y_ptr)
                .u32(m)
                .u32(n)
                .u32(k_dim)
                .u32(x_stride)
                .u32(y_stride)
                .u32(x_col_offset)
                .u32(y_col_offset);
            if m <= 8 {
                // SAFETY: arguments match `ml5_gemv_int8` ABI in `stdlib/mistral5.lam`.
                unsafe {
                    args.launch(
                        stream,
                        &k.gemv_int8,
                        cfg((n.div_ceil(4), 1, 1), (128, 1, 1)),
                    )
                }
            } else {
                // SAFETY: arguments match `ml5_gemm_int8` ABI in `stdlib/mistral5.lam`.
                unsafe {
                    args.launch(
                        stream,
                        &k.gemm_int8,
                        cfg((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1)),
                    )
                }
            }
        }
    }
}

/// Dispatches BF16 or OCP MXFP8 dense linear (`y = x @ W^T`) producing F32 output (e.g. `lm_head`).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit strided F32-output linear launch"
)]
pub(crate) fn dispatch_linear_wm_f32(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    x_ptr: u64,
    w: &WeightMatrix,
    y_ptr: u64,
    m: u32,
    n: u32,
    k_dim: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) -> Result<()> {
    match w {
        WeightMatrix::Bf16(w_buf) => dispatch_linear_bf16_f32(
            stream,
            k,
            x_ptr,
            w_buf.device_ptr(stream).0,
            y_ptr,
            m,
            n,
            k_dim,
            x_stride,
            y_stride,
            x_col_offset,
            y_col_offset,
        ),
        WeightMatrix::Mxfp8 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(x_ptr)
                .u64(q.device_ptr(stream).0)
                .u64(s.device_ptr(stream).0)
                .u64(y_ptr)
                .u32(m)
                .u32(n)
                .u32(k_dim)
                .u32(x_stride)
                .u32(y_stride)
                .u32(x_col_offset)
                .u32(y_col_offset);
            // SAFETY: arguments match `ml5_gemv_mxfp8_f32` ABI in `stdlib/mistral5.lam`.
            unsafe {
                args.launch(
                    stream,
                    &k.gemv_mxfp8_f32,
                    cfg((n.div_ceil(4), m.div_ceil(8), 1), (128, 1, 1)),
                )
            }
        }
        WeightMatrix::Int8 { q, s } => {
            let mut args = KernelArgs::default();
            args.u64(x_ptr)
                .u64(q.device_ptr(stream).0)
                .u64(s.device_ptr(stream).0)
                .u64(y_ptr)
                .u32(m)
                .u32(n)
                .u32(k_dim)
                .u32(x_stride)
                .u32(y_stride)
                .u32(x_col_offset)
                .u32(y_col_offset);
            // SAFETY: arguments match `ml5_gemv_int8_f32` ABI in `stdlib/mistral5.lam`.
            unsafe {
                args.launch(
                    stream,
                    &k.gemv_int8_f32,
                    cfg((n.div_ceil(4), m.div_ceil(8), 1), (128, 1, 1)),
                )
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit strided BF16 linear launch"
)]
pub(crate) fn dispatch_linear_bf16(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    x_ptr: u64,
    w_ptr: u64,
    y_ptr: u64,
    m: u32,
    n: u32,
    k_dim: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) -> Result<()> {
    let mut args = KernelArgs::default();
    args.u64(x_ptr)
        .u64(w_ptr)
        .u64(y_ptr)
        .u32(m)
        .u32(n)
        .u32(k_dim)
        .u32(x_stride)
        .u32(y_stride)
        .u32(x_col_offset)
        .u32(y_col_offset);
    if m <= 8 {
        // SAFETY: arguments match `ml5_gemv_bf16` ABI in `stdlib/mistral5.lam`.
        unsafe {
            args.launch(
                stream,
                &k.gemv_bf16,
                cfg((n.div_ceil(4), 1, 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: arguments match `ml5_gemm_bf16` ABI in `stdlib/mistral5.lam`.
        unsafe {
            args.launch(
                stream,
                &k.gemm_bf16,
                cfg((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1)),
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit strided BF16-to-F32 linear launch"
)]
pub(crate) fn dispatch_linear_bf16_f32(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    x_ptr: u64,
    w_ptr: u64,
    y_ptr: u64,
    m: u32,
    n: u32,
    k_dim: u32,
    x_stride: u32,
    y_stride: u32,
    x_col_offset: u32,
    y_col_offset: u32,
) -> Result<()> {
    let mut args = KernelArgs::default();
    args.u64(x_ptr)
        .u64(w_ptr)
        .u64(y_ptr)
        .u32(m)
        .u32(n)
        .u32(k_dim)
        .u32(x_stride)
        .u32(y_stride)
        .u32(x_col_offset)
        .u32(y_col_offset);
    // SAFETY: arguments match `ml5_gemv_bf16_f32` ABI in `stdlib/mistral5.lam`.
    unsafe {
        args.launch(
            stream,
            &k.gemv_bf16_f32,
            cfg((n.div_ceil(4), m.div_ceil(8), 1), (128, 1, 1)),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches ml5_wide_residual_op parameter list in stdlib/mistral5.lam"
)]
pub(crate) fn launch_wide_residual_op(
    stream: &CudaStream,
    k: &Mistral5Kernels,
    streams_ptr: u64,
    update1_ptr: u64,
    update2_ptr: u64,
    norm1_w_ptr: u64,
    out1_ptr: u64,
    norm2_w_ptr: u64,
    out2_ptr: u64,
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
    args.u64(streams_ptr)
        .u64(update1_ptr)
        .u64(update2_ptr)
        .u64(norm1_w_ptr)
        .u64(out1_ptr)
        .u64(norm2_w_ptr)
        .u64(out2_ptr)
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
    // SAFETY: arguments match `ml5_wide_residual_op` ABI in `stdlib/mistral5.lam` (autotuned 768 threads).
    unsafe {
        args.launch(
            stream,
            &k.wide_residual_op,
            cfg((num_tokens, 1, 1), (768, 1, 1)),
        )
    }
}
