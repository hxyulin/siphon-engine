//! Laminar CUDA kernel table and launch wrappers for Muse Glimmer 1.5.

use std::sync::Arc;

use anyhow::Result;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr as _, LaunchConfig,
};

use crate::gpu::{Cubins, KernelArgs};

use super::MAX_MG_ATTN_PART_SLOTS;
use super::weights::{DflashLinear, Nvfp4Linear};

pub(super) struct MgKernels {
    pub(super) _module: Arc<CudaModule>,
    pub(super) rmsnorm_bf16: CudaFunction,
    pub(super) post_norm_add_rmsnorm: CudaFunction,
    pub(super) gemv_nvfp4: CudaFunction,
    pub(super) gemv_nvfp4_qkvg: CudaFunction,
    pub(super) gemv_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) quant_act_nvfp4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_gate_up_swiglu: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a4_prefill_gate_up_swiglu: CudaFunction,
    pub(super) quant_act_fp8_e4m3: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_qkvg: CudaFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_gate_up_swiglu: CudaFunction,
    pub(super) lm_head_nvfp4_w4a4: CudaFunction,
    pub(super) lm_head_nvfp4: CudaFunction,
    pub(super) gemm_bf16: CudaFunction,
    pub(super) gemm_bf16_small_n: CudaFunction,
    pub(super) qk_norm_rope_kv_bf16: CudaFunction,
    pub(super) qk_norm_kv_nvfp4: CudaFunction,
    pub(super) gqa_attn_bf16: CudaFunction,
    pub(super) gqa_attn_nvfp4_splitk: CudaFunction,
    pub(super) gqa_attn_splitk_reduce: CudaFunction,
    pub(super) qk_norm_rope_kv_bf16_batched: CudaFunction,
    pub(super) qk_norm_kv_nvfp4_batched: CudaFunction,
    pub(super) gqa_attn_bf16_batched: CudaFunction,
    pub(super) gqa_attn_nvfp4_splitk_batched: CudaFunction,
    pub(super) swiglu_bf16: CudaFunction,
    pub(super) add_inplace_bf16: CudaFunction,
    pub(super) argmax_f32: CudaFunction,
    pub(super) sample_topkp_dflash: CudaFunction,
    pub(super) dflash_qk_norm_rope_kv: CudaFunction,
    pub(super) dflash_conv_apply: CudaFunction,
    pub(super) dflash_attn_bf16: CudaFunction,
    pub(super) dflash_topk_vocab: CudaFunction,
}

impl MgKernels {
    pub(super) fn load(ctx: &Arc<CudaContext>, modules: &Cubins<'_>) -> Result<Self> {
        let module = modules.load(ctx, "muse_glimmer", None)?;
        let f = |name: &str| modules.load_function(ctx, &module, name);
        Ok(Self {
            rmsnorm_bf16: f("laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: f("laminar_post_norm_add_rmsnorm_bf16")?,
            gemv_nvfp4: f("laminar_gemv_nvfp4_bf16")?,
            gemv_nvfp4_qkvg: f("laminar_gemv_nvfp4_qkvg_bf16")?,
            gemv_nvfp4_gate_up_swiglu: f("laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4: f("laminar_gemm_nvfp4_bf16")?,
            gemm_nvfp4_qkvg: f("laminar_gemm_nvfp4_qkvg_bf16")?,
            gemm_nvfp4_gate_up_swiglu: f("laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_prefill: f("laminar_gemm_nvfp4_prefill_bf16")?,
            gemm_nvfp4_prefill_qkvg: f("laminar_gemm_nvfp4_prefill_qkvg_bf16")?,
            gemm_nvfp4_prefill_gate_up_swiglu: f("laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16")?,
            quant_act_nvfp4: f("laminar_quant_act_nvfp4")?,
            gemm_nvfp4_w4a4: f("laminar_gemm_nvfp4_w4a4_bf16")?,
            gemm_nvfp4_w4a4_qkvg: f("laminar_gemm_nvfp4_w4a4_qkvg_bf16")?,
            gemm_nvfp4_w4a4_gate_up_swiglu: f("laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_w4a4_prefill: f("laminar_gemm_nvfp4_w4a4_prefill_bf16")?,
            gemm_nvfp4_w4a4_prefill_qkvg: f("laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16")?,
            gemm_nvfp4_w4a4_prefill_gate_up_swiglu: f(
                "laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
            )?,
            quant_act_fp8_e4m3: f("laminar_quant_act_fp8_e4m3")?,
            gemm_nvfp4_w4a8_prefill: f("laminar_gemm_nvfp4_w4a8_prefill_bf16")?,
            gemm_nvfp4_w4a8_prefill_qkvg: f("laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16")?,
            gemm_nvfp4_w4a8_prefill_gate_up_swiglu: f(
                "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
            )?,
            lm_head_nvfp4_w4a4: f("laminar_lm_head_nvfp4_w4a4_f32")?,
            lm_head_nvfp4: f("laminar_lm_head_nvfp4_f32")?,
            gemm_bf16: f("laminar_gemm_bf16")?,
            gemm_bf16_small_n: f("laminar_gemm_bf16_small_n")?,
            qk_norm_rope_kv_bf16: f("laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: f("laminar_qk_norm_kv_append_nvfp4")?,
            gqa_attn_bf16: f("laminar_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: f("laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: f("laminar_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: f("laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: f("laminar_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: f("laminar_gqa_attn_bf16_batched")?,
            gqa_attn_nvfp4_splitk_batched: f("laminar_gqa_attn_nvfp4_splitk_batched")?,
            swiglu_bf16: f("laminar_swiglu_bf16")?,
            add_inplace_bf16: f("laminar_add_inplace_bf16")?,
            argmax_f32: f("laminar_argmax_f32")?,
            sample_topkp_dflash: f("laminar_sample_topkp_dflash_f32")?,
            dflash_qk_norm_rope_kv: f("laminar_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: f("laminar_dflash_conv_apply")?,
            dflash_attn_bf16: f("laminar_dflash_attn_bf16")?,
            dflash_topk_vocab: f("laminar_dflash_topk_vocab")?,
            _module: module,
        })
    }
}

pub(super) const fn lcfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

pub(super) const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if seq_end <= 512 {
        return 1;
    }
    let max_fit = (MAX_MG_ATTN_PART_SLOTS / n_toks) as u32;
    let max_fit = if max_fit == 0 {
        1
    } else if max_fit > 64 {
        64
    } else {
        max_fit
    };
    let desired = if n_toks >= 128 {
        if seq_end >= 32_768 { 2 } else { 1 }
    } else if seq_end <= 2048 {
        4
    } else if seq_end <= 8192 {
        8
    } else if seq_end <= 32_768 {
        16
    } else if seq_end <= 131_072 {
        32
    } else {
        64
    };
    if desired < max_fit { desired } else { max_fit }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(eps)
        .arg(dim)
        .arg(rows)
        .arg(plus_one);
    // SAFETY: matches `laminar_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_post_norm_add_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    residual: u64,
    sub_out: u64,
    w_post: u64,
    w_next: u64,
    out_normed: u64,
    post_eps: f32,
    next_eps: f32,
    dim: u32,
    rows: u32,
    do_next: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(residual)
        .arg(sub_out)
        .arg(w_post)
        .arg(w_next)
        .arg(out_normed)
        .arg(post_eps)
        .arg(next_eps)
        .arg(dim)
        .arg(rows)
        .arg(do_next);
    // SAFETY: matches `laminar_post_norm_add_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
pub(super) fn launch_nvfp4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4,
                lcfg(((w.out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_quant_act_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(m as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_quant_act_nvfp4`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_bf16` (BM=128, BN=128, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill,
                lcfg(
                    (
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way Q/K/V/Gate ABI")]
pub(super) fn launch_nvfp4_qkvg_gemv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(8) * 2 + n_kv.div_ceil(8) * 2;
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemv_nvfp4_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &kernels.gemv_nvfp4_qkvg,
            lcfg((total_blks, 1, 1), (128, 1, 1)),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused 4-way W4A16 Q/K/V/Gate ABI"
)]
pub(super) fn launch_nvfp4_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q * 2 + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_qkvg_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16` (2-warp 64t k256 Split-K).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 3-way W4A16 Q/K/V ABI")]
pub(super) fn launch_nvfp4_qkv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yq)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wq.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_qkvg_bf16`; grid.x covers only [0..n_q + 2*n_kv).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_qkvg,
            lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way W4A4 Q/K/V/Gate ABI")]
pub(super) fn launch_nvfp4_w4a4_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(32) * 2 + n_kv.div_ceil(32) * 2;
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(128) * 2 + n_kv.div_ceil(128) * 2;
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_qkvg_bf16` (BM=128, BN=128, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(128), 1), (256, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (128, 1, 1)),
            )
        }
    }
}

pub(super) fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4_gate_up_swiglu,
                lcfg(((w_gate.out_dim as u32).div_ceil(4), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16` (BM=64, BN=64, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(64),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(16),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused W4A4 gate+up+SwiGLU ABI")]
pub(super) fn launch_nvfp4_w4a4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w_gate.w_u8.device_ptr(stream).0)
        .arg(w_gate.sc_u8.device_ptr(stream).0)
        .arg(w_up.w_u8.device_ptr(stream).0)
        .arg(w_up.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w_gate.gs2)
        .arg(w_up.gs2)
        .arg(m as u32)
        .arg(w_gate.out_dim as u32)
        .arg(w_gate.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16` (BM=128, BN=64, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `laminar_gemm_nvfp4_w4a4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(32),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

pub(super) fn launch_quant_act_fp8_e4m3(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_fp8: u64,
    x_scale: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x).arg(x_fp8).arg(x_scale).arg(m as u32).arg(k as u32);
    // SAFETY: matches `laminar_quant_act_fp8_e4m3` (grid=(m,1,1), block=(256,1,1)).
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

pub(super) fn launch_nvfp4_w4a8_prefill_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_fp8: u64,
    x_scale: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_bf16` (BM=128, BN=128, BK=64, 256t).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_w4a8_prefill,
            lcfg(
                (
                    (w.out_dim as u32).div_ceil(128),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a8_prefill_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_fp8: u64,
    x_scale: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(wq.out_dim as u32)
        .arg(wk.out_dim as u32)
        .arg(wq.in_dim as u32);
    let gx = (wq.out_dim as u32).div_ceil(128) * 2 + (wk.out_dim as u32).div_ceil(128) * 2;
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16` (BM=128, BN=128, BK=64, 256t).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_w4a8_prefill_qkvg,
            lcfg((gx, (m as u32).div_ceil(128), 1), (256, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_nvfp4_w4a8_prefill_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_fp8: u64,
    x_scale: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_fp8)
        .arg(x_scale)
        .arg(w_gate.w_u8.device_ptr(stream).0)
        .arg(w_gate.sc_u8.device_ptr(stream).0)
        .arg(w_up.w_u8.device_ptr(stream).0)
        .arg(w_up.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w_gate.gs2)
        .arg(w_up.gs2)
        .arg(m as u32)
        .arg(w_gate.out_dim as u32)
        .arg(w_gate.in_dim as u32);
    // SAFETY: matches `laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16` (BM=128, BN=64, BK=64, 256t).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_w4a8_prefill_gate_up_swiglu,
            lcfg(
                (
                    (w_gate.out_dim as u32).div_ceil(64),
                    (m as u32).div_ceil(128),
                    1,
                ),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
pub(super) fn launch_bf16_gemm_small_n(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_gemm_bf16_small_n` (BM=2, BN=4, 8-warp K-reduction, 256t).
    unsafe {
        a.launch(
            stream,
            func,
            lcfg(
                ((n as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
pub(super) fn launch_bf16_gemm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else {
        ((n as u32).div_ceil(16), (m as u32).div_ceil(16))
    };
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `laminar_gemm_bf16`.
    unsafe { a.launch(stream, func, lcfg((grid_x, grid_y, 1), (128, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
pub(super) fn launch_dflash_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &DflashLinear,
    y: u64,
    m: usize,
) -> Result<()> {
    match w {
        DflashLinear::Nvfp4(l) => launch_nvfp4_linear(stream, kernels, x, l, y, m),
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => launch_bf16_gemm(
            stream,
            &kernels.gemm_bf16,
            x,
            buf.device_ptr(stream).0,
            y,
            m,
            *out_dim,
            *in_dim,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
pub(super) fn launch_dflash_conv(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    base_k: u64,
    delta: u64,
    y: u64,
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(base_k)
        .arg(delta)
        .arg(y)
        .arg(block_len)
        .arg(hidden)
        .arg(group_size)
        .arg(side);
    // SAFETY: matches `laminar_dflash_conv_apply`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((hidden.div_ceil(256), block_len, 1), (256, 1, 1)),
        )
    }
}

pub(super) fn launch_add_inplace(
    stream: &CudaStream,
    func: &CudaFunction,
    a_ptr: u64,
    b_ptr: u64,
    n_elems: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(a_ptr).arg(b_ptr).arg(n_elems);
    // SAFETY: matches `laminar_add_inplace_bf16`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((n_elems.div_ceil(256), 1, 1), (256, 1, 1)),
        )
    }
}
