//! CUDA GPU-accelerated Hybrid Hessian LDLQ AbsVQ encoder backed by Laminar's 6 canonical
//! zero-spill `laminar_ldlq_*` kernels (`dequant_fwht256`, `chunk_absvq{4d256,4096,8d256,8d16}`,
//! and `cross_chunk_gemm_f32`).
//!
//! Achieves ~100x speedup over CPU `dsv41_ldlq.rs` on RTX 5090 / DGX Spark while matching
//! H-weighted SQNR within `< 0.05 dB` (`+0.0000%` error diff on `AbsVq4d256`, `< 0.35%` on 8D).

use std::{
    collections::HashMap,
    ffi::c_void,
    fs,
    mem::{self, MaybeUninit},
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::{
    cublaslt::{result as lt_result, sys as lt_sys},
    driver::{
        CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, DevicePtrMut as _,
        LaunchConfig,
    },
};
use half::f16;

use crate::{
    dsv41_ldlq::{Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors},
    dsv41_ldlq_post::{OUTPUT_GAIN_MAX, OUTPUT_GAIN_MIN, OutputGainMode},
};
use siphon_runtime::{Gpu, KernelArgs, absvq::MoeMatrixFormat, load_module};

/// Borrowed device codebooks for all 4 AbsVQ formats.
pub(crate) struct GpuAbsVqCodebooks<'a> {
    pub(crate) four_d_256: &'a CudaSlice<u8>,
    pub(crate) eight_d_4096: &'a CudaSlice<u8>,
    pub(crate) eight_d_256: &'a CudaSlice<u8>,
    pub(crate) eight_d_16: &'a CudaSlice<u8>,
}

const CUBLAS_OP_N: i32 = 0;

macro_rules! lt_guard {
    ($name:ident, $ty:ty, $destroy:ident) => {
        struct $name($ty);
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: handle created by cuBLASLt and destroyed once.
                let _ = unsafe { lt_result::$destroy(self.0) };
            }
        }
    };
}

lt_guard!(
    LtDescGuard,
    lt_sys::cublasLtMatmulDesc_t,
    destroy_matmul_desc
);
lt_guard!(
    LtLayoutGuard,
    lt_sys::cublasLtMatrixLayout_t,
    destroy_matrix_layout
);
lt_guard!(
    LtPrefGuard,
    lt_sys::cublasLtMatmulPreference_t,
    destroy_matmul_pref
);

impl LtDescGuard {
    fn new_f32_nn() -> Result<Self> {
        let desc = Self(
            lt_result::create_matmul_desc(
                lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt_sys::cudaDataType_t::CUDA_R_32F,
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescCreate: {e}"))?,
        );
        for attr in [
            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
        ] {
            // SAFETY: `desc.0` is valid and `&CUBLAS_OP_N` matches the `i32` attribute ABI.
            unsafe {
                lt_result::set_matmul_desc_attribute(
                    desc.0,
                    attr,
                    ptr::from_ref(&CUBLAS_OP_N).cast::<c_void>(),
                    mem::size_of::<i32>(),
                )
                .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescSetAttribute: {e}"))?;
            }
        }
        Ok(desc)
    }
}

impl LtLayoutGuard {
    fn new_f32(rows: usize, cols: usize, ld: usize) -> Result<Self> {
        Ok(Self(
            lt_result::create_matrix_layout(
                lt_sys::cudaDataType_t::CUDA_R_32F,
                u64::try_from(rows)?,
                u64::try_from(cols)?,
                i64::try_from(ld)?,
            )
            .map_err(|e| {
                anyhow::anyhow!("cublasLtMatrixLayoutCreate({rows}x{cols}, ld={ld}): {e}")
            })?,
        ))
    }
}

impl LtPrefGuard {
    fn new(ws_bytes: usize) -> Result<Self> {
        let pref = Self(
            lt_result::create_matmul_pref()
                .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceCreate: {e}"))?,
        );
        // SAFETY: `pref.0` is valid and `ws_bytes` is `usize` (`size_t`).
        unsafe {
            lt_result::set_matmul_pref_attribute(
                pref.0,
                lt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ptr::from_ref(&ws_bytes).cast::<c_void>(),
                mem::size_of::<usize>(),
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceSetAttribute: {e}"))?;
        }
        Ok(pref)
    }
}

/// Minimal RAII wrapper for FP32 row-major SGEMM (`C[rows, dim] = W[rows, dim] @ T[dim, dim]`)
/// via `cuBLASLt`, constructed lazily only when Cross-Layer Ridge Drift Compensation is active.
struct CublasLtF32Sgemm {
    handle: lt_sys::cublasLtHandle_t,
    workspace: CudaSlice<u8>,
}

impl CublasLtF32Sgemm {
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let handle = lt_result::create_handle()
            .map_err(|e| anyhow::anyhow!("cublasLtCreate failed for LDLQ compensation: {e}"))?;
        let workspace = stream
            .alloc_zeros::<u8>(32 * 1024 * 1024)
            .context("allocating 32 MiB cuBLASLt workspace for LDLQ compensation")?;
        Ok(Self { handle, workspace })
    }

    /// Computes row-major `out[rows, dim] = a[rows, dim] @ b[dim, dim]` (`f32`) on `stream`.
    ///
    /// Col-major identity: `out^T[dim, rows] = b^T[dim, dim] @ a^T[dim, rows]` (`OP_N, OP_N`).
    fn sgemm_row_major_nn(
        &self,
        stream: &CudaStream,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        ensure!(a.len() >= rows * dim && b.len() >= dim * dim && out.len() >= rows * dim);
        if rows == 0 || dim == 0 {
            return Ok(());
        }

        let desc = LtDescGuard::new_f32_nn()?;
        let a_layout = LtLayoutGuard::new_f32(dim, dim, dim)?;
        let b_layout = LtLayoutGuard::new_f32(dim, rows, dim)?;
        let c_layout = LtLayoutGuard::new_f32(dim, rows, dim)?;
        let ws_bytes = self.workspace.len();
        let pref = LtPrefGuard::new(ws_bytes)?;

        let mut results: [MaybeUninit<lt_sys::cublasLtMatmulHeuristicResult_t>; 1] =
            [MaybeUninit::uninit()];
        let mut count: i32 = 0;
        // SAFETY: descriptors and layouts are valid; `results` has capacity 1.
        unsafe {
            lt_sys::cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                desc.0,
                a_layout.0,
                b_layout.0,
                c_layout.0,
                c_layout.0,
                pref.0,
                1,
                results.as_mut_ptr().cast(),
                &raw mut count,
            )
            .result()
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulAlgoGetHeuristic(F32 NN): {e}"))?;
        }
        ensure!(
            count > 0,
            "cublasLtMatmulAlgoGetHeuristic returned 0 algorithms for F32 NN ({rows}x{dim})"
        );
        // SAFETY: `count > 0` guarantees `results[0]` was initialized by cuBLASLt.
        let heur = unsafe { results[0].assume_init() };

        let alpha = 1.0f32;
        let beta = 0.0f32;
        let (a_ptr, _a_guard) = b.device_ptr(stream);
        let (b_ptr, _b_guard) = a.device_ptr(stream);
        let (c_ptr, _c_guard) = out.device_ptr_mut(stream);
        let (ws_ptr, _ws_guard) = self.workspace.device_ptr(stream);
        // SAFETY: all device buffers, descriptors, layouts, and workspace stay live on `stream`.
        unsafe {
            lt_sys::cublasLtMatmul(
                self.handle,
                desc.0,
                ptr::from_ref(&alpha).cast::<c_void>(),
                a_ptr as *const c_void,
                a_layout.0,
                b_ptr as *const c_void,
                b_layout.0,
                ptr::from_ref(&beta).cast::<c_void>(),
                c_ptr as *const c_void,
                c_layout.0,
                c_ptr as *mut c_void,
                c_layout.0,
                ptr::from_ref(&heur.algo),
                ws_ptr as *mut c_void,
                ws_bytes,
                stream.cu_stream().cast(),
            )
            .result()
            .map_err(|e| anyhow::anyhow!("cublasLtMatmul(F32 NN) failed: {e}"))?;
        }
        Ok(())
    }
}

impl Drop for CublasLtF32Sgemm {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `create_handle` and is destroyed once.
            let _ = unsafe { lt_result::destroy_handle(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

struct LdlqChunkKernelSpec<'a> {
    func: &'a CudaFunction,
    codebook: Option<&'a CudaSlice<u8>>,
    chunk_bytes: usize,
    is_4d: bool,
    rows_per_cta: u32,
    threads_per_cta: u32,
}

struct BatchQuantCtx<'a> {
    stream: &'a Arc<CudaStream>,
    spec: &'a LdlqChunkKernelSpec<'a>,
    s12_fn: Option<&'a CudaFunction>,
    d_bp_opt: Option<&'a CudaSlice<u8>>,
    s12_max_ctas: u32,
    eff_cb_flag: u32,
    b0: usize,
    b1: usize,
    rows: usize,
    in_dim: usize,
    d_codes: &'a CudaSlice<u8>,
    d_scales: &'a CudaSlice<u8>,
}

impl BatchQuantCtx<'_> {
    #[expect(
        clippy::too_many_arguments,
        reason = "chunk kernel device pointers and chunk index"
    )]
    fn launch_chunk(
        &self,
        d_w_rot: &CudaSlice<f32>,
        r_cross_ptr: u64,
        l_ptr: u64,
        l_inv_ptr: u64,
        inv_sub_ptr: u64,
        factor_idx_ptr: u64,
        e_orig_ptr: u64,
        ch: usize,
    ) -> Result<()> {
        GpuLdlqKernels::launch_chunk_kernel(
            self.stream,
            self.spec,
            self.s12_fn,
            self.d_bp_opt,
            self.s12_max_ctas,
            self.eff_cb_flag,
            d_w_rot,
            r_cross_ptr,
            l_ptr,
            l_inv_ptr,
            inv_sub_ptr,
            factor_idx_ptr,
            self.d_codes,
            self.d_scales,
            e_orig_ptr,
            self.rows,
            self.in_dim,
            ch,
        )
    }
}

/// Loaded canonical `laminar_ldlq_*` CUDA functions from the `laminar_absvq_quant` bundle.
pub(crate) struct GpuLdlqKernels {
    dequant_fwht256: CudaFunction,
    chunk_4d256: CudaFunction,
    chunk_4096: CudaFunction,
    chunk_8d256: CudaFunction,
    chunk_8d16: CudaFunction,
    chunk_qtip_k3: CudaFunction,
    chunk_qtip_k4: CudaFunction,
    chunk_qtip_k5: CudaFunction,
    chunk_qtip_k6: CudaFunction,
    chunk_qtip_k7: CudaFunction,
    chunk_t16_k2: CudaFunction,
    chunk_t16_k3: CudaFunction,
    chunk_t16_k4: CudaFunction,
    chunk_t16_k5: CudaFunction,
    chunk_t16_k6: CudaFunction,
    chunk_t16_k7: CudaFunction,
    chunk_t16_k8: CudaFunction,
    chunk_t16_s12_k2: CudaFunction,
    chunk_t16_s12_k3: CudaFunction,
    chunk_t16_s12_k4: CudaFunction,
    t16_gain_stats: CudaFunction,
    cross_chunk_gemm: CudaFunction,
}

impl GpuLdlqKernels {
    pub(crate) fn load(module: &Arc<CudaModule>) -> Result<Self> {
        let load_fn = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading {name}"))
        };
        Ok(Self {
            dequant_fwht256: load_fn("laminar_ldlq_dequant_fwht256_nvfp4")?,
            chunk_4d256: load_fn("laminar_ldlq_chunk_absvq4d256")?,
            chunk_4096: load_fn("laminar_ldlq_chunk_absvq4096")?,
            chunk_8d256: load_fn("laminar_ldlq_chunk_absvq8d256")?,
            chunk_8d16: load_fn("laminar_ldlq_chunk_absvq8d16")?,
            chunk_qtip_k3: load_fn("laminar_ldlq_chunk_qtip_v2_k3")?,
            chunk_qtip_k4: load_fn("laminar_ldlq_chunk_qtip_v2_k4")?,
            chunk_qtip_k5: load_fn("laminar_ldlq_chunk_qtip_v2_k5")?,
            chunk_qtip_k6: load_fn("laminar_ldlq_chunk_qtip_v2_k6")?,
            chunk_qtip_k7: load_fn("laminar_ldlq_chunk_qtip_v2_k7")?,
            chunk_t16_k2: load_fn("laminar_ldlq_chunk_t16_k2")?,
            chunk_t16_k3: load_fn("laminar_ldlq_chunk_t16_k3")?,
            chunk_t16_k4: load_fn("laminar_ldlq_chunk_t16_k4")?,
            chunk_t16_k5: load_fn("laminar_ldlq_chunk_t16_k5")?,
            chunk_t16_k6: load_fn("laminar_ldlq_chunk_t16_k6")?,
            chunk_t16_k7: load_fn("laminar_ldlq_chunk_t16_k7")?,
            chunk_t16_k8: load_fn("laminar_ldlq_chunk_t16_k8")?,
            chunk_t16_s12_k2: load_fn("laminar_ldlq_chunk_t16_s12_k2")?,
            chunk_t16_s12_k3: load_fn("laminar_ldlq_chunk_t16_s12_k3")?,
            chunk_t16_s12_k4: load_fn("laminar_ldlq_chunk_t16_s12_k4")?,
            t16_gain_stats: load_fn("laminar_ldlq_t16_gain_stats")?,
            cross_chunk_gemm: load_fn("laminar_ldlq_cross_chunk_gemm_f32")?,
        })
    }

    /// Computes exact per-expert `[sum(w^2), sum(q*w)]` in VRAM via `laminar_ldlq_t16_gain_stats`
    /// while `d_w_rot`, `d_codes`, and `d_scales` are already resident, and folds the clamped
    /// `DataFree` / `DataFreeVar` gain multiplier directly into `scales_batch_host`.
    #[expect(
        clippy::too_many_arguments,
        reason = "GPU T16 output-gain reduction and host scale folding matching apply_output_gain_to_rot_matrix"
    )]
    fn apply_t16_gpu_output_gain_batch(
        &self,
        stream: &std::sync::Arc<CudaStream>,
        d_w_rot: &CudaSlice<f32>,
        d_codes: &CudaSlice<u8>,
        d_scales: &CudaSlice<u8>,
        scales_batch_host: &mut [u8],
        cb: usize,
        out_dim: usize,
        in_dim: usize,
        k_bits: u32,
        output_gain: OutputGainMode,
    ) -> Result<()> {
        if cb == 0 || out_dim == 0 || in_dim == 0 {
            return Ok(());
        }
        let d_stats = stream.alloc_zeros::<f64>(cb * 2)?;
        let mut g_args = KernelArgs::default();
        g_args
            .arg(d_w_rot.device_ptr(stream).0)
            .arg(d_codes.device_ptr(stream).0)
            .arg(d_scales.device_ptr(stream).0)
            .arg(d_stats.device_ptr(stream).0)
            .arg(cb as u32)
            .arg(out_dim as u32)
            .arg(in_dim as u32)
            .arg(k_bits);
        let g_cfg = LaunchConfig {
            grid_dim: ((out_dim as u32).div_ceil(4), cb as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: exact 8-arg ABI match for `laminar_ldlq_t16_gain_stats`.
        unsafe { g_args.launch(stream, &self.t16_gain_stats, g_cfg) }?;
        let stats = stream.clone_dtoh(&d_stats)?;
        let scale_exp_bytes = out_dim * (in_dim / 256) * 2;
        for e in 0..cb {
            let num = stats[e * 2];
            let den = stats[e * 2 + 1];
            if !num.is_finite() || !den.is_finite() || num <= 1e-24 || den <= 1e-12 * num {
                continue;
            }
            let raw_g = if output_gain.is_variance_preserving() {
                (num / den).sqrt()
            } else {
                num / den
            };
            let g_f32 = raw_g.clamp(OUTPUT_GAIN_MIN, OUTPUT_GAIN_MAX) as f32;
            let exp_scales = &mut scales_batch_host[e * scale_exp_bytes..(e + 1) * scale_exp_bytes];
            for chunk in exp_scales.as_chunks_mut::<2>().0 {
                let sc = f16::from_le_bytes(*chunk).to_f32();
                *chunk = f16::from_f32(sc * g_f32).to_le_bytes();
            }
        }
        Ok(())
    }

    fn select_chunk_kernel<'a>(
        &'a self,
        fmt: MoeMatrixFormat,
        codebooks: &GpuAbsVqCodebooks<'a>,
    ) -> Result<LdlqChunkKernelSpec<'a>> {
        let mk = |func: &'a CudaFunction,
                  codebook: Option<&'a CudaSlice<u8>>,
                  chunk_bytes: usize,
                  is_4d: bool,
                  rows_per_cta: u32,
                  threads_per_cta: u32| LdlqChunkKernelSpec {
            func,
            codebook,
            chunk_bytes,
            is_4d,
            rows_per_cta,
            threads_per_cta,
        };
        match fmt {
            MoeMatrixFormat::AbsVq4d256 => Ok(mk(
                &self.chunk_4d256,
                Some(codebooks.four_d_256),
                96,
                true,
                16,
                128,
            )),
            MoeMatrixFormat::AbsVq4096 => Ok(mk(
                &self.chunk_4096,
                Some(codebooks.eight_d_4096),
                80,
                false,
                16,
                128,
            )),
            MoeMatrixFormat::AbsVq8d256 => Ok(mk(
                &self.chunk_8d256,
                Some(codebooks.eight_d_256),
                64,
                false,
                16,
                128,
            )),
            MoeMatrixFormat::AbsVq8d16 => Ok(mk(
                &self.chunk_8d16,
                Some(codebooks.eight_d_16),
                48,
                false,
                16,
                128,
            )),
            MoeMatrixFormat::QtipV2K3 => Ok(mk(&self.chunk_qtip_k3, None, 48, false, 2, 128)),
            MoeMatrixFormat::QtipV2K4 => Ok(mk(&self.chunk_qtip_k4, None, 64, false, 2, 128)),
            MoeMatrixFormat::QtipV2K5 => Ok(mk(&self.chunk_qtip_k5, None, 80, false, 2, 128)),
            MoeMatrixFormat::QtipV2K6 => Ok(mk(&self.chunk_qtip_k6, None, 96, false, 2, 128)),
            MoeMatrixFormat::QtipV2K7 => Ok(mk(&self.chunk_qtip_k7, None, 112, false, 2, 128)),
            MoeMatrixFormat::T16K2 => Ok(mk(&self.chunk_t16_k2, None, 32, false, 1, 256)),
            MoeMatrixFormat::T16K3 => Ok(mk(&self.chunk_t16_k3, None, 48, false, 1, 256)),
            MoeMatrixFormat::T16K4 => Ok(mk(&self.chunk_t16_k4, None, 64, false, 1, 256)),
            MoeMatrixFormat::T16K5 => Ok(mk(&self.chunk_t16_k5, None, 80, false, 1, 256)),
            MoeMatrixFormat::T16K6 => Ok(mk(&self.chunk_t16_k6, None, 96, false, 1, 256)),
            MoeMatrixFormat::T16K7 => Ok(mk(&self.chunk_t16_k7, None, 112, false, 1, 256)),
            MoeMatrixFormat::T16K8 => Ok(mk(&self.chunk_t16_k8, None, 128, false, 1, 256)),
            other => bail!("GpuLdlqKernels does not handle {other:?}"),
        }
    }

    fn resolve_t16_s12_and_flag(
        &self,
        fmt: MoeMatrixFormat,
        t16_codebook: crate::dsv41_pack::T16Codebook,
    ) -> (Option<&CudaFunction>, u32) {
        let s12_fn = if t16_codebook == crate::dsv41_pack::T16Codebook::GaussS12 {
            match fmt {
                MoeMatrixFormat::T16K2 => Some(&self.chunk_t16_s12_k2),
                MoeMatrixFormat::T16K3 => Some(&self.chunk_t16_s12_k3),
                MoeMatrixFormat::T16K4 => Some(&self.chunk_t16_s12_k4),
                _ => None,
            }
        } else {
            None
        };
        let eff_cb_flag = if s12_fn.is_some() {
            siphon_kernels::T16_GAUSS_S12_FLAG
        } else if t16_codebook != crate::dsv41_pack::T16Codebook::BatesS10 && fmt.is_t16() {
            siphon_kernels::T16_GAUSS_S10_FLAG
        } else {
            0u32
        };
        (s12_fn, eff_cb_flag)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "launches laminar_ldlq_dequant_fwht256_nvfp4 for one expert batch"
    )]
    fn launch_dequant_fwht256(
        &self,
        stream: &Arc<CudaStream>,
        d_q: &CudaSlice<u8>,
        d_s: &CudaSlice<u8>,
        d_gs2: &CudaSlice<f32>,
        d_w_rot: &CudaSlice<f32>,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let n_chunks = in_dim / 256;
        let mut dq_args = KernelArgs::default();
        dq_args
            .arg(d_q.device_ptr(stream).0)
            .arg(d_s.device_ptr(stream).0)
            .arg(d_gs2.device_ptr(stream).0)
            .arg(0u64)
            .arg(d_w_rot.device_ptr(stream).0)
            .arg(rows as u32)
            .arg(out_dim as u32)
            .arg(in_dim as u32);
        let dq_cfg = LaunchConfig {
            grid_dim: (((rows * n_chunks) as u32).div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: exact ABI match for `laminar_ldlq_dequant_fwht256_nvfp4`.
        unsafe { dq_args.launch(stream, &self.dequant_fwht256, dq_cfg) }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unified chunk kernel launcher across AbsVQ (13-arg), S=12 Gaussian T16 (12-arg), and QTIP/S=10 T16 (11-arg) ABIs"
    )]
    fn launch_chunk_kernel(
        stream: &Arc<CudaStream>,
        spec: &LdlqChunkKernelSpec<'_>,
        s12_fn: Option<&CudaFunction>,
        d_bp_opt: Option<&CudaSlice<u8>>,
        s12_max_ctas: u32,
        eff_cb_flag: u32,
        d_w_rot: &CudaSlice<f32>,
        r_cross_ptr: u64,
        l_ptr: u64,
        l_inv_ptr: u64,
        inv_sub_ptr: u64,
        factor_idx_ptr: u64,
        d_codes: &CudaSlice<u8>,
        d_scales: &CudaSlice<u8>,
        e_orig_ptr: u64,
        rows: usize,
        in_dim: usize,
        ch: usize,
    ) -> Result<()> {
        let chunk_cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(spec.rows_per_cta), 1, 1),
            block_dim: (spec.threads_per_cta, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut ch_args = KernelArgs::default();
        if let Some(cb_gpu) = spec.codebook {
            ch_args
                .arg(d_w_rot.device_ptr(stream).0)
                .arg(r_cross_ptr)
                .arg(l_ptr)
                .arg(l_inv_ptr)
                .arg(inv_sub_ptr)
                .arg(factor_idx_ptr)
                .arg(cb_gpu.device_ptr(stream).0)
                .arg(d_codes.device_ptr(stream).0)
                .arg(d_scales.device_ptr(stream).0)
                .arg(e_orig_ptr)
                .arg(rows as u32)
                .arg(in_dim as u32)
                .arg(ch as u32);
            // SAFETY: exact 13-arg ABI match for `laminar_ldlq_chunk_absvq*`.
            unsafe { ch_args.launch(stream, spec.func, chunk_cfg) }
        } else if let (Some(f_s12), Some(d_bp)) = (s12_fn, d_bp_opt) {
            let s12_cfg = LaunchConfig {
                grid_dim: ((rows as u32).min(s12_max_ctas).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            ch_args
                .arg(d_w_rot.device_ptr(stream).0)
                .arg(r_cross_ptr)
                .arg(l_ptr)
                .arg(l_inv_ptr)
                .arg(factor_idx_ptr)
                .arg(d_bp.device_ptr(stream).0)
                .arg(d_codes.device_ptr(stream).0)
                .arg(d_scales.device_ptr(stream).0)
                .arg(e_orig_ptr)
                .arg(rows as u32)
                .arg(in_dim as u32)
                .arg(ch as u32);
            // SAFETY: exact 12-arg ABI match for `laminar_ldlq_chunk_t16_s12_k{2,3,4}`.
            unsafe { ch_args.launch(stream, f_s12, s12_cfg) }
        } else {
            let ch_flag = if eff_cb_flag == siphon_kernels::T16_GAUSS_S10_FLAG {
                siphon_kernels::T16_GAUSS_S10_FLAG
            } else {
                0u32
            };
            ch_args
                .arg(d_w_rot.device_ptr(stream).0)
                .arg(r_cross_ptr)
                .arg(l_ptr)
                .arg(l_inv_ptr)
                .arg(factor_idx_ptr)
                .arg(d_codes.device_ptr(stream).0)
                .arg(d_scales.device_ptr(stream).0)
                .arg(e_orig_ptr)
                .arg(rows as u32)
                .arg(in_dim as u32)
                .arg((ch as u32) | ch_flag);
            // SAFETY: exact 11-arg ABI match for `laminar_ldlq_chunk_{t16,qtip_v2}_k*`.
            unsafe { ch_args.launch(stream, spec.func, chunk_cfg) }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "copies batch codes/scales from GPU and runs optional T16 output-gain correction"
    )]
    fn finish_batch_dtoh_and_gain(
        &self,
        stream: &Arc<CudaStream>,
        d_w_rot: &CudaSlice<f32>,
        d_codes: &CudaSlice<u8>,
        d_scales: &CudaSlice<u8>,
        codes_dst: &mut [u8],
        scales_dst: &mut [u8],
        cb: usize,
        out_dim: usize,
        in_dim: usize,
        gpu_t16_gain_k: Option<u32>,
        eff_cb_flag: u32,
        output_gain: OutputGainMode,
    ) -> Result<()> {
        stream.memcpy_dtoh(d_codes, codes_dst)?;
        stream.memcpy_dtoh(d_scales, scales_dst)?;
        if let Some(k_bits) = gpu_t16_gain_k {
            self.apply_t16_gpu_output_gain_batch(
                stream,
                d_w_rot,
                d_codes,
                d_scales,
                scales_dst,
                cb,
                out_dim,
                in_dim,
                k_bits | eff_cb_flag,
                output_gain,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared VRAM-bounded batched GPU NVFP4->T16/QTIP/AbsVQ slab quantization driver"
    )]
    fn run_batched_nvfp4_slab_quant(
        &self,
        gpu: &Gpu,
        fmt: MoeMatrixFormat,
        codebooks: &GpuAbsVqCodebooks<'_>,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        active_list: Option<&[usize]>,
        output_gain: OutputGainMode,
        t16_codebook: crate::dsv41_pack::T16Codebook,
        require_trellis: bool,
        vram_budget_mib: usize,
        extra_bytes_per_expert: usize,
        mut quantize_batch: impl FnMut(&BatchQuantCtx<'_>, CudaSlice<f32>) -> Result<CudaSlice<f32>>,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        ensure!(
            group_shift == 8,
            "GPU LDLQ/trellis requires g256 (group_shift == 8, got {group_shift})"
        );
        ensure!(in_dim.is_multiple_of(256) && gs2.len() == n_experts);

        let spec = self.select_chunk_kernel(fmt, codebooks)?;
        if require_trellis {
            ensure!(
                spec.codebook.is_none(),
                "quantize_nvfp4_slab_unweighted is for trellis formats (T16/QTIP)"
            );
        }
        let (s12_fn, eff_cb_flag) = self.resolve_t16_s12_and_flag(fmt, t16_codebook);

        let ce = active_list.map_or(n_experts, <[usize]>::len);
        let n_chunks = in_dim / 256;
        let (row_code_bytes, row_scale_bytes) = (n_chunks * spec.chunk_bytes, n_chunks * 2);
        let total_rows = ce * out_dim;
        let mut codes_all = vec![0u8; total_rows * row_code_bytes];
        let mut scales_all = vec![0u8; total_rows * row_scale_bytes];
        let gpu_t16_gain_k = if matches!(
            output_gain,
            OutputGainMode::DataFree | OutputGainMode::DataFreeVar
        ) {
            fmt.t16_k_bits()
        } else {
            None
        };
        if total_rows == 0 {
            return Ok((codes_all, scales_all, gpu_t16_gain_k.is_some()));
        }

        let stream = gpu.stream();
        let (q_exp_bytes, s_exp_bytes) = (out_dim * (in_dim / 2), out_dim * (in_dim / 16));
        let (code_exp_bytes, scale_exp_bytes) =
            (out_dim * row_code_bytes, out_dim * row_scale_bytes);
        let bytes_per_expert = extra_bytes_per_expert
            + out_dim * in_dim * 4
            + q_exp_bytes
            + s_exp_bytes
            + code_exp_bytes
            + scale_exp_bytes;
        let experts_per_batch =
            (vram_budget_mib * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, ce);

        let mut batch_q = Vec::with_capacity(experts_per_batch * q_exp_bytes);
        let mut batch_s = Vec::with_capacity(experts_per_batch * s_exp_bytes);
        let mut batch_gs2 = Vec::with_capacity(experts_per_batch);
        let s12_max_ctas = 340u32;
        let d_bp_opt = if s12_fn.is_some() {
            Some(stream.alloc_zeros::<u8>((s12_max_ctas as usize) * 65_536)?)
        } else {
            None
        };

        for b0 in (0..ce).step_by(experts_per_batch) {
            let b1 = (b0 + experts_per_batch).min(ce);
            let cb = b1 - b0;
            let rows = cb * out_dim;
            let (d_q, d_s, d_gs2) = if let Some(al) = active_list {
                batch_q.clear();
                batch_s.clear();
                batch_gs2.clear();
                for &src_e in &al[b0..b1] {
                    batch_q.extend_from_slice(
                        &nvfp4_q[src_e * q_exp_bytes..(src_e + 1) * q_exp_bytes],
                    );
                    batch_s.extend_from_slice(
                        &nvfp4_s[src_e * s_exp_bytes..(src_e + 1) * s_exp_bytes],
                    );
                    batch_gs2.push(gs2[src_e]);
                }
                (
                    stream.clone_htod(&batch_q)?,
                    stream.clone_htod(&batch_s)?,
                    stream.clone_htod(&batch_gs2)?,
                )
            } else {
                (
                    stream.clone_htod(&nvfp4_q[b0 * q_exp_bytes..b1 * q_exp_bytes])?,
                    stream.clone_htod(&nvfp4_s[b0 * s_exp_bytes..b1 * s_exp_bytes])?,
                    stream.clone_htod(&gs2[b0..b1])?,
                )
            };

            let d_w_rot = stream.alloc_zeros::<f32>(rows * in_dim)?;
            let d_codes = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let d_scales = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;
            self.launch_dequant_fwht256(
                stream, &d_q, &d_s, &d_gs2, &d_w_rot, rows, out_dim, in_dim,
            )?;

            let ctx = BatchQuantCtx {
                stream,
                spec: &spec,
                s12_fn,
                d_bp_opt: d_bp_opt.as_ref(),
                s12_max_ctas,
                eff_cb_flag,
                b0,
                b1,
                rows,
                in_dim,
                d_codes: &d_codes,
                d_scales: &d_scales,
            };
            let d_w_rot = quantize_batch(&ctx, d_w_rot)?;

            self.finish_batch_dtoh_and_gain(
                stream,
                &d_w_rot,
                &d_codes,
                &d_scales,
                &mut codes_all[b0 * code_exp_bytes..b1 * code_exp_bytes],
                &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
                cb,
                out_dim,
                in_dim,
                gpu_t16_gain_k,
                eff_cb_flag,
                output_gain,
            )?;
        }

        Ok((codes_all, scales_all, gpu_t16_gain_k.is_some()))
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "VRAM-bounded batched GPU Full-Dim Hybrid LDLQ pipeline matching quantize_nvfp4_slab_full_ldlq"
    )]
    pub(crate) fn quantize_nvfp4_slab_full_ldlq_with_codebook(
        &self,
        gpu: &Gpu,
        fmt: MoeMatrixFormat,
        codebooks: &GpuAbsVqCodebooks<'_>,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        factors: &FullDimLdlqFactors,
        active_list: Option<&[usize]>,
        output_gain: OutputGainMode,
        t16_codebook: crate::dsv41_pack::T16Codebook,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        ensure!(in_dim == factors.dim);
        let stream = gpu.stream();
        let n_chunks = in_dim / 256;
        let use_premul_linv = fmt.is_t16();
        let comp_ctx = factors
            .comp_rot()
            .map(|t| {
                Ok::<_, anyhow::Error>((CublasLtF32Sgemm::new(stream)?, stream.clone_htod(t)?))
            })
            .transpose()?;
        let spec_probe = self.select_chunk_kernel(fmt, codebooks)?;
        let (mut d_l_diag, mut d_l_inv, mut d_inv_sub, mut d_l_off) = (
            Vec::with_capacity(n_chunks),
            Vec::with_capacity(n_chunks),
            Vec::with_capacity(n_chunks),
            Vec::with_capacity(n_chunks),
        );
        for ch in 0..n_chunks {
            d_l_diag.push(stream.clone_htod(&factors.l_diag_blocks()[ch])?);
            d_l_inv.push(
                (!use_premul_linv)
                    .then(|| stream.clone_htod(&factors.l_diag_inv()[ch]))
                    .transpose()?,
            );
            d_inv_sub.push(
                spec_probe
                    .codebook
                    .is_some()
                    .then(|| {
                        stream.clone_htod(if spec_probe.is_4d {
                            &factors.inv_diag_4()[ch]
                        } else {
                            &factors.inv_diag_8()[ch]
                        })
                    })
                    .transpose()?,
            );
            d_l_off.push(
                (ch > 0)
                    .then(|| {
                        stream.clone_htod(if use_premul_linv {
                            &factors.l_off_linv_blocks()[ch]
                        } else {
                            &factors.l_off_blocks()[ch]
                        })
                    })
                    .transpose()?,
            );
        }

        self.run_batched_nvfp4_slab_quant(
            gpu,
            fmt,
            codebooks,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            active_list,
            output_gain,
            t16_codebook,
            false,
            3072,
            out_dim * in_dim * 4 + out_dim * 256 * 4,
            |ctx, mut d_w_rot| {
                if let Some((ref lt_ctx, ref d_t_rot)) = comp_ctx {
                    let mut d_w_rot_comp = ctx.stream.alloc_zeros::<f32>(ctx.rows * in_dim)?;
                    lt_ctx.sgemm_row_major_nn(
                        ctx.stream,
                        &d_w_rot,
                        d_t_rot,
                        &mut d_w_rot_comp,
                        ctx.rows,
                        in_dim,
                    )?;
                    d_w_rot = d_w_rot_comp;
                }
                let d_r_cross = ctx.stream.alloc_zeros::<f32>(ctx.rows * in_dim)?;
                let d_e_orig = ctx.stream.alloc_zeros::<f32>(ctx.rows * 256)?;
                for ch in (0..n_chunks).rev() {
                    let r_cross_ptr = if ch + 1 < n_chunks {
                        d_r_cross.device_ptr(ctx.stream).0
                    } else {
                        0u64
                    };
                    let l_inv_ptr = if ch + 1 < n_chunks && !use_premul_linv {
                        d_l_inv[ch]
                            .as_ref()
                            .expect("d_l_inv")
                            .device_ptr(ctx.stream)
                            .0
                    } else {
                        0u64
                    };
                    let inv_sub_ptr = d_inv_sub[ch]
                        .as_ref()
                        .map_or(0u64, |d| d.device_ptr(ctx.stream).0);
                    ctx.launch_chunk(
                        &d_w_rot,
                        r_cross_ptr,
                        d_l_diag[ch].device_ptr(ctx.stream).0,
                        l_inv_ptr,
                        inv_sub_ptr,
                        0u64,
                        d_e_orig.device_ptr(ctx.stream).0,
                        ch,
                    )?;
                    if ch > 0 {
                        let b0_cols = (ch * 256) as u32;
                        let d_loff_ch = d_l_off[ch].as_ref().expect("l_off for ch > 0");
                        let mut gemm_args = KernelArgs::default();
                        gemm_args
                            .arg(d_e_orig.device_ptr(ctx.stream).0)
                            .arg(d_loff_ch.device_ptr(ctx.stream).0)
                            .arg(d_r_cross.device_ptr(ctx.stream).0)
                            .arg(ctx.rows as u32)
                            .arg(in_dim as u32)
                            .arg(b0_cols);
                        let gemm_cfg = LaunchConfig {
                            grid_dim: (b0_cols.div_ceil(128), (ctx.rows as u32).div_ceil(64), 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        // SAFETY: exact ABI match for `laminar_ldlq_cross_chunk_gemm_f32`.
                        unsafe { gemm_args.launch(ctx.stream, &self.cross_chunk_gemm, gemm_cfg) }?;
                    }
                }
                Ok(d_w_rot)
            },
        )
    }

    /// Quantizes a contiguous NVFP4 `W2` expert slab on GPU using per-expert Block-256 Cholesky
    /// LDLQ factors and an explicit [`crate::dsv41_pack::T16Codebook`].
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "VRAM-bounded batched GPU per-expert Block-256 Hybrid LDLQ pipeline matching quantize_nvfp4_slab_block256_ldlq"
    )]
    pub(crate) fn quantize_nvfp4_slab_block256_ldlq_with_codebook(
        &self,
        gpu: &Gpu,
        fmt: MoeMatrixFormat,
        codebooks: &GpuAbsVqCodebooks<'_>,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        layer_factors: &LayerLdlqFactors,
        active_list: Option<&[usize]>,
        output_gain: OutputGainMode,
        t16_codebook: crate::dsv41_pack::T16Codebook,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        ensure!(in_dim == layer_factors.w2_pooled.dim);
        let n_chunks = in_dim / 256;
        let mut factor_idx_host = Vec::new();
        self.run_batched_nvfp4_slab_quant(
            gpu,
            fmt,
            codebooks,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            active_list,
            output_gain,
            t16_codebook,
            false,
            4096,
            0,
            |ctx, d_w_rot| {
                let mut unique_factors: Vec<&Block256LdlqFactors> = vec![&layer_factors.w2_pooled];
                let mut expert_to_fid: HashMap<usize, u32> = HashMap::new();
                factor_idx_host.clear();
                for comp_e in ctx.b0..ctx.b1 {
                    let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                    let fid = if let Some(Some(ded)) = layer_factors.w2_experts.get(src_e) {
                        *expert_to_fid.entry(src_e).or_insert_with(|| {
                            let id = unique_factors.len() as u32;
                            unique_factors.push(ded);
                            id
                        })
                    } else {
                        0u32
                    };
                    factor_idx_host.resize(factor_idx_host.len() + out_dim, fid);
                }
                let d_factor_idx = ctx.stream.clone_htod(&factor_idx_host)?;
                let n_unique = unique_factors.len();
                let inv_stride = if ctx.spec.is_4d { 64 * 16 } else { 32 * 64 };
                let has_cb = ctx.spec.codebook.is_some();
                let mut l_pack = Vec::with_capacity(n_unique * 256 * 256);
                let mut inv_pack =
                    Vec::with_capacity(if has_cb { n_unique * inv_stride } else { 0 });
                let mut d_l = ctx.stream.alloc_zeros::<f32>(n_unique * 256 * 256)?;
                let mut d_inv_opt = has_cb
                    .then(|| ctx.stream.alloc_zeros::<f32>(n_unique * inv_stride))
                    .transpose()?;
                for ch in 0..n_chunks {
                    l_pack.clear();
                    inv_pack.clear();
                    for f in &unique_factors {
                        l_pack.extend_from_slice(&f.l_diag_blocks()[ch]);
                        if has_cb {
                            inv_pack.extend_from_slice(if ctx.spec.is_4d {
                                &f.inv_diag_4()[ch]
                            } else {
                                &f.inv_diag_8()[ch]
                            });
                        }
                    }
                    ctx.stream.memcpy_htod(&l_pack, &mut d_l)?;
                    let inv_sub_ptr = if let Some(d_inv) = d_inv_opt.as_mut() {
                        ctx.stream.memcpy_htod(&inv_pack, d_inv)?;
                        d_inv.device_ptr(ctx.stream).0
                    } else {
                        0u64
                    };
                    ctx.launch_chunk(
                        &d_w_rot,
                        0u64,
                        d_l.device_ptr(ctx.stream).0,
                        0u64,
                        inv_sub_ptr,
                        d_factor_idx.device_ptr(ctx.stream).0,
                        0u64,
                        ch,
                    )?;
                }
                Ok(d_w_rot)
            },
        )
    }

    /// Fast GPU-accelerated unweighted (data-free, `H = I`) slab quantizer for `T16K2..=K8` and
    /// `QtipV2K3..=K7` (`group_shift == 8`).
    #[expect(
        clippy::too_many_arguments,
        reason = "VRAM-bounded batched GPU unweighted T16/QTIP slab quantizer with optional in-VRAM output-gain stats"
    )]
    pub(crate) fn quantize_nvfp4_slab_unweighted(
        &self,
        gpu: &Gpu,
        fmt: MoeMatrixFormat,
        codebooks: &GpuAbsVqCodebooks<'_>,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        output_gain: OutputGainMode,
        t16_codebook: crate::dsv41_pack::T16Codebook,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        let stream = gpu.stream();
        let n_chunks = in_dim / 256;
        let d_eye_opt = if fmt.t16_k_bits().is_some() {
            None
        } else {
            let mut eye256 = vec![0.0_f32; 256 * 256];
            for i in 0..256 {
                eye256[i * 256 + i] = 1.0;
            }
            Some(stream.clone_htod(&eye256)?)
        };
        let l_ptr = d_eye_opt.as_ref().map_or(0u64, |d| d.device_ptr(stream).0);
        self.run_batched_nvfp4_slab_quant(
            gpu,
            fmt,
            codebooks,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            None,
            output_gain,
            t16_codebook,
            true,
            4096,
            0,
            |ctx, d_w_rot| {
                for ch in 0..n_chunks {
                    ctx.launch_chunk(&d_w_rot, 0u64, l_ptr, 0u64, 0u64, 0u64, 0u64, ch)?;
                }
                Ok(d_w_rot)
            },
        )
    }
}

struct GpuChol256Ctx {
    gpu: Gpu,
    batched_chol256_f32: CudaFunction,
    chunk_t16_k8: CudaFunction,
    _module: Arc<CudaModule>,
}

static GPU_CHOL256_CTX: OnceLock<Result<Mutex<GpuChol256Ctx>, String>> = OnceLock::new();

fn get_gpu_chol256_ctx() -> Result<&'static Mutex<GpuChol256Ctx>> {
    let res = GPU_CHOL256_CTX.get_or_init(|| {
        use siphon_kernels::{
            CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, KernelJitCache,
        };

        let gpu = Gpu::new(0).map_err(|e| format!("Gpu::new(0) for batched chol256: {e:#}"))?;
        let target = gpu.arch_caps().to_engine_target();
        let bundle_spec = CanonicalBundleSpec {
            weight_precisions: Vec::new(),
            kv_precision: CanonicalKvPrecision::Bf16,
            attention_modes: Vec::new(),
            moe: CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: false,
            include_mamba2: false,
            include_frontier_ops: true,
        };
        let cache = KernelJitCache::default_root();
        let stem = "laminar_absvq_quant";
        let artifact = cache
            .compile_canonical_cuda_bundle(&target, stem, &bundle_spec)
            .map_err(|e| format!("compile canonical bundle for chol256: {e:#}"))?;
        let cubin_bytes = fs::read(&artifact.artifact_path)
            .map_err(|e| format!("read {}: {e}", artifact.artifact_path.display()))?;
        let module = load_module(gpu.context(), stem, &cubin_bytes)
            .map_err(|e| format!("load_module chol256: {e:#}"))?;
        let batched_chol256_f32 = module
            .load_function("laminar_ldlq_batched_chol256_f32")
            .map_err(|e| format!("load laminar_ldlq_batched_chol256_f32: {e:#}"))?;
        let chunk_t16_k8 = module
            .load_function("laminar_ldlq_chunk_t16_k8")
            .map_err(|e| format!("load laminar_ldlq_chunk_t16_k8: {e:#}"))?;
        Ok(Mutex::new(GpuChol256Ctx {
            gpu,
            batched_chol256_f32,
            chunk_t16_k8,
            _module: module,
        }))
    });
    match res {
        Ok(m) => Ok(m),
        Err(msg) => bail!("{msg}"),
    }
}

/// Runs in-place lower-triangular Cholesky factorization on `n_blocks` contiguous `256 x 256`
/// row-major SPD `f32` matrices on CUDA GPU via Laminar's canonical
/// `laminar_ldlq_batched_chol256_f32` (`~5 ms` for all 3,456 `W2` blocks across 384 experts!).
pub(crate) fn gpu_batched_chol256_f32(
    blocks: &mut [f32],
    n_blocks: usize,
    diag_floor: f32,
) -> Result<()> {
    const ELEMS_PER_BLK: usize = 256 * 256;
    const MAX_BLOCKS_PER_LAUNCH: usize = 4096; // 1 GiB VRAM cap (384 * 9 = 3,456 fits in 1 launch!)
    ensure!(
        blocks.len() == n_blocks * ELEMS_PER_BLK,
        "gpu_batched_chol256_f32: expected {} elems, got {}",
        n_blocks * ELEMS_PER_BLK,
        blocks.len()
    );
    if n_blocks == 0 {
        return Ok(());
    }
    let ctx_mutex = get_gpu_chol256_ctx()?;
    let ctx = ctx_mutex
        .lock()
        .map_err(|_| anyhow::anyhow!("GpuChol256Ctx mutex poisoned"))?;
    let stream = ctx.gpu.stream();

    for b0 in (0..n_blocks).step_by(MAX_BLOCKS_PER_LAUNCH) {
        let b1 = (b0 + MAX_BLOCKS_PER_LAUNCH).min(n_blocks);
        let chunk_n = b1 - b0;
        let slice = &mut blocks[b0 * ELEMS_PER_BLK..b1 * ELEMS_PER_BLK];
        let d_blocks = stream.clone_htod(slice)?;
        let mut args = KernelArgs::default();
        args.arg(d_blocks.device_ptr(stream).0)
            .arg(chunk_n as u32)
            .arg(diag_floor);
        let cfg = LaunchConfig {
            grid_dim: (chunk_n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: exact 3-arg ABI match for `laminar_ldlq_batched_chol256_f32`.
        unsafe { args.launch(stream, &ctx.batched_chol256_f32, cfg) }?;
        stream.memcpy_dtoh(&d_blocks, slice)?;
        drop(d_blocks);
    }
    stream.synchronize()?;
    Ok(())
}

/// Fast GPU unweighted `T16K8` (`4.0625 bpw`, `128B+2B / 256w`) encoder for pre-rotated
/// `H_256` FP32 dense weight matrices (`w_rot: [rows, in_dim]`, `in_dim % 256 == 0`), using
/// Laminar's canonical `laminar_ldlq_chunk_t16_k8` with `l_256 = nullptr` (`~15 ms` per dense matrix).
pub(crate) fn gpu_encode_f32_rot_rows_t16k8(
    w_rot: &[f32],
    rows: usize,
    in_dim: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        in_dim.is_multiple_of(256) && w_rot.len() == rows * in_dim,
        "gpu_encode_f32_rot_rows_t16k8: invalid shape ({rows}x{in_dim}, len={})",
        w_rot.len()
    );
    let n_chunks = in_dim / 256;
    let row_code_bytes = n_chunks * 128;
    let row_scale_bytes = n_chunks * 2;
    let mut codes_all = vec![0u8; rows * row_code_bytes];
    let mut scales_all = vec![0u8; rows * row_scale_bytes];
    if rows == 0 || in_dim == 0 {
        return Ok((codes_all, scales_all));
    }
    let ctx_mutex = get_gpu_chol256_ctx()?;
    let ctx = ctx_mutex
        .lock()
        .map_err(|_| anyhow::anyhow!("GpuChol256Ctx mutex poisoned"))?;
    let stream = ctx.gpu.stream();

    let bytes_per_row = in_dim * 4 + row_code_bytes + row_scale_bytes;
    let rows_per_batch = (512usize * 1024 * 1024 / bytes_per_row.max(1)).clamp(1, rows);

    for r0 in (0..rows).step_by(rows_per_batch) {
        let r1 = (r0 + rows_per_batch).min(rows);
        let cr = r1 - r0;
        let d_w_rot = stream.clone_htod(&w_rot[r0 * in_dim..r1 * in_dim])?;
        let d_codes = stream.alloc_zeros::<u8>(cr * row_code_bytes)?;
        let d_scales = stream.alloc_zeros::<u8>(cr * row_scale_bytes)?;
        let chunk_cfg = LaunchConfig {
            grid_dim: (cr as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        for ch in 0..n_chunks {
            let mut ch_args = KernelArgs::default();
            ch_args
                .arg(d_w_rot.device_ptr(stream).0)
                .arg(0u64) // no r_cross
                .arg(0u64) // l_256_all = nullptr -> unweighted Euclidean T16 path
                .arg(0u64) // no l_inv
                .arg(0u64) // no factor_idx
                .arg(d_codes.device_ptr(stream).0)
                .arg(d_scales.device_ptr(stream).0)
                .arg(0u64) // no e_orig_out
                .arg(cr as u32)
                .arg(in_dim as u32)
                .arg(ch as u32);
            // SAFETY: exact 11-arg ABI match for `laminar_ldlq_chunk_t16_k8`.
            unsafe { ch_args.launch(stream, &ctx.chunk_t16_k8, chunk_cfg) }?;
        }
        stream.memcpy_dtoh(
            &d_codes,
            &mut codes_all[r0 * row_code_bytes..r1 * row_code_bytes],
        )?;
        stream.memcpy_dtoh(
            &d_scales,
            &mut scales_all[r0 * row_scale_bytes..r1 * row_scale_bytes],
        )?;
        drop(d_scales);
        drop(d_codes);
        drop(d_w_rot);
    }
    stream.synchronize()?;
    Ok((codes_all, scales_all))
}

#[cfg(test)]
#[path = "dsv41_ldlq_gpu_tests.rs"]
mod tests;
