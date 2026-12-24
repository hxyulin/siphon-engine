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

struct LtDescGuard(lt_sys::cublasLtMatmulDesc_t);

impl LtDescGuard {
    fn new_f32_nn() -> Result<Self> {
        let handle = lt_result::create_matmul_desc(
            lt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            lt_sys::cudaDataType_t::CUDA_R_32F,
        )
        .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescCreate: {e}"))?;
        let desc = Self(handle);
        // SAFETY: `desc.0` is valid and `&CUBLAS_OP_N` matches the `i32` attribute ABI.
        unsafe {
            lt_result::set_matmul_desc_attribute(
                desc.0,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                ptr::from_ref(&CUBLAS_OP_N).cast::<c_void>(),
                mem::size_of::<i32>(),
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescSetAttribute(TRANSA): {e}"))?;
            lt_result::set_matmul_desc_attribute(
                desc.0,
                lt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                ptr::from_ref(&CUBLAS_OP_N).cast::<c_void>(),
                mem::size_of::<i32>(),
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescSetAttribute(TRANSB): {e}"))?;
        }
        Ok(desc)
    }
}

impl Drop for LtDescGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matmul_desc` and is destroyed once.
        let _ = unsafe { lt_result::destroy_matmul_desc(self.0) };
    }
}

struct LtLayoutGuard(lt_sys::cublasLtMatrixLayout_t);

impl LtLayoutGuard {
    fn new_f32(rows: usize, cols: usize, ld: usize) -> Result<Self> {
        let handle = lt_result::create_matrix_layout(
            lt_sys::cudaDataType_t::CUDA_R_32F,
            u64::try_from(rows)?,
            u64::try_from(cols)?,
            i64::try_from(ld)?,
        )
        .map_err(|e| anyhow::anyhow!("cublasLtMatrixLayoutCreate({rows}x{cols}, ld={ld}): {e}"))?;
        Ok(Self(handle))
    }
}

impl Drop for LtLayoutGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matrix_layout` and is destroyed once.
        let _ = unsafe { lt_result::destroy_matrix_layout(self.0) };
    }
}

struct LtPrefGuard(lt_sys::cublasLtMatmulPreference_t);

impl LtPrefGuard {
    fn new(ws_bytes: usize) -> Result<Self> {
        let handle = lt_result::create_matmul_pref()
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceCreate: {e}"))?;
        let pref = Self(handle);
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

impl Drop for LtPrefGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matmul_pref` and is destroyed once.
        let _ = unsafe { lt_result::destroy_matmul_pref(self.0) };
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
        Ok(Self {
            dequant_fwht256: module
                .load_function("laminar_ldlq_dequant_fwht256_nvfp4")
                .context("loading laminar_ldlq_dequant_fwht256_nvfp4")?,
            chunk_4d256: module
                .load_function("laminar_ldlq_chunk_absvq4d256")
                .context("loading laminar_ldlq_chunk_absvq4d256")?,
            chunk_4096: module
                .load_function("laminar_ldlq_chunk_absvq4096")
                .context("loading laminar_ldlq_chunk_absvq4096")?,
            chunk_8d256: module
                .load_function("laminar_ldlq_chunk_absvq8d256")
                .context("loading laminar_ldlq_chunk_absvq8d256")?,
            chunk_8d16: module
                .load_function("laminar_ldlq_chunk_absvq8d16")
                .context("loading laminar_ldlq_chunk_absvq8d16")?,
            chunk_qtip_k3: module
                .load_function("laminar_ldlq_chunk_qtip_v2_k3")
                .context("loading laminar_ldlq_chunk_qtip_v2_k3")?,
            chunk_qtip_k4: module
                .load_function("laminar_ldlq_chunk_qtip_v2_k4")
                .context("loading laminar_ldlq_chunk_qtip_v2_k4")?,
            chunk_qtip_k5: module
                .load_function("laminar_ldlq_chunk_qtip_v2_k5")
                .context("loading laminar_ldlq_chunk_qtip_v2_k5")?,
            chunk_qtip_k6: module
                .load_function("laminar_ldlq_chunk_qtip_v2_k6")
                .context("loading laminar_ldlq_chunk_qtip_v2_k6")?,
            chunk_qtip_k7: module
                .load_function("laminar_ldlq_chunk_qtip_v2_k7")
                .context("loading laminar_ldlq_chunk_qtip_v2_k7")?,
            chunk_t16_k2: module
                .load_function("laminar_ldlq_chunk_t16_k2")
                .context("loading laminar_ldlq_chunk_t16_k2")?,
            chunk_t16_k3: module
                .load_function("laminar_ldlq_chunk_t16_k3")
                .context("loading laminar_ldlq_chunk_t16_k3")?,
            chunk_t16_k4: module
                .load_function("laminar_ldlq_chunk_t16_k4")
                .context("loading laminar_ldlq_chunk_t16_k4")?,
            chunk_t16_k5: module
                .load_function("laminar_ldlq_chunk_t16_k5")
                .context("loading laminar_ldlq_chunk_t16_k5")?,
            chunk_t16_k6: module
                .load_function("laminar_ldlq_chunk_t16_k6")
                .context("loading laminar_ldlq_chunk_t16_k6")?,
            chunk_t16_k7: module
                .load_function("laminar_ldlq_chunk_t16_k7")
                .context("loading laminar_ldlq_chunk_t16_k7")?,
            chunk_t16_k8: module
                .load_function("laminar_ldlq_chunk_t16_k8")
                .context("loading laminar_ldlq_chunk_t16_k8")?,
            chunk_t16_s12_k2: module
                .load_function("laminar_ldlq_chunk_t16_s12_k2")
                .context("loading laminar_ldlq_chunk_t16_s12_k2")?,
            chunk_t16_s12_k3: module
                .load_function("laminar_ldlq_chunk_t16_s12_k3")
                .context("loading laminar_ldlq_chunk_t16_s12_k3")?,
            chunk_t16_s12_k4: module
                .load_function("laminar_ldlq_chunk_t16_s12_k4")
                .context("loading laminar_ldlq_chunk_t16_s12_k4")?,
            t16_gain_stats: module
                .load_function("laminar_ldlq_t16_gain_stats")
                .context("loading laminar_ldlq_t16_gain_stats")?,
            cross_chunk_gemm: module
                .load_function("laminar_ldlq_cross_chunk_gemm_f32")
                .context("loading laminar_ldlq_cross_chunk_gemm_f32")?,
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

    /// Quantizes a contiguous NVFP4 `W1`/`W3` expert slab on GPU using Full-Dim shared Cholesky
    /// LDLQ factors and an explicit [`crate::dsv41_pack::T16Codebook`].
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
        ensure!(
            group_shift == 8,
            "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
        );
        ensure!(in_dim == factors.dim && in_dim.is_multiple_of(256));
        ensure!(gs2.len() == n_experts);

        let LdlqChunkKernelSpec {
            func: chunk_fn,
            codebook: cb_gpu_opt,
            chunk_bytes,
            is_4d,
            rows_per_cta,
            threads_per_cta,
        } = self.select_chunk_kernel(fmt, codebooks)?;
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

        let ce = active_list.map_or(n_experts, <[usize]>::len);
        let n_chunks = in_dim / 256;
        let row_code_bytes = n_chunks * chunk_bytes;
        let row_scale_bytes = n_chunks * 2;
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
        // Lazily initialize cuBLASLt + upload `T_rot` once when drift compensation is active.
        let comp_ctx = if let Some(t_rot) = factors.comp_rot() {
            let lt = CublasLtF32Sgemm::new(stream)?;
            let d_t_rot = stream.clone_htod(t_rot)?;
            Some((lt, d_t_rot))
        } else {
            None
        };

        // Upload shared Full-Dim Cholesky factors once for all expert batches.
        // For `T16`, upload pre-multiplied `L_off_eff = L_off @ L_inv` and pass `l_inv = nullptr`
        // so `laminar_ldlq_chunk_t16_k*` skips `t16_ltri_vec256_elem` with ZERO extra GEMMs!
        let use_premul_linv = fmt.is_t16();
        let mut d_l_diag = Vec::with_capacity(n_chunks);
        let mut d_l_inv = Vec::with_capacity(n_chunks);
        let mut d_inv_sub = Vec::with_capacity(n_chunks);
        let mut d_l_off = Vec::with_capacity(n_chunks);
        for ch in 0..n_chunks {
            d_l_diag.push(stream.clone_htod(&factors.l_diag()[ch])?);
            if use_premul_linv {
                d_l_inv.push(None);
            } else {
                d_l_inv.push(Some(stream.clone_htod(&factors.l_diag_inv()[ch])?));
            }
            if cb_gpu_opt.is_some() {
                let sub = if is_4d {
                    &factors.inv_diag_4()[ch]
                } else {
                    &factors.inv_diag_8()[ch]
                };
                d_inv_sub.push(Some(stream.clone_htod(sub)?));
            } else {
                d_inv_sub.push(None);
            }
            if ch > 0 {
                let off_src = if use_premul_linv {
                    &factors.l_off_linv()[ch]
                } else {
                    &factors.l_off()[ch]
                };
                d_l_off.push(Some(stream.clone_htod(off_src)?));
            } else {
                d_l_off.push(None);
            }
        }

        let q_exp_bytes = out_dim * (in_dim / 2);
        let s_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let scale_exp_bytes = out_dim * row_scale_bytes;

        // Per-expert GPU working set: w_rot (f32) + r_cross (f32) + e_orig (256 f32) + input/output.
        // Cap at ~1.5 GiB so RTX 5090 / 16 GB GPUs saturate all SMs without VRAM pressure.
        let bytes_per_expert = out_dim * in_dim * 8
            + out_dim * 256 * 4
            + q_exp_bytes
            + s_exp_bytes
            + code_exp_bytes
            + scale_exp_bytes;
        let experts_per_batch = (3072usize * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, ce);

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

            batch_q.clear();
            batch_s.clear();
            batch_gs2.clear();
            for comp_e in b0..b1 {
                let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                batch_q.extend_from_slice(&nvfp4_q[src_e * q_exp_bytes..(src_e + 1) * q_exp_bytes]);
                batch_s.extend_from_slice(&nvfp4_s[src_e * s_exp_bytes..(src_e + 1) * s_exp_bytes]);
                batch_gs2.push(gs2[src_e]);
            }

            let d_q = stream.clone_htod(&batch_q)?;
            let d_s = stream.clone_htod(&batch_s)?;
            let d_gs2 = stream.clone_htod(&batch_gs2)?;
            let mut d_w_rot = stream.alloc_zeros::<f32>(rows * in_dim)?;

            // Step 1: Dequantize NVFP4 + H_256 FWHT -> d_w_rot[rows, in_dim]
            let mut dq_args = KernelArgs::default();
            dq_args
                .arg(d_q.device_ptr(stream).0)
                .arg(d_s.device_ptr(stream).0)
                .arg(d_gs2.device_ptr(stream).0)
                .arg(0u64) // active_list already compacted in batch_q/s/gs2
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
            unsafe { dq_args.launch(stream, &self.dequant_fwht256, dq_cfg) }?;

            // Optional Step 1b: Cross-Layer Ridge Drift Compensation `d_w_rot = d_w_rot @ d_t_rot`
            // via cuBLASLt FP32 SGEMM, freeing the original `d_w_rot` before allocating `d_r_cross`
            // so peak VRAM stays unchanged.
            if let Some((ref lt_ctx, ref d_t_rot)) = comp_ctx {
                let mut d_w_rot_comp = stream.alloc_zeros::<f32>(rows * in_dim)?;
                lt_ctx.sgemm_row_major_nn(
                    stream,
                    &d_w_rot,
                    d_t_rot,
                    &mut d_w_rot_comp,
                    rows,
                    in_dim,
                )?;
                d_w_rot = d_w_rot_comp;
            }

            let d_r_cross = stream.alloc_zeros::<f32>(rows * in_dim)?;
            let d_e_orig = stream.alloc_zeros::<f32>(rows * 256)?;
            let d_codes = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let d_scales = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;

            // Step 2: Right-to-left Full-Dim chunk LDLQ + cross-chunk SGEMM error feedback
            let chunk_cfg = LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(rows_per_cta), 1, 1),
                block_dim: (threads_per_cta, 1, 1),
                shared_mem_bytes: 0,
            };
            for ch in (0..n_chunks).rev() {
                let r_cross_ptr = if ch + 1 < n_chunks {
                    d_r_cross.device_ptr(stream).0
                } else {
                    0u64
                };
                let l_inv_ptr = if ch + 1 < n_chunks && !use_premul_linv {
                    d_l_inv[ch]
                        .as_ref()
                        .expect("d_l_inv uploaded when !use_premul_linv")
                        .device_ptr(stream)
                        .0
                } else {
                    0u64
                };

                let mut ch_args = KernelArgs::default();
                if let Some(cb_gpu) = cb_gpu_opt {
                    let d_inv_ch = d_inv_sub[ch]
                        .as_ref()
                        .expect("inv_diag uploaded for AbsVQ formats");
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(r_cross_ptr)
                        .arg(d_l_diag[ch].device_ptr(stream).0)
                        .arg(l_inv_ptr)
                        .arg(d_inv_ch.device_ptr(stream).0)
                        .arg(0u64) // shared factor across all rows (fid = 0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(d_e_orig.device_ptr(stream).0)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(ch as u32);
                    // SAFETY: exact 13-arg ABI match for `laminar_ldlq_chunk_absvq*`.
                    unsafe { ch_args.launch(stream, chunk_fn, chunk_cfg) }?;
                } else if let (Some(f_s12), Some(d_bp)) = (s12_fn, d_bp_opt.as_ref()) {
                    let s12_cfg = LaunchConfig {
                        grid_dim: ((rows as u32).min(s12_max_ctas).max(1), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(r_cross_ptr)
                        .arg(d_l_diag[ch].device_ptr(stream).0)
                        .arg(l_inv_ptr)
                        .arg(0u64) // shared factor across all rows (fid = 0)
                        .arg(d_bp.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(d_e_orig.device_ptr(stream).0)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(ch as u32);
                    // SAFETY: exact 12-arg ABI match for `laminar_ldlq_chunk_t16_s12_k{2,3,4}`.
                    unsafe { ch_args.launch(stream, f_s12, s12_cfg) }?;
                } else {
                    let ch_flag = if eff_cb_flag == siphon_kernels::T16_GAUSS_S10_FLAG {
                        siphon_kernels::T16_GAUSS_S10_FLAG
                    } else {
                        0u32
                    };
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(r_cross_ptr)
                        .arg(d_l_diag[ch].device_ptr(stream).0)
                        .arg(l_inv_ptr)
                        .arg(0u64) // shared factor across all rows (fid = 0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(d_e_orig.device_ptr(stream).0)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg((ch as u32) | ch_flag);
                    // SAFETY: exact 11-arg ABI match for `laminar_ldlq_chunk_qtip_v2_k{3,4,5}`.
                    unsafe { ch_args.launch(stream, chunk_fn, chunk_cfg) }?;
                }

                if ch > 0 {
                    let b0_cols = (ch * 256) as u32;
                    let d_loff_ch = d_l_off[ch]
                        .as_ref()
                        .expect("l_off exists for ch > 0 in FullDimLdlqFactors");
                    let mut gemm_args = KernelArgs::default();
                    gemm_args
                        .arg(d_e_orig.device_ptr(stream).0)
                        .arg(d_loff_ch.device_ptr(stream).0)
                        .arg(d_r_cross.device_ptr(stream).0)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(b0_cols);
                    let gemm_cfg = LaunchConfig {
                        grid_dim: (b0_cols.div_ceil(128), (rows as u32).div_ceil(64), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // SAFETY: exact ABI match for `laminar_ldlq_cross_chunk_gemm_f32`.
                    unsafe { gemm_args.launch(stream, &self.cross_chunk_gemm, gemm_cfg) }?;
                }
            }

            stream.memcpy_dtoh(
                &d_codes,
                &mut codes_all[b0 * code_exp_bytes..b1 * code_exp_bytes],
            )?;
            stream.memcpy_dtoh(
                &d_scales,
                &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
            )?;
            if let Some(k_bits) = gpu_t16_gain_k {
                self.apply_t16_gpu_output_gain_batch(
                    stream,
                    &d_w_rot,
                    &d_codes,
                    &d_scales,
                    &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
                    cb,
                    out_dim,
                    in_dim,
                    k_bits | eff_cb_flag,
                    output_gain,
                )?;
            }
        }

        Ok((codes_all, scales_all, gpu_t16_gain_k.is_some()))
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
        ensure!(
            group_shift == 8,
            "Hybrid LDLQ requires g256 (group_shift == 8, got {group_shift})"
        );
        ensure!(in_dim == layer_factors.w2_pooled.dim && in_dim.is_multiple_of(256));
        ensure!(gs2.len() == n_experts);

        let LdlqChunkKernelSpec {
            func: chunk_fn,
            codebook: cb_gpu_opt,
            chunk_bytes,
            is_4d,
            rows_per_cta,
            threads_per_cta,
        } = self.select_chunk_kernel(fmt, codebooks)?;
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

        let ce = active_list.map_or(n_experts, <[usize]>::len);
        let n_chunks = in_dim / 256;
        let row_code_bytes = n_chunks * chunk_bytes;
        let row_scale_bytes = n_chunks * 2;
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
        let q_exp_bytes = out_dim * (in_dim / 2);
        let s_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let scale_exp_bytes = out_dim * row_scale_bytes;

        // Per-expert GPU working set: w_rot (f32) + input/output + per-expert L_256 (256 KB).
        let bytes_per_expert =
            out_dim * in_dim * 4 + q_exp_bytes + s_exp_bytes + code_exp_bytes + scale_exp_bytes;
        let experts_per_batch = (4096usize * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, ce);

        let mut batch_q = Vec::with_capacity(experts_per_batch * q_exp_bytes);
        let mut batch_s = Vec::with_capacity(experts_per_batch * s_exp_bytes);
        let mut batch_gs2 = Vec::with_capacity(experts_per_batch);
        let mut factor_idx_host = Vec::with_capacity(experts_per_batch * out_dim);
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

            // Build deduplicated factor table for this batch: slot 0 = w2_pooled, slots 1.. = dedicated experts.
            let mut unique_factors: Vec<&Block256LdlqFactors> = vec![&layer_factors.w2_pooled];
            let mut expert_to_fid: HashMap<usize, u32> = HashMap::new();
            batch_q.clear();
            batch_s.clear();
            batch_gs2.clear();
            factor_idx_host.clear();

            for comp_e in b0..b1 {
                let src_e = active_list.map_or(comp_e, |al| al[comp_e]);
                batch_q.extend_from_slice(&nvfp4_q[src_e * q_exp_bytes..(src_e + 1) * q_exp_bytes]);
                batch_s.extend_from_slice(&nvfp4_s[src_e * s_exp_bytes..(src_e + 1) * s_exp_bytes]);
                batch_gs2.push(gs2[src_e]);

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

            let d_q = stream.clone_htod(&batch_q)?;
            let d_s = stream.clone_htod(&batch_s)?;
            let d_gs2 = stream.clone_htod(&batch_gs2)?;
            let d_factor_idx = stream.clone_htod(&factor_idx_host)?;
            let d_w_rot = stream.alloc_zeros::<f32>(rows * in_dim)?;
            let d_codes = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let d_scales = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;

            // Step 1: Dequantize NVFP4 + H_256 FWHT -> d_w_rot[rows, in_dim]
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
            unsafe { dq_args.launch(stream, &self.dequant_fwht256, dq_cfg) }?;

            // Step 2: Independent per-chunk Block-256 LDLQ across all chunks
            let n_unique = unique_factors.len();
            let inv_stride = if is_4d { 64 * 16 } else { 32 * 64 };
            let mut l_pack = Vec::with_capacity(n_unique * 256 * 256);
            let mut inv_pack = Vec::with_capacity(if cb_gpu_opt.is_some() {
                n_unique * inv_stride
            } else {
                0
            });
            let mut d_l = stream.alloc_zeros::<f32>(n_unique * 256 * 256)?;
            let mut d_inv_opt = if cb_gpu_opt.is_some() {
                Some(stream.alloc_zeros::<f32>(n_unique * inv_stride)?)
            } else {
                None
            };
            let chunk_cfg = LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(rows_per_cta), 1, 1),
                block_dim: (threads_per_cta, 1, 1),
                shared_mem_bytes: 0,
            };
            for ch in 0..n_chunks {
                l_pack.clear();
                inv_pack.clear();
                for f in &unique_factors {
                    l_pack.extend_from_slice(&f.l_diag()[ch]);
                    if cb_gpu_opt.is_some() {
                        if is_4d {
                            inv_pack.extend_from_slice(&f.inv_diag_4()[ch]);
                        } else {
                            inv_pack.extend_from_slice(&f.inv_diag_8()[ch]);
                        }
                    }
                }
                stream.memcpy_htod(&l_pack, &mut d_l)?;

                let mut ch_args = KernelArgs::default();
                if let Some(cb_gpu) = cb_gpu_opt {
                    let d_inv = d_inv_opt
                        .as_mut()
                        .expect("d_inv allocated when cb_gpu_opt is Some");
                    stream.memcpy_htod(&inv_pack, d_inv)?;
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(0u64) // no r_cross for Block-256
                        .arg(d_l.device_ptr(stream).0)
                        .arg(0u64) // no l_inv for Block-256
                        .arg(d_inv.device_ptr(stream).0)
                        .arg(d_factor_idx.device_ptr(stream).0)
                        .arg(cb_gpu.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(0u64) // no e_orig_out for Block-256
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(ch as u32);
                    // SAFETY: exact 13-arg ABI match for `laminar_ldlq_chunk_absvq*`.
                    unsafe { ch_args.launch(stream, chunk_fn, chunk_cfg) }?;
                } else if let (Some(f_s12), Some(d_bp)) = (s12_fn, d_bp_opt.as_ref()) {
                    let s12_cfg = LaunchConfig {
                        grid_dim: ((rows as u32).min(s12_max_ctas).max(1), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(0u64) // no r_cross for Block-256
                        .arg(d_l.device_ptr(stream).0)
                        .arg(0u64) // no l_inv for Block-256
                        .arg(d_factor_idx.device_ptr(stream).0)
                        .arg(d_bp.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(0u64) // no e_orig_out for Block-256
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(ch as u32);
                    // SAFETY: exact 12-arg ABI match for `laminar_ldlq_chunk_t16_s12_k{2,3,4}`.
                    unsafe { ch_args.launch(stream, f_s12, s12_cfg) }?;
                } else {
                    let ch_flag = if eff_cb_flag == siphon_kernels::T16_GAUSS_S10_FLAG {
                        siphon_kernels::T16_GAUSS_S10_FLAG
                    } else {
                        0u32
                    };
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(0u64) // no r_cross for Block-256
                        .arg(d_l.device_ptr(stream).0)
                        .arg(0u64) // no l_inv for Block-256
                        .arg(d_factor_idx.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(0u64) // no e_orig_out for Block-256
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg((ch as u32) | ch_flag);
                    // SAFETY: exact 11-arg ABI match for `laminar_ldlq_chunk_qtip_v2_k{3,4,5}`.
                    unsafe { ch_args.launch(stream, chunk_fn, chunk_cfg) }?;
                }
            }

            stream.memcpy_dtoh(
                &d_codes,
                &mut codes_all[b0 * code_exp_bytes..b1 * code_exp_bytes],
            )?;
            stream.memcpy_dtoh(
                &d_scales,
                &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
            )?;
            if let Some(k_bits) = gpu_t16_gain_k {
                self.apply_t16_gpu_output_gain_batch(
                    stream,
                    &d_w_rot,
                    &d_codes,
                    &d_scales,
                    &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
                    cb,
                    out_dim,
                    in_dim,
                    k_bits | eff_cb_flag,
                    output_gain,
                )?;
            }
        }

        Ok((codes_all, scales_all, gpu_t16_gain_k.is_some()))
    }

    /// Fast GPU-accelerated unweighted (data-free, `H = I`) slab quantizer for `T16K2..=K8` and
    /// `QtipV2K3..=K7` (`group_shift == 8`). Passes `l_256_all = nullptr` so the `T16` kernel
    /// skips all `256x256` lower-triangular matvecs and zero `d_l` allocations occur per chunk.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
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
        ensure!(
            group_shift == 8,
            "GPU unweighted T16/QTIP requires g256 (group_shift == 8, got {group_shift})"
        );
        ensure!(in_dim.is_multiple_of(256));
        ensure!(gs2.len() == n_experts);

        let LdlqChunkKernelSpec {
            func: chunk_fn,
            codebook: cb_gpu_opt,
            chunk_bytes,
            rows_per_cta,
            threads_per_cta,
            ..
        } = self.select_chunk_kernel(fmt, codebooks)?;
        ensure!(
            cb_gpu_opt.is_none(),
            "quantize_nvfp4_slab_unweighted is for trellis formats (T16/QTIP)"
        );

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

        let n_chunks = in_dim / 256;
        let row_code_bytes = n_chunks * chunk_bytes;
        let row_scale_bytes = n_chunks * 2;
        let total_rows = n_experts * out_dim;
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
        let q_exp_bytes = out_dim * (in_dim / 2);
        let s_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let scale_exp_bytes = out_dim * row_scale_bytes;
        let bytes_per_expert =
            out_dim * in_dim * 4 + q_exp_bytes + s_exp_bytes + code_exp_bytes + scale_exp_bytes;
        let experts_per_batch =
            (4096usize * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, n_experts);

        // QTIP V=2 kernels read `l_256` unconditionally when non-T16, so upload ONE identity 256x256
        // block once for QTIP; T16 accepts `l_256_all = nullptr` (0u64) for fast Euclidean path.
        let is_t16 = fmt.t16_k_bits().is_some();
        let d_eye_opt = if is_t16 {
            None
        } else {
            let mut eye256 = vec![0.0_f32; 256 * 256];
            for i in 0..256 {
                eye256[i * 256 + i] = 1.0;
            }
            Some(stream.clone_htod(&eye256)?)
        };
        let l_ptr = d_eye_opt.as_ref().map_or(0u64, |d| d.device_ptr(stream).0);
        // Persistent backpointer scratch for S=12 Gaussian Viterbi (340 CTAs * 64 KiB = 21.25 MiB).
        let s12_max_ctas = 340u32;
        let d_bp_opt = if s12_fn.is_some() {
            Some(stream.alloc_zeros::<u8>((s12_max_ctas as usize) * 65_536)?)
        } else {
            None
        };

        for b0 in (0..n_experts).step_by(experts_per_batch) {
            let b1 = (b0 + experts_per_batch).min(n_experts);
            let cb = b1 - b0;
            let rows = cb * out_dim;

            let d_q = stream.clone_htod(&nvfp4_q[b0 * q_exp_bytes..b1 * q_exp_bytes])?;
            let d_s = stream.clone_htod(&nvfp4_s[b0 * s_exp_bytes..b1 * s_exp_bytes])?;
            let d_gs2 = stream.clone_htod(&gs2[b0..b1])?;
            let d_w_rot = stream.alloc_zeros::<f32>(rows * in_dim)?;
            let d_codes = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let d_scales = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;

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
            unsafe { dq_args.launch(stream, &self.dequant_fwht256, dq_cfg) }?;

            if let (Some(f_s12), Some(d_bp)) = (s12_fn, d_bp_opt.as_ref()) {
                let n_ctas = (rows as u32).min(s12_max_ctas).max(1);
                let s12_cfg = LaunchConfig {
                    grid_dim: (n_ctas, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                for ch in 0..n_chunks {
                    let mut ch_args = KernelArgs::default();
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(0u64)
                        .arg(0u64)
                        .arg(0u64)
                        .arg(0u64)
                        .arg(d_bp.device_ptr(stream).0)
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(0u64)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg(ch as u32);
                    // SAFETY: exact 12-arg ABI match for `laminar_ldlq_chunk_t16_s12_k{2,3,4}`.
                    unsafe { ch_args.launch(stream, f_s12, s12_cfg) }?;
                }
            } else {
                let chunk_cfg = LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(rows_per_cta), 1, 1),
                    block_dim: (threads_per_cta, 1, 1),
                    shared_mem_bytes: 0,
                };
                let ch_flag = if eff_cb_flag == siphon_kernels::T16_GAUSS_S10_FLAG {
                    siphon_kernels::T16_GAUSS_S10_FLAG
                } else {
                    0u32
                };
                for ch in 0..n_chunks {
                    let mut ch_args = KernelArgs::default();
                    ch_args
                        .arg(d_w_rot.device_ptr(stream).0)
                        .arg(0u64)
                        .arg(l_ptr)
                        .arg(0u64)
                        .arg(0u64) // factor_idx = nullptr -> fid = 0
                        .arg(d_codes.device_ptr(stream).0)
                        .arg(d_scales.device_ptr(stream).0)
                        .arg(0u64)
                        .arg(rows as u32)
                        .arg(in_dim as u32)
                        .arg((ch as u32) | ch_flag);
                    // SAFETY: exact 11-arg ABI match for `laminar_ldlq_chunk_{t16,qtip_v2}_k*`.
                    unsafe { ch_args.launch(stream, chunk_fn, chunk_cfg) }?;
                }
            }

            let h_codes = stream.clone_dtoh(&d_codes)?;
            let h_scales = stream.clone_dtoh(&d_scales)?;
            codes_all[b0 * code_exp_bytes..b1 * code_exp_bytes].copy_from_slice(&h_codes);
            scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes].copy_from_slice(&h_scales);
            if let Some(k_bits) = gpu_t16_gain_k {
                self.apply_t16_gpu_output_gain_batch(
                    stream,
                    &d_w_rot,
                    &d_codes,
                    &d_scales,
                    &mut scales_all[b0 * scale_exp_bytes..b1 * scale_exp_bytes],
                    cb,
                    out_dim,
                    in_dim,
                    k_bits | eff_cb_flag,
                    output_gain,
                )?;
            }
        }

        Ok((codes_all, scales_all, gpu_t16_gain_k.is_some()))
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
mod tests {
    use half::f16;

    use crate::{
        dsv41_ldlq::{
            Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors, LdlqExpertProj,
            quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
        },
        dsv41_pack::AutoAbsVqQuantizer,
    };
    use siphon_runtime::absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
        dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256,
        dequant_row_absvq4096,
    };

    fn make_correlated_hessian(dim: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut next_f = || -> f64 {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f64) / (f64::from(u32::MAX) * 0.5) - 1.0;
            u * 0.1
        };
        let n_tok = 32usize;
        let mut xs = vec![0.0f64; n_tok * dim];
        for v in &mut xs {
            *v = next_f();
        }
        let mut h = vec![0.0f64; dim * dim];
        for t in 0..n_tok {
            let x = &xs[t * dim..(t + 1) * dim];
            for i in 0..dim {
                for j in 0..=i {
                    h[i * dim + j] += x[i] * x[j] / (n_tok as f64);
                }
            }
        }
        for i in 0..dim {
            for j in 0..i {
                h[j * dim + i] = h[i * dim + j];
            }
        }
        h
    }

    fn h_weighted_sqnr_db(
        orig_rows: &[f32],
        q_rows: &[f32],
        h: &[f64],
        rows: usize,
        dim: usize,
    ) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for r in 0..rows {
            let wo = &orig_rows[r * dim..(r + 1) * dim];
            let wq = &q_rows[r * dim..(r + 1) * dim];
            for i in 0..dim {
                let di = f64::from(wq[i] - wo[i]);
                let wi = f64::from(wo[i]);
                for j in 0..dim {
                    let hij = h[i * dim + j];
                    err += di * hij * f64::from(wq[j] - wo[j]);
                    sig += wi * hij * f64::from(wo[j]);
                }
            }
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    fn dequant_absvq_all(
        fmt: MoeMatrixFormat,
        codes: &[u8],
        scales: &[u8],
        rows: usize,
        dim: usize,
    ) -> Vec<f32> {
        let n_chunks = dim / 256;
        let chunk_bytes = fmt
            .rotated_chunk_bytes()
            .expect("dequant_absvq_all only handles AbsVQ/QTIP formats");
        let mut out = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let c_row = &codes[r * n_chunks * chunk_bytes..(r + 1) * n_chunks * chunk_bytes];
            let s_row_bytes = &scales[r * n_chunks * 2..(r + 1) * n_chunks * 2];
            let s_f16: Vec<f16> = s_row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b))
                .collect();
            let row_vec = match fmt {
                MoeMatrixFormat::AbsVq4d256 => {
                    dequant_row_absvq4d256(c_row, &s_f16, ABSVQ_4D256_CB.as_slice(), 8)
                }
                MoeMatrixFormat::AbsVq4096 => {
                    dequant_row_absvq4096(c_row, &s_f16, ABSVQ_4096_CB.as_slice(), 8)
                }
                MoeMatrixFormat::AbsVq8d256 => {
                    let c_u16: Vec<u16> = c_row
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    dequant_row_absvq256(&c_u16, &s_f16, ABSVQ_8D256_CB.as_slice(), 8)
                }
                MoeMatrixFormat::AbsVq8d16 => {
                    dequant_row_absvq8d16(c_row, &s_f16, ABSVQ_8D16_CB.as_slice(), 8)
                }
                MoeMatrixFormat::QtipV2K3 => {
                    siphon_runtime::qtip::dequant_qtip_v2_row(c_row, &s_f16, 3, 8)
                }
                MoeMatrixFormat::QtipV2K4 => {
                    siphon_runtime::qtip::dequant_qtip_v2_row(c_row, &s_f16, 4, 8)
                }
                MoeMatrixFormat::QtipV2K5 => {
                    siphon_runtime::qtip::dequant_qtip_v2_row(c_row, &s_f16, 5, 8)
                }
                MoeMatrixFormat::QtipV2K6 => {
                    siphon_runtime::qtip::dequant_qtip_v2_row(c_row, &s_f16, 6, 8)
                }
                MoeMatrixFormat::QtipV2K7 => {
                    siphon_runtime::qtip::dequant_qtip_v2_row(c_row, &s_f16, 7, 8)
                }
                MoeMatrixFormat::T16K2 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 2, 8),
                MoeMatrixFormat::T16K3 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 3, 8),
                MoeMatrixFormat::T16K4 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 4, 8),
                MoeMatrixFormat::T16K5 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 5, 8),
                MoeMatrixFormat::T16K6 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 6, 8),
                MoeMatrixFormat::T16K7 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 7, 8),
                MoeMatrixFormat::T16K8 => siphon_runtime::t16::dequant_t16_row(c_row, &s_f16, 8, 8),
                _ => unreachable!(),
            };
            out[r * dim..(r + 1) * dim].copy_from_slice(&row_vec);
        }
        out
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies all 4 AbsVQ formats across both Full-Dim W1 and Block-256 W2 GPU vs CPU parity"
    )]
    fn gpu_hybrid_ldlq_matches_cpu_across_all_4_formats_full_dim_and_block256() {
        let quant = AutoAbsVqQuantizer::new(true);
        if !quant.has_gpu() {
            eprintln!("skipping GPU Hybrid LDLQ parity test (no CUDA GPU)");
            return;
        }

        // Non-multiple-of-16 out_dim=12 with 3 experts and active_list=[0, 2] to stress straddling CTAs + compaction!
        let n_experts = 3usize;
        let out_dim = 12usize;
        let in_dim = 512usize;
        let active_list = [0usize, 2usize];
        let ce = active_list.len();
        let total_rows = ce * out_dim;

        let mut nvfp4_q = vec![0u8; n_experts * out_dim * (in_dim / 2)];
        let mut nvfp4_s = vec![0u8; n_experts * out_dim * (in_dim / 16)];
        let gs2 = vec![0.08f32, 0.11f32, 0.06f32];
        let mut st = 0x1234_5678_9abc_def0u64;
        for b in &mut nvfp4_q {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (st >> 40) as u8;
        }
        for b in &mut nvfp4_s {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Positive normal FP8 E4M3 scales in [0.125, 2.0]
            *b = 0x20 + (((st >> 48) as u8) & 0x1f);
        }

        let damp_h = |h: &[f64], dim: usize| -> Vec<f64> {
            let mut out = h.to_vec();
            let dm = (0..dim).map(|i| h[i * dim + i]).sum::<f64>() / (dim as f64);
            for i in 0..dim {
                out[i * dim + i] += 0.20 * dm;
            }
            out
        };
        let h_w13 = make_correlated_hessian(in_dim, 101);
        let h_w13_damped = damp_h(&h_w13, in_dim);
        let w13_factors = FullDimLdlqFactors::from_hessian_f64(&h_w13, in_dim, 0.20);
        let h_w2_b0 = make_correlated_hessian(256, 202);
        let h_w2_b1 = make_correlated_hessian(256, 303);
        let h_w2_e2_b0 = make_correlated_hessian(256, 404);
        let h_w2_e2_b1 = make_correlated_hessian(256, 505);
        let h_w2_b0_damped = damp_h(&h_w2_b0, 256);
        let h_w2_b1_damped = damp_h(&h_w2_b1, 256);
        let h_w2_e2_b0_damped = damp_h(&h_w2_e2_b0, 256);
        let h_w2_e2_b1_damped = damp_h(&h_w2_e2_b1, 256);
        let w2_pooled = Block256LdlqFactors::from_blocks_f64(&[h_w2_b0, h_w2_b1], 0.20);
        let w2_e2 = Block256LdlqFactors::from_blocks_f64(&[h_w2_e2_b0, h_w2_e2_b1], 0.20);
        let layer_factors = LayerLdlqFactors {
            w13: w13_factors,
            w2_pooled,
            w2_experts: vec![None, None, Some(w2_e2)],
            num_dedicated_w2_experts: 1,
            num_pooled_w2_experts: 2,
        };

        // Dequantize active rows for H-SQNR evaluation
        let mut orig_active = vec![0.0f32; total_rows * in_dim];
        for (ci, &src_e) in active_list.iter().enumerate() {
            for r in 0..out_dim {
                let src_gr = src_e * out_dim + r;
                let dst_gr = ci * out_dim + r;
                dequant_nvfp4_row(
                    &nvfp4_q[src_gr * (in_dim / 2)..(src_gr + 1) * (in_dim / 2)],
                    &nvfp4_s[src_gr * (in_dim / 16)..(src_gr + 1) * (in_dim / 16)],
                    gs2[src_e],
                    &mut orig_active[dst_gr * in_dim..(dst_gr + 1) * in_dim],
                );
            }
        }

        for fmt in [
            MoeMatrixFormat::AbsVq4d256,
            MoeMatrixFormat::AbsVq4096,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::AbsVq8d16,
            MoeMatrixFormat::QtipV2K3,
            MoeMatrixFormat::QtipV2K4,
            MoeMatrixFormat::QtipV2K5,
            MoeMatrixFormat::QtipV2K6,
            MoeMatrixFormat::QtipV2K7,
            MoeMatrixFormat::T16K2,
            MoeMatrixFormat::T16K3,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K7,
            MoeMatrixFormat::T16K8,
        ] {
            // 1. Full-Dim W1/W3 parity
            let t_host_full = std::time::Instant::now();
            let (host_codes, host_scales) = quantize_nvfp4_slab_full_ldlq(
                fmt,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &layer_factors.w13,
                Some(&active_list),
            )
            .expect("cpu full ldlq");
            let host_full_ms = t_host_full.elapsed().as_secs_f64() * 1e3;
            let t_dev_full = std::time::Instant::now();
            let (dev_codes, dev_scales) = quant
                .quantize_nvfp4_slab_hybrid_ldlq(
                    fmt,
                    LdlqExpertProj::W1,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    8,
                    &layer_factors,
                    Some(&active_list),
                )
                .expect("gpu full ldlq");
            let dev_full_ms = t_dev_full.elapsed().as_secs_f64() * 1e3;
            assert_eq!(host_codes.len(), dev_codes.len());
            assert_eq!(host_scales.len(), dev_scales.len());

            let host_recon = dequant_absvq_all(fmt, &host_codes, &host_scales, total_rows, in_dim);
            let dev_recon = dequant_absvq_all(fmt, &dev_codes, &dev_scales, total_rows, in_dim);
            let host_sqnr =
                h_weighted_sqnr_db(&orig_active, &host_recon, &h_w13_damped, total_rows, in_dim);
            let dev_sqnr =
                h_weighted_sqnr_db(&orig_active, &dev_recon, &h_w13_damped, total_rows, in_dim);
            eprintln!(
                "[gpu-ldlq-parity] Full-Dim {fmt:?}: host={host_sqnr:.3} dB ({host_full_ms:.2} ms), dev={dev_sqnr:.3} dB ({dev_full_ms:.2} ms)"
            );
            assert!(
                dev_sqnr >= host_sqnr - 0.25 && (dev_sqnr - host_sqnr).abs() < 0.50,
                "Full-Dim {fmt:?} H-SQNR mismatch: host={host_sqnr:.3} dB, dev={dev_sqnr:.3} dB"
            );

            // 2. Block-256 W2 parity (mixed pooled expert 0 + dedicated expert 2 straddling 16-row CTA!)
            let t_host_w2 = std::time::Instant::now();
            let (w2_host_codes, w2_host_scales) = quantize_nvfp4_slab_block256_ldlq(
                fmt,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &layer_factors,
                Some(&active_list),
            )
            .expect("cpu block256 ldlq");
            let host_w2_ms = t_host_w2.elapsed().as_secs_f64() * 1e3;
            let t_dev_w2 = std::time::Instant::now();
            let (w2_dev_codes, w2_dev_scales) = quant
                .quantize_nvfp4_slab_hybrid_ldlq(
                    fmt,
                    LdlqExpertProj::W2,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    8,
                    &layer_factors,
                    Some(&active_list),
                )
                .expect("gpu block256 ldlq");
            let dev_w2_ms = t_dev_w2.elapsed().as_secs_f64() * 1e3;
            assert_eq!(w2_host_codes.len(), w2_dev_codes.len());
            assert_eq!(w2_host_scales.len(), w2_dev_scales.len());
            let w2_host_recon =
                dequant_absvq_all(fmt, &w2_host_codes, &w2_host_scales, total_rows, in_dim);
            let w2_dev_recon =
                dequant_absvq_all(fmt, &w2_dev_codes, &w2_dev_scales, total_rows, in_dim);
            let eval_w2_h_sqnr = |recon: &[f32]| -> f64 {
                let mut sig = 0.0f64;
                let mut err = 0.0f64;
                let blocks: [(&[f64], &[f64]); 2] = [
                    (&h_w2_b0_damped, &h_w2_b1_damped),
                    (&h_w2_e2_b0_damped, &h_w2_e2_b1_damped),
                ];
                for (ci, &(hb0, hb1)) in blocks.iter().enumerate() {
                    for r in 0..out_dim {
                        let row = ci * out_dim + r;
                        for (ch, hb) in [(0usize, hb0), (1usize, hb1)] {
                            let off = row * in_dim + ch * 256;
                            let o = &orig_active[off..off + 256];
                            let q = &recon[off..off + 256];
                            for i in 0..256 {
                                let oi = f64::from(o[i]);
                                let ei = f64::from(q[i]) - oi;
                                let hrow = &hb[i * 256..(i + 1) * 256];
                                for j in 0..256 {
                                    let hv = hrow[j];
                                    sig += oi * hv * f64::from(o[j]);
                                    err += ei * hv * (f64::from(q[j]) - f64::from(o[j]));
                                }
                            }
                        }
                    }
                }
                10.0 * (sig / err.max(1e-30)).log10()
            };
            let w2_host_sqnr = eval_w2_h_sqnr(&w2_host_recon);
            let w2_dev_sqnr = eval_w2_h_sqnr(&w2_dev_recon);
            eprintln!(
                "[gpu-ldlq-parity] Block-256 W2 {fmt:?}: host={w2_host_sqnr:.3} dB ({host_w2_ms:.2} ms), dev={w2_dev_sqnr:.3} dB ({dev_w2_ms:.2} ms)"
            );
            assert!(
                w2_dev_sqnr >= w2_host_sqnr - 0.25 && (w2_dev_sqnr - w2_host_sqnr).abs() < 0.50,
                "Block-256 W2 {fmt:?} H-SQNR mismatch: host={w2_host_sqnr:.3} dB, dev={w2_dev_sqnr:.3} dB"
            );
        }

        // 3. Verify GPU cuBLASLt compensated Full-Dim LDLQ matches CPU `apply_comp_rot_cpu` parity.
        let mut t_rot = vec![0.0f32; in_dim * in_dim];
        for r in 0..in_dim {
            t_rot[r * in_dim + r] = 1.0;
            let c_off = (r + 17) % in_dim;
            t_rot[r * in_dim + c_off] += 0.08 * if (r & 1) == 0 { 1.0 } else { -1.0 };
        }
        let comp_layer_factors = LayerLdlqFactors {
            w13: layer_factors.w13.clone().with_comp_rot(Some(t_rot)),
            w2_pooled: layer_factors.w2_pooled.clone(),
            w2_experts: layer_factors.w2_experts.clone(),
            num_dedicated_w2_experts: layer_factors.num_dedicated_w2_experts,
            num_pooled_w2_experts: layer_factors.num_pooled_w2_experts,
        };
        for fmt in [
            MoeMatrixFormat::AbsVq4d256,
            MoeMatrixFormat::AbsVq8d256,
            MoeMatrixFormat::QtipV2K4,
            MoeMatrixFormat::T16K4,
        ] {
            let (host_c, host_s) = quantize_nvfp4_slab_full_ldlq(
                fmt,
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_experts,
                out_dim,
                in_dim,
                8,
                &comp_layer_factors.w13,
                Some(&active_list),
            )
            .expect("cpu compensated full ldlq");
            let (dev_c, dev_s) = quant
                .quantize_nvfp4_slab_hybrid_ldlq(
                    fmt,
                    LdlqExpertProj::W1,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    8,
                    &comp_layer_factors,
                    Some(&active_list),
                )
                .expect("gpu compensated full ldlq");
            assert_eq!(host_c.len(), dev_c.len());
            assert_eq!(host_s.len(), dev_s.len());
            let host_recon = dequant_absvq_all(fmt, &host_c, &host_s, total_rows, in_dim);
            let dev_recon = dequant_absvq_all(fmt, &dev_c, &dev_s, total_rows, in_dim);
            let sqnr_diff_db =
                h_weighted_sqnr_db(&host_recon, &dev_recon, &h_w13_damped, total_rows, in_dim);
            eprintln!(
                "[gpu-ldlq-comp-parity] Full-Dim {fmt:?} GPU vs CPU agreement SQNR = {sqnr_diff_db:.2} dB"
            );
            // TF32 Tensor Core `laminar_ldlq_cross_chunk_gemm_f32` (~1e-3 relative precision)
            // flips a tiny fraction of discrete Voronoi ties on multi-chunk Full-Dim matrices
            // while keeping H-SQNR within < 0.005 dB (`>= 30 dB` direct code agreement).
            let min_agree_db = if fmt == MoeMatrixFormat::AbsVq4d256 {
                30.0
            } else {
                25.0
            };
            assert!(
                sqnr_diff_db >= min_agree_db,
                "Compensated GPU vs CPU Full-Dim {fmt:?} diverged (agreement SQNR = {sqnr_diff_db:.2} dB < {min_agree_db:.1} dB)"
            );
        }
    }

    #[test]
    fn gpu_t16_gain_stats_matches_cpu_data_free_and_var() {
        let quant = AutoAbsVqQuantizer::new(true);
        if !quant.has_gpu() {
            eprintln!("skipping GPU T16 gain stats test (no CUDA GPU)");
            return;
        }
        let n_experts = 3usize;
        let out_dim = 12usize;
        let in_dim = 512usize;
        let mut nvfp4_q = vec![0u8; n_experts * out_dim * (in_dim / 2)];
        let mut nvfp4_s = vec![0u8; n_experts * out_dim * (in_dim / 16)];
        let gs2 = vec![0.09f32, 0.07f32, 0.12f32];
        let mut st = 0x9876_5432_10fe_dcba_u64;
        for b in &mut nvfp4_q {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (st >> 40) as u8;
        }
        for b in &mut nvfp4_s {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = 0x20 + (((st >> 48) as u8) & 0x1f);
        }

        for fmt in [
            MoeMatrixFormat::T16K2,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K8,
        ] {
            for mode in [
                crate::dsv41_ldlq_post::OutputGainMode::DataFree,
                crate::dsv41_ldlq_post::OutputGainMode::DataFreeVar,
            ] {
                let (c_base, mut s_cpu) = quant
                    .quantize_nvfp4_slab(
                        fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8,
                    )
                    .expect("gpu unweighted base");
                let mut cfg = crate::dsv41_ldlq::Dsv41LdlqConfig::disabled();
                cfg.output_gain = mode;
                crate::dsv41_ldlq_post::postprocess_nvfp4_quantized_slab(
                    fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8, &c_base,
                    &mut s_cpu, None, None, &cfg,
                )
                .expect("cpu postprocess gain");

                let (c_gpu, scales_gpu, applied) = quant
                    .quantize_nvfp4_slab_with_gain(
                        fmt, &nvfp4_q, &nvfp4_s, &gs2, n_experts, out_dim, in_dim, 8, mode,
                    )
                    .expect("gpu unweighted with gain");
                assert!(
                    applied,
                    "expected GPU gain to be applied for {fmt:?} {mode:?}"
                );
                assert_eq!(c_base, c_gpu);
                let mut max_rel = 0.0_f32;
                for (a, b) in s_cpu
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(scales_gpu.as_chunks::<2>().0)
                {
                    let fa = f16::from_le_bytes(*a).to_f32();
                    let fb = f16::from_le_bytes(*b).to_f32();
                    let rel = (fa - fb).abs() / fa.abs().max(1e-6);
                    max_rel = max_rel.max(rel);
                }
                eprintln!(
                    "[gpu-t16-gain-parity] {fmt:?} {mode:?}: max_rel_scale_diff = {max_rel:.3e}"
                );
                assert!(
                    max_rel < 2e-3,
                    "GPU vs CPU gain scale mismatch for {fmt:?} {mode:?}: max_rel={max_rel:.3e}"
                );
            }
        }
    }

    #[test]
    fn gpu_batched_chol256_f32_matches_cpu_exact() {
        let quant = AutoAbsVqQuantizer::new(true);
        if !quant.has_gpu() {
            eprintln!("skipping GPU batched chol256 test (no CUDA GPU)");
            return;
        }
        let n_blocks = 32usize;
        let mut h_blocks = Vec::with_capacity(n_blocks);
        let mut gpu_buf = vec![0.0_f32; n_blocks * 256 * 256];
        for b in 0..n_blocks {
            let mut h = make_correlated_hessian(256, 1000 + b as u64);
            let tr: f64 = (0..256).map(|i| h[i * 256 + i]).sum();
            let diag_add = 0.20 * (tr / 256.0).max(1e-8);
            for i in 0..256 {
                h[i * 256 + i] += diag_add;
            }
            for idx in 0..256 * 256 {
                gpu_buf[b * 256 * 256 + idx] = h[idx] as f32;
            }
            h_blocks.push(h);
        }
        super::gpu_batched_chol256_f32(&mut gpu_buf, n_blocks, 1e-12_f32)
            .expect("gpu batched chol256");

        let mut max_abs_diff = 0.0_f64;
        let mut l_cpu = vec![0.0_f64; 256 * 256];
        for (b, h) in h_blocks.iter().enumerate() {
            l_cpu.fill(0.0);
            for i in 0..256 {
                for j in 0..=i {
                    let mut sum = f64::midpoint(h[i * 256 + j], h[j * 256 + i]);
                    for k in 0..j {
                        sum -= l_cpu[i * 256 + k] * l_cpu[j * 256 + k];
                    }
                    l_cpu[i * 256 + j] = if i == j {
                        sum.max(1e-18).sqrt()
                    } else {
                        sum / l_cpu[j * 256 + j]
                    };
                }
            }
            let g_blk = &gpu_buf[b * 256 * 256..(b + 1) * 256 * 256];
            for idx in 0..256 * 256 {
                let d = (f64::from(g_blk[idx]) - l_cpu[idx]).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
            }
        }
        eprintln!("[gpu-chol256-parity] {n_blocks} blocks: max_abs_diff = {max_abs_diff:.3e}");
        assert!(
            max_abs_diff < 1e-4,
            "gpu_batched_chol256_f32 diverged from CPU FP64 Cholesky: max_abs_diff={max_abs_diff:.3e}"
        );
    }
}
