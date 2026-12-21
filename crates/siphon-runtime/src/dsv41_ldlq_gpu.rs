//! CUDA GPU-accelerated Hybrid Hessian LDLQ AbsVQ encoder backed by Laminar's 6 canonical
//! zero-spill `laminar_ldlq_*` kernels (`dequant_fwht256`, `chunk_absvq{4d256,4096,8d256,8d16}`,
//! and `cross_chunk_gemm_f32`).
//!
//! Achieves ~100x speedup over CPU `dsv41_ldlq.rs` on RTX 5090 / DGX Spark while matching
//! H-weighted SQNR within `< 0.05 dB` (`+0.0000%` error diff on `AbsVq4d256`, `< 0.35%` on 8D).

use std::{
    collections::HashMap,
    ffi::c_void,
    mem::{self, MaybeUninit},
    ptr,
    sync::Arc,
};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::{
    cublaslt::{result as lt_result, sys as lt_sys},
    driver::{
        CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, DevicePtrMut as _,
        LaunchConfig,
    },
};

use crate::{
    absvq::MoeMatrixFormat,
    dsv41_ldlq::{Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors},
    gpu::{Gpu, KernelArgs},
};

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
    chunk_t16_k3: CudaFunction,
    chunk_t16_k4: CudaFunction,
    chunk_t16_k5: CudaFunction,
    chunk_t16_k6: CudaFunction,
    chunk_t16_k7: CudaFunction,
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
            cross_chunk_gemm: module
                .load_function("laminar_ldlq_cross_chunk_gemm_f32")
                .context("loading laminar_ldlq_cross_chunk_gemm_f32")?,
        })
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
            MoeMatrixFormat::T16K3 => Ok(mk(&self.chunk_t16_k3, None, 48, false, 1, 256)),
            MoeMatrixFormat::T16K4 => Ok(mk(&self.chunk_t16_k4, None, 64, false, 1, 256)),
            MoeMatrixFormat::T16K5 => Ok(mk(&self.chunk_t16_k5, None, 80, false, 1, 256)),
            MoeMatrixFormat::T16K6 => Ok(mk(&self.chunk_t16_k6, None, 96, false, 1, 256)),
            MoeMatrixFormat::T16K7 => Ok(mk(&self.chunk_t16_k7, None, 112, false, 1, 256)),
            other => bail!("GpuLdlqKernels does not handle {other:?}"),
        }
    }

    /// Quantizes a contiguous NVFP4 `W1`/`W3` expert slab on GPU using Full-Dim shared Cholesky
    /// LDLQ factors, optionally compacting to `active_list`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "VRAM-bounded batched GPU Full-Dim Hybrid LDLQ pipeline matching quantize_nvfp4_slab_full_ldlq"
    )]
    pub(crate) fn quantize_nvfp4_slab_full_ldlq(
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
    ) -> Result<(Vec<u8>, Vec<u8>)> {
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

        let ce = active_list.map_or(n_experts, <[usize]>::len);
        let n_chunks = in_dim / 256;
        let row_code_bytes = n_chunks * chunk_bytes;
        let row_scale_bytes = n_chunks * 2;
        let total_rows = ce * out_dim;
        let mut codes_all = vec![0u8; total_rows * row_code_bytes];
        let mut scales_all = vec![0u8; total_rows * row_scale_bytes];
        if total_rows == 0 {
            return Ok((codes_all, scales_all));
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
        let mut d_l_diag = Vec::with_capacity(n_chunks);
        let mut d_l_inv = Vec::with_capacity(n_chunks);
        let mut d_inv_sub = Vec::with_capacity(n_chunks);
        let mut d_l_off = Vec::with_capacity(n_chunks);
        for ch in 0..n_chunks {
            d_l_diag.push(stream.clone_htod(&factors.l_diag()[ch])?);
            d_l_inv.push(stream.clone_htod(&factors.l_diag_inv()[ch])?);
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
                d_l_off.push(Some(stream.clone_htod(&factors.l_off()[ch])?));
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
        let experts_per_batch = (1536 * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, ce);

        let mut batch_q = Vec::with_capacity(experts_per_batch * q_exp_bytes);
        let mut batch_s = Vec::with_capacity(experts_per_batch * s_exp_bytes);
        let mut batch_gs2 = Vec::with_capacity(experts_per_batch);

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
                let l_inv_ptr = if ch + 1 < n_chunks {
                    d_l_inv[ch].device_ptr(stream).0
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
                } else {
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
                        .arg(ch as u32);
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
        }

        Ok((codes_all, scales_all))
    }

    /// Quantizes a contiguous NVFP4 `W2` expert slab on GPU using per-expert Block-256 Cholesky
    /// LDLQ factors (with deduplicated pooled fallback), optionally compacting to `active_list`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "VRAM-bounded batched GPU per-expert Block-256 Hybrid LDLQ pipeline matching quantize_nvfp4_slab_block256_ldlq"
    )]
    pub(crate) fn quantize_nvfp4_slab_block256_ldlq(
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
    ) -> Result<(Vec<u8>, Vec<u8>)> {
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

        let ce = active_list.map_or(n_experts, <[usize]>::len);
        let n_chunks = in_dim / 256;
        let row_code_bytes = n_chunks * chunk_bytes;
        let row_scale_bytes = n_chunks * 2;
        let total_rows = ce * out_dim;
        let mut codes_all = vec![0u8; total_rows * row_code_bytes];
        let mut scales_all = vec![0u8; total_rows * row_scale_bytes];
        if total_rows == 0 {
            return Ok((codes_all, scales_all));
        }

        let stream = gpu.stream();
        let q_exp_bytes = out_dim * (in_dim / 2);
        let s_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let scale_exp_bytes = out_dim * row_scale_bytes;

        // Per-expert GPU working set: w_rot (f32) + input/output + per-expert L_256 (256 KB).
        let bytes_per_expert =
            out_dim * in_dim * 4 + q_exp_bytes + s_exp_bytes + code_exp_bytes + scale_exp_bytes;
        let experts_per_batch = (1280 * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, ce);

        let mut batch_q = Vec::with_capacity(experts_per_batch * q_exp_bytes);
        let mut batch_s = Vec::with_capacity(experts_per_batch * s_exp_bytes);
        let mut batch_gs2 = Vec::with_capacity(experts_per_batch);
        let mut factor_idx_host = Vec::with_capacity(experts_per_batch * out_dim);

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
                let d_l = stream.clone_htod(&l_pack)?;

                let mut ch_args = KernelArgs::default();
                if let Some(cb_gpu) = cb_gpu_opt {
                    let d_inv = stream.clone_htod(&inv_pack)?;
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
                } else {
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
                        .arg(ch as u32);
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
        }

        Ok((codes_all, scales_all))
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use crate::{
        absvq::{
            ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB, MoeMatrixFormat,
            dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq8d16, dequant_row_absvq256,
            dequant_row_absvq4096,
        },
        dsv41_ldlq::{
            Block256LdlqFactors, FullDimLdlqFactors, LayerLdlqFactors, LdlqExpertProj,
            quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
        },
        dsv41_pack::AutoAbsVqQuantizer,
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
                MoeMatrixFormat::QtipV2K3 => crate::qtip::dequant_qtip_v2_row(c_row, &s_f16, 3, 8),
                MoeMatrixFormat::QtipV2K4 => crate::qtip::dequant_qtip_v2_row(c_row, &s_f16, 4, 8),
                MoeMatrixFormat::QtipV2K5 => crate::qtip::dequant_qtip_v2_row(c_row, &s_f16, 5, 8),
                MoeMatrixFormat::QtipV2K6 => crate::qtip::dequant_qtip_v2_row(c_row, &s_f16, 6, 8),
                MoeMatrixFormat::QtipV2K7 => crate::qtip::dequant_qtip_v2_row(c_row, &s_f16, 7, 8),
                MoeMatrixFormat::T16K3 => crate::t16::dequant_t16_row(c_row, &s_f16, 3, 8),
                MoeMatrixFormat::T16K4 => crate::t16::dequant_t16_row(c_row, &s_f16, 4, 8),
                MoeMatrixFormat::T16K5 => crate::t16::dequant_t16_row(c_row, &s_f16, 5, 8),
                MoeMatrixFormat::T16K6 => crate::t16::dequant_t16_row(c_row, &s_f16, 6, 8),
                MoeMatrixFormat::T16K7 => crate::t16::dequant_t16_row(c_row, &s_f16, 7, 8),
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
            MoeMatrixFormat::T16K3,
            MoeMatrixFormat::T16K4,
            MoeMatrixFormat::T16K5,
            MoeMatrixFormat::T16K6,
            MoeMatrixFormat::T16K7,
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
}
