//! GPU-accelerated linear algebra for Hybrid Hessian LDLQ (`dsv41_ldlq.rs`) backed purely by
//! dynamically loaded `libcublas` (`libcublas.so.13` / `libcublas.so.12` / `libcublas.so` on
//! Linux; `cublas64_13.dll` on Windows) + tiny `NB = 64` CPU diagonal panel Cholesky.
//!
//! **Zero handwritten `.cu` files, zero `libcusolver` dependency, zero `ash`/`keel` bloat.**
//! On non-CUDA hosts (macOS / CPU-only environments) or whenever `libcublas` / CUDA is
//! unavailable, every operation cleanly reports unavailability so callers fall back to exact CPU
//! routines.
//!
//! # Offloaded Operations (`5120x5120` & `2304x2304`)
//! - `H_ffn = (1/N) X^T X` & `C_qd = (1/N) A^T B` via `cublasDgemm_v2`
//! - 2D Block-256 Walsh-Hadamard Transform `H_rot = (I_b ⊗ H_256) H (I_b ⊗ H_256)` via 2 cuBLAS
//!   calls (`cublasDgemm_v2` + `cublasDgemmStridedBatched`), plus batched `N x (256x256)` 2D FWHT
//!   for per-expert `H_w2`
//! - Blocked Cholesky (`potrf`, FP64 & FP32): `NB = 64` CPU diagonal panel (`~0.03 ms`) +
//!   `cublasDtrsm_v2`/`cublasStrsm_v2` + `cublasDsyrk_v2`/`cublasSsyrk_v2` (offloads 99.8% of the
//!   `44.7G` flops to GPU)
//! - Cross-Layer Ridge Solve `(H_q + lam I) M_delta = -C_qd` + `T_rot = I + alpha * H_256 M_delta^T H_256`
//!   via GPU blocked Cholesky + `2x cublasDtrsm_v2` + 2-call GPU 2D FWHT
//! - Batched FP32/TF32 row-major GEMM (`cublasSgemm_v2`) for Joint Cross-Chunk Scale Refit and
//!   Hessian Output-Gain Correction

use anyhow::Result;

/// Panel block size for hybrid CPU-panel / GPU-trailing blocked Cholesky (`64x64` = `87K` flops).
pub const CHOLESKY_PANEL_NB: usize = 64;

/// Builds the normalized symmetric orthogonal `256 x 256` Walsh-Hadamard matrix
/// `H_256[i, j] = (-1)^popcount(i & j) / 16.0` in row-major `f64`.
#[must_use]
pub fn build_h256_matrix_f64() -> Vec<f64> {
    let mut h = vec![0.0_f64; 256 * 256];
    for i in 0..256usize {
        for j in 0..256usize {
            let sign = if (i & j).count_ones().is_multiple_of(2) {
                0.0625_f64
            } else {
                -0.0625_f64
            };
            h[i * 256 + j] = sign;
        }
    }
    h
}

/// Exact CPU lower-triangular Cholesky (`A = L L^T`) on a small `n x n` row-major `f64` diagonal
/// panel, reading only the lower triangle (`i >= j`), adding `diag_add` to each diagonal entry
/// before factorization, and zeroing the strict upper triangle.
#[inline]
pub(crate) fn cholesky_panel_lower_f64(panel: &mut [f64], n: usize, diag_add: f64) {
    debug_assert_eq!(panel.len(), n * n);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let mut sum = panel[row_i + j];
            for k in 0..j {
                sum -= panel[row_i + k] * panel[row_j + k];
            }
            let d = panel[row_j + j];
            panel[row_i + j] = if d > 1e-18 { sum / d } else { 0.0 };
        }
        let mut diag_sum = panel[row_i + i] + diag_add;
        for k in 0..i {
            let v = panel[row_i + k];
            diag_sum -= v * v;
        }
        panel[row_i + i] = diag_sum.max(1e-18).sqrt();
        for j in (i + 1)..n {
            panel[row_i + j] = 0.0;
        }
    }
}

/// Exact CPU lower-triangular Cholesky (`A = L L^T`) on a small `n x n` row-major `f32` diagonal
/// panel (accumulating inner products in `f64` for stability), reading only the lower triangle
/// (`i >= j`), adding `diag_add` to each diagonal entry, and zeroing the strict upper triangle.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
#[inline]
pub(crate) fn cholesky_panel_lower_f32(panel: &mut [f32], n: usize, diag_add: f32) {
    debug_assert_eq!(panel.len(), n * n);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let mut sum = f64::from(panel[row_i + j]);
            for k in 0..j {
                sum -= f64::from(panel[row_i + k]) * f64::from(panel[row_j + k]);
            }
            let d = f64::from(panel[row_j + j]);
            panel[row_i + j] = if d > 1e-12 { (sum / d) as f32 } else { 0.0 };
        }
        let mut diag_sum = f64::from(panel[row_i + i]) + f64::from(diag_add);
        for k in 0..i {
            let v = f64::from(panel[row_i + k]);
            diag_sum -= v * v;
        }
        panel[row_i + i] = diag_sum.max(1e-12).sqrt() as f32;
        for j in (i + 1)..n {
            panel[row_i + j] = 0.0;
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda_impl {
    use std::{
        ffi::c_void,
        mem::size_of,
        ptr,
        sync::{Arc, Mutex, OnceLock},
    };

    use anyhow::{Context as _, Result, anyhow, bail, ensure};
    use cudarc::driver::{
        CudaContext, CudaSlice, CudaStream, DevicePtr as _, DevicePtrMut as _, sys,
    };
    use libloading::Library;

    use super::{
        CHOLESKY_PANEL_NB, build_h256_matrix_f64, cholesky_panel_lower_f32,
        cholesky_panel_lower_f64,
    };

    type CublasHandle = *mut c_void;
    type CublasStatus = i32;

    const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
    const CUBLAS_OP_N: i32 = 0;
    const CUBLAS_OP_T: i32 = 1;
    const CUBLAS_FILL_MODE_UPPER: i32 = 1;
    const CUBLAS_SIDE_LEFT: i32 = 0;
    const CUBLAS_DIAG_NON_UNIT: i32 = 0;
    const CUBLAS_TF32_TENSOR_OP_MATH: i32 = 3;

    type FnCreate = unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus;
    type FnDestroy = unsafe extern "C" fn(CublasHandle) -> CublasStatus;
    type FnSetStream = unsafe extern "C" fn(CublasHandle, *mut c_void) -> CublasStatus;
    type FnSetMathMode = unsafe extern "C" fn(CublasHandle, i32) -> CublasStatus;
    type FnDgemm = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        *const f64,
        i32,
        *const f64,
        i32,
        *const f64,
        *mut f64,
        i32,
    ) -> CublasStatus;
    type FnSgemm = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        *const f32,
        i32,
        *const f32,
        *mut f32,
        i32,
    ) -> CublasStatus;
    type FnDgemmStridedBatched = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        *const f64,
        i32,
        i64,
        *const f64,
        i32,
        i64,
        *const f64,
        *mut f64,
        i32,
        i64,
        i32,
    ) -> CublasStatus;
    type FnDsyrk = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        *const f64,
        i32,
        *const f64,
        *mut f64,
        i32,
    ) -> CublasStatus;
    type FnSsyrk = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        *const f32,
        *mut f32,
        i32,
    ) -> CublasStatus;
    type FnDtrsm = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        *const f64,
        i32,
        *mut f64,
        i32,
    ) -> CublasStatus;
    type FnStrsm = unsafe extern "C" fn(
        CublasHandle,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f32,
        *const f32,
        i32,
        *mut f32,
        i32,
    ) -> CublasStatus;

    struct CublasApi {
        _lib: Library,
        create: FnCreate,
        destroy: FnDestroy,
        set_stream: FnSetStream,
        set_math_mode: FnSetMathMode,
        dgemm: FnDgemm,
        sgemm: FnSgemm,
        dgemm_strided_batched: FnDgemmStridedBatched,
        dsyrk: FnDsyrk,
        ssyrk: FnSsyrk,
        dtrsm: FnDtrsm,
        strsm: FnStrsm,
    }

    impl CublasApi {
        fn load() -> Result<Self> {
            #[cfg(target_os = "linux")]
            const CANDIDATES: &[&str] = &["libcublas.so.13", "libcublas.so.12", "libcublas.so"];
            #[cfg(target_os = "windows")]
            const CANDIDATES: &[&str] = &["cublas64_13.dll", "cublas64_12.dll", "cublas64.dll"];

            let mut last_err = None;
            let mut loaded = None;
            for name in CANDIDATES {
                // SAFETY: dynamically loading NVIDIA's standard cuBLAS shared library.
                match unsafe { Library::new(name) } {
                    Ok(lib) => {
                        loaded = Some(lib);
                        break;
                    }
                    Err(err) => last_err = Some(format!("{name}: {err}")),
                }
            }
            let lib = loaded.ok_or_else(|| {
                anyhow!(
                    "failed to dynamically load cuBLAS ({})",
                    last_err.unwrap_or_else(|| "no candidates".to_owned())
                )
            })?;

            // SAFETY: all resolved symbol signatures match CUDA `cublas_v2.h`.
            unsafe {
                let create = *lib
                    .get::<FnCreate>(b"cublasCreate_v2\0")
                    .context("resolving cublasCreate_v2")?;
                let destroy = *lib
                    .get::<FnDestroy>(b"cublasDestroy_v2\0")
                    .context("resolving cublasDestroy_v2")?;
                let set_stream = *lib
                    .get::<FnSetStream>(b"cublasSetStream_v2\0")
                    .context("resolving cublasSetStream_v2")?;
                let set_math_mode = *lib
                    .get::<FnSetMathMode>(b"cublasSetMathMode\0")
                    .context("resolving cublasSetMathMode")?;
                let dgemm = *lib
                    .get::<FnDgemm>(b"cublasDgemm_v2\0")
                    .context("resolving cublasDgemm_v2")?;
                let sgemm = *lib
                    .get::<FnSgemm>(b"cublasSgemm_v2\0")
                    .context("resolving cublasSgemm_v2")?;
                let dgemm_strided_batched = *lib
                    .get::<FnDgemmStridedBatched>(b"cublasDgemmStridedBatched\0")
                    .context("resolving cublasDgemmStridedBatched")?;
                let dsyrk = *lib
                    .get::<FnDsyrk>(b"cublasDsyrk_v2\0")
                    .context("resolving cublasDsyrk_v2")?;
                let ssyrk = *lib
                    .get::<FnSsyrk>(b"cublasSsyrk_v2\0")
                    .context("resolving cublasSsyrk_v2")?;
                let dtrsm = *lib
                    .get::<FnDtrsm>(b"cublasDtrsm_v2\0")
                    .context("resolving cublasDtrsm_v2")?;
                let strsm = *lib
                    .get::<FnStrsm>(b"cublasStrsm_v2\0")
                    .context("resolving cublasStrsm_v2")?;

                Ok(Self {
                    _lib: lib,
                    create,
                    destroy,
                    set_stream,
                    set_math_mode,
                    dgemm,
                    sgemm,
                    dgemm_strided_batched,
                    dsyrk,
                    ssyrk,
                    dtrsm,
                    strsm,
                })
            }
        }
    }

    fn check_cublas(status: CublasStatus, op: &str) -> Result<()> {
        if status == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            bail!("{op} failed with cublasStatus_t = {status}")
        }
    }

    pub(super) struct CublasLinalg {
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        api: CublasApi,
        handle: CublasHandle,
        d_h256_f64: CudaSlice<f64>,
    }

    // SAFETY: `CublasLinalg` is exclusively accessed through a `Mutex` and binds `self.ctx` to
    // the calling thread before every CUDA / cuBLAS operation.
    unsafe impl Send for CublasLinalg {}

    impl Drop for CublasLinalg {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                let _ = self.ctx.bind_to_thread();
                // SAFETY: `self.handle` was created by `cublasCreate_v2` and is destroyed once.
                let _ = unsafe { (self.api.destroy)(self.handle) };
                self.handle = ptr::null_mut();
            }
        }
    }

    impl CublasLinalg {
        fn init() -> Result<Self> {
            let api = CublasApi::load()?;
            let ctx = CudaContext::new(0).context("opening CUDA device 0 for cuBLAS linalg")?;
            ctx.bind_to_thread()?;
            let stream = ctx.new_stream()?;
            let mut handle: CublasHandle = ptr::null_mut();
            // SAFETY: valid pointer to receive handle on active CUDA context.
            check_cublas(unsafe { (api.create)(&raw mut handle) }, "cublasCreate_v2")?;
            // SAFETY: valid handle and live stream pointer.
            check_cublas(
                unsafe { (api.set_stream)(handle, stream.cu_stream().cast::<c_void>()) },
                "cublasSetStream_v2",
            )?;
            // Enable TF32 Tensor Cores for FP32 GEMM/TRSM/SYRK (FP64 calls are unaffected).
            // SAFETY: valid handle and cublasMath_t constant.
            let _ = unsafe { (api.set_math_mode)(handle, CUBLAS_TF32_TENSOR_OP_MATH) };
            let h256 = build_h256_matrix_f64();
            let d_h256_f64 = stream.clone_htod(&h256)?;
            stream.synchronize()?;
            Ok(Self {
                ctx,
                stream,
                api,
                handle,
                d_h256_f64,
            })
        }

        fn bind(&self) -> Result<()> {
            self.ctx
                .bind_to_thread()
                .context("binding CUDA context for cuBLAS linalg")
        }

        /// Copies a strided `jb x jb` submatrix at row-major `(k, k)` of `d_a` (`ld = dim`)
        /// from device to contiguous host `panel` (`jb * jb`).
        fn dtoh_panel<T>(
            &self,
            d_a_base: u64,
            dim: usize,
            k: usize,
            jb: usize,
            panel: &mut [T],
        ) -> Result<()> {
            let elem_bytes = size_of::<T>();
            let offset_bytes = (k * dim + k) * elem_bytes;
            let copy = sys::CUDA_MEMCPY2D_st {
                srcXInBytes: 0,
                srcY: 0,
                srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                srcHost: ptr::null(),
                srcDevice: d_a_base + offset_bytes as u64,
                srcArray: ptr::null_mut(),
                srcPitch: dim * elem_bytes,
                dstXInBytes: 0,
                dstY: 0,
                dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                dstHost: panel.as_mut_ptr().cast::<c_void>(),
                dstDevice: 0,
                dstArray: ptr::null_mut(),
                dstPitch: jb * elem_bytes,
                WidthInBytes: jb * elem_bytes,
                Height: jb,
            };
            // SAFETY: `d_a_base` covers `dim * dim` elements and `panel` covers `jb * jb`.
            unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, self.stream.cu_stream()) }
                .result()
                .map_err(|e| anyhow!("cuMemcpy2DAsync_v2(DtoH panel k={k}, jb={jb}): {e}"))?;
            self.stream.synchronize()?;
            Ok(())
        }

        /// Copies contiguous host `panel` (`jb * jb`) into row-major `(k, k)` of `d_a` (`ld = dim`).
        fn htod_panel<T>(
            &self,
            d_a_base: u64,
            dim: usize,
            k: usize,
            jb: usize,
            panel: &[T],
        ) -> Result<()> {
            let elem_bytes = size_of::<T>();
            let offset_bytes = (k * dim + k) * elem_bytes;
            let copy = sys::CUDA_MEMCPY2D_st {
                srcXInBytes: 0,
                srcY: 0,
                srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                srcHost: panel.as_ptr().cast::<c_void>(),
                srcDevice: 0,
                srcArray: ptr::null_mut(),
                srcPitch: jb * elem_bytes,
                dstXInBytes: 0,
                dstY: 0,
                dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                dstHost: ptr::null_mut(),
                dstDevice: d_a_base + offset_bytes as u64,
                dstArray: ptr::null_mut(),
                dstPitch: dim * elem_bytes,
                WidthInBytes: jb * elem_bytes,
                Height: jb,
            };
            // SAFETY: `d_a_base` covers `dim * dim` elements and `panel` covers `jb * jb`.
            unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, self.stream.cu_stream()) }
                .result()
                .map_err(|e| anyhow!("cuMemcpy2DAsync_v2(HtoD panel k={k}, jb={jb}): {e}"))?;
            Ok(())
        }

        /// In-place GPU blocked Cholesky on row-major `[dim, dim]` `d_a` (`f64`), adding `diag_add`
        /// to every diagonal entry during the `NB = 64` CPU panel factorization (avoiding any
        /// custom diagonal-add kernel!). On return, the row-major lower triangle (= col-major upper
        /// triangle) of `d_a` holds the exact lower-triangular factor `L` (`A + diag_add*I = L L^T`).
        fn blocked_cholesky_on_device_f64(
            &self,
            d_a: &mut CudaSlice<f64>,
            dim: usize,
            diag_add: f64,
        ) -> Result<()> {
            ensure!(d_a.len() >= dim * dim);
            if dim == 0 {
                return Ok(());
            }
            let dim_i = i32::try_from(dim)?;
            let one = 1.0_f64;
            let neg_one = -1.0_f64;
            let mut panel = vec![0.0_f64; CHOLESKY_PANEL_NB * CHOLESKY_PANEL_NB];
            let (base_u64, _guard) = d_a.device_ptr_mut(&self.stream);
            let base_ptr = base_u64 as *mut f64;

            let mut k = 0usize;
            while k < dim {
                let jb = CHOLESKY_PANEL_NB.min(dim - k);
                let p_slice = &mut panel[..jb * jb];
                self.dtoh_panel(base_u64, dim, k, jb, p_slice)?;
                cholesky_panel_lower_f64(p_slice, jb, diag_add);
                self.htod_panel(base_u64, dim, k, jb, p_slice)?;

                let rem = dim - (k + jb);
                if rem > 0 {
                    let jb_i = i32::try_from(jb)?;
                    let rem_i = i32::try_from(rem)?;
                    // SAFETY: offsets stay within `dim * dim` device allocation.
                    unsafe {
                        let a11 = base_ptr.add(k * dim + k);
                        let a21 = base_ptr.add((k + jb) * dim + k);
                        let a22 = base_ptr.add((k + jb) * dim + (k + jb));
                        // Row-major `L21 L11^T = A21` <=> Col-major `U11^T U12 = A21^T`
                        check_cublas(
                            (self.api.dtrsm)(
                                self.handle,
                                CUBLAS_SIDE_LEFT,
                                CUBLAS_FILL_MODE_UPPER,
                                CUBLAS_OP_T,
                                CUBLAS_DIAG_NON_UNIT,
                                jb_i,
                                rem_i,
                                &raw const one,
                                a11,
                                dim_i,
                                a21,
                                dim_i,
                            ),
                            "cublasDtrsm_v2(chol panel)",
                        )?;
                        // Row-major lower `A22 -= L21 L21^T` <=> Col-major upper `A22 -= U12^T U12`
                        check_cublas(
                            (self.api.dsyrk)(
                                self.handle,
                                CUBLAS_FILL_MODE_UPPER,
                                CUBLAS_OP_T,
                                rem_i,
                                jb_i,
                                &raw const neg_one,
                                a21,
                                dim_i,
                                &raw const one,
                                a22,
                                dim_i,
                            ),
                            "cublasDsyrk_v2(chol trailing)",
                        )?;
                    }
                }
                k += jb;
            }
            Ok(())
        }

        /// In-place GPU blocked Cholesky on row-major `[dim, dim]` `d_a` (`f32`).
        fn blocked_cholesky_on_device_f32(
            &self,
            d_a: &mut CudaSlice<f32>,
            dim: usize,
            diag_add: f32,
        ) -> Result<()> {
            ensure!(d_a.len() >= dim * dim);
            if dim == 0 {
                return Ok(());
            }
            let dim_i = i32::try_from(dim)?;
            let one = 1.0_f32;
            let neg_one = -1.0_f32;
            let mut panel = vec![0.0_f32; CHOLESKY_PANEL_NB * CHOLESKY_PANEL_NB];
            let (base_u64, _guard) = d_a.device_ptr_mut(&self.stream);
            let base_ptr = base_u64 as *mut f32;

            let mut k = 0usize;
            while k < dim {
                let jb = CHOLESKY_PANEL_NB.min(dim - k);
                let p_slice = &mut panel[..jb * jb];
                self.dtoh_panel(base_u64, dim, k, jb, p_slice)?;
                cholesky_panel_lower_f32(p_slice, jb, diag_add);
                self.htod_panel(base_u64, dim, k, jb, p_slice)?;

                let rem = dim - (k + jb);
                if rem > 0 {
                    let jb_i = i32::try_from(jb)?;
                    let rem_i = i32::try_from(rem)?;
                    // SAFETY: offsets stay within `dim * dim` device allocation.
                    unsafe {
                        let a11 = base_ptr.add(k * dim + k);
                        let a21 = base_ptr.add((k + jb) * dim + k);
                        let a22 = base_ptr.add((k + jb) * dim + (k + jb));
                        check_cublas(
                            (self.api.strsm)(
                                self.handle,
                                CUBLAS_SIDE_LEFT,
                                CUBLAS_FILL_MODE_UPPER,
                                CUBLAS_OP_T,
                                CUBLAS_DIAG_NON_UNIT,
                                jb_i,
                                rem_i,
                                &raw const one,
                                a11,
                                dim_i,
                                a21,
                                dim_i,
                            ),
                            "cublasStrsm_v2(chol panel)",
                        )?;
                        check_cublas(
                            (self.api.ssyrk)(
                                self.handle,
                                CUBLAS_FILL_MODE_UPPER,
                                CUBLAS_OP_T,
                                rem_i,
                                jb_i,
                                &raw const neg_one,
                                a21,
                                dim_i,
                                &raw const one,
                                a22,
                                dim_i,
                            ),
                            "cublasSsyrk_v2(chol trailing)",
                        )?;
                    }
                }
                k += jb;
            }
            Ok(())
        }

        /// On-device 2D Block-256 FWHT: `d_out = alpha * (I_b ⊗ H_256) d_in (I_b ⊗ H_256)`
        /// (`[dim, dim]` row-major `f64`), using `d_tmp` as `[dim, dim]` scratch.
        fn fwht_2d_block256_on_device_f64(
            &self,
            d_in: &CudaSlice<f64>,
            d_tmp: &mut CudaSlice<f64>,
            d_out: &mut CudaSlice<f64>,
            dim: usize,
            alpha: f64,
        ) -> Result<()> {
            ensure!(dim.is_multiple_of(256));
            ensure!(
                d_in.len() >= dim * dim && d_tmp.len() >= dim * dim && d_out.len() >= dim * dim
            );
            let n_chunks = dim / 256;
            let one = 1.0_f64;
            let zero = 0.0_f64;

            let (h256_ptr, _gh) = self.d_h256_f64.device_ptr(&self.stream);
            let (in_ptr, _gi) = d_in.device_ptr(&self.stream);
            let (tmp_ptr, _gt) = d_tmp.device_ptr_mut(&self.stream);
            let (out_ptr, _go) = d_out.device_ptr_mut(&self.stream);

            // Step 1 (row-wise block-256 FWHT): treat `d_in` as `[dim * n_chunks, 256]` row-major.
            // Col-major `[256, dim * n_chunks]`: `tmp_cm = H_256 @ in_cm`.
            let total_rows_256 = i32::try_from(dim * n_chunks)?;
            // SAFETY: valid device pointers and dimensions.
            check_cublas(
                unsafe {
                    (self.api.dgemm)(
                        self.handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        256,
                        total_rows_256,
                        256,
                        &raw const one,
                        h256_ptr as *const f64,
                        256,
                        in_ptr as *const f64,
                        256,
                        &raw const zero,
                        tmp_ptr as *mut f64,
                        256,
                    )
                },
                "cublasDgemm_v2(fwht row)",
            )?;

            // Step 2 (col-wise block-256 FWHT): `n_chunks` batches of `[256, dim]` row-major
            // (= `[dim, 256]` col-major): `out_ch_cm = alpha * tmp_ch_cm @ H_256`.
            let dim_i = i32::try_from(dim)?;
            let batch_i = i32::try_from(n_chunks)?;
            let stride_ac = i64::try_from(256 * dim)?;
            // SAFETY: valid device pointers, strides, and batch count.
            check_cublas(
                unsafe {
                    (self.api.dgemm_strided_batched)(
                        self.handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        dim_i,
                        256,
                        256,
                        &raw const alpha,
                        tmp_ptr as *const f64,
                        dim_i,
                        stride_ac,
                        h256_ptr as *const f64,
                        256,
                        0,
                        &raw const zero,
                        out_ptr as *mut f64,
                        dim_i,
                        stride_ac,
                        batch_i,
                    )
                },
                "cublasDgemmStridedBatched(fwht col)",
            )?;
            Ok(())
        }

        /// On-device `H = (1 / seq_len) X^T X` (`[dim, dim]` symmetric `f64`).
        fn collect_h_on_device_f64(
            &self,
            d_x: &CudaSlice<f64>,
            d_h: &mut CudaSlice<f64>,
            seq_len: usize,
            dim: usize,
        ) -> Result<()> {
            let dim_i = i32::try_from(dim)?;
            let seq_i = i32::try_from(seq_len)?;
            let alpha = 1.0_f64 / (seq_len as f64);
            let zero = 0.0_f64;
            let (x_ptr, _gx) = d_x.device_ptr(&self.stream);
            let (h_ptr, _gh) = d_h.device_ptr_mut(&self.stream);
            // X row-major [seq, dim] <=> X_cm = X^T [dim, seq].
            // H = alpha * X_cm * X_cm^T (symmetric => H_cm == H_rm).
            // SAFETY: valid device pointers and dimensions.
            check_cublas(
                unsafe {
                    (self.api.dgemm)(
                        self.handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        dim_i,
                        dim_i,
                        seq_i,
                        &raw const alpha,
                        x_ptr as *const f64,
                        dim_i,
                        x_ptr as *const f64,
                        dim_i,
                        &raw const zero,
                        h_ptr as *mut f64,
                        dim_i,
                    )
                },
                "cublasDgemm_v2(H_ffn)",
            )
        }

        pub(super) fn collect_h_ffn_f64(
            &self,
            x_ffn: &[f32],
            seq_len: usize,
            dim: usize,
        ) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(x_ffn.len() == seq_len * dim);
            if seq_len == 0 || dim == 0 {
                let mut h = vec![0.0_f64; dim * dim];
                for i in 0..dim {
                    h[i * dim + i] = 1.0;
                }
                return Ok(h);
            }
            let x_f64: Vec<f64> = x_ffn.iter().map(|&v| f64::from(v)).collect();
            let d_x = self.stream.clone_htod(&x_f64)?;
            let mut d_h = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.collect_h_on_device_f64(&d_x, &mut d_h, seq_len, dim)?;
            let h = self.stream.clone_dtoh(&d_h)?;
            Ok(h)
        }

        pub(super) fn collect_cross_cov_f64(
            &self,
            a: &[f32],
            b: &[f32],
            seq_len: usize,
            dim: usize,
        ) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(a.len() == seq_len * dim && b.len() == seq_len * dim);
            if seq_len == 0 || dim == 0 {
                return Ok(vec![0.0_f64; dim * dim]);
            }
            let a_f64: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
            let b_f64: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
            let d_a = self.stream.clone_htod(&a_f64)?;
            let d_b = self.stream.clone_htod(&b_f64)?;
            let mut d_c = self.stream.alloc_zeros::<f64>(dim * dim)?;
            let dim_i = i32::try_from(dim)?;
            let seq_i = i32::try_from(seq_len)?;
            let alpha = 1.0_f64 / (seq_len as f64);
            let zero = 0.0_f64;
            {
                let (a_ptr, _ga) = d_a.device_ptr(&self.stream);
                let (b_ptr, _gb) = d_b.device_ptr(&self.stream);
                let (c_ptr, _gc) = d_c.device_ptr_mut(&self.stream);
                // Row-major C = alpha * A^T B <=> Col-major C_cm = alpha * B^T A = alpha * B_cm * A_cm^T.
                // SAFETY: valid device pointers and dimensions.
                check_cublas(
                    unsafe {
                        (self.api.dgemm)(
                            self.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            dim_i,
                            dim_i,
                            seq_i,
                            &raw const alpha,
                            b_ptr as *const f64,
                            dim_i,
                            a_ptr as *const f64,
                            dim_i,
                            &raw const zero,
                            c_ptr as *mut f64,
                            dim_i,
                        )
                    },
                    "cublasDgemm_v2(C_qd)",
                )?;
            }
            let c = self.stream.clone_dtoh(&d_c)?;
            Ok(c)
        }

        pub(super) fn fwht_2d_block256_f64(&self, h: &[f64], dim: usize) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(h.len() == dim * dim && dim.is_multiple_of(256));
            if dim == 0 {
                return Ok(Vec::new());
            }
            let d_in = self.stream.clone_htod(h)?;
            let mut d_tmp = self.stream.alloc_zeros::<f64>(dim * dim)?;
            let mut d_out = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.fwht_2d_block256_on_device_f64(&d_in, &mut d_tmp, &mut d_out, dim, 1.0)?;
            let out = self.stream.clone_dtoh(&d_out)?;
            drop(d_out);
            drop(d_tmp);
            drop(d_in);
            self.stream.synchronize()?;
            Ok(out)
        }

        pub(super) fn fwht_2d_blocks_256_f64(&self, blocks: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
            self.bind()?;
            if blocks.is_empty() {
                return Ok(Vec::new());
            }
            let n_blocks = blocks.len();
            let blk_elems = 256 * 256;
            let mut flat = Vec::with_capacity(n_blocks * blk_elems);
            for b in blocks {
                ensure!(b.len() == blk_elems);
                flat.extend_from_slice(b);
            }
            let d_in = self.stream.clone_htod(&flat)?;
            let mut d_tmp = self.stream.alloc_zeros::<f64>(n_blocks * blk_elems)?;
            let mut d_out = self.stream.alloc_zeros::<f64>(n_blocks * blk_elems)?;
            let one = 1.0_f64;
            let zero = 0.0_f64;
            {
                let (h256_ptr, _gh) = self.d_h256_f64.device_ptr(&self.stream);
                let (in_ptr, _gi) = d_in.device_ptr(&self.stream);
                let (tmp_ptr, _gt) = d_tmp.device_ptr_mut(&self.stream);
                let (out_ptr, _go) = d_out.device_ptr_mut(&self.stream);

                let total_rows = i32::try_from(n_blocks * 256)?;
                // SAFETY: valid device buffers and dimensions.
                check_cublas(
                    unsafe {
                        (self.api.dgemm)(
                            self.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            256,
                            total_rows,
                            256,
                            &raw const one,
                            h256_ptr as *const f64,
                            256,
                            in_ptr as *const f64,
                            256,
                            &raw const zero,
                            tmp_ptr as *mut f64,
                            256,
                        )
                    },
                    "cublasDgemm_v2(batched 256x256 fwht row)",
                )?;

                let batch_i = i32::try_from(n_blocks)?;
                let stride = i64::try_from(blk_elems)?;
                // SAFETY: valid device buffers, strides, and batch count.
                check_cublas(
                    unsafe {
                        (self.api.dgemm_strided_batched)(
                            self.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            256,
                            256,
                            256,
                            &raw const one,
                            tmp_ptr as *const f64,
                            256,
                            stride,
                            h256_ptr as *const f64,
                            256,
                            0,
                            &raw const zero,
                            out_ptr as *mut f64,
                            256,
                            stride,
                            batch_i,
                        )
                    },
                    "cublasDgemmStridedBatched(batched 256x256 fwht col)",
                )?;
            }
            let flat_out = self.stream.clone_dtoh(&d_out)?;
            Ok(flat_out
                .chunks_exact(blk_elems)
                .map(<[f64]>::to_vec)
                .collect())
        }

        pub(super) fn blocked_cholesky_f64(&self, a: &mut [f64], dim: usize) -> Result<()> {
            self.bind()?;
            ensure!(a.len() == dim * dim);
            let mut d_a = self.stream.clone_htod(a)?;
            self.blocked_cholesky_on_device_f64(&mut d_a, dim, 0.0)?;
            self.stream.memcpy_dtoh(&d_a, a)?;
            for i in 0..dim {
                a[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
            }
            Ok(())
        }

        pub(super) fn blocked_cholesky_f32(&self, a: &mut [f32], dim: usize) -> Result<()> {
            self.bind()?;
            ensure!(a.len() == dim * dim);
            let mut d_a = self.stream.clone_htod(a)?;
            self.blocked_cholesky_on_device_f32(&mut d_a, dim, 0.0)?;
            self.stream.memcpy_dtoh(&d_a, a)?;
            for i in 0..dim {
                a[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
            }
            Ok(())
        }

        /// Solves `L L^T X = RHS` for `[dim, dim]` row-major `f64` matrices where `l_lower` is
        /// lower-triangular (`U_cm = L^T`).
        pub(super) fn ridge_solve_f64(
            &self,
            l_lower: &[f64],
            rhs: &[f64],
            dim: usize,
        ) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(l_lower.len() == dim * dim && rhs.len() == dim * dim);
            if dim == 0 {
                return Ok(Vec::new());
            }
            // Transpose RHS on host into col-major `B_cm = RHS` so `SIDE_LEFT` solves `L L^T X = RHS`,
            // then transpose back (or solve `X^T L L^T = RHS^T` via `SIDE_RIGHT` with zero transpose!).
            // Using `SIDE_RIGHT`: in col-major, `d_b` holds `RHS^T`.
            // 1) `Y^T U_cm = RHS^T` (`SIDE_RIGHT`, `UPLO_UPPER`, `OP_N`) => `Y^T = (L^{-1} RHS)^T`
            // 2) `X^T U_cm^T = Y^T` (`SIDE_RIGHT`, `UPLO_UPPER`, `OP_T`) => `X^T` in col-major = `X` in row-major!
            let d_l = self.stream.clone_htod(l_lower)?;
            let mut d_b = self.stream.clone_htod(rhs)?;
            let dim_i = i32::try_from(dim)?;
            let one = 1.0_f64;
            {
                let (l_ptr, _gl) = d_l.device_ptr(&self.stream);
                let (b_ptr, _gb) = d_b.device_ptr_mut(&self.stream);
                // SAFETY: valid device buffers and dimensions; `CUBLAS_SIDE_RIGHT = 1`.
                unsafe {
                    check_cublas(
                        (self.api.dtrsm)(
                            self.handle,
                            1, // CUBLAS_SIDE_RIGHT
                            CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_OP_N,
                            CUBLAS_DIAG_NON_UNIT,
                            dim_i,
                            dim_i,
                            &raw const one,
                            l_ptr as *const f64,
                            dim_i,
                            b_ptr as *mut f64,
                            dim_i,
                        ),
                        "cublasDtrsm_v2(ridge forward)",
                    )?;
                    check_cublas(
                        (self.api.dtrsm)(
                            self.handle,
                            1, // CUBLAS_SIDE_RIGHT
                            CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_OP_T,
                            CUBLAS_DIAG_NON_UNIT,
                            dim_i,
                            dim_i,
                            &raw const one,
                            l_ptr as *const f64,
                            dim_i,
                            b_ptr as *mut f64,
                            dim_i,
                        ),
                        "cublasDtrsm_v2(ridge backward)",
                    )?;
                }
            }
            let x = self.stream.clone_dtoh(&d_b)?;
            Ok(x)
        }

        /// Fused on-GPU pipeline: `h_orig -> 2D Block-256 FWHT -> +diag_add*I -> Blocked Cholesky -> L`.
        pub(super) fn build_full_dim_cholesky_from_h_f64(
            &self,
            h_orig: &[f64],
            dim: usize,
            damp: f32,
        ) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(h_orig.len() == dim * dim && dim.is_multiple_of(256));
            let mut trace = 0.0_f64;
            for r in 0..dim {
                trace += h_orig[r * dim + r];
            }
            let diag_add = f64::from(damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

            let d_in = self.stream.clone_htod(h_orig)?;
            let mut d_tmp = self.stream.alloc_zeros::<f64>(dim * dim)?;
            let mut d_l = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.fwht_2d_block256_on_device_f64(&d_in, &mut d_tmp, &mut d_l, dim, 1.0)?;
            drop(d_in);
            drop(d_tmp);
            self.blocked_cholesky_on_device_f64(&mut d_l, dim, diag_add)?;
            let mut l_mat = self.stream.clone_dtoh(&d_l)?;
            for i in 0..dim {
                l_mat[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
            }
            Ok(l_mat)
        }

        /// Fused on-GPU pipeline: `x_ffn -> H_ffn = (1/N) X^T X -> 2D FWHT -> +diag_add*I -> Blocked Cholesky -> L`.
        pub(super) fn build_full_dim_cholesky_from_x_f32(
            &self,
            x_ffn: &[f32],
            seq_len: usize,
            dim: usize,
            damp: f32,
        ) -> Result<Vec<f64>> {
            self.bind()?;
            ensure!(x_ffn.len() == seq_len * dim && dim.is_multiple_of(256));
            if seq_len == 0 {
                let mut l_mat = vec![0.0_f64; dim * dim];
                let d = (1.0 + f64::from(damp.max(1e-6))).sqrt();
                for i in 0..dim {
                    l_mat[i * dim + i] = d;
                }
                return Ok(l_mat);
            }
            let mut sum_sq = 0.0_f64;
            let x_f64: Vec<f64> = x_ffn
                .iter()
                .map(|&v| {
                    let vf = f64::from(v);
                    sum_sq += vf * vf;
                    vf
                })
                .collect();
            let trace = sum_sq / (seq_len as f64);
            let diag_add = f64::from(damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

            let d_x = self.stream.clone_htod(&x_f64)?;
            let mut d_h = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.collect_h_on_device_f64(&d_x, &mut d_h, seq_len, dim)?;
            drop(d_x);
            let mut d_tmp = self.stream.alloc_zeros::<f64>(dim * dim)?;
            let mut d_l = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.fwht_2d_block256_on_device_f64(&d_h, &mut d_tmp, &mut d_l, dim, 1.0)?;
            drop(d_h);
            drop(d_tmp);
            self.blocked_cholesky_on_device_f64(&mut d_l, dim, diag_add)?;
            let mut l_mat = self.stream.clone_dtoh(&d_l)?;
            for i in 0..dim {
                l_mat[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
            }
            Ok(l_mat)
        }

        /// Fused on-GPU Cross-Layer Ridge Drift Compensation:
        /// computes `T_rot = I + alpha * H_256 M_delta^T H_256` (`[dim, dim]` row-major `f32`)
        /// where `(H_qq + comp_damp * mean(diag(H_qq)) * I) M_delta = -C_qd`.
        #[expect(
            clippy::too_many_arguments,
            clippy::too_many_lines,
            reason = "fused GPU cross-layer ridge compensation matching compute_full_dim_comp_rot_from_hqq_f32"
        )]
        pub(super) fn compute_full_dim_comp_rot_f32(
            &self,
            h_qq_opt: Option<&[f64]>,
            x_q: &[f32],
            x_ref: &[f32],
            seq_len: usize,
            dim: usize,
            alpha: f32,
            comp_damp: f32,
        ) -> Result<Option<Vec<f32>>> {
            self.bind()?;
            ensure!(x_q.len() == seq_len * dim && x_ref.len() == seq_len * dim);
            ensure!(dim.is_multiple_of(256));
            if seq_len == 0 || dim == 0 || alpha <= 0.0 {
                return Ok(None);
            }

            let mut dx_f64 = Vec::with_capacity(seq_len * dim);
            let mut xq_f64 = Vec::with_capacity(seq_len * dim);
            let mut dx_norm2 = 0.0_f64;
            let mut xref_norm2 = 0.0_f64;
            let mut xq_norm2 = 0.0_f64;
            for (&xq, &xr) in x_q.iter().zip(x_ref) {
                let xf = f64::from(xq);
                let rf = f64::from(xr);
                let df = xf - rf;
                xq_f64.push(xf);
                dx_f64.push(df);
                dx_norm2 += df * df;
                xref_norm2 += rf * rf;
                xq_norm2 += xf * xf;
            }
            if xref_norm2 <= 0.0 || dx_norm2 <= 1e-12 * xref_norm2 {
                return Ok(None);
            }

            let dim_i = i32::try_from(dim)?;
            let seq_i = i32::try_from(seq_len)?;
            let inv_n = 1.0_f64 / (seq_len as f64);
            let zero = 0.0_f64;
            let one = 1.0_f64;
            let neg_one = -1.0_f64;

            let d_xq = self.stream.clone_htod(&xq_f64)?;
            let d_dx = self.stream.clone_htod(&dx_f64)?;

            // Build `d_l = H_qq` (either uploaded from caller or computed on GPU).
            let (mut d_l, trace) = if let Some(h_qq) = h_qq_opt {
                ensure!(h_qq.len() == dim * dim);
                let mut tr = 0.0_f64;
                for r in 0..dim {
                    tr += h_qq[r * dim + r];
                }
                (self.stream.clone_htod(h_qq)?, tr)
            } else {
                let mut d_h = self.stream.alloc_zeros::<f64>(dim * dim)?;
                self.collect_h_on_device_f64(&d_xq, &mut d_h, seq_len, dim)?;
                (d_h, xq_norm2 * inv_n)
            };
            let diag_add = f64::from(comp_damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

            // Compute col-major `B_cm = C_qd = (1/N) X_q^T dX = (1/N) X_q_cm * dX_cm^T` into `d_c`.
            let mut d_c = self.stream.alloc_zeros::<f64>(dim * dim)?;
            {
                let (xq_ptr, _gx) = d_xq.device_ptr(&self.stream);
                let (dx_ptr, _gd) = d_dx.device_ptr(&self.stream);
                let (c_ptr, _gc) = d_c.device_ptr_mut(&self.stream);
                // SAFETY: valid device pointers and dimensions.
                check_cublas(
                    unsafe {
                        (self.api.dgemm)(
                            self.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            dim_i,
                            dim_i,
                            seq_i,
                            &raw const inv_n,
                            xq_ptr as *const f64,
                            dim_i,
                            dx_ptr as *const f64,
                            dim_i,
                            &raw const zero,
                            c_ptr as *mut f64,
                            dim_i,
                        )
                    },
                    "cublasDgemm_v2(C_qd_cm)",
                )?;
            }
            drop(d_xq);
            drop(d_dx);

            // Factor `H_qq + diag_add * I = L L^T` in-place on `d_l` (col-major `U_cm = L^T`).
            self.blocked_cholesky_on_device_f64(&mut d_l, dim, diag_add)?;

            // Solve `L L^T M_delta = -C_qd` in col-major directly in-place on `d_c`:
            // 1) `U_cm^T Y = -C_qd` (`SIDE_LEFT`, `UPLO_UPPER`, `OP_T`, `alpha = -1.0`)
            // 2) `U_cm M_delta = Y` (`SIDE_LEFT`, `UPLO_UPPER`, `OP_N`, `alpha = +1.0`)
            // On exit, `d_c` in col-major is `M_delta`, so in row-major `d_c` IS `M_delta^T`!
            {
                let (l_ptr, _gl) = d_l.device_ptr(&self.stream);
                let (c_ptr, _gc) = d_c.device_ptr_mut(&self.stream);
                // SAFETY: valid device buffers and dimensions.
                unsafe {
                    check_cublas(
                        (self.api.dtrsm)(
                            self.handle,
                            CUBLAS_SIDE_LEFT,
                            CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_OP_T,
                            CUBLAS_DIAG_NON_UNIT,
                            dim_i,
                            dim_i,
                            &raw const neg_one,
                            l_ptr as *const f64,
                            dim_i,
                            c_ptr as *mut f64,
                            dim_i,
                        ),
                        "cublasDtrsm_v2(comp forward)",
                    )?;
                    check_cublas(
                        (self.api.dtrsm)(
                            self.handle,
                            CUBLAS_SIDE_LEFT,
                            CUBLAS_FILL_MODE_UPPER,
                            CUBLAS_OP_N,
                            CUBLAS_DIAG_NON_UNIT,
                            dim_i,
                            dim_i,
                            &raw const one,
                            l_ptr as *const f64,
                            dim_i,
                            c_ptr as *mut f64,
                            dim_i,
                        ),
                        "cublasDtrsm_v2(comp backward)",
                    )?;
                }
            }

            // Reuse `d_l` as scratch `d_tmp` and allocate `d_out` for
            // `alpha * H_256 M_delta^T H_256`. Since `H_256 I H_256 = I`, adding `+ 1.0` to the
            // diagonal after D2H yields exact `T_rot = H_256 (I + alpha * M_delta^T) H_256`!
            let mut d_out = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.fwht_2d_block256_on_device_f64(&d_c, &mut d_l, &mut d_out, dim, f64::from(alpha))?;
            drop(d_c);
            drop(d_l);

            let mut t_rot_f64 = self.stream.clone_dtoh(&d_out)?;
            for i in 0..dim {
                t_rot_f64[i * dim + i] += 1.0;
            }
            let t_rot: Vec<f32> = t_rot_f64.into_iter().map(|v| v as f32).collect();
            Ok(Some(t_rot))
        }

        /// Row-major FP32/TF32 matrix multiply `C[rows, cols] = lhs[rows, inner] @ rhs[inner, cols]` via `cublasSgemm_v2`.
        pub(super) fn matmul_f32(
            &self,
            lhs: &[f32],
            rhs: &[f32],
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> Result<Vec<f32>> {
            self.bind()?;
            ensure!(lhs.len() == rows * inner && rhs.len() == inner * cols);
            if rows == 0 || inner == 0 || cols == 0 {
                return Ok(vec![0.0_f32; rows * cols]);
            }
            let d_lhs = self.stream.clone_htod(lhs)?;
            let d_rhs = self.stream.clone_htod(rhs)?;
            let mut d_out = self.stream.alloc_zeros::<f32>(rows * cols)?;
            let m_i = i32::try_from(rows)?;
            let k_i = i32::try_from(inner)?;
            let n_i = i32::try_from(cols)?;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            {
                let (a_ptr, _ga) = d_lhs.device_ptr(&self.stream);
                let (b_ptr, _gb) = d_rhs.device_ptr(&self.stream);
                let (c_ptr, _gc) = d_out.device_ptr_mut(&self.stream);
                // Row-major C[m,n] = A[m,k] @ B[k,n] <=> Col-major C_cm[n,m] = B_cm[n,k] @ A_cm[k,m].
                // SAFETY: valid device pointers and dimensions.
                check_cublas(
                    unsafe {
                        (self.api.sgemm)(
                            self.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            n_i,
                            m_i,
                            k_i,
                            &raw const one,
                            b_ptr as *const f32,
                            n_i,
                            a_ptr as *const f32,
                            k_i,
                            &raw const zero,
                            c_ptr as *mut f32,
                            n_i,
                        )
                    },
                    "cublasSgemm_v2(matmul_f32)",
                )?;
            }
            let out = self.stream.clone_dtoh(&d_out)?;
            drop(d_out);
            drop(d_rhs);
            drop(d_lhs);
            self.stream.synchronize()?;
            Ok(out)
        }

        /// Row-major FP32/TF32 matrix multiply `C[rows, cols] = lhs[rows, inner] @ rhs[cols, inner]^T`
        /// via `cublasSgemm_v2` (zero transpose copy for weight-shaped row-major `rhs[cols, inner]`).
        pub(super) fn matmul_nt_f32(
            &self,
            lhs: &[f32],
            rhs: &[f32],
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> Result<Vec<f32>> {
            self.bind()?;
            ensure!(lhs.len() == rows * inner && rhs.len() == cols * inner);
            if rows == 0 || inner == 0 || cols == 0 {
                return Ok(vec![0.0_f32; rows * cols]);
            }
            let d_lhs = self.stream.clone_htod(lhs)?;
            let d_rhs = self.stream.clone_htod(rhs)?;
            let mut d_out = self.stream.alloc_zeros::<f32>(rows * cols)?;
            let m_i = i32::try_from(rows)?;
            let k_i = i32::try_from(inner)?;
            let n_i = i32::try_from(cols)?;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            {
                let (a_ptr, _ga) = d_lhs.device_ptr(&self.stream);
                let (b_ptr, _gb) = d_rhs.device_ptr(&self.stream);
                let (c_ptr, _gc) = d_out.device_ptr_mut(&self.stream);
                // Row-major C[m,n] = A[m,k] @ B[n,k]^T <=> Col-major C_cm[n,m] = B_cm^T[n,k] @ A_cm[k,m].
                // SAFETY: valid device pointers and dimensions.
                check_cublas(
                    unsafe {
                        (self.api.sgemm)(
                            self.handle,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            n_i,
                            m_i,
                            k_i,
                            &raw const one,
                            b_ptr as *const f32,
                            k_i,
                            a_ptr as *const f32,
                            k_i,
                            &raw const zero,
                            c_ptr as *mut f32,
                            n_i,
                        )
                    },
                    "cublasSgemm_v2(matmul_nt_f32)",
                )?;
            }
            let out = self.stream.clone_dtoh(&d_out)?;
            drop(d_out);
            drop(d_rhs);
            drop(d_lhs);
            self.stream.synchronize()?;
            Ok(out)
        }

        /// Executes `f` with row-major `mat[rows, cols]` (`f32`) resident in VRAM ONCE, reusing
        /// pre-allocated scratch buffers for arbitrarily many `matmul_nt` (`lhs[m, cols] @ mat^T`)
        /// and `matmul_nn` (`lhs[m, rows] @ mat`) calls with zero repeated PCIe uploads or
        /// per-step `cudaMalloc`/`cudaFree`, and synchronizes cleanly before releasing VRAM.
        pub(super) fn with_resident_f32_matrix<R>(
            &self,
            mat: &[f32],
            rows: usize,
            cols: usize,
            max_m: usize,
            f: impl FnOnce(&mut GpuResidentMatrixF32<'_>) -> R,
        ) -> Result<R> {
            self.bind()?;
            ensure!(mat.len() == rows * cols);
            let d_mat = self.stream.clone_htod(mat)?;
            let cap_m = max_m.max(1);
            let d_lhs_trans = self.stream.alloc_zeros::<f32>(cap_m * cols)?;
            let d_out_trans = self.stream.alloc_zeros::<f32>(cap_m * rows)?;
            let d_lhs_plain = self.stream.alloc_zeros::<f32>(cap_m * rows)?;
            let d_out_plain = self.stream.alloc_zeros::<f32>(cap_m * cols)?;
            let mut handle = GpuResidentMatrixF32 {
                ctx: self,
                rows,
                cols,
                cap_m,
                d_mat,
                d_lhs_trans,
                d_out_trans,
                d_lhs_plain,
                d_out_plain,
            };
            let res = f(&mut handle);
            drop(handle);
            self.stream.synchronize()?;
            Ok(res)
        }

        /// GPU batched outer-product accumulation for per-expert Block-256 `H_w2` Hessians via
        /// `cublasDgemmStridedBatched`: for each expert `e` in `non_empty_experts`, computes all
        /// `n_chunks = inter / 256` symmetric `[256, 256]` blocks
        /// `H_sum[e][ch] = sum_{(slot, rw)} (rw * hidden[slot, ch*256..])^T (rw * hidden[slot, ch*256..])`
        /// in exact FP64 with VRAM bounded to `<= 320 MiB` per expert batch.
        #[expect(
            clippy::too_many_lines,
            reason = "VRAM-bounded batched H2D/cublasDgemmStridedBatched/D2H for per-expert Block-256 H_w2"
        )]
        #[expect(
            clippy::type_complexity,
            reason = "returns per-expert (expert_id, token_count, n_chunks x 256x256 f64 blocks)"
        )]
        pub(super) fn accumulate_w2_diag_blocks_f64(
            &self,
            expert_hidden: &[f32],
            inter: usize,
            routed_by_exp: &[Vec<(usize, f32)>],
            non_empty_experts: &[usize],
        ) -> Result<Vec<(usize, usize, Vec<Vec<f64>>)>> {
            self.bind()?;
            ensure!(inter.is_multiple_of(256));
            let n_chunks = inter / 256;
            if non_empty_experts.is_empty() || n_chunks == 0 {
                return Ok(Vec::new());
            }

            // Cap output buffer to <= 256 MiB (`n_chunks * 65536 * 8 B` per expert).
            let out_bytes_per_exp = n_chunks * 256 * 256 * size_of::<f64>();
            let max_exp_per_batch =
                (256usize * 1024 * 1024 / out_bytes_per_exp.max(1)).clamp(1, 64);
            let max_slots_per_batch = (64usize * 1024 * 1024 / (inter * size_of::<f64>())).max(1);

            let mut results = Vec::with_capacity(non_empty_experts.len());
            let mut batch_x_f64 = Vec::<f64>::new();
            let mut batch_meta = Vec::<(usize, usize, usize)>::new(); // (expert_id, nt, x_elem_off)
            let one = 1.0_f64;
            let zero = 0.0_f64;
            let n_chunks_i = i32::try_from(n_chunks)?;
            let stride_c = i64::from(256 * 256);

            let mut idx = 0usize;
            while idx < non_empty_experts.len() {
                batch_x_f64.clear();
                batch_meta.clear();
                let mut slots_in_batch = 0usize;

                while idx < non_empty_experts.len() && batch_meta.len() < max_exp_per_batch {
                    let e = non_empty_experts[idx];
                    let slots = &routed_by_exp[e];
                    let nt = slots.len();
                    if !batch_meta.is_empty() && slots_in_batch + nt > max_slots_per_batch {
                        break;
                    }
                    let x_off = batch_x_f64.len();
                    // Pack expert `e` as `[n_chunks, nt, 256]` row-major f64 (col-major `[256, nt]` per chunk).
                    batch_x_f64.resize(x_off + n_chunks * nt * 256, 0.0_f64);
                    for ch in 0..n_chunks {
                        let ch_base = x_off + ch * nt * 256;
                        let col_off = ch * 256;
                        for (t_i, &(slot, rw)) in slots.iter().enumerate() {
                            let rw64 = f64::from(rw);
                            let src = &expert_hidden
                                [slot * inter + col_off..slot * inter + col_off + 256];
                            let dst =
                                &mut batch_x_f64[ch_base + t_i * 256..ch_base + (t_i + 1) * 256];
                            for (d, &s) in dst.iter_mut().zip(src) {
                                *d = f64::from(s) * rw64;
                            }
                        }
                    }
                    batch_meta.push((e, nt, x_off));
                    slots_in_batch += nt;
                    idx += 1;
                }

                let batch_n = batch_meta.len();
                let d_x = self.stream.clone_htod(&batch_x_f64)?;
                let mut d_h = self
                    .stream
                    .alloc_zeros::<f64>(batch_n * n_chunks * 256 * 256)?;
                {
                    let (x_base, _gx) = d_x.device_ptr(&self.stream);
                    let (h_base, _gh) = d_h.device_ptr_mut(&self.stream);
                    let x_ptr_base = x_base as *const f64;
                    let h_ptr_base = h_base as *mut f64;
                    for (bi, &(_, nt, x_off)) in batch_meta.iter().enumerate() {
                        let nt_i = i32::try_from(nt)?;
                        let stride_a = i64::try_from(nt * 256)?;
                        // SAFETY: offsets stay strictly within `d_x` and `d_h`.
                        unsafe {
                            let xe_ptr = x_ptr_base.add(x_off);
                            let he_ptr = h_ptr_base.add(bi * n_chunks * 256 * 256);
                            // Col-major `C_cm[256, 256] = A_cm[256, nt] @ A_cm^T[nt, 256]`
                            // equals row-major symmetric `X_ch^T X_ch`.
                            check_cublas(
                                (self.api.dgemm_strided_batched)(
                                    self.handle,
                                    CUBLAS_OP_N,
                                    CUBLAS_OP_T,
                                    256,
                                    256,
                                    nt_i,
                                    &raw const one,
                                    xe_ptr,
                                    256,
                                    stride_a,
                                    xe_ptr,
                                    256,
                                    stride_a,
                                    &raw const zero,
                                    he_ptr,
                                    256,
                                    stride_c,
                                    n_chunks_i,
                                ),
                                "cublasDgemmStridedBatched(H_w2)",
                            )?;
                        }
                    }
                }
                let h_host = self.stream.clone_dtoh(&d_h)?;
                drop(d_h);
                drop(d_x);
                self.stream.synchronize()?;

                for (bi, &(e, nt, _)) in batch_meta.iter().enumerate() {
                    let exp_base = bi * n_chunks * 256 * 256;
                    let mut h_sum = Vec::with_capacity(n_chunks);
                    for ch in 0..n_chunks {
                        let c0 = exp_base + ch * 65536;
                        let mut hb = h_host[c0..c0 + 65536].to_vec();
                        // Enforce exact symmetry against minor floating-point asymmetry.
                        for i in 0..256 {
                            for j in 0..i {
                                let v = f64::midpoint(hb[i * 256 + j], hb[j * 256 + i]);
                                hb[i * 256 + j] = v;
                                hb[j * 256 + i] = v;
                            }
                        }
                        h_sum.push(hb);
                    }
                    results.push((e, nt, h_sum));
                }
            }
            Ok(results)
        }
    }

    pub(super) struct GpuResidentMatrixF32<'a> {
        ctx: &'a CublasLinalg,
        rows: usize,
        cols: usize,
        cap_m: usize,
        d_mat: CudaSlice<f32>,
        d_lhs_trans: CudaSlice<f32>,
        d_out_trans: CudaSlice<f32>,
        d_lhs_plain: CudaSlice<f32>,
        d_out_plain: CudaSlice<f32>,
    }

    impl GpuResidentMatrixF32<'_> {
        /// Computes `out[m, rows] = lhs[m, cols] @ d_mat[rows, cols]^T` using the resident VRAM
        /// matrix (zero weight upload, zero per-step allocation).
        pub(super) fn matmul_nt_into(
            &mut self,
            lhs: &[f32],
            m: usize,
            out: &mut [f32],
        ) -> Result<()> {
            ensure!(
                lhs.len() == m * self.cols && out.len() == m * self.rows && m <= self.cap_m,
                "GpuResidentMatrixF32::matmul_nt_into shape mismatch"
            );
            if m == 0 || self.rows == 0 || self.cols == 0 {
                out.fill(0.0);
                return Ok(());
            }
            let stream = &self.ctx.stream;
            let a_len = m * self.cols;
            let c_len = m * self.rows;
            stream.memcpy_htod(lhs, &mut self.d_lhs_trans.slice_mut(0..a_len))?;
            let m_i = i32::try_from(m)?;
            let k_i = i32::try_from(self.cols)?;
            let n_i = i32::try_from(self.rows)?;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            {
                let (a_ptr, _ga) = self.d_lhs_trans.device_ptr(stream);
                let (b_ptr, _gb) = self.d_mat.device_ptr(stream);
                let (c_ptr, _gc) = self.d_out_trans.device_ptr_mut(stream);
                // Row-major C[m, rows] = A[m, cols] @ B[rows, cols]^T
                // <=> Col-major C_cm[rows, m] = B_cm^T[rows, cols] @ A_cm[cols, m].
                // SAFETY: valid device pointers and dimensions within resident buffers.
                check_cublas(
                    unsafe {
                        (self.ctx.api.sgemm)(
                            self.ctx.handle,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            n_i,
                            m_i,
                            k_i,
                            &raw const one,
                            b_ptr as *const f32,
                            k_i,
                            a_ptr as *const f32,
                            k_i,
                            &raw const zero,
                            c_ptr as *mut f32,
                            n_i,
                        )
                    },
                    "cublasSgemm_v2(resident_matmul_nt)",
                )?;
            }
            stream.memcpy_dtoh(&self.d_out_trans.slice(0..c_len), out)?;
            Ok(())
        }

        /// Computes `out[m, cols] = lhs[m, rows] @ d_mat[rows, cols]` using the resident VRAM
        /// matrix (zero weight upload, zero per-step allocation).
        pub(super) fn matmul_nn_into(
            &mut self,
            lhs: &[f32],
            m: usize,
            out: &mut [f32],
        ) -> Result<()> {
            ensure!(
                lhs.len() == m * self.rows && out.len() == m * self.cols && m <= self.cap_m,
                "GpuResidentMatrixF32::matmul_nn_into shape mismatch"
            );
            if m == 0 || self.rows == 0 || self.cols == 0 {
                out.fill(0.0);
                return Ok(());
            }
            let stream = &self.ctx.stream;
            let a_len = m * self.rows;
            let c_len = m * self.cols;
            stream.memcpy_htod(lhs, &mut self.d_lhs_plain.slice_mut(0..a_len))?;
            let m_i = i32::try_from(m)?;
            let k_i = i32::try_from(self.rows)?;
            let n_i = i32::try_from(self.cols)?;
            let one = 1.0_f32;
            let zero = 0.0_f32;
            {
                let (a_ptr, _ga) = self.d_lhs_plain.device_ptr(stream);
                let (b_ptr, _gb) = self.d_mat.device_ptr(stream);
                let (c_ptr, _gc) = self.d_out_plain.device_ptr_mut(stream);
                // Row-major C[m, cols] = A[m, rows] @ B[rows, cols]
                // <=> Col-major C_cm[cols, m] = B_cm[cols, rows] @ A_cm[rows, m].
                // SAFETY: valid device pointers and dimensions within resident buffers.
                check_cublas(
                    unsafe {
                        (self.ctx.api.sgemm)(
                            self.ctx.handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            n_i,
                            m_i,
                            k_i,
                            &raw const one,
                            b_ptr as *const f32,
                            n_i,
                            a_ptr as *const f32,
                            k_i,
                            &raw const zero,
                            c_ptr as *mut f32,
                            n_i,
                        )
                    },
                    "cublasSgemm_v2(resident_matmul_nn)",
                )?;
            }
            stream.memcpy_dtoh(&self.d_out_plain.slice(0..c_len), out)?;
            Ok(())
        }
    }

    static CUBLAS_LINALG: OnceLock<Option<Mutex<CublasLinalg>>> = OnceLock::new();

    pub(super) fn get_cublas() -> Option<&'static Mutex<CublasLinalg>> {
        CUBLAS_LINALG
            .get_or_init(|| match CublasLinalg::init() {
                Ok(ctx) => Some(Mutex::new(ctx)),
                Err(err) => {
                    eprintln!("[ldlq-linalg] cuBLAS GPU offload unavailable ({err:#}); using CPU");
                    None
                }
            })
            .as_ref()
    }
}

/// Returns `true` when dynamic `libcublas` GPU linear algebra offload is active on this host.
#[must_use]
pub fn cublas_linalg_available() -> bool {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        cuda_impl::get_cublas().is_some()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

/// Computes `H = (1 / seq_len) X^T X` (`[dim, dim]` symmetric `f64`) via GPU `cublasDgemm_v2`.
pub fn gpu_collect_h_ffn_f64(x_ffn: &[f32], seq_len: usize, dim: usize) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.collect_h_ffn_f64(x_ffn, seq_len, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (x_ffn, seq_len, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Computes `C = (1 / seq_len) A^T B` (`[dim, dim]` row-major `f64`) via GPU `cublasDgemm_v2`.
pub fn gpu_collect_cross_cov_f64(
    a: &[f32],
    b: &[f32],
    seq_len: usize,
    dim: usize,
) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.collect_cross_cov_f64(a, b, seq_len, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (a, b, seq_len, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Applies 2D Block-256 Walsh-Hadamard transform `(I_b ⊗ H_256) H (I_b ⊗ H_256)` on GPU via 2
/// cuBLAS calls (`cublasDgemm_v2` + `cublasDgemmStridedBatched`).
pub fn gpu_fwht_2d_block256_f64(h: &[f64], dim: usize) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.fwht_2d_block256_f64(h, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (h, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Applies batched 2D `256 x 256` Walsh-Hadamard transform `H_256 B_i H_256` to all `blocks`
/// simultaneously on GPU via `cublasDgemm_v2` + `cublasDgemmStridedBatched`.
pub fn gpu_fwht_2d_blocks_256_f64(blocks: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.fwht_2d_blocks_256_f64(blocks)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = blocks;
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// In-place GPU Blocked Cholesky (`A = L L^T`, FP64) using `NB = 64` CPU diagonal panels +
/// `cublasDtrsm_v2` + `cublasDsyrk_v2`. Zero custom CUDA kernels.
pub fn gpu_blocked_cholesky_f64(a: &mut [f64], dim: usize) -> Result<()> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.blocked_cholesky_f64(a, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (a, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// In-place GPU Blocked Cholesky (`A = L L^T`, FP32) using `NB = 64` CPU diagonal panels +
/// `cublasStrsm_v2` + `cublasSsyrk_v2`. Zero custom CUDA kernels.
pub fn gpu_blocked_cholesky_f32(a: &mut [f32], dim: usize) -> Result<()> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.blocked_cholesky_f32(a, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (a, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Solves `L L^T X = RHS` (`[dim, dim]` row-major `f64`) on GPU via `2x cublasDtrsm_v2`.
pub fn gpu_ridge_solve_f64(l_lower: &[f64], rhs: &[f64], dim: usize) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.ridge_solve_f64(l_lower, rhs, dim)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (l_lower, rhs, dim);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Fused GPU pipeline: `h_orig -> 2D Block-256 FWHT -> +diag_add*I -> Blocked Cholesky -> L` (`f64`).
pub fn gpu_build_full_dim_cholesky_from_h_f64(
    h_orig: &[f64],
    dim: usize,
    damp: f32,
) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.build_full_dim_cholesky_from_h_f64(h_orig, dim, damp)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (h_orig, dim, damp);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Fused GPU pipeline: `x_ffn -> (1/N) X^T X -> 2D Block-256 FWHT -> +diag_add*I -> Blocked Cholesky -> L`.
pub fn gpu_build_full_dim_cholesky_from_x_f32(
    x_ffn: &[f32],
    seq_len: usize,
    dim: usize,
    damp: f32,
) -> Result<Vec<f64>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.build_full_dim_cholesky_from_x_f32(x_ffn, seq_len, dim, damp)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (x_ffn, seq_len, dim, damp);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Fused GPU Cross-Layer Ridge Drift Compensation: computes
/// `T_rot = H_256 (I + alpha * M_delta^T) H_256` (`[dim, dim]` row-major `f32`) in `< 40 ms`.
pub fn gpu_compute_full_dim_comp_rot_f32(
    h_qq_opt: Option<&[f64]>,
    x_q: &[f32],
    x_ref: &[f32],
    seq_len: usize,
    dim: usize,
    alpha: f32,
    comp_damp: f32,
) -> Result<Option<Vec<f32>>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.compute_full_dim_comp_rot_f32(h_qq_opt, x_q, x_ref, seq_len, dim, alpha, comp_damp)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (h_qq_opt, x_q, x_ref, seq_len, dim, alpha, comp_damp);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// GPU row-major FP32/TF32 matrix multiply `C[rows, cols] = A[rows, inner] @ B[inner, cols]`
/// via `cublasSgemm_v2`.
pub fn gpu_matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.matmul_f32(lhs, rhs, rows, inner, cols)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (lhs, rhs, rows, inner, cols);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// GPU row-major FP32/TF32 matrix multiply `C[rows, cols] = A[rows, inner] @ B[cols, inner]^T`
/// via `cublasSgemm_v2` (zero transpose copy for weight-shaped `[cols, inner]` `rhs`).
pub fn gpu_matmul_nt_f32(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.matmul_nt_f32(lhs, rhs, rows, inner, cols)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (lhs, rhs, rows, inner, cols);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Cross-platform row-major FP32 matrix multiply `C[rows, cols] = lhs[rows, inner] @ rhs[inner, cols]`,
/// dispatching to GPU `cublasSgemm_v2` when available on CUDA and falling back to parallel CPU.
#[must_use]
pub fn matmul_f32_auto(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(lhs.len(), rows * inner);
    assert_eq!(rhs.len(), inner * cols);
    if rows == 0 || inner == 0 || cols == 0 {
        return vec![0.0_f32; rows * cols];
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 65_536
        && cublas_linalg_available()
        && let Ok(out) = gpu_matmul_f32(lhs, rhs, rows, inner, cols)
    {
        return out;
    }
    let mut out = vec![0.0_f32; rows * cols];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(rows);
    if n_threads <= 1 || rows * inner * cols < 131_072 {
        for r in 0..rows {
            let lrow = &lhs[r * inner..(r + 1) * inner];
            let orow = &mut out[r * cols..(r + 1) * cols];
            for (k, &lv) in lrow.iter().enumerate() {
                let rrow = &rhs[k * cols..(k + 1) * cols];
                for (dst, &rv) in orow.iter_mut().zip(rrow) {
                    *dst = lv.mul_add(rv, *dst);
                }
            }
        }
        return out;
    }
    let rows_per_t = rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut rem = out.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < rows {
            let take = rows_per_t.min(rows - r0);
            let (part, next) = rem.split_at_mut(take * cols);
            rem = next;
            let start = r0;
            r0 += take;
            scope.spawn(move || {
                for lr in 0..take {
                    let lrow = &lhs[(start + lr) * inner..(start + lr + 1) * inner];
                    let orow = &mut part[lr * cols..(lr + 1) * cols];
                    for (k, &lv) in lrow.iter().enumerate() {
                        let rrow = &rhs[k * cols..(k + 1) * cols];
                        for (dst, &rv) in orow.iter_mut().zip(rrow) {
                            *dst = lv.mul_add(rv, *dst);
                        }
                    }
                }
            });
        }
    });
    out
}

/// Cross-platform row-major FP32 matrix multiply `C[rows, cols] = lhs[rows, inner] @ rhs[cols, inner]^T`,
/// dispatching to GPU `cublasSgemm_v2` (`OP_T, OP_N`) on CUDA and falling back to parallel CPU.
#[must_use]
pub fn matmul_nt_f32_auto(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(lhs.len(), rows * inner);
    assert_eq!(rhs.len(), cols * inner);
    if rows == 0 || inner == 0 || cols == 0 {
        return vec![0.0_f32; rows * cols];
    }
    if rows.saturating_mul(inner).saturating_mul(cols) >= 65_536
        && cublas_linalg_available()
        && let Ok(out) = gpu_matmul_nt_f32(lhs, rhs, rows, inner, cols)
    {
        return out;
    }
    let mut out = vec![0.0_f32; rows * cols];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(cols);
    if n_threads <= 1 || rows * inner * cols < 131_072 {
        for r in 0..rows {
            let lrow = &lhs[r * inner..(r + 1) * inner];
            let orow = &mut out[r * cols..(r + 1) * cols];
            for (c, dst) in orow.iter_mut().enumerate() {
                let rrow = &rhs[c * inner..(c + 1) * inner];
                let mut acc = 0.0_f32;
                for (&lv, &rv) in lrow.iter().zip(rrow) {
                    acc = lv.mul_add(rv, acc);
                }
                *dst = acc;
            }
        }
        return out;
    }
    // Parallelize over output rows when `rows >= 4`, else over output columns (common for small `nt`).
    if rows >= n_threads {
        let rows_per_t = rows.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem = out.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let take = rows_per_t.min(rows - r0);
                let (part, next) = rem.split_at_mut(take * cols);
                rem = next;
                let start = r0;
                r0 += take;
                scope.spawn(move || {
                    for lr in 0..take {
                        let lrow = &lhs[(start + lr) * inner..(start + lr + 1) * inner];
                        let orow = &mut part[lr * cols..(lr + 1) * cols];
                        for (c, dst) in orow.iter_mut().enumerate() {
                            let rrow = &rhs[c * inner..(c + 1) * inner];
                            let mut acc = 0.0_f32;
                            for (&lv, &rv) in lrow.iter().zip(rrow) {
                                acc = lv.mul_add(rv, acc);
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        let cols_per_t = cols.div_ceil(n_threads);
        let mut col_chunks: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        let mut c0 = 0usize;
        while c0 < cols {
            let take = cols_per_t.min(cols - c0);
            col_chunks.push((c0, take, vec![0.0_f32; rows * take]));
            c0 += take;
        }
        std::thread::scope(|scope| {
            for (start_c, take_c, buf) in &mut col_chunks {
                let sc = *start_c;
                let tc = *take_c;
                scope.spawn(move || {
                    for r in 0..rows {
                        let lrow = &lhs[r * inner..(r + 1) * inner];
                        for lc in 0..tc {
                            let c = sc + lc;
                            let rrow = &rhs[c * inner..(c + 1) * inner];
                            let mut acc = 0.0_f32;
                            for (&lv, &rv) in lrow.iter().zip(rrow) {
                                acc = lv.mul_add(rv, acc);
                            }
                            buf[r * tc + lc] = acc;
                        }
                    }
                });
            }
        });
        for (sc, tc, buf) in col_chunks {
            for r in 0..rows {
                out[r * cols + sc..r * cols + sc + tc].copy_from_slice(&buf[r * tc..(r + 1) * tc]);
            }
        }
    }
    out
}

enum ResidentMatrixInner<'a, 'g> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Gpu {
        inner: &'a mut cuda_impl::GpuResidentMatrixF32<'g>,
        fallback: &'a [f32],
        rows: usize,
        cols: usize,
    },
    Cpu {
        mat: &'a [f32],
        rows: usize,
        cols: usize,
        _marker: std::marker::PhantomData<&'g ()>,
    },
}

/// Cross-platform handle to a frozen `[rows, cols]` row-major `f32` matrix uploaded ONCE to GPU
/// VRAM (when cuBLAS is available on Linux/Windows) or borrowed on CPU (macOS / fallback),
/// eliminating repeated PCIe uploads across multi-step iterative loops (e.g. `block-adam`).
pub struct ResidentMatrixF32<'a, 'g>(ResidentMatrixInner<'a, 'g>);

impl ResidentMatrixF32<'_, '_> {
    /// Computes `out[m, rows] = lhs[m, cols] @ mat[rows, cols]^T` (`f32`) into `out`.
    pub fn matmul_nt_into(&mut self, lhs: &[f32], m: usize, out: &mut [f32]) {
        match &mut self.0 {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            ResidentMatrixInner::Gpu {
                inner,
                fallback,
                rows,
                cols,
            } => {
                if inner.matmul_nt_into(lhs, m, out).is_err() {
                    let tmp = matmul_nt_f32_auto(lhs, fallback, m, *cols, *rows);
                    out.copy_from_slice(&tmp);
                }
            }
            ResidentMatrixInner::Cpu {
                mat, rows, cols, ..
            } => {
                let tmp = matmul_nt_f32_auto(lhs, mat, m, *cols, *rows);
                out.copy_from_slice(&tmp);
            }
        }
    }

    /// Computes `out[m, cols] = lhs[m, rows] @ mat[rows, cols]` (`f32`) into `out`.
    pub fn matmul_nn_into(&mut self, lhs: &[f32], m: usize, out: &mut [f32]) {
        match &mut self.0 {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            ResidentMatrixInner::Gpu {
                inner,
                fallback,
                rows,
                cols,
            } => {
                if inner.matmul_nn_into(lhs, m, out).is_err() {
                    let tmp = matmul_f32_auto(lhs, fallback, m, *rows, *cols);
                    out.copy_from_slice(&tmp);
                }
            }
            ResidentMatrixInner::Cpu {
                mat, rows, cols, ..
            } => {
                let tmp = matmul_f32_auto(lhs, mat, m, *rows, *cols);
                out.copy_from_slice(&tmp);
            }
        }
    }
}

/// Executes `f` with row-major `mat[rows, cols]` (`f32`) resident ONCE in GPU VRAM (when cuBLAS
/// is available on CUDA and `rows * cols >= 65_536`), or borrowed on CPU otherwise.
pub fn with_resident_f32_matrix<R>(
    mat: &[f32],
    rows: usize,
    cols: usize,
    max_m: usize,
    f: impl FnOnce(&mut ResidentMatrixF32<'_, '_>) -> R,
) -> R {
    assert_eq!(mat.len(), rows * cols);
    let mut f_opt = Some(f);
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if rows.saturating_mul(cols) >= 65_536
        && let Some(mtx) = cuda_impl::get_cublas()
    {
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        if let Ok(res) = guard.with_resident_f32_matrix(mat, rows, cols, max_m, |inner| {
            let mut handle = ResidentMatrixF32(ResidentMatrixInner::Gpu {
                inner,
                fallback: mat,
                rows,
                cols,
            });
            let func = f_opt.take().expect("closure invoked once");
            func(&mut handle)
        }) {
            return res;
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = max_m;
    let mut handle = ResidentMatrixF32(ResidentMatrixInner::Cpu {
        mat,
        rows,
        cols,
        _marker: std::marker::PhantomData,
    });
    let func = f_opt.take().expect("closure invoked once");
    func(&mut handle)
}

/// Per-expert Block-256 `H_w2` unnormalized outer-product sum `(expert_id, token_count, h_blocks)`.
pub type ExpertW2BlockSums = Vec<(usize, usize, Vec<Vec<f64>>)>;

/// GPU batched outer-product accumulation for per-expert Block-256 `H_w2` Hessians via
/// `cublasDgemmStridedBatched` (exact FP64, zero custom CUDA kernels).
pub fn gpu_accumulate_w2_diag_blocks_f64(
    expert_hidden: &[f32],
    inter: usize,
    routed_by_exp: &[Vec<(usize, f32)>],
    non_empty_experts: &[usize],
) -> Result<ExpertW2BlockSums> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let mtx = cuda_impl::get_cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS GPU linear algebra is unavailable"))?;
        let guard = mtx.lock().expect("cuBLAS linalg mutex poisoned");
        guard.accumulate_w2_diag_blocks_f64(expert_hidden, inter, routed_by_exp, non_empty_experts)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (expert_hidden, inter, routed_by_exp, non_empty_experts);
        anyhow::bail!("cuBLAS GPU linear algebra is only supported on Linux/Windows")
    }
}

/// Exact parallel CPU outer-product accumulation for per-expert Block-256 `H_w2` Hessians.
#[must_use]
pub fn accumulate_w2_diag_blocks_cpu_f64(
    expert_hidden: &[f32],
    inter: usize,
    routed_by_exp: &[Vec<(usize, f32)>],
    non_empty_experts: &[usize],
) -> ExpertW2BlockSums {
    assert!(inter.is_multiple_of(256));
    let n_w2_chunks = inter / 256;
    if non_empty_experts.is_empty() || n_w2_chunks == 0 {
        return Vec::new();
    }
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(non_empty_experts.len());
    let chunk_e = non_empty_experts.len().div_ceil(n_threads);
    let mut thread_outputs: Vec<ExpertW2BlockSums> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut off = 0usize;
        for out_vec in &mut thread_outputs {
            if off >= non_empty_experts.len() {
                break;
            }
            let take = chunk_e.min(non_empty_experts.len() - off);
            let exp_slice = &non_empty_experts[off..off + take];
            off += take;
            scope.spawn(move || {
                for &e in exp_slice {
                    let slots = &routed_by_exp[e];
                    let nt = slots.len();
                    let mut h_sum: Vec<Vec<f64>> =
                        (0..n_w2_chunks).map(|_| vec![0.0_f64; 256 * 256]).collect();
                    for &(slot, route_w) in slots {
                        let a_row = &expert_hidden[slot * inter..(slot + 1) * inter];
                        let rw2 = f64::from(route_w) * f64::from(route_w);
                        for ch in 0..n_w2_chunks {
                            let ac = &a_row[ch * 256..(ch + 1) * 256];
                            let hb = &mut h_sum[ch];
                            for i in 0..256 {
                                let ai = f64::from(ac[i]) * rw2;
                                let row_h = &mut hb[i * 256..(i + 1) * 256];
                                for j in 0..=i {
                                    row_h[j] += ai * f64::from(ac[j]);
                                }
                            }
                        }
                    }
                    for hb in &mut h_sum {
                        for i in 0..256 {
                            for j in 0..i {
                                hb[j * 256 + i] = hb[i * 256 + j];
                            }
                        }
                    }
                    out_vec.push((e, nt, h_sum));
                }
            });
        }
    });

    let mut out = Vec::with_capacity(non_empty_experts.len());
    for batch in thread_outputs {
        out.extend(batch);
    }
    out
}

/// Cross-platform per-expert Block-256 `H_w2` outer-product accumulation: offloads to GPU
/// `cublasDgemmStridedBatched` on CUDA when `total_slots >= 32`, falling back to parallel CPU.
#[must_use]
pub fn accumulate_w2_diag_blocks_auto_f64(
    expert_hidden: &[f32],
    inter: usize,
    routed_by_exp: &[Vec<(usize, f32)>],
    non_empty_experts: &[usize],
) -> ExpertW2BlockSums {
    let total_slots: usize = non_empty_experts
        .iter()
        .map(|&e| routed_by_exp[e].len())
        .sum();
    if total_slots >= 32
        && cublas_linalg_available()
        && let Ok(res) = gpu_accumulate_w2_diag_blocks_f64(
            expert_hidden,
            inter,
            routed_by_exp,
            non_empty_experts,
        )
    {
        return res;
    }
    accumulate_w2_diag_blocks_cpu_f64(expert_hidden, inter, routed_by_exp, non_empty_experts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }

    fn make_spd_f64(dim: usize, seed: u64) -> Vec<f64> {
        let mut rng = seed;
        let rank = 32usize.min(dim);
        let mut x = vec![0.0_f64; rank * dim];
        for v in &mut x {
            *v = f64::from(next_f32(&mut rng));
        }
        let mut a = vec![0.0_f64; dim * dim];
        for r in 0..rank {
            for i in 0..dim {
                let xi = x[r * dim + i];
                for j in 0..=i {
                    a[i * dim + j] += xi * x[r * dim + j];
                }
            }
        }
        for i in 0..dim {
            a[i * dim + i] += 4.0;
            for j in 0..i {
                a[j * dim + i] = a[i * dim + j];
            }
        }
        a
    }

    #[test]
    fn h256_matrix_is_symmetric_orthogonal_and_matches_fwht() {
        let h256 = build_h256_matrix_f64();
        for i in 0..256 {
            for j in 0..256 {
                assert!((h256[i * 256 + j] - h256[j * 256 + i]).abs() < 1e-15);
            }
        }
        let mut rng = 0x1234_5678_u64;
        let v: Vec<f64> = (0..256).map(|_| f64::from(next_f32(&mut rng))).collect();
        let mut y = vec![0.0_f64; 256];
        for i in 0..256 {
            let mut s = 0.0_f64;
            for j in 0..256 {
                s += h256[i * 256 + j] * v[j];
            }
            y[i] = s;
        }
        let mut z = vec![0.0_f64; 256];
        for i in 0..256 {
            let mut s = 0.0_f64;
            for j in 0..256 {
                s += h256[i * 256 + j] * y[j];
            }
            z[i] = s;
        }
        let max_err = v
            .iter()
            .zip(&z)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-13, "H_256^2 != I (max_err={max_err})");
    }

    #[test]
    fn cpu_panel_cholesky_exact_f64_and_f32() {
        let n = 64usize;
        let a64 = make_spd_f64(n, 0x9988_7766);
        let mut l64 = a64.clone();
        cholesky_panel_lower_f64(&mut l64, n, 0.25);
        let mut max_err64 = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0_f64;
                for k in 0..=i.min(j) {
                    prod += l64[i * n + k] * l64[j * n + k];
                }
                let expected = a64[i * n + j] + if i == j { 0.25 } else { 0.0 };
                max_err64 = max_err64.max((prod - expected).abs());
            }
        }
        assert!(max_err64 < 1e-12, "f64 panel chol max_err={max_err64}");

        let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let mut l32 = a32.clone();
        cholesky_panel_lower_f32(&mut l32, n, 0.25);
        let mut max_err32 = 0.0_f32;
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0_f32;
                for k in 0..=i.min(j) {
                    prod += l32[i * n + k] * l32[j * n + k];
                }
                let expected = a32[i * n + j] + if i == j { 0.25 } else { 0.0 };
                max_err32 = max_err32.max((prod - expected).abs());
            }
        }
        assert!(max_err32 < 1e-4, "f32 panel chol max_err={max_err32}");
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[expect(
        clippy::similar_names,
        reason = "paired host_*/dev_* parity variables compare CPU vs GPU results"
    )]
    fn gpu_cublas_linalg_matches_cpu_fp64_reference() {
        if !cublas_linalg_available() {
            eprintln!("skipping GPU cuBLAS linalg parity test: cuBLAS unavailable");
            return;
        }
        let dim = 512usize;
        let seq = 128usize;
        let mut rng = 0xCAFE_BABE_u64;
        let x_q: Vec<f32> = (0..seq * dim).map(|_| next_f32(&mut rng)).collect();
        let x_ref: Vec<f32> = x_q
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                v * 0.92 + 0.05 * next_f32(&mut rng) + if idx % 7 == 0 { 0.02 } else { 0.0 }
            })
            .collect();

        // 1. H_ffn = (1/N) X^T X
        let h_cpu = crate::dsv41_ldlq::collect_h_ffn_f64_cpu(&x_q, seq, dim);
        let h_gpu = gpu_collect_h_ffn_f64(&x_q, seq, dim).expect("gpu H_ffn");
        let h_err = h_cpu
            .iter()
            .zip(&h_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(h_err < 1e-11, "gpu H_ffn max_err={h_err}");

        // 2. C_qd = (1/N) A^T B
        let c_cpu = crate::dsv41_ldlq::collect_cross_cov_f64_cpu(&x_q, &x_ref, seq, dim);
        let c_gpu = gpu_collect_cross_cov_f64(&x_q, &x_ref, seq, dim).expect("gpu C_qd");
        let c_err = c_cpu
            .iter()
            .zip(&c_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(c_err < 1e-11, "gpu C_qd max_err={c_err}");

        // 3. 2D Block-256 FWHT
        let fwht_gpu = gpu_fwht_2d_block256_f64(&h_cpu, dim).expect("gpu 2D FWHT");
        // Applying 2D FWHT twice must recover `h_cpu` exactly.
        let fwht_rt = gpu_fwht_2d_block256_f64(&fwht_gpu, dim).expect("gpu 2D FWHT roundtrip");
        let rt_err = h_cpu
            .iter()
            .zip(&fwht_rt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(rt_err < 1e-11, "gpu 2D FWHT involution err={rt_err}");

        // Batched 256x256 FWHT (4 blocks)
        let blocks: Vec<Vec<f64>> = (0u64..4).map(|i| make_spd_f64(256, 0x100 + i)).collect();
        let rot_blocks = gpu_fwht_2d_blocks_256_f64(&blocks).expect("batched 256 FWHT");
        let rt_blocks = gpu_fwht_2d_blocks_256_f64(&rot_blocks).expect("batched 256 FWHT rt");
        for (a, b) in blocks.iter().zip(&rt_blocks) {
            let e = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(e < 1e-11, "batched 256x256 FWHT involution err={e}");
        }

        // 4. Blocked Cholesky FP64 & FP32 vs CPU FP64
        let a_spd = make_spd_f64(dim, 0xABCD_EF01);
        let mut l_cpu = a_spd.clone();
        crate::dsv41_ldlq::cholesky_lower_f64_inplace_cpu(&mut l_cpu, dim);
        for i in 0..dim {
            l_cpu[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
        }
        let mut l_gpu64 = a_spd.clone();
        gpu_blocked_cholesky_f64(&mut l_gpu64, dim).expect("gpu chol f64");
        let chol64_err = l_cpu
            .iter()
            .zip(&l_gpu64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(chol64_err < 1e-10, "gpu chol f64 max_err={chol64_err}");

        let mut l_gpu32: Vec<f32> = a_spd.iter().map(|&v| v as f32).collect();
        gpu_blocked_cholesky_f32(&mut l_gpu32, dim).expect("gpu chol f32");
        let chol32_err = l_cpu
            .iter()
            .zip(&l_gpu32)
            .map(|(&a, &b)| (a - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(chol32_err < 1e-3, "gpu chol f32 max_err={chol32_err}");

        // 5. GPU Ridge Solve `L L^T X = RHS`
        let x_gpu = gpu_ridge_solve_f64(&l_gpu64, &c_cpu, dim).expect("gpu ridge solve");
        // Verify residual `||A X - C||_max`
        let mut max_res = 0.0_f64;
        for i in (0..dim).step_by(17) {
            for j in (0..dim).step_by(19) {
                let mut prod = 0.0_f64;
                for k in 0..dim {
                    prod += a_spd[i * dim + k] * x_gpu[k * dim + j];
                }
                max_res = max_res.max((prod - c_cpu[i * dim + j]).abs());
            }
        }
        assert!(max_res < 1e-9, "gpu ridge solve residual={max_res}");

        // 6. Fused `gpu_compute_full_dim_comp_rot_f32` vs CPU
        let t_cpu = crate::dsv41_ldlq::compute_full_dim_comp_rot_from_hqq_f32_cpu(
            &h_cpu, &x_q, &x_ref, seq, dim, 0.75, 1.0,
        )
        .expect("cpu comp_rot");
        let t_gpu =
            gpu_compute_full_dim_comp_rot_f32(Some(&h_cpu), &x_q, &x_ref, seq, dim, 0.75, 1.0)
                .expect("gpu comp_rot")
                .expect("some comp_rot");
        let t_err = t_cpu
            .iter()
            .zip(&t_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(t_err < 1e-5, "gpu comp_rot max_err={t_err}");
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[expect(
        clippy::similar_names,
        reason = "paired *_cpu/*_gpu timing variables measure RTX 5090 speedup"
    )]
    fn gpu_cublas_5120_speedup_benchmark() {
        use std::time::Instant;
        if !cublas_linalg_available() {
            eprintln!("skipping 5120x5120 GPU linalg speedup test: cuBLAS unavailable");
            return;
        }
        let dim = 5120usize;
        let seq = 512usize;
        let mut rng = 0x5120_0001_u64;
        let x_q: Vec<f32> = (0..seq * dim).map(|_| next_f32(&mut rng) * 0.1).collect();
        let x_ref: Vec<f32> = x_q
            .iter()
            .map(|&v| v * 0.95 + 0.01 * next_f32(&mut rng))
            .collect();

        // Warmup cuBLAS context
        let _ = gpu_collect_h_ffn_f64(&x_q[..64 * 256], 64, 256).expect("warmup");

        let t0 = Instant::now();
        let h_gpu = gpu_collect_h_ffn_f64(&x_q, seq, dim).expect("gpu h_ffn 5120");
        let ms_h_gpu = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let l_gpu =
            gpu_build_full_dim_cholesky_from_h_f64(&h_gpu, dim, 0.20).expect("gpu fwht+chol 5120");
        let ms_fwht_chol_gpu = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        let t_rot_gpu =
            gpu_compute_full_dim_comp_rot_f32(Some(&h_gpu), &x_q, &x_ref, seq, dim, 0.75, 1.0)
                .expect("gpu comp_rot 5120")
                .expect("some comp_rot 5120");
        let ms_comp_gpu = t2.elapsed().as_secs_f64() * 1e3;

        // Time the pure-CPU reference on the exact same 5120x5120 inputs for speedup verification.
        let tc0 = Instant::now();
        let h_cpu = crate::dsv41_ldlq::collect_h_ffn_f64_cpu(&x_q, seq, dim);
        let ms_h_cpu = tc0.elapsed().as_secs_f64() * 1e3;

        let tc1 = Instant::now();
        let mut l_cpu = h_cpu.clone();
        for idx in 0..dim {
            l_cpu[idx * dim + idx] += 0.20;
        }
        crate::dsv41_ldlq::cholesky_lower_f64_inplace_cpu(&mut l_cpu, dim);
        let ms_chol_cpu = tc1.elapsed().as_secs_f64() * 1e3;

        let tc2 = Instant::now();
        let _t_rot_cpu = crate::dsv41_ldlq::compute_full_dim_comp_rot_from_hqq_f32_cpu(
            &h_cpu, &x_q, &x_ref, seq, dim, 0.75, 1.0,
        )
        .expect("cpu comp_rot 5120");
        let ms_comp_cpu = tc2.elapsed().as_secs_f64() * 1e3;

        let gpu_total = ms_h_gpu + ms_fwht_chol_gpu + ms_comp_gpu;
        let cpu_total = ms_h_cpu + ms_chol_cpu + ms_comp_cpu;

        assert_eq!(l_gpu.len(), dim * dim);
        assert_eq!(t_rot_gpu.len(), dim * dim);
        assert!(l_gpu[0].is_finite() && l_gpu[0] > 0.0);
        assert!(t_rot_gpu[0].is_finite());

        eprintln!(
            "[gpu-linalg-5120] GPU: H_ffn={ms_h_gpu:.1} ms | 2D-FWHT+Chol(f64)={ms_fwht_chol_gpu:.1} ms | CompRidge+FWHT={ms_comp_gpu:.1} ms | TOTAL={gpu_total:.1} ms"
        );
        eprintln!(
            "[cpu-linalg-5120] CPU: H_ffn={ms_h_cpu:.1} ms | Chol(f64)={ms_chol_cpu:.1} ms | CompRidge+FWHT={ms_comp_cpu:.1} ms | TOTAL={cpu_total:.1} ms | SPEEDUP={:.1}x",
            cpu_total / gpu_total
        );
    }

    #[test]
    fn matmul_auto_nn_and_nt_match_fp64_reference() {
        let mut rng = 0x51a0_aa01_u64;
        let rows = 24usize;
        let inner = 128usize;
        let cols = 48usize;
        let lhs: Vec<f32> = (0..rows * inner).map(|_| next_f32(&mut rng)).collect();
        let rhs_nn: Vec<f32> = (0..inner * cols).map(|_| next_f32(&mut rng)).collect();
        let mut rhs_nt = vec![0.0_f32; cols * inner];
        for c in 0..cols {
            for k in 0..inner {
                rhs_nt[c * inner + k] = rhs_nn[k * cols + c];
            }
        }
        let prod_nn = matmul_f32_auto(&lhs, &rhs_nn, rows, inner, cols);
        let prod_trans = matmul_nt_f32_auto(&lhs, &rhs_nt, rows, inner, cols);
        let mut max_err_nn = 0.0_f64;
        let mut max_err_trans = 0.0_f64;
        for r in 0..rows {
            for c in 0..cols {
                let mut exact = 0.0_f64;
                for k in 0..inner {
                    exact += f64::from(lhs[r * inner + k]) * f64::from(rhs_nn[k * cols + c]);
                }
                max_err_nn = max_err_nn.max((f64::from(prod_nn[r * cols + c]) - exact).abs());
                max_err_trans =
                    max_err_trans.max((f64::from(prod_trans[r * cols + c]) - exact).abs());
            }
        }
        // On CUDA `cublasSgemm_v2` uses TF32 Tensor Cores (`10`-bit mantissa -> ~3.5e-3 max err on
        // `inner = 128`); CPU fallback runs exact IEEE FP32 (`< 1e-4`).
        let tol = if cublas_linalg_available() {
            1e-2
        } else {
            1e-4
        };
        assert!(
            max_err_nn < tol,
            "matmul_f32_auto max_err={max_err_nn} (tol={tol})"
        );
        assert!(
            max_err_trans < tol,
            "matmul_nt_f32_auto max_err={max_err_trans} (tol={tol})"
        );
    }

    #[test]
    fn accumulate_w2_diag_blocks_matches_reference_and_gpu_parity() {
        let mut rng = 0x51a0_aa02_u64;
        let inter = 512usize; // 2 blocks of 256
        let n_slots = 64usize;
        let n_exp = 6usize;
        let hidden: Vec<f32> = (0..n_slots * inter)
            .map(|_| next_f32(&mut rng) * 0.5)
            .collect();
        let mut routed_by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for slot in 0..n_slots {
            let e = slot % (n_exp - 1); // leave expert 5 empty
            let rw = 0.2 + 0.8 * next_f32(&mut rng).abs();
            routed_by_exp[e].push((slot, rw));
        }
        let non_empty: Vec<usize> = (0..n_exp)
            .filter(|&e| !routed_by_exp[e].is_empty())
            .collect();

        let cpu = accumulate_w2_diag_blocks_cpu_f64(&hidden, inter, &routed_by_exp, &non_empty);
        let auto = accumulate_w2_diag_blocks_auto_f64(&hidden, inter, &routed_by_exp, &non_empty);
        assert_eq!(cpu.len(), auto.len());
        let mut max_diff = 0.0_f64;
        for (a, b) in cpu.iter().zip(&auto) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
            assert_eq!(a.2.len(), b.2.len());
            for (ha, hb) in a.2.iter().zip(&b.2) {
                for (&va, &vb) in ha.iter().zip(hb) {
                    max_diff = max_diff.max((va - vb).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-10,
            "accumulate_w2_diag_blocks auto vs cpu max_diff={max_diff:e}"
        );

        // Verify symmetry and exact diagonal sum `sum_t (rw * x[t, i])^2` on expert 0.
        let (e0, nt0, ref blocks0) = cpu[0];
        assert_eq!(e0, 0);
        assert_eq!(nt0, routed_by_exp[0].len());
        let mut diag_err = 0.0_f64;
        for ch in 0..2 {
            for i in 0..256 {
                let mut expect = 0.0_f64;
                for &(slot, rw) in &routed_by_exp[0] {
                    let v = f64::from(hidden[slot * inter + ch * 256 + i]) * f64::from(rw);
                    expect += v * v;
                }
                diag_err = diag_err.max((blocks0[ch][i * 256 + i] - expect).abs());
            }
        }
        assert!(diag_err < 1e-11, "H_w2 diag_err={diag_err:e}");
    }

    #[test]
    fn resident_f32_matrix_matmul_nt_and_nn_match_reference_exact() {
        let mut rng = 0x51a0_f321_u64;
        let rows = 512usize;
        let cols = 256usize;
        let m = 24usize;
        let mat: Vec<f32> = (0..rows * cols).map(|_| next_f32(&mut rng) * 0.2).collect();
        let lhs_trans: Vec<f32> = (0..m * cols).map(|_| next_f32(&mut rng) * 0.5).collect();
        let lhs_plain: Vec<f32> = (0..m * rows).map(|_| next_f32(&mut rng) * 0.5).collect();

        let expected_trans = matmul_nt_f32_auto(&lhs_trans, &mat, m, cols, rows);
        let expected_plain = matmul_f32_auto(&lhs_plain, &mat, m, rows, cols);

        let mut out_trans = vec![0.0_f32; m * rows];
        let mut out_plain = vec![0.0_f32; m * cols];
        let mut out_plain_sub = vec![0.0_f32; (m - 4) * cols];
        with_resident_f32_matrix(&mat, rows, cols, m, |res| {
            res.matmul_nt_into(&lhs_trans, m, &mut out_trans);
            res.matmul_nn_into(&lhs_plain, m, &mut out_plain);
            res.matmul_nn_into(&lhs_plain[..(m - 4) * rows], m - 4, &mut out_plain_sub);
        });
        let expected_plain_sub =
            matmul_f32_auto(&lhs_plain[..(m - 4) * rows], &mat, m - 4, rows, cols);

        let err_trans = expected_trans
            .iter()
            .zip(&out_trans)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        let err_plain = expected_plain
            .iter()
            .zip(&out_plain)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        let err_plain_sub = expected_plain_sub
            .iter()
            .zip(&out_plain_sub)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            err_trans < 1e-4 && err_plain < 1e-4 && err_plain_sub < 1e-4,
            "resident matrix parity failed: err_trans={err_trans:e}, err_plain={err_plain:e}, err_plain_sub={err_plain_sub:e}"
        );
    }
}
