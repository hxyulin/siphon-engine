use std::{
    ffi::c_void,
    mem::size_of,
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr as _, DevicePtrMut as _, sys};
use libloading::Library;

use super::{
    CHOLESKY_PANEL_NB, build_h256_matrix_f64, cholesky_panel_lower_f32, cholesky_panel_lower_f64,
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

macro_rules! fn_gemm {
    ($t:ty) => {
        unsafe extern "C" fn(CublasHandle, i32, i32, i32, i32, i32, *const $t, *const $t, i32, *const $t, i32, *const $t, *mut $t, i32) -> CublasStatus
    };
}
macro_rules! fn_syrk {
    ($t:ty) => {
        unsafe extern "C" fn(CublasHandle, i32, i32, i32, i32, *const $t, *const $t, i32, *const $t, *mut $t, i32) -> CublasStatus
    };
}
macro_rules! fn_trsm {
    ($t:ty) => {
        unsafe extern "C" fn(CublasHandle, i32, i32, i32, i32, i32, i32, *const $t, *const $t, i32, *mut $t, i32) -> CublasStatus
    };
}

type FnCreate = unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus;
type FnDestroy = unsafe extern "C" fn(CublasHandle) -> CublasStatus;
type FnSetStream = unsafe extern "C" fn(CublasHandle, *mut c_void) -> CublasStatus;
type FnSetMathMode = unsafe extern "C" fn(CublasHandle, i32) -> CublasStatus;
type FnDgemm = fn_gemm!(f64);
type FnSgemm = fn_gemm!(f32);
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
type FnDsyrk = fn_syrk!(f64);
type FnSsyrk = fn_syrk!(f32);
type FnDtrsm = fn_trsm!(f64);
type FnStrsm = fn_trsm!(f32);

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
            macro_rules! sym {
                ($ty:ty, $name:literal) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .context(concat!("resolving ", $name))?
                };
            }
            Ok(Self {
                create: sym!(FnCreate, "cublasCreate_v2"),
                destroy: sym!(FnDestroy, "cublasDestroy_v2"),
                set_stream: sym!(FnSetStream, "cublasSetStream_v2"),
                set_math_mode: sym!(FnSetMathMode, "cublasSetMathMode"),
                dgemm: sym!(FnDgemm, "cublasDgemm_v2"),
                sgemm: sym!(FnSgemm, "cublasSgemm_v2"),
                dgemm_strided_batched: sym!(FnDgemmStridedBatched, "cublasDgemmStridedBatched"),
                dsyrk: sym!(FnDsyrk, "cublasDsyrk_v2"),
                ssyrk: sym!(FnSsyrk, "cublasSsyrk_v2"),
                dtrsm: sym!(FnDtrsm, "cublasDtrsm_v2"),
                strsm: sym!(FnStrsm, "cublasStrsm_v2"),
                _lib: lib,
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

    fn panel_memcpy2d<T>(
        &self,
        d_a_base: u64,
        dim: usize,
        k: usize,
        jb: usize,
        host_ptr: *mut c_void,
        to_host: bool,
    ) -> Result<()> {
        let eb = size_of::<T>();
        let dev = d_a_base + ((k * dim + k) * eb) as u64;
        let (src_ty, src_h, src_d, src_p, dst_ty, dst_h, dst_d, dst_p) = if to_host {
            (
                sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                ptr::null(),
                dev,
                dim * eb,
                sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                host_ptr,
                0,
                jb * eb,
            )
        } else {
            (
                sys::CUmemorytype::CU_MEMORYTYPE_HOST,
                host_ptr.cast_const(),
                0,
                jb * eb,
                sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                ptr::null_mut(),
                dev,
                dim * eb,
            )
        };
        let copy = sys::CUDA_MEMCPY2D_st {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: src_ty,
            srcHost: src_h,
            srcDevice: src_d,
            srcArray: ptr::null_mut(),
            srcPitch: src_p,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: dst_ty,
            dstHost: dst_h,
            dstDevice: dst_d,
            dstArray: ptr::null_mut(),
            dstPitch: dst_p,
            WidthInBytes: jb * eb,
            Height: jb,
        };
        // SAFETY: `d_a_base` covers `dim * dim` elements and `host_ptr` covers `jb * jb`.
        unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, self.stream.cu_stream()) }
            .result()
            .map_err(|e| anyhow!("cuMemcpy2DAsync_v2(panel k={k}, jb={jb}): {e}"))?;
        if to_host {
            self.stream.synchronize()?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "thin cublasDgemm_v2 wrapper matching BLAS parameter names"
    )]
    unsafe fn dgemm(
        &self,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
        op: &str,
    ) -> Result<()> {
        // SAFETY: caller guarantees valid device pointers and dimensions.
        check_cublas(
            unsafe {
                (self.api.dgemm)(
                    self.handle,
                    op_a,
                    op_b,
                    m,
                    n,
                    k,
                    &raw const alpha,
                    a,
                    lda,
                    b,
                    ldb,
                    &raw const beta,
                    c,
                    ldc,
                )
            },
            op,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "thin cublasDgemmStridedBatched wrapper matching BLAS parameter names"
    )]
    unsafe fn dgemm_strided_batched(
        &self,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        stride_a: i64,
        b: *const f64,
        ldb: i32,
        stride_b: i64,
        beta: f64,
        c: *mut f64,
        ldc: i32,
        stride_c: i64,
        batch_count: i32,
        op: &str,
    ) -> Result<()> {
        // SAFETY: caller guarantees valid device pointers, strides, and batch count.
        check_cublas(
            unsafe {
                (self.api.dgemm_strided_batched)(
                    self.handle,
                    op_a,
                    op_b,
                    m,
                    n,
                    k,
                    &raw const alpha,
                    a,
                    lda,
                    stride_a,
                    b,
                    ldb,
                    stride_b,
                    &raw const beta,
                    c,
                    ldc,
                    stride_c,
                    batch_count,
                )
            },
            op,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "thin cublasDtrsm_v2 wrapper")]
    unsafe fn dtrsm(
        &self,
        side: i32,
        op_a: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
        op: &str,
    ) -> Result<()> {
        // SAFETY: caller guarantees valid device pointers and dimensions.
        check_cublas(
            unsafe {
                (self.api.dtrsm)(
                    self.handle,
                    side,
                    CUBLAS_FILL_MODE_UPPER,
                    op_a,
                    CUBLAS_DIAG_NON_UNIT,
                    m,
                    n,
                    &raw const alpha,
                    a,
                    lda,
                    b,
                    ldb,
                )
            },
            op,
        )
    }

    fn blocked_cholesky_on_device_f64(
        &self,
        d_a: &mut CudaSlice<f64>,
        dim: usize,
        diag_add: f64,
    ) -> Result<()> {
        self.blocked_cholesky_on_device_impl(
            d_a,
            dim,
            diag_add,
            cholesky_panel_lower_f64,
            |h, jb, rem, d, a11, a21, a22| unsafe {
                let (one, neg) = (1.0_f64, -1.0_f64);
                self.dtrsm(
                    CUBLAS_SIDE_LEFT,
                    CUBLAS_OP_T,
                    jb,
                    rem,
                    one,
                    a11,
                    d,
                    a21,
                    d,
                    "cublasDtrsm_v2(chol panel)",
                )?;
                check_cublas(
                    (self.api.dsyrk)(
                        h,
                        CUBLAS_FILL_MODE_UPPER,
                        CUBLAS_OP_T,
                        rem,
                        jb,
                        &raw const neg,
                        a21.cast_const(),
                        d,
                        &raw const one,
                        a22,
                        d,
                    ),
                    "cublasDsyrk_v2(chol trailing)",
                )
            },
        )
    }

    fn blocked_cholesky_on_device_f32(
        &self,
        d_a: &mut CudaSlice<f32>,
        dim: usize,
        diag_add: f32,
    ) -> Result<()> {
        self.blocked_cholesky_on_device_impl(
            d_a,
            dim,
            diag_add,
            cholesky_panel_lower_f32,
            |h, jb, rem, d, a11, a21, a22| unsafe {
                let (one, neg) = (1.0_f32, -1.0_f32);
                check_cublas(
                    (self.api.strsm)(
                        h,
                        CUBLAS_SIDE_LEFT,
                        CUBLAS_FILL_MODE_UPPER,
                        CUBLAS_OP_T,
                        CUBLAS_DIAG_NON_UNIT,
                        jb,
                        rem,
                        &raw const one,
                        a11,
                        d,
                        a21,
                        d,
                    ),
                    "cublasStrsm_v2(chol panel)",
                )?;
                check_cublas(
                    (self.api.ssyrk)(
                        h,
                        CUBLAS_FILL_MODE_UPPER,
                        CUBLAS_OP_T,
                        rem,
                        jb,
                        &raw const neg,
                        a21.cast_const(),
                        d,
                        &raw const one,
                        a22,
                        d,
                    ),
                    "cublasSsyrk_v2(chol trailing)",
                )
            },
        )
    }

    fn blocked_cholesky_on_device_impl<T: Copy + Default>(
        &self,
        d_a: &mut CudaSlice<T>,
        dim: usize,
        diag_add: T,
        panel_chol: fn(&mut [T], usize, T),
        trailing_update: impl Fn(CublasHandle, i32, i32, i32, *const T, *mut T, *mut T) -> Result<()>,
    ) -> Result<()> {
        ensure!(d_a.len() >= dim * dim);
        if dim == 0 {
            return Ok(());
        }
        let dim_i = i32::try_from(dim)?;
        #[expect(
            clippy::useless_vec,
            reason = "keep Cholesky panel buffer off the stack"
        )]
        let mut panel = vec![T::default(); CHOLESKY_PANEL_NB * CHOLESKY_PANEL_NB];
        let (base_u64, _guard) = d_a.device_ptr_mut(&self.stream);
        let base_ptr = base_u64 as *mut T;

        let mut k = 0usize;
        while k < dim {
            let jb = CHOLESKY_PANEL_NB.min(dim - k);
            let p_slice = &mut panel[..jb * jb];
            let p_ptr = p_slice.as_mut_ptr().cast::<c_void>();
            self.panel_memcpy2d::<T>(base_u64, dim, k, jb, p_ptr, true)?;
            panel_chol(p_slice, jb, diag_add);
            self.panel_memcpy2d::<T>(base_u64, dim, k, jb, p_ptr, false)?;

            let rem = dim - (k + jb);
            if rem > 0 {
                // SAFETY: offsets stay within `dim * dim` device allocation.
                let (a11, a21, a22) = unsafe {
                    (
                        base_ptr.add(k * dim + k).cast_const(),
                        base_ptr.add((k + jb) * dim + k),
                        base_ptr.add((k + jb) * dim + (k + jb)),
                    )
                };
                trailing_update(
                    self.handle,
                    i32::try_from(jb)?,
                    i32::try_from(rem)?,
                    dim_i,
                    a11,
                    a21,
                    a22,
                )?;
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
        ensure!(d_in.len() >= dim * dim && d_tmp.len() >= dim * dim && d_out.len() >= dim * dim);
        let n_chunks = dim / 256;
        let (h256_ptr, _gh) = self.d_h256_f64.device_ptr(&self.stream);
        let (in_ptr, _gi) = d_in.device_ptr(&self.stream);
        let (tmp_ptr, _gt) = d_tmp.device_ptr_mut(&self.stream);
        let (out_ptr, _go) = d_out.device_ptr_mut(&self.stream);
        let dim_i = i32::try_from(dim)?;
        // SAFETY: valid device pointers, dimensions, strides, and batch count.
        unsafe {
            self.dgemm(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                256,
                i32::try_from(dim * n_chunks)?,
                256,
                1.0,
                h256_ptr as *const f64,
                256,
                in_ptr as *const f64,
                256,
                0.0,
                tmp_ptr as *mut f64,
                256,
                "cublasDgemm_v2(fwht row)",
            )?;
            let stride_ac = i64::try_from(256 * dim)?;
            self.dgemm_strided_batched(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                dim_i,
                256,
                256,
                alpha,
                tmp_ptr as *const f64,
                dim_i,
                stride_ac,
                h256_ptr as *const f64,
                256,
                0,
                0.0,
                out_ptr as *mut f64,
                dim_i,
                stride_ac,
                i32::try_from(n_chunks)?,
                "cublasDgemmStridedBatched(fwht col)",
            )
        }
    }

    /// On-device `d_out = (1 / seq_len) * lhs_cm @ rhs_cm^T` (`[dim, dim]` `f64`).
    fn cross_cov_on_device_f64(
        &self,
        d_left_cm: &CudaSlice<f64>,
        d_right_cm: &CudaSlice<f64>,
        d_out: &mut CudaSlice<f64>,
        seq_len: usize,
        dim: usize,
        op: &str,
    ) -> Result<()> {
        let (dim_i, seq_i) = (i32::try_from(dim)?, i32::try_from(seq_len)?);
        let (l_ptr, _gl) = d_left_cm.device_ptr(&self.stream);
        let (r_ptr, _gr) = d_right_cm.device_ptr(&self.stream);
        let (o_ptr, _go) = d_out.device_ptr_mut(&self.stream);
        // SAFETY: valid device pointers and dimensions.
        unsafe {
            self.dgemm(
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                dim_i,
                dim_i,
                seq_i,
                1.0 / (seq_len as f64),
                l_ptr as *const f64,
                dim_i,
                r_ptr as *const f64,
                dim_i,
                0.0,
                o_ptr as *mut f64,
                dim_i,
                op,
            )
        }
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
        self.cross_cov_on_device_f64(&d_x, &d_x, &mut d_h, seq_len, dim, "cublasDgemm_v2(H_ffn)")?;
        Ok(self.stream.clone_dtoh(&d_h)?)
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
        // Row-major C = alpha * A^T B <=> Col-major C_cm = alpha * B_cm * A_cm^T.
        self.cross_cov_on_device_f64(&d_b, &d_a, &mut d_c, seq_len, dim, "cublasDgemm_v2(C_qd)")?;
        Ok(self.stream.clone_dtoh(&d_c)?)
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
        {
            let (h256_ptr, _gh) = self.d_h256_f64.device_ptr(&self.stream);
            let (in_ptr, _gi) = d_in.device_ptr(&self.stream);
            let (tmp_ptr, _gt) = d_tmp.device_ptr_mut(&self.stream);
            let (out_ptr, _go) = d_out.device_ptr_mut(&self.stream);
            let stride = i64::try_from(blk_elems)?;
            // SAFETY: valid device buffers, dimensions, strides, and batch count.
            unsafe {
                self.dgemm(
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    256,
                    i32::try_from(n_blocks * 256)?,
                    256,
                    1.0,
                    h256_ptr as *const f64,
                    256,
                    in_ptr as *const f64,
                    256,
                    0.0,
                    tmp_ptr as *mut f64,
                    256,
                    "cublasDgemm_v2(batched 256x256 fwht row)",
                )?;
                self.dgemm_strided_batched(
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    256,
                    256,
                    256,
                    1.0,
                    tmp_ptr as *const f64,
                    256,
                    stride,
                    h256_ptr as *const f64,
                    256,
                    0,
                    0.0,
                    out_ptr as *mut f64,
                    256,
                    stride,
                    i32::try_from(n_blocks)?,
                    "cublasDgemmStridedBatched(batched 256x256 fwht col)",
                )?;
            }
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

    /// Solves `L L^T X = RHS` for `[dim, dim]` row-major `f64` matrices (`l_lower` lower-triangular).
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
        let d_l = self.stream.clone_htod(l_lower)?;
        let mut d_b = self.stream.clone_htod(rhs)?;
        let dim_i = i32::try_from(dim)?;
        {
            let (l_ptr, _gl) = d_l.device_ptr(&self.stream);
            let (b_ptr, _gb) = d_b.device_ptr_mut(&self.stream);
            // SAFETY: valid device buffers and dimensions; `CUBLAS_SIDE_RIGHT = 1`.
            unsafe {
                self.dtrsm(
                    1,
                    CUBLAS_OP_N,
                    dim_i,
                    dim_i,
                    1.0,
                    l_ptr as *const f64,
                    dim_i,
                    b_ptr as *mut f64,
                    dim_i,
                    "cublasDtrsm_v2(ridge forward)",
                )?;
                self.dtrsm(
                    1,
                    CUBLAS_OP_T,
                    dim_i,
                    dim_i,
                    1.0,
                    l_ptr as *const f64,
                    dim_i,
                    b_ptr as *mut f64,
                    dim_i,
                    "cublasDtrsm_v2(ridge backward)",
                )?;
            }
        }
        Ok(self.stream.clone_dtoh(&d_b)?)
    }

    fn fwht_and_chol_on_device_f64(
        &self,
        d_in: &CudaSlice<f64>,
        dim: usize,
        diag_add: f64,
    ) -> Result<Vec<f64>> {
        let mut d_tmp = self.stream.alloc_zeros::<f64>(dim * dim)?;
        let mut d_l = self.stream.alloc_zeros::<f64>(dim * dim)?;
        self.fwht_2d_block256_on_device_f64(d_in, &mut d_tmp, &mut d_l, dim, 1.0)?;
        drop(d_tmp);
        self.blocked_cholesky_on_device_f64(&mut d_l, dim, diag_add)?;
        let mut l_mat = self.stream.clone_dtoh(&d_l)?;
        for i in 0..dim {
            l_mat[i * dim + (i + 1)..(i + 1) * dim].fill(0.0);
        }
        Ok(l_mat)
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
        let trace: f64 = (0..dim).map(|r| h_orig[r * dim + r]).sum();
        let diag_add = f64::from(damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);
        let d_in = self.stream.clone_htod(h_orig)?;
        self.fwht_and_chol_on_device_f64(&d_in, dim, diag_add)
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
        let diag_add =
            f64::from(damp.max(1e-6)) * (sum_sq / (seq_len as f64) / (dim as f64)).max(1e-8);
        let d_x = self.stream.clone_htod(&x_f64)?;
        let mut d_h = self.stream.alloc_zeros::<f64>(dim * dim)?;
        self.cross_cov_on_device_f64(&d_x, &d_x, &mut d_h, seq_len, dim, "cublasDgemm_v2(H_ffn)")?;
        drop(d_x);
        self.fwht_and_chol_on_device_f64(&d_h, dim, diag_add)
    }

    /// Fused on-GPU Cross-Layer Ridge Drift Compensation:
    /// computes `T_rot = I + alpha * H_256 M_delta^T H_256` (`[dim, dim]` row-major `f32`)
    /// where `(H_qq + comp_damp * mean(diag(H_qq)) * I) M_delta = -C_qd`.
    #[expect(
        clippy::too_many_arguments,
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
        ensure!(
            x_q.len() == seq_len * dim && x_ref.len() == seq_len * dim && dim.is_multiple_of(256)
        );
        if seq_len == 0 || dim == 0 || alpha <= 0.0 {
            return Ok(None);
        }

        let (mut dx_f64, mut xq_f64) = (
            Vec::with_capacity(seq_len * dim),
            Vec::with_capacity(seq_len * dim),
        );
        let (mut dx_norm2, mut xref_norm2, mut xq_norm2) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&xq, &xr) in x_q.iter().zip(x_ref) {
            let (xf, rf) = (f64::from(xq), f64::from(xr));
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
        let inv_n = 1.0_f64 / (seq_len as f64);
        let d_xq = self.stream.clone_htod(&xq_f64)?;
        let d_dx = self.stream.clone_htod(&dx_f64)?;

        let (mut d_l, trace) = if let Some(h_qq) = h_qq_opt {
            ensure!(h_qq.len() == dim * dim);
            let tr: f64 = (0..dim).map(|r| h_qq[r * dim + r]).sum();
            (self.stream.clone_htod(h_qq)?, tr)
        } else {
            let mut d_h = self.stream.alloc_zeros::<f64>(dim * dim)?;
            self.cross_cov_on_device_f64(
                &d_xq,
                &d_xq,
                &mut d_h,
                seq_len,
                dim,
                "cublasDgemm_v2(H_ffn)",
            )?;
            (d_h, xq_norm2 * inv_n)
        };
        let diag_add = f64::from(comp_damp.max(1e-6)) * (trace / (dim as f64)).max(1e-8);

        let mut d_c = self.stream.alloc_zeros::<f64>(dim * dim)?;
        self.cross_cov_on_device_f64(
            &d_xq,
            &d_dx,
            &mut d_c,
            seq_len,
            dim,
            "cublasDgemm_v2(C_qd_cm)",
        )?;
        drop(d_xq);
        drop(d_dx);

        self.blocked_cholesky_on_device_f64(&mut d_l, dim, diag_add)?;
        {
            let (l_ptr, _gl) = d_l.device_ptr(&self.stream);
            let (c_ptr, _gc) = d_c.device_ptr_mut(&self.stream);
            // SAFETY: valid device buffers and dimensions.
            unsafe {
                self.dtrsm(
                    CUBLAS_SIDE_LEFT,
                    CUBLAS_OP_T,
                    dim_i,
                    dim_i,
                    -1.0,
                    l_ptr as *const f64,
                    dim_i,
                    c_ptr as *mut f64,
                    dim_i,
                    "cublasDtrsm_v2(comp forward)",
                )?;
                self.dtrsm(
                    CUBLAS_SIDE_LEFT,
                    CUBLAS_OP_N,
                    dim_i,
                    dim_i,
                    1.0,
                    l_ptr as *const f64,
                    dim_i,
                    c_ptr as *mut f64,
                    dim_i,
                    "cublasDtrsm_v2(comp backward)",
                )?;
            }
        }

        let mut d_out = self.stream.alloc_zeros::<f64>(dim * dim)?;
        self.fwht_2d_block256_on_device_f64(&d_c, &mut d_l, &mut d_out, dim, f64::from(alpha))?;
        drop(d_c);
        drop(d_l);

        let mut t_rot_f64 = self.stream.clone_dtoh(&d_out)?;
        for i in 0..dim {
            t_rot_f64[i * dim + i] += 1.0;
        }
        Ok(Some(t_rot_f64.into_iter().map(|v| v as f32).collect()))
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
        let (m_i, k_i, n_i) = (
            i32::try_from(rows)?,
            i32::try_from(inner)?,
            i32::try_from(cols)?,
        );
        let (one, zero) = (1.0_f32, 0.0_f32);
        {
            let ((a_ptr, _ga), (b_ptr, _gb), (c_ptr, _gc)) = (
                d_lhs.device_ptr(&self.stream),
                d_rhs.device_ptr(&self.stream),
                d_out.device_ptr_mut(&self.stream),
            );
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
        drop((d_out, d_rhs, d_lhs));
        self.stream.synchronize()?;
        Ok(out)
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
        let max_exp_per_batch = (256usize * 1024 * 1024 / out_bytes_per_exp.max(1)).clamp(1, 64);
        let max_slots_per_batch = (64usize * 1024 * 1024 / (inter * size_of::<f64>())).max(1);

        let mut results = Vec::with_capacity(non_empty_experts.len());
        let mut batch_x_f64 = Vec::<f64>::new();
        let mut batch_meta = Vec::<(usize, usize, usize)>::new(); // (expert_id, nt, x_elem_off)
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
                        let src =
                            &expert_hidden[slot * inter + col_off..slot * inter + col_off + 256];
                        let dst = &mut batch_x_f64[ch_base + t_i * 256..ch_base + (t_i + 1) * 256];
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
                        self.dgemm_strided_batched(
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            256,
                            256,
                            nt_i,
                            1.0,
                            xe_ptr,
                            256,
                            stride_a,
                            xe_ptr,
                            256,
                            stride_a,
                            0.0,
                            he_ptr,
                            256,
                            stride_c,
                            n_chunks_i,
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
