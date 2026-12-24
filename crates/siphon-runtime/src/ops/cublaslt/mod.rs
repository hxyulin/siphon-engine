//! Portable cuBLASLt dense BF16 GEMM backend.
//!
//! Used as a fallback on GPU architectures without hand-tuned Siphon MMA/TMA kernels
//! (`cfg!(cublas_fallback)`), or when explicitly selected at runtime via
//! `SIPHON_GEMM_BACKEND=cublaslt` for A/B benchmarking and correctness verification.
//!
//! Because `cudarc` loads `libcublasLt.so` lazily via `dynamic-loading`, the default
//! hand-tuned `sm_120a`/`sm_89` path never opens `libcublasLt.so` unless this backend
//! is constructed.
//!
//! Every `cublasLtMatmul` call uses a pre-allocated device workspace (`32 MiB` on
//! Hopper/Blackwell, `4 MiB` on Ampere/Ada) and caches heuristic `cublasLtMatmulAlgo_t`
//! descriptors by `(kind, m, n, k)` so warm-up and CUDA-graph-captured decode/verify
//! steps execute without allocations or repeated heuristic searches.

use std::{
    cell::RefCell,
    collections::HashMap,
    env,
    ffi::c_void,
    fmt,
    mem::{self, MaybeUninit},
    ptr,
    sync::Arc,
};

use anyhow::{Context as _, ensure};
use cudarc::{
    cublaslt::{result, sys},
    driver::{CudaSlice, CudaStream, DevicePtr as _, DevicePtrMut as _, sys::CUdevice_attribute},
};
use half::bf16;

use crate::{DeviceIn, DeviceOut};

/// Standard `cublasOperation_t` integer values (`0 = N`, `1 = T`).
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

/// Cached heuristic algorithm key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AlgoKind {
    Bf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AlgoKey {
    kind: AlgoKind,
    m: usize,
    n: usize,
    k: usize,
}

/// RAII wrapper around `cublasLtMatrixLayout_t`.
struct MatrixLayout(sys::cublasLtMatrixLayout_t);

impl MatrixLayout {
    fn new(dtype: sys::cudaDataType, rows: u64, cols: u64, ld: i64) -> anyhow::Result<Self> {
        let handle = result::create_matrix_layout(dtype, rows, cols, ld).map_err(|e| {
            anyhow::anyhow!("cublasLtMatrixLayoutCreate({rows}x{cols}, ld={ld}): {e}")
        })?;
        Ok(Self(handle))
    }
}

impl Drop for MatrixLayout {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matrix_layout` and is destroyed once.
        let _ = unsafe { result::destroy_matrix_layout(self.0) };
    }
}

/// RAII wrapper around `cublasLtMatmulDesc_t`.
struct MatmulDesc(sys::cublasLtMatmulDesc_t);

impl MatmulDesc {
    fn new_tn() -> anyhow::Result<Self> {
        let handle = result::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cudaDataType_t::CUDA_R_32F,
        )
        .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescCreate: {e}"))?;
        let desc = Self(handle);
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            &CUBLAS_OP_T,
        )?;
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            &CUBLAS_OP_N,
        )?;
        Ok(desc)
    }

    fn set_attr<T>(
        &self,
        attr: sys::cublasLtMatmulDescAttributes_t,
        value: &T,
    ) -> anyhow::Result<()> {
        // SAFETY: `self.0` is valid and `value` has the attribute's exact ABI size.
        unsafe {
            result::set_matmul_desc_attribute(
                self.0,
                attr,
                ptr::from_ref(value).cast::<c_void>(),
                mem::size_of::<T>(),
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulDescSetAttribute({attr:?}): {e}"))
        }
    }
}

impl Drop for MatmulDesc {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matmul_desc` and is destroyed once.
        let _ = unsafe { result::destroy_matmul_desc(self.0) };
    }
}

/// RAII wrapper around `cublasLtMatmulPreference_t`.
struct MatmulPref(sys::cublasLtMatmulPreference_t);

impl MatmulPref {
    fn new(workspace_bytes: usize) -> anyhow::Result<Self> {
        let handle = result::create_matmul_pref()
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceCreate: {e}"))?;
        let pref = Self(handle);
        // SAFETY: `pref.0` is valid and `workspace_bytes` is a `usize` (`size_t`).
        unsafe {
            result::set_matmul_pref_attribute(
                pref.0,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ptr::from_ref(&workspace_bytes).cast::<c_void>(),
                mem::size_of::<usize>(),
            )
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulPreferenceSetAttribute: {e}"))?;
        }
        Ok(pref)
    }
}

impl Drop for MatmulPref {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `create_matmul_pref` and is destroyed once.
        let _ = unsafe { result::destroy_matmul_pref(self.0) };
    }
}

/// Portable cuBLASLt dense GEMM backend with pre-allocated workspace and algorithm cache.
pub struct CublasLt {
    handle: sys::cublasLtHandle_t,
    workspace: CudaSlice<u8>,
    algo_cache: RefCell<HashMap<AlgoKey, sys::cublasLtMatmulAlgo_t>>,
    compute_major: i32,
    compute_minor: i32,
}

impl fmt::Debug for CublasLt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasLt")
            .field("compute_cap", &(self.compute_major, self.compute_minor))
            .field("workspace_bytes", &self.workspace.len())
            .field("cached_algos", &self.algo_cache.borrow().len())
            .finish_non_exhaustive()
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `cublasLtCreate` and is destroyed once.
            let _ = unsafe { result::destroy_handle(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl CublasLt {
    /// Returns whether the cuBLASLt fallback backend should be active: true when built for a
    /// non-hand-tuned target (`cfg!(cublas_fallback)`) or when `SIPHON_GEMM_BACKEND` is set to
    /// `"cublaslt"` / `"cublas"`.
    #[must_use]
    pub fn should_use() -> bool {
        if crate::gpu::is_cublas_fallback() {
            return true;
        }
        env::var("SIPHON_GEMM_BACKEND")
            .is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "cublaslt" | "cublas"))
    }

    /// Creates a new cuBLASLt handle and pre-allocates its workspace.
    ///
    /// # Errors
    ///
    /// Returns an error if `libcublasLt` cannot create a handle or workspace allocation fails.
    pub fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        let major = stream
            .context()
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .context("reading device compute capability major")?;
        let minor = stream
            .context()
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .context("reading device compute capability minor")?;
        let handle = result::create_handle().map_err(|e| {
            anyhow::anyhow!("cublasLtCreate failed (is libcublasLt installed?): {e}")
        })?;
        // NVIDIA recommends 32 MiB workspace on Hopper/Blackwell (`sm_90+`) and 4 MiB on Ampere/Ada.
        let workspace_bytes = if major >= 9 {
            32 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        let workspace = stream
            .alloc_zeros::<u8>(workspace_bytes)
            .context("allocating cuBLASLt workspace")?;
        Ok(Self {
            handle,
            workspace,
            algo_cache: RefCell::new(HashMap::new()),
            compute_major: major,
            compute_minor: minor,
        })
    }

    /// Row-major `out[m, n] = x[m, k] @ weight[n, k]^T` with BF16 operands and F32 accumulation.
    ///
    /// # Errors
    ///
    /// Returns an error on dimension mismatch or if cuBLASLt finds no valid algorithm.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors GEMM operand pointers and dimensions"
    )]
    pub fn gemm_bf16(
        &self,
        stream: &CudaStream,
        weight: &impl DeviceIn<bf16>,
        input: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let weight_view = weight.view();
        let input_view = input.view();
        let mut out_view = out.view_mut();
        ensure!(
            weight_view.len() >= n * k,
            "weight len {} < {n}*{k}",
            weight_view.len()
        );
        ensure!(
            input_view.len() >= m * k,
            "input len {} < {m}*{k}",
            input_view.len()
        );
        ensure!(
            out_view.len() >= m * n,
            "out len {} < {m}*{n}",
            out_view.len()
        );
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let (weight_ptr, _) = weight_view.device_ptr(stream);
        let (input_ptr, _) = input_view.device_ptr(stream);
        let (out_ptr, _) = out_view.device_ptr_mut(stream);
        // SAFETY: slice bounds validated above.
        unsafe { self.gemm_bf16_raw_ptrs(stream, weight_ptr, input_ptr, out_ptr, m, n, k) }
    }

    /// Raw device-pointer variant of [`Self::gemm_bf16`]: computes row-major
    /// `out[m, n] = input[m, k] @ weight[n, k]^T` with BF16 operands and F32 accumulation.
    ///
    /// # Safety
    ///
    /// `weight_ptr` (`n * k` BF16), `input_ptr` (`m * k` BF16), and `out_ptr` (`m * n` BF16) must
    /// be valid device pointers accessible on `stream`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw GEMM device pointers and dimensions"
    )]
    pub unsafe fn gemm_bf16_raw_ptrs(
        &self,
        stream: &CudaStream,
        weight_ptr: u64,
        input_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        // Col-major transpose identity: out^T[n, m] = weight[k, n]^T @ input[k, m].
        let desc = MatmulDesc::new_tn()?;
        let a_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_16BF,
            u64::try_from(k)?,
            u64::try_from(n)?,
            i64::try_from(k)?,
        )?;
        let b_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_16BF,
            u64::try_from(k)?,
            u64::try_from(m)?,
            i64::try_from(k)?,
        )?;
        let c_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_16BF,
            u64::try_from(n)?,
            u64::try_from(m)?,
            i64::try_from(n)?,
        )?;

        let key = AlgoKey {
            kind: AlgoKind::Bf16,
            m,
            n,
            k,
        };
        let algo = self.lookup_or_search_algo(key, &desc, &a_layout, &b_layout, &c_layout)?;
        self.exec_matmul(
            stream, &desc, &a_layout, &b_layout, &c_layout, &algo, weight_ptr, input_ptr, out_ptr,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper around cublasLtMatmul"
    )]
    fn exec_matmul(
        &self,
        stream: &CudaStream,
        desc: &MatmulDesc,
        a_layout: &MatrixLayout,
        b_layout: &MatrixLayout,
        c_layout: &MatrixLayout,
        algo: &sys::cublasLtMatmulAlgo_t,
        a_ptr: u64,
        b_ptr: u64,
        out_ptr: u64,
    ) -> anyhow::Result<()> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let (workspace_ptr, _) = self.workspace.device_ptr(stream);
        // SAFETY: all pointers, layouts, and workspace stay live on `stream`.
        unsafe {
            sys::cublasLtMatmul(
                self.handle,
                desc.0,
                ptr::from_ref(&alpha).cast::<c_void>(),
                a_ptr as *const c_void,
                a_layout.0,
                b_ptr as *const c_void,
                b_layout.0,
                ptr::from_ref(&beta).cast::<c_void>(),
                out_ptr as *const c_void,
                c_layout.0,
                out_ptr as *mut c_void,
                c_layout.0,
                ptr::from_ref(algo),
                workspace_ptr as *mut c_void,
                self.workspace.len(),
                stream.cu_stream().cast(),
            )
            .result()
            .map_err(|e| anyhow::anyhow!("cublasLtMatmul failed: {e}"))
        }
    }

    fn lookup_or_search_algo(
        &self,
        key: AlgoKey,
        desc: &MatmulDesc,
        a_layout: &MatrixLayout,
        b_layout: &MatrixLayout,
        c_layout: &MatrixLayout,
    ) -> anyhow::Result<sys::cublasLtMatmulAlgo_t> {
        if let Some(&algo) = self.algo_cache.borrow().get(&key) {
            return Ok(algo);
        }
        let pref = MatmulPref::new(self.workspace.len())?;
        let mut results: [MaybeUninit<sys::cublasLtMatmulHeuristicResult_t>; 1] =
            [MaybeUninit::uninit()];
        let mut count: i32 = 0;
        // SAFETY: descriptors and layouts are valid; `results` has capacity 1.
        unsafe {
            sys::cublasLtMatmulAlgoGetHeuristic(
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
            .map_err(|e| anyhow::anyhow!("cublasLtMatmulAlgoGetHeuristic({key:?}): {e}"))?;
        }
        ensure!(
            count > 0,
            "cublasLtMatmulAlgoGetHeuristic returned 0 algorithms for {key:?}"
        );
        // SAFETY: `count > 0` guarantees element 0 was initialized by cuBLASLt.
        let heur = unsafe { results[0].assume_init() };
        self.algo_cache.borrow_mut().insert(key, heur.algo);
        Ok(heur.algo)
    }
}
