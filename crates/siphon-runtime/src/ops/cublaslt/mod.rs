//! Portable cuBLASLt dense GEMM backend (`BF16` and rowwise-scaled `FP8-E4M3`).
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

#[cfg(feature = "legacy-qwen4")]
use crate::ops::{linear_fp8::Fp8RawGemm, qwen4::Qwen4Ops};
use crate::{DeviceIn, DeviceOut};

/// Standard `cublasOperation_t` integer values (`0 = N`, `1 = T`).
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

/// Cached heuristic algorithm key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AlgoKind {
    Bf16,
    Fp8OuterVec,
    Fp8UnscaledF32,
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

/// Scratch buffers for dynamic BF16 -> FP8-E4M3 quantization and unscaled F32 GEMM output.
struct Fp8Scratch {
    x_q: CudaSlice<u8>,
    x_scale: CudaSlice<f32>,
    f32_out: CudaSlice<f32>,
}

/// Device pointers for an FP8 GEMM invocation.
#[derive(Clone, Copy)]
struct Fp8LaunchPtrs {
    weight_q: u64,
    weight_scale: u64,
    input_q: u64,
    input_scale: u64,
    out: u64,
}

/// Portable cuBLASLt dense GEMM backend with pre-allocated workspace and algorithm cache.
pub struct CublasLt {
    handle: sys::cublasLtHandle_t,
    workspace: CudaSlice<u8>,
    algo_cache: RefCell<HashMap<AlgoKey, sys::cublasLtMatmulAlgo_t>>,
    fp8_scratch: RefCell<Fp8Scratch>,
    compute_major: i32,
    compute_minor: i32,
    has_fp8_tensor: bool,
    has_fp8_outer_vec: bool,
}

impl fmt::Debug for CublasLt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasLt")
            .field("compute_cap", &(self.compute_major, self.compute_minor))
            .field("workspace_bytes", &self.workspace.len())
            .field("has_fp8_tensor", &self.has_fp8_tensor)
            .field("has_fp8_outer_vec", &self.has_fp8_outer_vec)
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

/// Probes whether `cublasLtMatmulAlgoGetHeuristic` supports FP8 `TN` GEMM with the given scale
/// mode and output type on the active GPU.
fn probe_fp8_support(
    handle: sys::cublasLtHandle_t,
    workspace_bytes: usize,
    outer_vec: bool,
) -> bool {
    let Ok(desc) = MatmulDesc::new_tn() else {
        return false;
    };
    if outer_vec {
        let mode =
            sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F as u32;
        let dummy_ptr: u64 = 0x10000;
        if desc
            .set_attr(
                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                &mode,
            )
            .is_err()
            || desc
                .set_attr(
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    &mode,
                )
                .is_err()
            || desc
                .set_attr(
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &dummy_ptr,
                )
                .is_err()
            || desc
                .set_attr(
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &dummy_ptr,
                )
                .is_err()
        {
            return false;
        }
    }
    let out_dt = if outer_vec {
        sys::cudaDataType_t::CUDA_R_16BF
    } else {
        sys::cudaDataType_t::CUDA_R_32F
    };
    let (Ok(a_layout), Ok(b_layout), Ok(c_layout), Ok(pref)) = (
        MatrixLayout::new(sys::cudaDataType_t::CUDA_R_8F_E4M3, 256, 256, 256),
        MatrixLayout::new(sys::cudaDataType_t::CUDA_R_8F_E4M3, 256, 16, 256),
        MatrixLayout::new(out_dt, 256, 16, 256),
        MatmulPref::new(workspace_bytes),
    ) else {
        return false;
    };
    let mut results: [MaybeUninit<sys::cublasLtMatmulHeuristicResult_t>; 1] =
        [MaybeUninit::uninit()];
    let mut count: i32 = 0;
    // SAFETY: all handles are valid and `results` holds 1 slot.
    let status = unsafe {
        sys::cublasLtMatmulAlgoGetHeuristic(
            handle,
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
    };
    status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS && count > 0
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

    /// Creates a new cuBLASLt handle, probes FP8 capabilities, and pre-allocates its workspace.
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
        let arch_has_fp8 = major > 8 || (major == 8 && minor >= 9);
        let has_fp8_outer_vec = arch_has_fp8 && probe_fp8_support(handle, workspace_bytes, true);
        let has_fp8_tensor = arch_has_fp8
            && (has_fp8_outer_vec || probe_fp8_support(handle, workspace_bytes, false));
        let x_q = stream
            .alloc_zeros::<u8>(16)
            .context("allocating initial cuBLASLt FP8 input scratch")?;
        let x_scale = stream
            .alloc_zeros::<f32>(1)
            .context("allocating initial cuBLASLt FP8 scale scratch")?;
        let f32_out = stream
            .alloc_zeros::<f32>(16)
            .context("allocating initial cuBLASLt FP8 F32 scratch")?;
        Ok(Self {
            handle,
            workspace,
            algo_cache: RefCell::new(HashMap::new()),
            fp8_scratch: RefCell::new(Fp8Scratch {
                x_q,
                x_scale,
                f32_out,
            }),
            compute_major: major,
            compute_minor: minor,
            has_fp8_tensor,
            has_fp8_outer_vec,
        })
    }

    /// Whether the active GPU supports FP8-E4M3 Tensor Core cuBLASLt GEMM (`sm_89+`).
    #[must_use]
    pub const fn supports_fp8(&self) -> bool {
        self.has_fp8_tensor
    }

    /// Whether the active GPU supports hardware-fused `OUTER_VEC_32F` FP8 epilogue scaling
    /// (Hopper `sm_90` / Datacenter Blackwell `sm_100`; consumer `sm_89`/`sm_120` automatically
    /// uses unscaled FP8 -> F32 + `qwen4_scale_f32_to_bf16`).
    #[must_use]
    pub const fn supports_fp8_outer_vec(&self) -> bool {
        self.has_fp8_outer_vec
    }

    /// Pre-allocates dynamic BF16 -> FP8 quantization scratch and F32 output scratch so
    /// subsequent calls inside CUDA graph capture never allocate.
    ///
    /// # Errors
    ///
    /// Returns an error if device allocation fails.
    pub fn reserve_fp8_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_x_elems: usize,
        max_rows: usize,
        max_out_elems: usize,
    ) -> anyhow::Result<()> {
        let mut scratch = self.fp8_scratch.borrow_mut();
        if scratch.x_q.len() < max_x_elems {
            scratch.x_q = stream
                .alloc_zeros::<u8>(max_x_elems)
                .context("growing cuBLASLt FP8 input buffer")?;
        }
        if scratch.x_scale.len() < max_rows {
            scratch.x_scale = stream
                .alloc_zeros::<f32>(max_rows)
                .context("growing cuBLASLt FP8 scale buffer")?;
        }
        if !self.has_fp8_outer_vec && scratch.f32_out.len() < max_out_elems {
            scratch.f32_out = stream
                .alloc_zeros::<f32>(max_out_elems)
                .context("growing cuBLASLt FP8 F32 output buffer")?;
        }
        Ok(())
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

    /// Row-major `out[m, n] = diag(x_scale) * (x_q[m, k] @ w_q[n, k]^T) * diag(w_scale)`
    /// with FP8-E4M3 operands, F32 accumulation, and BF16 output.
    ///
    /// Uses fused `OUTER_VEC_32F` epilogue scaling where supported (`sm_90`/`sm_100`), and
    /// unscaled FP8 -> F32 followed by [`Qwen4Ops::scale_f32_to_bf16`] everywhere else
    /// (`sm_89`, `sm_120`).
    ///
    /// # Errors
    ///
    /// Returns an error if the device lacks FP8 cuBLASLt support, dimensions are unaligned
    /// (`k % 16 != 0` or `n % 16 != 0`), or cuBLASLt returns an error.
    #[cfg(feature = "legacy-qwen4")]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors FP8 rowwise GEMM operands, scales, and dimensions"
    )]
    pub fn gemm_fp8_rowwise(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        w_q: &impl DeviceIn<u8>,
        w_scale: &impl DeviceIn<f32>,
        x_q: &impl DeviceIn<u8>,
        x_scale: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let w_q = w_q.view();
        let w_scale = w_scale.view();
        let x_q = x_q.view();
        let x_scale = x_scale.view();
        let mut out = out.view_mut();
        ensure!(w_q.len() >= n * k, "w_q len {} < {n}*{k}", w_q.len());
        ensure!(w_scale.len() >= n, "w_scale len {} < {n}", w_scale.len());
        ensure!(x_q.len() >= m * k, "x_q len {} < {m}*{k}", x_q.len());
        ensure!(x_scale.len() >= m, "x_scale len {} < {m}", x_scale.len());
        ensure!(out.len() >= m * n, "out len {} < {m}*{n}", out.len());
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let (weight_q, _) = w_q.device_ptr(stream);
        let (weight_scale, _) = w_scale.device_ptr(stream);
        let (input_q, _) = x_q.device_ptr(stream);
        let (input_scale, _) = x_scale.device_ptr(stream);

        if self.has_fp8_outer_vec {
            let (out_ptr, _) = out.device_ptr_mut(stream);
            return self.launch_fp8_outer_vec(
                stream,
                Fp8LaunchPtrs {
                    weight_q,
                    weight_scale,
                    input_q,
                    input_scale,
                    out: out_ptr,
                },
                m,
                n,
                k,
            );
        }

        let mut scratch = self.fp8_scratch.borrow_mut();
        if scratch.f32_out.len() < m * n {
            scratch.f32_out = stream
                .alloc_zeros::<f32>(m * n)
                .context("growing cuBLASLt FP8 F32 output buffer")?;
        }
        let (f32_ptr, _) = scratch.f32_out.device_ptr_mut(stream);
        self.launch_fp8_unscaled_f32(stream, weight_q, input_q, f32_ptr, m, n, k)?;
        let raw_view = scratch.f32_out.slice(..m * n);
        ops.scale_f32_to_bf16(stream, &raw_view, &x_scale, &w_scale, &mut out, m, n)
    }

    /// Runs a batch of FP8 dense projections `out = x @ weight^T` via dynamic per-row FP8 input
    /// quantization (`ops.quantize_fp8_rows`) followed by `cuBLASLt` FP8 matmul.
    ///
    /// Products sharing the same input pointer reuse the quantized input buffer without
    /// re-quantizing.
    ///
    /// # Errors
    ///
    /// Returns an error if quantization or `cuBLASLt` matmul fails.
    #[cfg(feature = "legacy-qwen4")]
    pub fn gemm_fp8_raw_batch(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        products: &mut [Fp8RawGemm<'_>],
        m: usize,
    ) -> anyhow::Result<()> {
        if products.is_empty() || m == 0 {
            return Ok(());
        }
        let k = products[0].k;
        let max_n = products.iter().map(|p| p.rows).max().unwrap_or(0);
        self.reserve_fp8_scratch(stream, m * k, m, m * max_n)?;
        let mut last_x_ptr: Option<u64> = None;

        for p in products.iter_mut() {
            ensure!(p.k == k, "batch k mismatch: {} != {k}", p.k);
            let (x_ptr, _) = p.x.device_ptr(stream);
            if last_x_ptr != Some(x_ptr) {
                let mut scratch = self.fp8_scratch.borrow_mut();
                let Fp8Scratch { x_q, x_scale, .. } = &mut *scratch;
                let mut x_q_mut = x_q.slice_mut(..m * k);
                let mut x_scale_mut = x_scale.slice_mut(..m);
                ops.quantize_fp8_rows(stream, &p.x, &mut x_q_mut, &mut x_scale_mut, m, k)?;
                last_x_ptr = Some(x_ptr);
            }

            let n = p.rows;
            let (weight_q, _) = p.values.device_ptr(stream);
            let (weight_scale, _) = p.scales.device_ptr(stream);
            let mut scratch = self.fp8_scratch.borrow_mut();
            let Fp8Scratch {
                x_q,
                x_scale,
                f32_out,
            } = &mut *scratch;
            let (input_q, _) = x_q.device_ptr(stream);
            let (input_scale, _) = x_scale.device_ptr(stream);

            if self.has_fp8_outer_vec {
                let (out_ptr, _) = p.out.device_ptr_mut(stream);
                self.launch_fp8_outer_vec(
                    stream,
                    Fp8LaunchPtrs {
                        weight_q,
                        weight_scale,
                        input_q,
                        input_scale,
                        out: out_ptr,
                    },
                    m,
                    n,
                    k,
                )?;
            } else {
                let (f32_ptr, _) = f32_out.device_ptr_mut(stream);
                self.launch_fp8_unscaled_f32(stream, weight_q, input_q, f32_ptr, m, n, k)?;
                let raw_view = f32_out.slice(..m * n);
                let scale_view = x_scale.slice(..m);
                ops.scale_f32_to_bf16(stream, &raw_view, &scale_view, &p.scales, &mut p.out, m, n)?;
            }
        }
        Ok(())
    }

    fn validate_fp8_dims(&self, n: usize, k: usize) -> anyhow::Result<()> {
        ensure!(
            self.has_fp8_tensor,
            "cuBLASLt FP8 requires sm_89+ (found sm_{}{})",
            self.compute_major,
            self.compute_minor
        );
        ensure!(
            k.is_multiple_of(16) && n.is_multiple_of(16),
            "cuBLASLt FP8 requires k ({k}) and n ({n}) divisible by 16"
        );
        Ok(())
    }

    fn launch_fp8_outer_vec(
        &self,
        stream: &CudaStream,
        ptrs: Fp8LaunchPtrs,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        self.validate_fp8_dims(n, k)?;
        let desc = MatmulDesc::new_tn()?;
        let outer_vec =
            sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F as u32;
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
            &outer_vec,
        )?;
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
            &outer_vec,
        )?;
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &ptrs.weight_scale,
        )?;
        desc.set_attr(
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &ptrs.input_scale,
        )?;
        let a_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_8F_E4M3,
            u64::try_from(k)?,
            u64::try_from(n)?,
            i64::try_from(k)?,
        )?;
        let b_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_8F_E4M3,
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
            kind: AlgoKind::Fp8OuterVec,
            m,
            n,
            k,
        };
        let algo = self.lookup_or_search_algo(key, &desc, &a_layout, &b_layout, &c_layout)?;
        self.exec_matmul(
            stream,
            &desc,
            &a_layout,
            &b_layout,
            &c_layout,
            &algo,
            ptrs.weight_q,
            ptrs.input_q,
            ptrs.out,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw device pointers and GEMM shape"
    )]
    fn launch_fp8_unscaled_f32(
        &self,
        stream: &CudaStream,
        weight_q: u64,
        input_q: u64,
        f32_out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        self.validate_fp8_dims(n, k)?;
        let desc = MatmulDesc::new_tn()?;
        let a_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_8F_E4M3,
            u64::try_from(k)?,
            u64::try_from(n)?,
            i64::try_from(k)?,
        )?;
        let b_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_8F_E4M3,
            u64::try_from(k)?,
            u64::try_from(m)?,
            i64::try_from(k)?,
        )?;
        let c_layout = MatrixLayout::new(
            sys::cudaDataType_t::CUDA_R_32F,
            u64::try_from(n)?,
            u64::try_from(m)?,
            i64::try_from(n)?,
        )?;
        let key = AlgoKey {
            kind: AlgoKind::Fp8UnscaledF32,
            m,
            n,
            k,
        };
        let algo = self.lookup_or_search_algo(key, &desc, &a_layout, &b_layout, &c_layout)?;
        self.exec_matmul(
            stream, &desc, &a_layout, &b_layout, &c_layout, &algo, weight_q, input_q, f32_out,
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
