//! Matrix-vector products with FP8 E4M3 weights for decode (`src/ops/linear_fp8/linear_fp8.cu`).
//!
//! [`LinearFp8::quantize`] turns a BF16 weight into an [`Fp8Matrix`]: E4M3 values with one
//! F32 scale per row, `amax / 448`. [`LinearFp8::gemv`] then runs a batch of products
//! `out = weight @ x` as [`crate::ops::linear::Linear::gemv_bf16`] does, with BF16 inputs
//! and outputs and F32 accumulation, reading half the weight bytes. A [`Start`] picks
//! whether a launch overlaps the previous kernel, as for the BF16 GEMV.
//!
//! For prefill, [`LinearFp8::gemm`] runs matrix products `out = x @ weight^T` on FP8 tensor
//! cores, with `x` quantized to MXFP8 first (see `src/ops/linear_fp8/linear_fp8.cu`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    DevicePtrMut as _, LaunchConfig, PushKernelArg as _,
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{ArenaBuf, ArenaSlice, Cubins, KernelArgs, cubin},
    ops::linear::{Prefetch, Start, launch_by_value},
};

/// Products one launch accepts, `kMaxSegments` in the kernel.
pub const MAX_PRODUCTS: usize = 8;
/// Threads per block, `kThreads` in the kernel.
const THREADS: u32 = 128;
/// Rows per block of every entry point: 4 warps of 2 rows.
const ROWS_PER_BLOCK: usize = 8;
/// Rows of an [`Fp8Matrix`] round up to a multiple of this, which `ROWS_PER_BLOCK`
/// divides, so no load leaves the matrix.
const ROW_PAD: usize = 32;
const _: () = assert!(ROW_PAD == siphon::memory::FP8_ROW_PAD);

/// A weight `[rows, k]` as E4M3 bytes `[padded_rows, k]` followed by one F32 scale per
/// padded row, in one device buffer. Padding rows are zero.
#[derive(Debug)]
pub struct Fp8Matrix {
    data: CudaSlice<u8>,
    rows: usize,
    k: usize,
}

impl Fp8Matrix {
    /// Number of logical weight rows, excluding padding.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Inner dimension of the weight, in elements per row.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    fn padded_rows(&self) -> usize {
        self.rows.next_multiple_of(ROW_PAD)
    }

    /// The whole buffer: values, padding and scales.
    #[must_use]
    pub fn buffer(&self) -> &CudaSlice<u8> {
        &self.data
    }

    /// Device bytes the matrix takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The E4M3 values `[rows, k]`, as bytes.
    #[must_use]
    pub fn values(&self) -> CudaView<'_, u8> {
        self.data.slice(..self.rows * self.k)
    }

    /// The scales of the rows, as the F32 values' little-endian bytes.
    #[must_use]
    pub fn scales(&self) -> CudaView<'_, u8> {
        let start = self.padded_rows() * self.k;
        self.data.slice(start..start + 4 * self.rows)
    }
}

/// One product `out = weight @ x` of a batch.
pub struct Fp8Gemv<'a> {
    weight: &'a Fp8Matrix,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> Fp8Gemv<'a> {
    /// `x` has `weight.k()` elements and `out` `weight.rows()`.
    pub fn new(
        weight: &'a Fp8Matrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight,
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Kernel parameter: one segment per product, as `Segment` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Segment {
    w: u64,
    scale: u64,
    x: u64,
    out: u64,
    rows: i32,
    block_end: i32,
}

/// Kernel parameter, as `Batch` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Batch {
    seg: [Segment; MAX_PRODUCTS],
    count: i32,
    pdl: i32,
}

/// One entry point and the `k` it serves.
#[derive(Debug)]
struct Entry {
    k: usize,
    function: CudaFunction,
}

/// A weight `[rows, k]` in MXFP8 format: E4M3 bytes `[padded_rows, k]` followed by one
/// UE8M0 scale byte per 32 values `[padded_rows, k / 32]`, in one device buffer. Padding
/// rows are zero. Used for `W_o` under `--output-projection mxfp8` and `--prefill-dense fp8`,
/// where per-32 block scales preserve outlier head precision that per-row F32 scales lose.
#[derive(Debug)]
pub struct Mxfp8Matrix {
    data: CudaSlice<u8>,
    rows: usize,
    k: usize,
}

impl Mxfp8Matrix {
    /// Number of logical weight rows, excluding padding.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Inner dimension of the weight, in elements per row.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    fn padded_rows(&self) -> usize {
        self.rows.next_multiple_of(ROW_PAD)
    }

    /// The whole buffer: values, padding and scales.
    #[must_use]
    pub fn buffer(&self) -> &CudaSlice<u8> {
        &self.data
    }

    /// Device bytes the matrix takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The E4M3 values `[rows, k]`, as bytes.
    #[must_use]
    pub fn values(&self) -> CudaView<'_, u8> {
        self.data.slice(..self.rows * self.k)
    }

    /// The UE8M0 scales `[rows, k / 32]`, as bytes.
    #[must_use]
    pub fn scales(&self) -> CudaView<'_, u8> {
        let start = self.padded_rows() * self.k;
        self.data.slice(start..start + self.rows * (self.k / 32))
    }
}

/// One product `out = weight @ x` of an MXFP8 GEMV batch.
pub struct Mxfp8Gemv<'a> {
    weight: &'a Mxfp8Matrix,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> Mxfp8Gemv<'a> {
    /// `x` has `weight.k()` elements and `out` `weight.rows()`.
    pub fn new(
        weight: &'a Mxfp8Matrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight,
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Tile variants of one FP8 GEMM family (`128x128`, `64x128`, `64x64`, `32x64`), deterministic
/// split-K (`32x64_splitk`), and Blackwell `sm_120a` TMA warp-specialized kernels (`128x128`,
/// `128x256`, `64x128`), along with each variant's dynamic shared-memory budget.
#[derive(Debug)]
struct GemmFamily {
    large: CudaFunction,
    large_shared: u32,
    med: CudaFunction,
    med_shared: u32,
    small: CudaFunction,
    small_shared: u32,
    narrow: CudaFunction,
    narrow_splitk: CudaFunction,
    narrow_shared: u32,
    thin: CudaFunction,
    thin_splitk: CudaFunction,
    thin_shared: u32,
    tma_128x128: CudaFunction,
    tma_128x128_shared: u32,
    tma_128x192: CudaFunction,
    tma_128x192_shared: u32,
}

/// CUDA entry points for FP8 weight conversion and matrix products.
#[derive(Debug)]
pub struct LinearFp8 {
    entries: Vec<Entry>,
    mxfp8_entries: Vec<Entry>,
    quantize: CudaFunction,
    /// `gemm_fp8_{128x128,64x64,32x64}` (per-row F32 weight scales).
    gemm: GemmFamily,
    /// `gemm_mxfp8_{128x128,64x64,32x64}` (per-32 UE8M0 weight scales).
    gemm_mxfp8: GemmFamily,
    /// `gemm_fp8_128x128_argmax` (fused LM head + tile argmax).
    gemm_argmax: CudaFunction,
    /// `quantize_rows_mxfp8_dense`: per-32 MXFP8 quantization (weights on all arches, inputs on sm_120a).
    quantize_rows: CudaFunction,
    /// `quantize_rows_mxfp8_dense_batch`: batched PDL-aware MXFP8 activation quantization.
    quantize_rows_batch: CudaFunction,
    /// `quantize_rows_mxfp8_dense_batch_row`: 1-row/CTA batched MXFP8 quantizer for `m <= 128`.
    quantize_rows_batch_row: CudaFunction,
    /// `quantize_rows_fp8_dense`: per-row E4M3 + F32 scale quantization for sm_89 Ada FP8 GEMMs.
    quantize_rows_fp8: CudaFunction,
    /// `quantize_rows_fp8_dense_batch`: batched per-row FP8 activation quantization for sm_89.
    quantize_rows_fp8_batch: CudaFunction,
    /// Scratch partials (`SPLITK_PARTIAL_FLOATS`) and self-resetting tile counters for split-K.
    splitk_partials: CudaSlice<f32>,
    splitk_counters: CudaSlice<u32>,
    /// Persistent Stream-K partials (`sms * 128 * 256` floats) and self-resetting ready flags.
    #[cfg_attr(sm89, expect(dead_code, reason = "TMA Stream-K is sm_120a only"))]
    streamk_partials: CudaSlice<f32>,
    #[cfg_attr(sm89, expect(dead_code, reason = "TMA Stream-K is sm_120a only"))]
    streamk_flags: CudaSlice<u32>,
    /// Multiprocessor count, for picking tile shapes and split-K factors.
    sms: usize,
}

/// Tile shapes, threads, and dynamic shared memory of the FP8/MXFP8 GEMM kernels
/// (3 stages of `bm` x rows and `bn` W rows of 128 bytes plus `bm` x row scales, and `bn` W
/// block scales for MXFP8 on `128x128`, `64x128`, and `32x64`).
pub const GEMM_TILE: usize = 128;
const GEMM_THREADS: u32 = 256;
const GEMM_SHARED: u32 = 3 * (2 * 128 * 128 + 128 * 4);
const GEMM_MXFP8_SHARED: u32 = 3 * (2 * 128 * 128 + 2 * 128 * 4);
const GEMM_MED_M: usize = 64;
const GEMM_MED_N: usize = 128;
const GEMM_MED_SHARED: u32 = 3 * ((64 + 128) * 128 + 64 * 4);
const GEMM_MXFP8_MED_SHARED: u32 = 3 * ((64 + 128) * 128 + (64 + 128) * 4);
const GEMM_SMALL_TILE: usize = 64;
const GEMM_SMALL_THREADS: u32 = 128;
const GEMM_SMALL_SHARED: u32 = 3 * (2 * 64 * 128 + 64 * 4);
const GEMM_NARROW_M: usize = 64;
const GEMM_NARROW_N: usize = 32;
const GEMM_NARROW_SHARED: u32 = 3 * ((64 + 32) * 128 + 64 * 4);
const GEMM_MXFP8_NARROW_SHARED: u32 = 3 * ((64 + 32) * 128 + (64 + 32) * 4);
const GEMM_THIN_M: usize = 32;
const GEMM_THIN_N: usize = 64;
const GEMM_THIN_SHARED: u32 = 3 * ((32 + 64) * 128 + 32 * 4);
const GEMM_MXFP8_THIN_SHARED: u32 = 3 * ((32 + 64) * 128 + (32 + 64) * 4);
/// Blackwell sm_120a TMA warp-specialized dense GEMM constants:
/// - `128x128`: `4x4+1` warps (544 threads, 0 spills), 5 stages + 4 scale slots.
/// - `128x192`: `4x3+1` warps (416 threads, 4 warps/SMSP -> 128 regs/thread, 0 spills),
///   4 stages + 4 scale slots (83,968 B FP8 / 87,168 B MXFP8, exact divisor of 384/2304/3072).
const TMA_WIDE_N: usize = 192;
const TMA_THREADS_16P1: u32 = 544;
const TMA_THREADS_12P1: u32 = 416;
const TMA_FP8_128X128_SHARED: u32 = 5 * (128 + 128) * 64 + 4 * (128 * 4) + 128;
const TMA_MXFP8_128X128_SHARED: u32 = 5 * (128 + 128) * 64 + 4 * ((128 + 128) * 4) + 128;
const TMA_FP8_128X192_SHARED: u32 = 4 * (128 + 192) * 64 + 4 * (128 * 4) + 128;
const TMA_MXFP8_128X192_SHARED: u32 = 4 * (128 + 192) * 64 + 4 * ((128 + 192) * 4) + 128;
/// k of [`LinearFp8::gemm`] must be a multiple of this: one pipeline stage.
const GEMM_K: usize = 128;
/// Maximum tiles and total float capacity of the split-K partial workspace (3.0 MiB: covers
/// low-tile thin/narrow projections (`m <= 64`) such as `W_o` (36 or 72 tiles) at up to split_k=4..6).
const SPLITK_MAX_TILES: usize = 128;
const SPLITK_PARTIAL_FLOATS: usize = 64 * 6 * GEMM_THIN_M * GEMM_THIN_N;

/// Device scratch for [`LinearFp8::gemm`]: the inputs quantized to MXFP8, E4M3 values and
/// one UE8M0 scale per 32.
#[derive(Debug)]
pub struct Fp8Rows {
    values: ArenaBuf<u8>,
    scales: ArenaBuf<u8>,
}

impl Fp8Rows {
    /// Room for `max_values` input values in all, over the distinct inputs of a call.
    pub fn new(stream: &Arc<CudaStream>, max_values: usize) -> anyhow::Result<Self> {
        Ok(Self {
            values: ArenaBuf::Owned(stream.alloc_zeros(max_values.max(1))?),
            scales: ArenaBuf::Owned(stream.alloc_zeros((max_values / 32).max(1))?),
        })
    }

    /// Creates arena-backed FP8 scratch from pre-carved value and scale slices.
    pub(crate) fn from_arena(values: ArenaSlice<u8>, scales: ArenaSlice<u8>) -> Self {
        Self {
            values: ArenaBuf::Arena(values),
            scales: ArenaBuf::Arena(scales),
        }
    }

    /// Device bytes the scratch takes for `max_values`.
    #[must_use]
    pub fn bytes(max_values: usize) -> usize {
        max_values.max(1) + (max_values / 32).max(1)
    }

    /// The E4M3 quantized values buffer.
    #[must_use]
    pub fn values(&self) -> &CudaSlice<u8> {
        &self.values
    }

    /// The UE8M0 block-scale buffer (one byte per 32 values).
    #[must_use]
    pub fn scales(&self) -> &CudaSlice<u8> {
        &self.scales
    }

    /// Splits the leading `count` slots of `rows * k` values into disjoint mutable
    /// `(values, scales)` views for fused norm-quant epilogues.
    pub fn split_slots_mut(
        &mut self,
        rows: usize,
        k: usize,
        count: usize,
    ) -> anyhow::Result<Vec<(CudaViewMut<'_, u8>, CudaViewMut<'_, u8>)>> {
        ensure!(rows > 0, "no rows");
        ensure!(count > 0, "need at least one slot");
        ensure!(
            k > 0 && k.is_multiple_of(32),
            "k = {k} is not a multiple of 32"
        );
        let slot_vals = rows * k;
        let slot_scales = slot_vals / 32;
        ensure!(
            count * slot_vals <= self.values.len() && count * slot_scales <= self.scales.len(),
            "the FP8 scratch holds {} values, need {}",
            self.values.len(),
            count * slot_vals
        );
        let vals = self
            .values
            .slice_mut(..count * slot_vals)
            .chunks_exact_mut(slot_vals);
        let scales = self
            .scales
            .slice_mut(..count * slot_scales)
            .chunks_exact_mut(slot_scales);
        Ok(vals.zip(scales).collect())
    }

    /// Splits slots `first .. first + count` of `rows * stride` values into disjoint mutable
    /// `(values, scales)` views for strided fused MXFP8 epilogues such as message-gate
    /// half-inputs (`stride = 4608`).
    pub fn split_slots_range_mut(
        &mut self,
        rows: usize,
        stride: usize,
        first: usize,
        count: usize,
    ) -> anyhow::Result<Vec<(CudaViewMut<'_, u8>, CudaViewMut<'_, u8>)>> {
        ensure!(rows > 0, "no rows");
        ensure!(count > 0, "need at least one slot");
        ensure!(
            stride > 0 && stride.is_multiple_of(32),
            "stride = {stride} is not a multiple of 32"
        );
        let slot_vals = rows * stride;
        let slot_scales = slot_vals / 32;
        let start_val = first * slot_vals;
        let end_val = (first + count) * slot_vals;
        let start_scl = first * slot_scales;
        let end_scl = (first + count) * slot_scales;
        ensure!(
            end_val <= self.values.len() && end_scl <= self.scales.len(),
            "the FP8 scratch holds {} values, need {end_val}",
            self.values.len()
        );
        let vals = self
            .values
            .slice_mut(start_val..end_val)
            .chunks_exact_mut(slot_vals);
        let scales = self
            .scales
            .slice_mut(start_scl..end_scl)
            .chunks_exact_mut(slot_scales);
        Ok(vals.zip(scales).collect())
    }
}

/// One product `out [m, n] = x [m, k] @ weight [n, k]^T` of [`LinearFp8::gemm`].
pub struct Fp8Gemm<'a> {
    /// E4M3 weights with one F32 scale per row.
    pub weight: &'a Fp8Matrix,
    /// Row-major BF16 input, `[m, k]`.
    pub x: CudaView<'a, bf16>,
    /// Row-major BF16 output, `[m, n]`.
    pub out: CudaViewMut<'a, bf16>,
}

/// One product `out [m, n] = x_q [m, k] @ weight [n, k]^T` of [`LinearFp8::gemm_quantized`]
/// whose MXFP8 input is already stored in [`Fp8Rows`] at value offset `x_offset`.
pub struct Fp8GemmQuantized<'a> {
    /// E4M3 weights with one F32 scale per row.
    pub weight: &'a Fp8Matrix,
    /// Offset into the activation's value buffer in bytes, a multiple of 32.
    pub x_offset: usize,
    /// Row-major BF16 output, `[m, n]`.
    pub out: CudaViewMut<'a, bf16>,
}

/// One product `out [m, n] = x_q [m, k] @ weight [n, k]^T` of [`LinearFp8::gemm_mxfp8_quantized`]
/// with MXFP8 block-32 weights and an MXFP8 input already stored in [`Fp8Rows`] at `x_offset`.
pub struct Mxfp8GemmQuantized<'a> {
    /// MXFP8 weights with one scale per 32 values.
    pub weight: &'a Mxfp8Matrix,
    /// Offset into the activation's value buffer in bytes, a multiple of 32.
    pub x_offset: usize,
    /// Row-major BF16 output, `[m, n]`.
    pub out: CudaViewMut<'a, bf16>,
}

/// One product `out [m, n] = x [m, k] @ weight [n, k]^T` with separate E4M3 values and
/// per-row F32 scales (e.g. draft weights in `ops::draft::Fp8Rows`).
pub struct Fp8RawGemm<'a> {
    /// Row-major E4M3 weights, `[rows, k]`.
    pub values: CudaView<'a, u8>,
    /// One F32 scale per weight row.
    pub scales: CudaView<'a, f32>,
    /// Number of weight rows and output columns.
    pub rows: usize,
    /// Number of weight columns and input columns.
    pub k: usize,
    /// Row-major BF16 input, `[m, k]`.
    pub x: CudaView<'a, bf16>,
    /// Row-major BF16 output, `[m, n]`.
    pub out: CudaViewMut<'a, bf16>,
}

/// One product `out [m, n] = x [m, k] @ weight [n, k]^T` with MXFP8 block-32 weights.
pub struct Mxfp8Gemm<'a> {
    /// MXFP8 weights with one scale per 32 values.
    pub weight: &'a Mxfp8Matrix,
    /// Row-major BF16 input, `[m, k]`.
    pub x: CudaView<'a, bf16>,
    /// Row-major BF16 output, `[m, n]`.
    pub out: CudaViewMut<'a, bf16>,
}

/// Internal descriptor shared by [`LinearFp8::gemm`], [`LinearFp8::gemm_raw`], and
/// [`LinearFp8::gemm_mxfp8`].
struct RawProduct<'a> {
    w_ptr: u64,
    w_scale_ptr: u64,
    rows: usize,
    k: usize,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

/// Internal descriptor shared by [`LinearFp8::gemm_quantized`] and
/// [`LinearFp8::gemm_mxfp8_quantized`].
struct RawQuantizedProduct<'a> {
    w_ptr: u64,
    w_scale_ptr: u64,
    rows: usize,
    k: usize,
    x_offset: usize,
    out: CudaViewMut<'a, bf16>,
}
/// Kernel parameter: one product, as `gemm8::Product` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmProduct {
    w: u64,
    w_scale: u64,
    x: u64,
    x_scale: u64,
    out: u64,
    n: i32,
    tile_end: i32,
}

/// Kernel parameter, as `gemm8::Batch` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmBatch {
    p: [GemmProduct; MAX_PRODUCTS],
    count: i32,
    m: i32,
    k: i32,
    pdl: i32,
    w_stride: i32,
}

/// 128-byte aligned `CUtensorMap` wrapper matching `gemm8::TensorMap`.
#[cfg(not(sm89))]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct TensorMap(cudarc::driver::sys::CUtensorMap);

#[cfg(not(sm89))]
impl Default for TensorMap {
    fn default() -> Self {
        // SAFETY: zero-initialized opaque descriptor; overwritten before kernel launch.
        Self(unsafe { std::mem::zeroed() })
    }
}

/// Kernel parameter for `gemm_*_tma_*`, matching `gemm8::TmaBatch`.
#[cfg(not(sm89))]
#[repr(C, align(128))]
#[derive(Clone, Copy, Default)]
struct TmaBatch {
    tmap_w: [TensorMap; MAX_PRODUCTS],
    tmap_x: [TensorMap; MAX_PRODUCTS],
    b: GemmBatch,
    partials: u64,
    flags: u64,
    total_tiles: i32,
    dp_tiles: i32,
}

/// Encodes a 2D row-major `u8` matrix `[rows, k]` into a `SWIZZLE_64B` TMA descriptor
/// with box `[64, box_rows]`.
#[cfg(not(sm89))]
fn encode_tma_2d(ptr: u64, rows: usize, k: usize, box_rows: u32) -> anyhow::Result<TensorMap> {
    use cudarc::driver::sys;
    let mut tmap = TensorMap::default();
    let global_dim = [u64::try_from(k)?, u64::try_from(rows)?];
    let global_strides = [u64::try_from(k)?];
    let box_dim = [64u32, box_rows];
    let element_strides = [1u32, 1u32];
    // SAFETY: `ptr` is 16-byte aligned device memory of shape `[rows, k]` with `k % 16 == 0`,
    // and all array lengths match `tensorRank = 2`.
    let res = unsafe {
        sys::cuTensorMapEncodeTiled(
            &raw mut tmap.0,
            sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            ptr as *mut std::ffi::c_void,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            sys::CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
            sys::CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            sys::CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(
        res == sys::CUresult::CUDA_SUCCESS,
        "cuTensorMapEncodeTiled failed: {res:?} (ptr={ptr:#x}, rows={rows}, k={k}, box_rows={box_rows})"
    );
    Ok(tmap)
}

/// Kernel parameter, as `gemm8::SplitKBatch` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SplitKBatch {
    p: [GemmProduct; MAX_PRODUCTS],
    partials: u64,
    counters: u64,
    count: i32,
    m: i32,
    k: i32,
    pdl: i32,
    w_stride: i32,
}

/// One activation input to quantize, as `gemm8::QuantItem` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QuantItem {
    x: u64,
    values: u64,
    scales: u64,
}

/// Batched MXFP8 quantization descriptor, as `gemm8::QuantBatch` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QuantBatch {
    item: [QuantItem; MAX_PRODUCTS],
    count: i32,
    rows: i32,
    k: i32,
    pdl: i32,
}

impl LinearFp8 {
    /// Loads the FP8 linear kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "linear_fp8", cubin!("linear_fp8"))?;
        let sms = usize::try_from(ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)?;
        let entry = |k, name: &str| -> anyhow::Result<Entry> {
            Ok(Entry {
                k,
                function: module.load_function(name)?,
            })
        };
        let load_gemm = |name: &str, shared: u32| -> anyhow::Result<CudaFunction> {
            let function = module.load_function(name)?;
            function.set_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared.cast_signed(),
            )?;
            if cfg!(sm89) && shared > 32_768 && shared <= 51_200 {
                // On sm_89 (100 KiB SMEM/SM, 64 KiB default carveout), prefer 100% SMEM carveout
                // so 37-50 KiB/CTA tiles (64x64, 64x32, 32x64) run 2 CTAs/SM instead of 1 CTA/SM.
                function.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
            }
            Ok(function)
        };
        let init_stream = ctx.default_stream();
        let splitk_partials = init_stream.alloc_zeros::<f32>(SPLITK_PARTIAL_FLOATS)?;
        let splitk_counters = init_stream.alloc_zeros::<u32>(SPLITK_MAX_TILES)?;
        let streamk_floats = if cfg!(sm89) {
            1
        } else {
            sms.max(1) * GEMM_TILE * TMA_WIDE_N
        };
        let streamk_partials = init_stream.alloc_zeros::<f32>(streamk_floats)?;
        let streamk_flags = init_stream.alloc_zeros::<u32>(sms.max(1))?;
        init_stream.synchronize()?;
        Ok(Self {
            entries: vec![
                entry(2304, "gemv_fp8_k2304")?,
                entry(3072, "gemv_fp8_k3072")?,
            ],
            mxfp8_entries: vec![entry(3072, "gemv_mxfp8_k3072")?],
            quantize: module.load_function("quantize_e4m3_rows")?,
            gemm: GemmFamily {
                large: load_gemm("gemm_fp8_128x128", GEMM_SHARED)?,
                large_shared: GEMM_SHARED,
                med: load_gemm("gemm_fp8_64x128", GEMM_MED_SHARED)?,
                med_shared: GEMM_MED_SHARED,
                small: load_gemm("gemm_fp8_64x64", GEMM_SMALL_SHARED)?,
                small_shared: GEMM_SMALL_SHARED,
                narrow: load_gemm("gemm_fp8_64x32", GEMM_NARROW_SHARED)?,
                narrow_splitk: load_gemm("gemm_fp8_64x32_splitk", GEMM_NARROW_SHARED)?,
                narrow_shared: GEMM_NARROW_SHARED,
                thin: load_gemm("gemm_fp8_32x64", GEMM_THIN_SHARED)?,
                thin_splitk: load_gemm("gemm_fp8_32x64_splitk", GEMM_THIN_SHARED)?,
                thin_shared: GEMM_THIN_SHARED,
                tma_128x128: load_gemm("gemm_fp8_tma_128x128", TMA_FP8_128X128_SHARED)?,
                tma_128x128_shared: TMA_FP8_128X128_SHARED,
                tma_128x192: load_gemm("gemm_fp8_tma_128x192", TMA_FP8_128X192_SHARED)?,
                tma_128x192_shared: TMA_FP8_128X192_SHARED,
            },
            gemm_mxfp8: GemmFamily {
                large: load_gemm("gemm_mxfp8_128x128", GEMM_MXFP8_SHARED)?,
                large_shared: GEMM_MXFP8_SHARED,
                med: load_gemm("gemm_mxfp8_64x128", GEMM_MXFP8_MED_SHARED)?,
                med_shared: GEMM_MXFP8_MED_SHARED,
                small: load_gemm("gemm_mxfp8_64x64", GEMM_SMALL_SHARED)?,
                small_shared: GEMM_SMALL_SHARED,
                narrow: load_gemm("gemm_mxfp8_64x32", GEMM_MXFP8_NARROW_SHARED)?,
                narrow_splitk: load_gemm("gemm_mxfp8_64x32_splitk", GEMM_MXFP8_NARROW_SHARED)?,
                narrow_shared: GEMM_MXFP8_NARROW_SHARED,
                thin: load_gemm("gemm_mxfp8_32x64", GEMM_MXFP8_THIN_SHARED)?,
                thin_splitk: load_gemm("gemm_mxfp8_32x64_splitk", GEMM_MXFP8_THIN_SHARED)?,
                thin_shared: GEMM_MXFP8_THIN_SHARED,
                tma_128x128: load_gemm("gemm_mxfp8_tma_128x128", TMA_MXFP8_128X128_SHARED)?,
                tma_128x128_shared: TMA_MXFP8_128X128_SHARED,
                tma_128x192: load_gemm("gemm_mxfp8_tma_128x192", TMA_MXFP8_128X192_SHARED)?,
                tma_128x192_shared: TMA_MXFP8_128X192_SHARED,
            },
            gemm_argmax: load_gemm("gemm_fp8_128x128_argmax", GEMM_SHARED)?,
            quantize_rows: module.load_function("quantize_rows_mxfp8_dense")?,
            quantize_rows_batch: module.load_function("quantize_rows_mxfp8_dense_batch")?,
            quantize_rows_batch_row: module.load_function("quantize_rows_mxfp8_dense_batch_row")?,
            quantize_rows_fp8: module.load_function("quantize_rows_fp8_dense")?,
            quantize_rows_fp8_batch: module.load_function("quantize_rows_fp8_dense_batch")?,
            splitk_partials,
            splitk_counters,
            streamk_partials,
            streamk_flags,
            sms,
        })
    }

    /// Quantizes `weight` (`[rows, k]` row-major) to MXFP8: E4M3 values `[rows, k]` and
    /// one UE8M0 scale per 32 values `[rows, k / 32]`. `k` must be a multiple of 128.
    pub fn quantize_mxfp8(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Mxfp8Matrix> {
        ensure!(rows > 0, "no rows to quantize");
        ensure!(
            k > 0 && k.is_multiple_of(GEMM_K),
            "MXFP8 weight needs k a positive multiple of {GEMM_K}, not {k}"
        );
        ensure!(
            weight.len() == rows * k,
            "weight has {} elements, expected {rows} x {k}",
            weight.len()
        );
        let padded = rows.next_multiple_of(ROW_PAD);
        let mut data = stream.alloc_zeros::<u8>(padded * k + padded * (k / 32))?;
        {
            let (mut values, mut scales) = data.split_at_mut(padded * k);
            let rows_arg = i32::try_from(rows)?;
            let k_arg = i32::try_from(k)?;
            let x = weight.slice(..);
            let mut launch = stream.launch_builder(&self.quantize_rows);
            launch
                .arg(&x)
                .arg(&rows_arg)
                .arg(&k_arg)
                .arg(&mut values)
                .arg(&mut scales);
            let config = LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match `quantize_rows_mxfp8_dense(const bf16*, int, int, u8*,
            // u8*)`; `weight` holds `rows * k` elements, `values` holds `padded * k` bytes,
            // `scales` holds `padded * (k / 32)` bytes, and `k` is a multiple of 128 (hence 32).
            unsafe { launch.launch(config) }?;
        }
        Ok(Mxfp8Matrix { data, rows, k })
    }

    /// Runs every product `out = x @ weight^T`, all with `m` rows and the same k (a multiple
    /// of 128), on FP8 tensor cores: quantizes each distinct `x` once into `scratch` as
    /// MXFP8 (E4M3 values, a UE8M0 scale per 32, the block's amax / 448 rounded up to a
    /// power of two), multiplies the E4M3 values with the weights' in F32, and applies each
    /// weight row's scale to its sums before they round to BF16. Lowers precision on
    /// purpose: the inputs round to E4M3.
    pub fn gemm(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8Gemm<'_>],
        m: usize,
        scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawProduct<'_>> = products
            .iter_mut()
            .map(|p| {
                let (w_ptr, _) = p.weight.data.device_ptr(stream);
                let scale_off = u64::try_from(p.weight.padded_rows() * p.weight.k)?;
                Ok(RawProduct {
                    w_ptr,
                    w_scale_ptr: w_ptr + scale_off,
                    rows: p.weight.rows,
                    k: p.weight.k,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm(&self.gemm, stream, &mut raw, m, scratch)
    }

    /// [`Self::gemm`] for FP8 weights stored as separate E4M3 values `[rows, k]` and
    /// per-row F32 scales `[rows]` (such as draft backbone/head weights).
    pub fn gemm_raw(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8RawGemm<'_>],
        m: usize,
        scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawProduct<'_>> = products
            .iter_mut()
            .enumerate()
            .map(|(i, p)| {
                ensure!(
                    p.values.len() >= p.rows * p.k && p.scales.len() >= p.rows,
                    "product {i}: FP8 raw buffers too short for {} x {}",
                    p.rows,
                    p.k
                );
                let (w_ptr, _) = p.values.device_ptr(stream);
                let (w_scale_ptr, _) = p.scales.device_ptr(stream);
                Ok(RawProduct {
                    w_ptr,
                    w_scale_ptr,
                    rows: p.rows,
                    k: p.k,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm(&self.gemm, stream, &mut raw, m, scratch)
    }

    /// [`Self::gemm`] for MXFP8 block-scaled weights (`[n, k]` E4M3 + `[n, k / 32]` UE8M0
    /// scales): on `sm_120a`, both operands use hardware block-32 scales inside
    /// `mma.sync.aligned.kind::mxf8f6f4`; on `sm_89`, Ada FP8 MMA runs per-32 k-slices scaled
    /// by each column's UE8M0 weight scale with per-row F32 input scales applied in the epilogue.
    pub fn gemm_mxfp8(
        &self,
        stream: &CudaStream,
        products: &mut [Mxfp8Gemm<'_>],
        m: usize,
        scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawProduct<'_>> = products
            .iter_mut()
            .map(|p| {
                let (w_ptr, _) = p.weight.data.device_ptr(stream);
                let scale_off = u64::try_from(p.weight.padded_rows() * p.weight.k)?;
                Ok(RawProduct {
                    w_ptr,
                    w_scale_ptr: w_ptr + scale_off,
                    rows: p.weight.rows,
                    k: p.weight.k,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm(&self.gemm_mxfp8, stream, &mut raw, m, scratch)
    }

    fn launch_gemm(
        &self,
        family: &GemmFamily,
        stream: &CudaStream,
        products: &mut [RawProduct<'_>],
        m: usize,
        scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PRODUCTS).contains(&products.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            products.len()
        );
        ensure!(m > 0, "no rows");
        let k = products[0].k;
        ensure!(
            k > 0 && k.is_multiple_of(GEMM_K),
            "the FP8 GEMM needs k a positive multiple of {GEMM_K}, not {k}"
        );
        let (function, tile_m, tile_n, threads, shared, use_tma) =
            self.select_gemm_tile(family, m, products.iter().map(|p| p.rows), true);
        // Each distinct input, by address, and its offset in the scratch.
        let mut inputs: Vec<(u64, usize)> = Vec::new();
        let use_pdl = !cfg!(sm89) && m <= GEMM_SMALL_TILE;
        let mut quant_batch = QuantBatch {
            rows: i32::try_from(m).context("too many rows")?,
            k: i32::try_from(k)?,
            pdl: i32::from(use_pdl),
            ..QuantBatch::default()
        };
        let mut batch = GemmBatch {
            count: i32::try_from(products.len())?,
            m: i32::try_from(m).context("too many rows")?,
            k: i32::try_from(k)?,
            pdl: i32::from(use_pdl),
            ..GemmBatch::default()
        };
        let (values_base, _) = scratch.values.device_ptr(stream);
        let (scales_base, _) = scratch.scales.device_ptr(stream);
        let mut tiles = 0usize;
        for (i, p) in products.iter_mut().enumerate() {
            let n = p.rows;
            ensure!(p.k == k, "product {i} has k = {}, expected {k}", p.k);
            ensure!(
                p.x.len() == m * k && p.out.len() == m * n,
                "product {i}: x has {} and out {} elements, expected {m} x {k} and {m} x {n}",
                p.x.len(),
                p.out.len()
            );
            ensure!(
                p.w_ptr.is_multiple_of(16),
                "product {i}: weight must be 16-byte aligned"
            );
            let (x_ptr, _) = p.x.device_ptr(stream);
            let offset = if let Some(&(_, offset)) = inputs.iter().find(|&&(a, _)| a == x_ptr) {
                offset
            } else {
                let offset = inputs.len() * m * k;
                ensure!(
                    offset + m * k <= scratch.values.len(),
                    "the FP8 scratch holds {} values, the call needs {}",
                    scratch.values.len(),
                    offset + m * k
                );
                let q_idx = usize::try_from(quant_batch.count)?;
                quant_batch.item[q_idx] = QuantItem {
                    x: x_ptr,
                    values: values_base + u64::try_from(offset)?,
                    scales: scales_base + u64::try_from(offset / 32)?,
                };
                quant_batch.count += 1;
                inputs.push((x_ptr, offset));
                offset
            };
            tiles += m.div_ceil(tile_m) * n.div_ceil(tile_n);
            let (out_ptr, _) = p.out.device_ptr_mut(stream);
            batch.p[i] = GemmProduct {
                w: p.w_ptr,
                w_scale: p.w_scale_ptr,
                x: values_base + u64::try_from(offset)?,
                x_scale: scales_base + u64::try_from(offset / 32)?,
                out: out_ptr,
                n: i32::try_from(n).context("too many columns")?,
                tile_end: i32::try_from(tiles).context("too many tiles")?,
            };
        }
        if quant_batch.count > 0 {
            let (quant_fn, grid_x, block_x) = if cfg!(sm89) {
                let wpb = if m <= GEMM_THIN_M { 1 } else { 8 };
                (&self.quantize_rows_fp8_batch, m.div_ceil(wpb), 32 * wpb)
            } else if m <= GEMM_TILE {
                (&self.quantize_rows_batch_row, m, 128)
            } else {
                (&self.quantize_rows_batch, m.div_ceil(8), 256)
            };
            let qconfig = LaunchConfig {
                grid_dim: (u32::try_from(grid_x)?, u32::try_from(quant_batch.count)?, 1),
                block_dim: (u32::try_from(block_x)?, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: every `quant_batch.item[..count]` holds valid `[m, k]` BF16 input and
            // `[m, k]` / `[m, k / 32]` quantized scratch slices validated above.
            unsafe {
                launch_by_value(stream, quant_fn, qconfig, &quant_batch, use_pdl)?;
            }
        }
        self.dispatch_gemm(
            family, stream, &batch, tiles, tile_m, tile_n, threads, shared, function, use_tma,
        )
    }

    /// Chooses the tile kernel (`32x64`, `64x64`, `64x128`, `128x128`, or Blackwell `sm_120a`
    /// TMA warp-specialized `64x128` / `128x128` / `128x256`) for a batch of products of
    /// height `m`.
    fn select_gemm_tile<'a>(
        &self,
        family: &'a GemmFamily,
        m: usize,
        n_rows: impl Iterator<Item = usize>,
        allow_tma: bool,
    ) -> (&'a CudaFunction, usize, usize, u32, u32, bool) {
        let ns: Vec<usize> = n_rows.collect();
        let n_tiles_128: usize = ns.iter().map(|&n| n.div_ceil(GEMM_TILE)).sum();
        let tiles_128 = m.div_ceil(GEMM_TILE) * n_tiles_128;
        if m <= GEMM_THIN_M {
            (
                &family.thin,
                GEMM_THIN_M,
                GEMM_THIN_N,
                GEMM_SMALL_THREADS,
                family.thin_shared,
                false,
            )
        } else if m <= GEMM_NARROW_M {
            (
                &family.narrow,
                GEMM_NARROW_M,
                GEMM_NARROW_N,
                GEMM_SMALL_THREADS,
                family.narrow_shared,
                false,
            )
        } else if m > GEMM_SMALL_TILE && tiles_128 >= self.sms {
            let sms = self.sms.max(1);
            let tiles_med = m.div_ceil(GEMM_MED_M) * n_tiles_128;
            let eff_128 = tiles_128 as f64 / (tiles_128.div_ceil(sms) * sms) as f64;
            let eff_med = tiles_med as f64 / (tiles_med.div_ceil(sms) * sms) as f64;
            if !cfg!(sm89) && allow_tma {
                let n_tiles_wide: usize = ns.iter().map(|&n| n.div_ceil(TMA_WIDE_N)).sum();
                let tiles_wide = m.div_ceil(GEMM_TILE) * n_tiles_wide;
                let mostly_wide = ns.iter().all(|&n| !(GEMM_TILE..TMA_WIDE_N).contains(&n));
                if tiles_wide >= sms && mostly_wide {
                    return (
                        &family.tma_128x192,
                        GEMM_TILE,
                        TMA_WIDE_N,
                        TMA_THREADS_12P1,
                        family.tma_128x192_shared,
                        true,
                    );
                }
                return (
                    &family.tma_128x128,
                    GEMM_TILE,
                    GEMM_TILE,
                    TMA_THREADS_16P1,
                    family.tma_128x128_shared,
                    true,
                );
            }
            let med_eff_cutoff = if cfg!(sm89) { 0.70 } else { 0.80 };
            if eff_128 < med_eff_cutoff && eff_med >= eff_128 + 0.10 {
                (
                    &family.med,
                    GEMM_MED_M,
                    GEMM_MED_N,
                    GEMM_THREADS,
                    family.med_shared,
                    false,
                )
            } else {
                (
                    &family.large,
                    GEMM_TILE,
                    GEMM_TILE,
                    GEMM_THREADS,
                    family.large_shared,
                    false,
                )
            }
        } else {
            let n_tiles_64: usize = ns.iter().map(|&n| n.div_ceil(GEMM_SMALL_TILE)).sum();
            let tiles_64 = m.div_ceil(GEMM_SMALL_TILE) * n_tiles_64;
            // `64x64` drops to 1 CTA/SM (50.9 KiB SMEM) and has no split-K. Very low-tile
            // projections (`tiles_64 <= 48`, e.g. `message_gate_down` in batched verify and
            // small-chunk prefill) leave most SMs idle on both Ada and Blackwell; `64x32` +
            // split-K (38 KiB SMEM, 2 CTAs/SM) increases active CTAs by 6-12x without doubling
            // `x` loads on wide-N projections (`W_o`, QKV, DFlash 2 `O`/`Down`).
            if tiles_64 <= 48 {
                (
                    &family.narrow,
                    GEMM_NARROW_M,
                    GEMM_NARROW_N,
                    GEMM_SMALL_THREADS,
                    family.narrow_shared,
                    false,
                )
            } else {
                (
                    &family.small,
                    GEMM_SMALL_TILE,
                    GEMM_SMALL_TILE,
                    GEMM_SMALL_THREADS,
                    family.small_shared,
                    false,
                )
            }
        }
    }

    /// Launches the TMA warp-specialized GEMM, split-K GEMM, or standard GEMM.
    #[expect(
        clippy::too_many_arguments,
        reason = "family, stream, descriptor, grid and tile metadata"
    )]
    fn dispatch_gemm(
        &self,
        family: &GemmFamily,
        stream: &CudaStream,
        batch: &GemmBatch,
        tiles: usize,
        tile_m: usize,
        tile_n: usize,
        threads: u32,
        shared: u32,
        function: &CudaFunction,
        use_tma: bool,
    ) -> anyhow::Result<()> {
        let pdl = batch.pdl != 0;
        #[cfg(not(sm89))]
        if use_tma {
            let (partials, _) = self.streamk_partials.device_ptr(stream);
            let (flags, _) = self.streamk_flags.device_ptr(stream);
            let count = usize::try_from(batch.count)?;
            let m = usize::try_from(batch.m)?;
            let k = usize::try_from(batch.k)?;
            let k_iters = k / GEMM_K;
            let num_ctas = self.sms.max(1).min(tiles).max(1);
            let rem = tiles % num_ctas;
            let wave_eff = tiles as f64 / (tiles.div_ceil(num_ctas) * num_ctas) as f64;
            // Hybrid DP + Stream-K: run full waves with zero split overhead; Stream-K a moderate
            // tail (`rem >= 32` -> at most ~3 helpers/owner) or last `1.x` waves when `wave_eff < 0.80`
            // (at most 1 helper/owner, avoiding serial multi-helper reduction on tiny tails).
            let dp_tiles = if rem == 0 {
                tiles
            } else if rem * k_iters >= num_ctas && rem >= 32 && rem <= num_ctas / 2 {
                tiles - rem
            } else if wave_eff < 0.80 {
                (tiles / num_ctas).saturating_sub(1) * num_ctas
            } else {
                tiles
            };
            let mut tma = TmaBatch {
                b: *batch,
                partials,
                flags,
                total_tiles: i32::try_from(tiles)?,
                dp_tiles: i32::try_from(dp_tiles)?,
                ..TmaBatch::default()
            };
            let box_m = u32::try_from(tile_m)?;
            let box_n = u32::try_from(tile_n)?;
            for i in 0..count {
                let p = batch.p[i];
                let n = usize::try_from(p.n)?;
                tma.tmap_w[i] = encode_tma_2d(p.w, n, k, box_n)?;
                tma.tmap_x[i] = encode_tma_2d(p.x, m, k, box_m)?;
            }
            let config = LaunchConfig {
                grid_dim: (u32::try_from(num_ctas)?, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: shared,
            };
            // SAFETY: `tma` matches `gemm8::TmaBatch`; every `tmap_w[i]` / `tmap_x[i]` encodes
            // validated 16B-aligned `[n, k]` / `[m, k]` device buffers with `SWIZZLE_64B`;
            // `num_ctas <= sms` so `partials` and `flags` hold at least one slot per CTA and
            // flags self-reset to 0 before completion.
            return unsafe { launch_by_value(stream, function, config, &tma, pdl) };
        }
        let _ = use_tma;
        let steps = usize::try_from(batch.k)? / GEMM_K;
        let splitk_fn = if tile_m == GEMM_THIN_M && tile_n == GEMM_THIN_N {
            Some(&family.thin_splitk)
        } else if tile_m == GEMM_NARROW_M && tile_n == GEMM_NARROW_N {
            Some(&family.narrow_splitk)
        } else {
            None
        };
        let split_k = if splitk_fn.is_some() && tiles > 0 && tiles <= SPLITK_MAX_TILES {
            let desired = (2 * self.sms) / tiles;
            let max_by_steps = steps / 4;
            let max_by_buf = (SPLITK_PARTIAL_FLOATS / (tile_m * tile_n)) / tiles;
            desired.min(max_by_steps).min(max_by_buf).clamp(1, 6)
        } else {
            1
        };
        if let Some(splitk_fn) = splitk_fn
            && split_k > 1
        {
            let (partials, _) = self.splitk_partials.device_ptr(stream);
            let (counters, _) = self.splitk_counters.device_ptr(stream);
            let sk = SplitKBatch {
                p: batch.p,
                partials,
                counters,
                count: batch.count,
                m: batch.m,
                k: batch.k,
                pdl: batch.pdl,
                w_stride: batch.w_stride,
            };
            let config = LaunchConfig {
                grid_dim: (u32::try_from(tiles)?, u32::try_from(split_k)?, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: shared,
            };
            // SAFETY: `sk` matches `gemm8::SplitKBatch`; `tiles * split_k * tile_m * tile_n <=
            // SPLITK_PARTIAL_FLOATS` and `tiles <= SPLITK_MAX_TILES` were enforced above, and
            // counters self-reset to 0 before the last split exits.
            return unsafe { launch_by_value(stream, splitk_fn, config, &sk, pdl) };
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: shared,
        };
        // SAFETY: `batch` has the kernel's `gemm8::Batch` layout, validated by the caller.
        unsafe { launch_by_value(stream, function, config, batch, pdl) }
    }

    /// Single-product FP8 tensor-core LM head with a fused 128 x 128 tile-argmax epilogue:
    /// quantizes `x` (`[m, k]`) to MXFP8 in `scratch`, runs `gemm_fp8_128x128_argmax` over
    /// the first `vocab` rows of `weight`, writes one `(max_val, max_idx)` partial per
    /// `(row, n_tile)` into `partial_vals` / `partial_idxs`, and returns `tiles_n`
    /// (`vocab.div_ceil(GEMM_TILE)`). Triggers PDL for the follow-on `argmax_partials`.
    #[expect(
        clippy::too_many_arguments,
        reason = "weight, input, vocab, scratch and partials"
    )]
    pub fn gemm_argmax(
        &self,
        stream: &CudaStream,
        weight: &Fp8Matrix,
        x: &impl DeviceIn<bf16>,
        vocab: usize,
        scratch: &mut Fp8Rows,
        partial_vals: &mut impl DeviceOut<f32>,
        partial_idxs: &mut impl DeviceOut<i32>,
        m: usize,
    ) -> anyhow::Result<usize> {
        let (x, mut partial_vals, mut partial_idxs) =
            (x.view(), partial_vals.view_mut(), partial_idxs.view_mut());
        ensure!(m > 0, "no rows");
        ensure!(
            vocab > 0 && vocab <= weight.rows,
            "vocab {vocab} out of range for weight rows {}",
            weight.rows
        );
        let k = weight.k;
        ensure!(
            k.is_multiple_of(GEMM_K),
            "the FP8 GEMM needs k a multiple of {GEMM_K}, not {k}"
        );
        ensure!(
            x.len() == m * k,
            "x has {} elements, expected {m} x {k}",
            x.len()
        );
        ensure!(
            scratch.values.len() >= m * k && scratch.scales.len() >= m * k / 32,
            "the FP8 scratch holds {} values, the call needs {}",
            scratch.values.len(),
            m * k
        );
        let tiles_m = m.div_ceil(GEMM_TILE);
        let tiles_n = vocab.div_ceil(GEMM_TILE);
        ensure!(
            partial_vals.len() >= m * tiles_n && partial_idxs.len() >= m * tiles_n,
            "partial buffers ({}, {}) need at least {} elements ({m} x {tiles_n})",
            partial_vals.len(),
            partial_idxs.len(),
            m * tiles_n
        );
        self.quantize_rows(stream, &x, m, k, scratch, 0)?;
        let (w_ptr, _) = weight.data.device_ptr(stream);
        let w_scale_ptr = w_ptr + u64::try_from(weight.padded_rows() * k)?;
        let (x_vals_ptr, _) = scratch.values.device_ptr(stream);
        let (x_scales_ptr, _) = scratch.scales.device_ptr(stream);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(tiles_m * tiles_n)?, 1, 1),
            block_dim: (GEMM_THREADS, 1, 1),
            shared_mem_bytes: GEMM_SHARED,
        };
        let mut args = KernelArgs::default();
        args.u64(w_ptr)
            .u64(w_scale_ptr)
            .u64(x_vals_ptr)
            .u64(x_scales_ptr)
            .ptr_mut(&mut partial_vals, stream)
            .ptr_mut(&mut partial_idxs, stream)
            .i32(i32::try_from(m).context("too many rows")?)
            .i32(i32::try_from(vocab).context("vocab too large")?)
            .i32(i32::try_from(k)?);
        // SAFETY: arguments match `gemm_fp8_128x128_argmax(const u8*, const float*, const u8*,
        // const u8*, float*, int*, int, int, int)`. `scratch` holds m * k quantized values and
        // m * k / 32 scales written above; `weight` holds at least `vocab` rows of k bytes and
        // scales; `partial_vals` and `partial_idxs` hold at least m * tiles_n elements.
        unsafe { args.launch(stream, &self.gemm_argmax, config) }?;
        Ok(tiles_n)
    }

    /// Runs every product `out = x_q @ weight^T` directly from MXFP8 inputs already written
    /// into `scratch` by fused norm-quant epilogues, skipping `quantize_rows_mxfp8_dense`.
    pub fn gemm_quantized(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8GemmQuantized<'_>],
        m: usize,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawQuantizedProduct<'_>> = products
            .iter_mut()
            .map(|p| {
                let (w_ptr, _) = p.weight.data.device_ptr(stream);
                let scale_off = u64::try_from(p.weight.padded_rows() * p.weight.k)?;
                Ok(RawQuantizedProduct {
                    w_ptr,
                    w_scale_ptr: w_ptr + scale_off,
                    rows: p.weight.rows,
                    k: p.weight.k,
                    x_offset: p.x_offset,
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm_quantized(&self.gemm, stream, &mut raw, m, 0, scratch)
    }

    /// Runs `out = x_q @ weight[:, w_col_offset..w_col_offset + slice_k]^T` directly from
    /// MXFP8 inputs in `scratch` over a column slice of each per-row FP8 weight matrix
    /// (zero weight duplication; shares each row's F32 scale).
    pub fn gemm_quantized_strided(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8GemmQuantized<'_>],
        m: usize,
        slice_k: usize,
        w_col_offset: usize,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        ensure!(!products.is_empty(), "no products");
        let w_stride = products[0].weight.k;
        ensure!(
            w_col_offset.is_multiple_of(16) && w_col_offset + slice_k <= w_stride,
            "column slice {w_col_offset}..{} out of bounds for weight k = {w_stride}",
            w_col_offset + slice_k
        );
        let mut raw: Vec<RawQuantizedProduct<'_>> = products
            .iter_mut()
            .map(|p| {
                ensure!(
                    p.weight.k == w_stride,
                    "strided weight k {} != {w_stride}",
                    p.weight.k
                );
                let (w_ptr, _) = p.weight.data.device_ptr(stream);
                let scale_off = u64::try_from(p.weight.padded_rows() * p.weight.k)?;
                Ok(RawQuantizedProduct {
                    w_ptr: w_ptr + u64::try_from(w_col_offset)?,
                    w_scale_ptr: w_ptr + scale_off,
                    rows: p.weight.rows,
                    k: slice_k,
                    x_offset: p.x_offset,
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm_quantized(&self.gemm, stream, &mut raw, m, w_stride, scratch)
    }

    /// [`Self::gemm_quantized`] for MXFP8 block-scaled weights (`gemm_mxfp8_*`), reading
    /// pre-quantized MXFP8 activations directly from `scratch` (e.g. from
    /// [`crate::ops::elementwise::Elementwise::attention_gate_quant_mxfp8`]).
    pub fn gemm_mxfp8_quantized(
        &self,
        stream: &CudaStream,
        products: &mut [Mxfp8GemmQuantized<'_>],
        m: usize,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawQuantizedProduct<'_>> = products
            .iter_mut()
            .map(|p| {
                let (w_ptr, _) = p.weight.values().device_ptr(stream);
                let (w_scale_ptr, _) = p.weight.scales().device_ptr(stream);
                RawQuantizedProduct {
                    w_ptr,
                    w_scale_ptr,
                    rows: p.weight.rows,
                    k: p.weight.k,
                    x_offset: p.x_offset,
                    out: p.out.slice_mut(..),
                }
            })
            .collect();
        self.launch_gemm_quantized(&self.gemm_mxfp8, stream, &mut raw, m, 0, scratch)
    }

    fn launch_gemm_quantized(
        &self,
        family: &GemmFamily,
        stream: &CudaStream,
        products: &mut [RawQuantizedProduct<'_>],
        m: usize,
        w_stride: usize,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PRODUCTS).contains(&products.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            products.len()
        );
        ensure!(m > 0, "no rows");
        let k = products[0].k;
        ensure!(
            k.is_multiple_of(GEMM_K),
            "the FP8 GEMM needs k a multiple of {GEMM_K}, not {k}"
        );
        let (function, tile_m, tile_n, threads, shared, use_tma) =
            self.select_gemm_tile(family, m, products.iter().map(|p| p.rows), w_stride == 0);
        let mut batch = GemmBatch {
            count: i32::try_from(products.len())?,
            m: i32::try_from(m).context("too many rows")?,
            k: i32::try_from(k)?,
            pdl: i32::from(!cfg!(sm89) && m <= GEMM_SMALL_TILE),
            w_stride: i32::try_from(w_stride)?,
            ..GemmBatch::default()
        };
        let (values_base, _) = scratch.values.device_ptr(stream);
        let (scales_base, _) = scratch.scales.device_ptr(stream);
        let mut tiles = 0usize;
        for (i, p) in products.iter_mut().enumerate() {
            let n = p.rows;
            ensure!(p.k == k, "product {i} has k = {}, expected {k}", p.k);
            ensure!(
                p.out.len() == m * n,
                "product {i}: out has {} elements, expected {m} x {n}",
                p.out.len()
            );
            ensure!(
                p.x_offset.is_multiple_of(32) && p.x_offset + m * k <= scratch.values.len(),
                "product {i}: x_offset {} + {} exceeds scratch capacity {}",
                p.x_offset,
                m * k,
                scratch.values.len()
            );
            tiles += m.div_ceil(tile_m) * n.div_ceil(tile_n);
            let (out_ptr, _) = p.out.device_ptr_mut(stream);
            batch.p[i] = GemmProduct {
                w: p.w_ptr,
                w_scale: p.w_scale_ptr,
                x: values_base + u64::try_from(p.x_offset)?,
                x_scale: scales_base + u64::try_from(p.x_offset / 32)?,
                out: out_ptr,
                n: i32::try_from(n).context("too many columns")?,
                tile_end: i32::try_from(tiles).context("too many tiles")?,
            };
        }
        self.dispatch_gemm(
            family, stream, &batch, tiles, tile_m, tile_n, threads, shared, function, use_tma,
        )
    }

    /// Quantizes `x` (`[rows, k]`) into `scratch` at value offset `offset` (a multiple of
    /// 32 k).
    fn quantize_rows(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, bf16>,
        rows: usize,
        k: usize,
        scratch: &mut Fp8Rows,
        offset: usize,
    ) -> anyhow::Result<()> {
        let mut values = scratch.values.slice_mut(offset..offset + rows * k);
        let mut scales = scratch
            .scales
            .slice_mut(offset / 32..(offset + rows * k) / 32);
        let rows_arg = i32::try_from(rows)?;
        let k_arg = i32::try_from(k)?;
        let func = if cfg!(sm89) {
            &self.quantize_rows_fp8
        } else {
            &self.quantize_rows
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(x)
            .arg(&rows_arg)
            .arg(&k_arg)
            .arg(&mut values)
            .arg(&mut scales);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match `quantize_rows_mxfp8_dense(const bf16*, int, int, u8*,
        // u8*)`; `x` holds rows * k values, `values` rows * k bytes and `scales` rows * k / 32,
        // and k is a multiple of 32.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Whether [`Self::gemv`] runs products with input length `k`.
    #[must_use]
    pub fn supports(&self, k: usize) -> bool {
        self.entries.iter().any(|e| e.k == k)
    }

    /// Quantizes `weight`, `[rows, k]` row-major, to E4M3 with one scale per row. `k` must
    /// be one [`Self::supports`].
    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Fp8Matrix> {
        ensure!(self.supports(k), "no FP8 product for k = {k}");
        self.quantize_any(stream, weight, rows, k)
    }

    /// [`Self::quantize`] for any `k` that is a multiple of 16, for kernels other than
    /// [`Self::gemv`] that read the same layout.
    pub fn quantize_any(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Fp8Matrix> {
        ensure!(
            k > 0 && k.is_multiple_of(16),
            "k = {k} is not a positive multiple of 16"
        );
        ensure!(rows > 0, "no rows to quantize");
        ensure!(
            weight.len() == rows * k,
            "weight has {} elements, expected {rows} x {k}",
            weight.len()
        );
        let padded = rows.next_multiple_of(ROW_PAD);
        let mut data = stream.alloc_zeros::<u8>(padded * k + 4 * padded)?;
        {
            let (mut values, mut scales) = data.split_at_mut(padded * k);
            let config = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let k_arg = i32::try_from(k)?;
            let mut launch = stream.launch_builder(&self.quantize);
            launch
                .arg(weight)
                .arg(&k_arg)
                .arg(&mut values)
                .arg(&mut scales);
            // SAFETY: one block per row reads the row's k weights and writes its k bytes
            // and its 4-byte scale, all inside the buffers sized above; the scales start at
            // padded * k, a multiple of 16, so the F32 stores are aligned.
            unsafe { launch.launch(config) }?;
        }
        Ok(Fp8Matrix { data, rows, k })
    }

    /// Runs every product in one launch: BF16 inputs and outputs, F32 accumulation, and
    /// each row's scale applied once to its F32 sum before the output rounds to nearest
    /// even. All weights have the same `k`, one [`Self::supports`].
    pub fn gemv(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8Gemv<'_>],
        start: Start,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PRODUCTS).contains(&products.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            products.len()
        );
        let k = products[0].weight.k;
        let entry = self
            .entries
            .iter()
            .find(|e| e.k == k)
            .with_context(|| format!("no FP8 product for k = {k}"))?;
        let mut batch = Batch {
            count: i32::try_from(products.len())?,
            pdl: i32::from(start == Start::Early),
            ..Batch::default()
        };
        let mut blocks = 0usize;
        for (i, p) in products.iter_mut().enumerate() {
            let rows = p.weight.rows;
            ensure!(
                p.weight.k == k,
                "product {i} has k = {}, expected {k}",
                p.weight.k
            );
            ensure!(
                p.x.len() == k,
                "product {i}: input has {} elements",
                p.x.len()
            );
            ensure!(
                p.out.len() == rows,
                "product {i}: output has {} elements, expected {rows}",
                p.out.len()
            );
            blocks += rows.div_ceil(ROWS_PER_BLOCK);
            // Event tracking is off (see `Gpu`), so the guards do nothing.
            let (w, _) = p.weight.data.device_ptr(stream);
            let (x, _) = p.x.device_ptr(stream);
            let (out, _) = p.out.device_ptr_mut(stream);
            ensure!(
                (w | x).is_multiple_of(16),
                "product {i}: weight and input must be 16-byte aligned"
            );
            batch.seg[i] = Segment {
                w,
                scale: w + u64::try_from(p.weight.padded_rows() * k)?,
                x,
                out,
                rows: i32::try_from(rows).context("too many rows")?,
                block_end: i32::try_from(blocks).context("too many rows")?,
            };
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks)?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(k * size_of::<bf16>())?,
        };
        // SAFETY: `batch` has the kernel's `Batch` layout. Each weight buffer holds
        // `padded_rows` rows of k bytes and their scales, and a segment's blocks cover at
        // most its padded rows, so every load stays inside it; the kernel stores only rows
        // below `rows`, the output length checked above, and reads k inputs. The buffers
        // outlive the borrow of `products`, and the stream orders later work after the
        // kernel. The kernel reads x only after `pdl_wait`.
        unsafe {
            launch_by_value(
                stream,
                &entry.function,
                config,
                &batch,
                start == Start::Early,
            )
        }
    }

    /// Runs every MXFP8 block-32 product in one launch: BF16 inputs and outputs, F32
    /// accumulation, with each 32-element UE8M0 block scale applied as weights accumulate.
    pub fn gemv_mxfp8(
        &self,
        stream: &CudaStream,
        products: &mut [Mxfp8Gemv<'_>],
        start: Start,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PRODUCTS).contains(&products.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            products.len()
        );
        let k = products[0].weight.k;
        let entry = self
            .mxfp8_entries
            .iter()
            .find(|e| e.k == k)
            .with_context(|| format!("no MXFP8 GEMV product for k = {k}"))?;
        let mut batch = Batch {
            count: i32::try_from(products.len())?,
            pdl: i32::from(start == Start::Early),
            ..Batch::default()
        };
        let mut blocks = 0usize;
        for (i, p) in products.iter_mut().enumerate() {
            let rows = p.weight.rows;
            ensure!(
                p.weight.k == k,
                "product {i} has k = {}, expected {k}",
                p.weight.k
            );
            ensure!(
                p.x.len() == k,
                "product {i}: input has {} elements",
                p.x.len()
            );
            ensure!(
                p.out.len() == rows,
                "product {i}: output has {} elements, expected {rows}",
                p.out.len()
            );
            blocks += rows.div_ceil(ROWS_PER_BLOCK);
            let (w, _) = p.weight.data.device_ptr(stream);
            let (x, _) = p.x.device_ptr(stream);
            let (out, _) = p.out.device_ptr_mut(stream);
            ensure!(
                (w | x).is_multiple_of(16),
                "product {i}: weight and input must be 16-byte aligned"
            );
            batch.seg[i] = Segment {
                w,
                scale: w + u64::try_from(p.weight.padded_rows() * k)?,
                x,
                out,
                rows: i32::try_from(rows).context("too many rows")?,
                block_end: i32::try_from(blocks).context("too many rows")?,
            };
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks)?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(k * size_of::<bf16>())?,
        };
        // SAFETY: `batch` has the kernel's `Batch` layout. Each weight buffer holds
        // `padded_rows` rows of k bytes and `padded_rows * (k / 32)` scale bytes, and a
        // segment's blocks cover at most its padded rows, so every load stays inside it;
        // the kernel stores only rows below `rows` and reads x only after `pdl_wait`.
        unsafe {
            launch_by_value(
                stream,
                &entry.function,
                config,
                &batch,
                start == Start::Early,
            )
        }
    }
}

impl Prefetch for Fp8Matrix {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        self.data.device_bytes(stream)
    }
}

impl Prefetch for Mxfp8Matrix {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        self.data.device_bytes(stream)
    }
}
