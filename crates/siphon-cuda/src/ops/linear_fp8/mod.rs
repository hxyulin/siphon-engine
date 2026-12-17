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

#[cfg(not(sm89))]
use crate::gpu::{TensorMap, encode_tma_2d};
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

    fn weight_slice(&self, stream: &CudaStream) -> anyhow::Result<WeightSlice> {
        let (w_ptr, _) = self.data.device_ptr(stream);
        let scale_off = u64::try_from(self.padded_rows() * self.k)?;
        Ok(WeightSlice {
            w_ptr,
            w_scale_ptr: w_ptr + scale_off,
            rows: self.rows,
            k: self.k,
        })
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

    fn weight_slice(&self, stream: &CudaStream) -> anyhow::Result<WeightSlice> {
        let (w_ptr, _) = self.data.device_ptr(stream);
        let scale_off = u64::try_from(self.padded_rows() * self.k)?;
        Ok(WeightSlice {
            w_ptr,
            w_scale_ptr: w_ptr + scale_off,
            rows: self.rows,
            k: self.k,
        })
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
    #[cfg(sm89)]
    large_splitk: Option<CudaFunction>,
    #[cfg(sm89)]
    wide: Option<CudaFunction>,
    #[cfg(not(sm89))]
    tma_128x128: CudaFunction,
    #[cfg(not(sm89))]
    tma_128x128_shared: u32,
    #[cfg(not(sm89))]
    tma_128x192: CudaFunction,
    #[cfg(not(sm89))]
    tma_128x192_shared: u32,
    large_threads: u32,
    small_threads: u32,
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
    #[cfg(not(sm89))]
    quantize_rows_batch: CudaFunction,
    /// `quantize_rows_mxfp8_dense_batch_row`: 1-row/CTA batched MXFP8 quantizer for `m <= 128`.
    #[cfg(not(sm89))]
    quantize_rows_batch_row: CudaFunction,
    /// `quantize_rows_fp8_dense`: per-row E4M3 + F32 scale quantization for sm_89 Ada FP8 GEMMs.
    #[cfg(sm89)]
    quantize_rows_fp8: CudaFunction,
    /// `quantize_rows_fp8_dense_batch`: batched per-row FP8 activation quantization for sm_89.
    #[cfg(sm89)]
    quantize_rows_fp8_batch: CudaFunction,
    /// Scratch partials (`SPLITK_PARTIAL_FLOATS`) and self-resetting tile counters for split-K.
    splitk_partials: CudaSlice<f32>,
    splitk_counters: CudaSlice<u32>,
    /// Persistent Stream-K partials (`sms * 128 * 256` floats) and self-resetting ready flags.
    #[cfg(not(sm89))]
    streamk_partials: CudaSlice<f32>,
    #[cfg(not(sm89))]
    streamk_flags: CudaSlice<u32>,
    /// Multiprocessor count, for picking tile shapes and split-K factors.
    sms: usize,
}

/// Tile shapes, threads, and dynamic shared memory of the FP8/MXFP8 GEMM kernels
/// (3 stages of `bm` x rows and `bn` W rows of 128 bytes plus `bm` x row scales, and `bn` W
/// block scales for MXFP8 on `128x128`, `64x128`, and `32x64`).
pub const GEMM_TILE: usize = 128;
const GEMM_THREADS: u32 = 256;
const GEMM_FP8_LARGE_THREADS: u32 = if cfg!(sm89) { 512 } else { 256 };
const GEMM_SCALE_SMEM: u32 = if cfg!(sm89) { 0 } else { 4 };
const GEMM_SHARED: u32 = 3 * (2 * 128 * 128 + 128 * GEMM_SCALE_SMEM);
const GEMM_MXFP8_SHARED: u32 = 3 * (2 * 128 * 128 + 128 * GEMM_SCALE_SMEM + 128 * 4);
const GEMM_MED_M: usize = 64;
const GEMM_MED_N: usize = 128;
const GEMM_MED_SHARED: u32 = 3 * ((64 + 128) * 128 + 64 * GEMM_SCALE_SMEM);
const GEMM_MXFP8_MED_SHARED: u32 = 3 * ((64 + 128) * 128 + 64 * GEMM_SCALE_SMEM + 128 * 4);
const GEMM_SMALL_TILE: usize = 64;
const GEMM_SMALL_THREADS: u32 = 128;
const GEMM_FP8_SMALL_THREADS: u32 = if cfg!(sm89) { 512 } else { 128 };
const GEMM_SMALL_SHARED: u32 = 3 * (2 * 64 * 128 + 64 * GEMM_SCALE_SMEM);
const GEMM_NARROW_M: usize = 64;
const GEMM_NARROW_N: usize = 32;
const GEMM_NARROW_SHARED: u32 = 3 * ((64 + 32) * 128 + 64 * GEMM_SCALE_SMEM);
const GEMM_MXFP8_NARROW_SHARED: u32 = 3 * ((64 + 32) * 128 + 64 * GEMM_SCALE_SMEM + 32 * 4);
const GEMM_THIN_M: usize = 32;
const GEMM_THIN_N: usize = 64;
const GEMM_THIN_SHARED: u32 = 3 * ((32 + 64) * 128 + 32 * GEMM_SCALE_SMEM);
const GEMM_MXFP8_THIN_SHARED: u32 = 3 * ((32 + 64) * 128 + 32 * GEMM_SCALE_SMEM + 64 * 4);
/// Ada sm_89 wide-N 4-stage k64 FP8 GEMM constants (`128x256`, 512 threads, 98,304 B SMEM).
#[cfg(sm89)]
const GEMM_WIDE_SM89_N: usize = 256;
#[cfg(sm89)]
const GEMM_WIDE_SM89_SHARED: u32 = 4 * (128 + 256) * 64;
/// Blackwell sm_120a TMA warp-specialized dense GEMM constants:
/// - `128x128`: `4x4+1` warps (544 threads, 0 spills), 5 stages + 128B bars +
///   16 * 8 * 32 * 2B coalesced epilogue staging (92,288B FP8 / 94,336B MXFP8).
/// - `128x192`: `4x4+1` warps (544 threads, 0 spills, 4 warps/SMSP), 4 stages + 128B bars +
///   16 * 8 * 48 * 2B coalesced epilogue staging (96,384B FP8 / 99,456B MXFP8).
#[cfg(not(sm89))]
const TMA_WIDE_N: usize = 192;
#[cfg(not(sm89))]
const TMA_THREADS_16P1: u32 = 544;
#[cfg(not(sm89))]
const TMA_FP8_128X128_SHARED: u32 = 5 * (128 + 128) * 64 + 4 * (128 * 4) + 128 + 16 * 8 * 32 * 2;
#[cfg(not(sm89))]
const TMA_MXFP8_128X128_SHARED: u32 =
    5 * (128 + 128) * 64 + 4 * ((128 + 128) * 4) + 128 + 16 * 8 * 32 * 2;
#[cfg(not(sm89))]
const TMA_FP8_128X192_SHARED: u32 = 4 * (128 + 192) * 64 + 4 * (128 * 4) + 128 + 16 * 8 * 48 * 2;
#[cfg(not(sm89))]
const TMA_MXFP8_128X192_SHARED: u32 =
    4 * (128 + 192) * 64 + 4 * ((128 + 192) * 4) + 128 + 16 * 8 * 48 * 2;
/// k of [`LinearFp8::gemm`] must be a multiple of this: one pipeline stage.
const GEMM_K: usize = 128;
/// Maximum tiles and total float capacity of the split-K partial workspace (3.0 MiB on sm_120a,
/// 8.0 MiB on sm_89 to cover `128x128` split-K=4 on `hc.down` `M=2048, K=8192, N=256`).
const SPLITK_MAX_TILES: usize = 128;
const SPLITK_PARTIAL_FLOATS: usize = if cfg!(sm89) {
    32 * 4 * GEMM_TILE * GEMM_TILE
} else {
    64 * 6 * GEMM_THIN_M * GEMM_THIN_N
};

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
        self.split_slots_range_mut(rows, k, 0, count)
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

/// One product `out [m, n] = x_q [m, k] @ weight [n, k]^T` of [`LinearFp8::gemm_raw_quantized`]
/// with separate E4M3 values + per-row F32 scales and an MXFP8 input already stored in [`Fp8Rows`].
pub struct Fp8RawGemmQuantized<'a> {
    /// Row-major E4M3 weights, `[rows, k]`.
    pub values: CudaView<'a, u8>,
    /// One F32 scale per weight row.
    pub scales: CudaView<'a, f32>,
    /// Number of weight rows and output columns.
    pub rows: usize,
    /// Number of weight columns and input columns.
    pub k: usize,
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

/// Device pointers and logical shape of one FP8/MXFP8 GEMM weight matrix (or column slice).
#[derive(Clone, Copy)]
struct WeightSlice {
    w_ptr: u64,
    w_scale_ptr: u64,
    rows: usize,
    k: usize,
}

/// Internal descriptor shared by [`LinearFp8::gemm`], [`LinearFp8::gemm_raw`], and
/// [`LinearFp8::gemm_mxfp8`].
struct RawProduct<'a> {
    w: WeightSlice,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

/// Internal descriptor shared by [`LinearFp8::gemm_quantized`] and
/// [`LinearFp8::gemm_mxfp8_quantized`].
struct RawQuantizedProduct<'a> {
    w: WeightSlice,
    x_offset: usize,
    out: CudaViewMut<'a, bf16>,
}

struct GemmTile<'a> {
    function: &'a CudaFunction,
    tile_m: usize,
    tile_n: usize,
    threads: u32,
    shared: u32,
    use_tma: bool,
}

impl<'a> GemmTile<'a> {
    const fn std(
        function: &'a CudaFunction,
        tile_m: usize,
        tile_n: usize,
        threads: u32,
        shared: u32,
    ) -> Self {
        Self {
            function,
            tile_m,
            tile_n,
            threads,
            shared,
            use_tma: false,
        }
    }
}

#[derive(Clone, Copy)]
struct GemmDims {
    m: usize,
    k: usize,
    w_stride: usize,
}

struct GemmBatchBuilder<'a> {
    tile: GemmTile<'a>,
    batch: GemmBatch,
    m: usize,
    k: usize,
    tiles: usize,
    values_base: u64,
    scales_base: u64,
}

impl GemmBatchBuilder<'_> {
    fn push(
        &mut self,
        i: usize,
        stream: &CudaStream,
        w: &WeightSlice,
        x_offset: usize,
        out: &mut CudaViewMut<'_, bf16>,
    ) -> anyhow::Result<()> {
        let n = w.rows;
        ensure!(
            w.k == self.k,
            "product {i} has k = {}, expected {}",
            w.k,
            self.k
        );
        ensure!(
            out.len() == self.m * n,
            "product {i}: out has {} elements, expected {} x {n}",
            out.len(),
            self.m
        );
        self.tiles += self.m.div_ceil(self.tile.tile_m) * n.div_ceil(self.tile.tile_n);
        let (out_ptr, _) = out.device_ptr_mut(stream);
        self.batch.p[i] = GemmProduct {
            w: w.w_ptr,
            w_scale: w.w_scale_ptr,
            x: self.values_base + u64::try_from(x_offset)?,
            x_scale: self.scales_base + u64::try_from(x_offset / 32)?,
            out: out_ptr,
            n: i32::try_from(n).context("too many columns")?,
            tile_end: i32::try_from(self.tiles).context("too many tiles")?,
        };
        Ok(())
    }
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

    fn load_gemm_family(
        load_gemm: &impl Fn(&str, u32) -> anyhow::Result<CudaFunction>,
        mxfp8: bool,
        has_native_fp8: bool,
    ) -> anyhow::Result<GemmFamily> {
        let _ = has_native_fp8;
        let p = if mxfp8 { "gemm_mxfp8" } else { "gemm_fp8" };
        let large_shared = if mxfp8 {
            GEMM_MXFP8_SHARED
        } else {
            GEMM_SHARED
        };
        let med_shared = if mxfp8 {
            GEMM_MXFP8_MED_SHARED
        } else {
            GEMM_MED_SHARED
        };
        let narrow_shared = if mxfp8 {
            GEMM_MXFP8_NARROW_SHARED
        } else {
            GEMM_NARROW_SHARED
        };
        let thin_shared = if mxfp8 {
            GEMM_MXFP8_THIN_SHARED
        } else {
            GEMM_THIN_SHARED
        };
        #[cfg(not(sm89))]
        let tma_128x128_shared = if mxfp8 {
            TMA_MXFP8_128X128_SHARED
        } else {
            TMA_FP8_128X128_SHARED
        };
        #[cfg(not(sm89))]
        let tma_128x192_shared = if mxfp8 {
            TMA_MXFP8_128X192_SHARED
        } else {
            TMA_FP8_128X192_SHARED
        };
        Ok(GemmFamily {
            large: load_gemm(&format!("{p}_128x128"), large_shared)?,
            large_shared,
            med: load_gemm(&format!("{p}_64x128"), med_shared)?,
            med_shared,
            small: load_gemm(&format!("{p}_64x64"), GEMM_SMALL_SHARED)?,
            small_shared: GEMM_SMALL_SHARED,
            narrow: load_gemm(&format!("{p}_64x32"), narrow_shared)?,
            narrow_splitk: load_gemm(&format!("{p}_64x32_splitk"), narrow_shared)?,
            narrow_shared,
            thin: load_gemm(&format!("{p}_32x64"), thin_shared)?,
            thin_splitk: load_gemm(&format!("{p}_32x64_splitk"), thin_shared)?,
            thin_shared,
            #[cfg(sm89)]
            large_splitk: if mxfp8 {
                None
            } else {
                Some(load_gemm("gemm_fp8_128x128_splitk", GEMM_SHARED)?)
            },
            #[cfg(sm89)]
            wide: if mxfp8 || !has_native_fp8 {
                None
            } else {
                Some(load_gemm("gemm_fp8_128x256", GEMM_WIDE_SM89_SHARED)?)
            },
            #[cfg(not(sm89))]
            tma_128x128: load_gemm(&format!("{p}_tma_128x128"), tma_128x128_shared)?,
            #[cfg(not(sm89))]
            tma_128x128_shared,
            #[cfg(not(sm89))]
            tma_128x192: load_gemm(&format!("{p}_tma_128x192"), tma_128x192_shared)?,
            #[cfg(not(sm89))]
            tma_128x192_shared,
            large_threads: if mxfp8 {
                GEMM_THREADS
            } else {
                GEMM_FP8_LARGE_THREADS
            },
            small_threads: if mxfp8 {
                GEMM_SMALL_THREADS
            } else {
                GEMM_FP8_SMALL_THREADS
            },
        })
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "linear_fp8", cubin!("linear_fp8"))?;
        let load_fn = |name: &str| cubins.load_function(ctx, &module, name);
        let sms = usize::try_from(ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)?;
        let cc_major = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )?;
        let cc_minor = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )?;
        let has_native_fp8 = (cc_major, cc_minor) >= (8, 9);
        let entry = |k, name: &str| -> anyhow::Result<Entry> {
            Ok(Entry {
                k,
                function: load_fn(name)?,
            })
        };
        let load_gemm = |name: &str, shared: u32| -> anyhow::Result<CudaFunction> {
            let function = load_fn(name)?;
            cubins.set_default_dynamic_smem(name, &function, usize::try_from(shared)?)?;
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
        #[cfg(not(sm89))]
        let streamk_partials =
            init_stream.alloc_zeros::<f32>(sms.max(1) * GEMM_TILE * TMA_WIDE_N)?;
        #[cfg(not(sm89))]
        let streamk_flags = init_stream.alloc_zeros::<u32>(sms.max(1))?;
        init_stream.synchronize()?;
        Ok(Self {
            entries: vec![
                entry(2304, "gemv_fp8_k2304")?,
                entry(3072, "gemv_fp8_k3072")?,
            ],
            mxfp8_entries: vec![entry(3072, "gemv_mxfp8_k3072")?],
            quantize: load_fn("quantize_e4m3_rows")?,
            gemm: Self::load_gemm_family(&load_gemm, false, has_native_fp8)?,
            gemm_mxfp8: Self::load_gemm_family(&load_gemm, true, has_native_fp8)?,
            gemm_argmax: load_gemm("gemm_fp8_128x128_argmax", GEMM_SHARED)?,
            quantize_rows: load_fn("quantize_rows_mxfp8_dense")?,
            #[cfg(not(sm89))]
            quantize_rows_batch: load_fn("quantize_rows_mxfp8_dense_batch")?,
            #[cfg(not(sm89))]
            quantize_rows_batch_row: load_fn("quantize_rows_mxfp8_dense_batch_row")?,
            #[cfg(sm89)]
            quantize_rows_fp8: load_fn("quantize_rows_fp8_dense")?,
            #[cfg(sm89)]
            quantize_rows_fp8_batch: load_fn("quantize_rows_fp8_dense_batch")?,
            splitk_partials,
            splitk_counters,
            #[cfg(not(sm89))]
            streamk_partials,
            #[cfg(not(sm89))]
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
                Ok(RawProduct {
                    w: p.weight.weight_slice(stream)?,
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
                    w: WeightSlice {
                        w_ptr,
                        w_scale_ptr,
                        rows: p.rows,
                        k: p.k,
                    },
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
                Ok(RawProduct {
                    w: p.weight.weight_slice(stream)?,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm(&self.gemm_mxfp8, stream, &mut raw, m, scratch)
    }

    fn start_gemm_batch<'a>(
        &self,
        family: &'a GemmFamily,
        stream: &CudaStream,
        n_rows: &[usize],
        dims: GemmDims,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<GemmBatchBuilder<'a>> {
        let GemmDims { m, k, w_stride } = dims;
        ensure!(
            (1..=MAX_PRODUCTS).contains(&n_rows.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            n_rows.len()
        );
        ensure!(m > 0, "no rows");
        ensure!(
            k > 0 && k.is_multiple_of(GEMM_K),
            "the FP8 GEMM needs k a positive multiple of {GEMM_K}, not {k}"
        );
        let tile = self.select_gemm_tile(family, m, k, n_rows, w_stride == 0);
        let batch = GemmBatch {
            count: i32::try_from(n_rows.len())?,
            m: i32::try_from(m).context("too many rows")?,
            k: i32::try_from(k)?,
            pdl: i32::from(!cfg!(sm89) && m <= GEMM_SMALL_TILE),
            w_stride: i32::try_from(w_stride)?,
            ..GemmBatch::default()
        };
        let (values_base, _) = scratch.values.device_ptr(stream);
        let (scales_base, _) = scratch.scales.device_ptr(stream);
        Ok(GemmBatchBuilder {
            tile,
            batch,
            m,
            k,
            tiles: 0,
            values_base,
            scales_base,
        })
    }

    fn launch_gemm(
        &self,
        family: &GemmFamily,
        stream: &CudaStream,
        products: &mut [RawProduct<'_>],
        m: usize,
        scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        let n_rows: Vec<usize> = products.iter().map(|p| p.w.rows).collect();
        let k = products.first().map_or(0, |p| p.w.k);
        let mut builder = self.start_gemm_batch(
            family,
            stream,
            &n_rows,
            GemmDims { m, k, w_stride: 0 },
            scratch,
        )?;
        let use_pdl = builder.batch.pdl != 0;
        // Each distinct input, by address, and its offset in the scratch.
        let mut inputs: Vec<(u64, usize)> = Vec::new();
        let mut quant_batch = QuantBatch {
            rows: builder.batch.m,
            k: builder.batch.k,
            pdl: builder.batch.pdl,
            ..QuantBatch::default()
        };
        for (i, p) in products.iter_mut().enumerate() {
            ensure!(
                p.x.len() == m * k,
                "product {i}: x has {} elements, expected {m} x {k}",
                p.x.len()
            );
            ensure!(
                p.w.w_ptr.is_multiple_of(16),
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
                    values: builder.values_base + u64::try_from(offset)?,
                    scales: builder.scales_base + u64::try_from(offset / 32)?,
                };
                quant_batch.count += 1;
                inputs.push((x_ptr, offset));
                offset
            };
            builder.push(i, stream, &p.w, offset, &mut p.out)?;
        }
        if quant_batch.count > 0 {
            #[cfg(sm89)]
            let (quant_fn, grid_x, block_x) = {
                let wpb = if m <= GEMM_THIN_M { 1 } else { 8 };
                (&self.quantize_rows_fp8_batch, m.div_ceil(wpb), 32 * wpb)
            };
            #[cfg(not(sm89))]
            let (quant_fn, grid_x, block_x) = if m <= GEMM_TILE {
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
        self.dispatch_gemm(family, stream, &builder.batch, builder.tiles, &builder.tile)
    }

    /// Chooses the tile kernel (`32x64`, `64x64`, `64x128`, `128x128`, or Blackwell `sm_120a`
    /// TMA warp-specialized `64x128` / `128x128` / `128x256`) for a batch of products of
    /// height `m`.
    fn select_gemm_tile<'a>(
        &self,
        family: &'a GemmFamily,
        m: usize,
        k: usize,
        ns: &[usize],
        allow_tma: bool,
    ) -> GemmTile<'a> {
        let n_tiles_128: usize = ns.iter().map(|&n| n.div_ceil(GEMM_TILE)).sum();
        let tiles_128 = m.div_ceil(GEMM_TILE) * n_tiles_128;
        let k_iters = k / GEMM_K;
        if m <= GEMM_THIN_M {
            GemmTile::std(
                &family.thin,
                GEMM_THIN_M,
                GEMM_THIN_N,
                GEMM_SMALL_THREADS,
                family.thin_shared,
            )
        } else if m <= GEMM_NARROW_M {
            GemmTile::std(
                &family.narrow,
                GEMM_NARROW_M,
                GEMM_NARROW_N,
                GEMM_SMALL_THREADS,
                family.narrow_shared,
            )
        } else if m > GEMM_SMALL_TILE
            && (tiles_128 >= self.sms
                || (!cfg!(sm89)
                    && allow_tma
                    && (tiles_128 * 4 >= self.sms * 3
                        || (tiles_128 >= 32 && tiles_128 * k_iters >= self.sms * 4)))
                || (cfg!(sm89) && m >= 1024 && k >= 4096 && tiles_128 > 0 && tiles_128 <= 32))
        {
            self.select_large_gemm_tile(family, m, k, ns, n_tiles_128, tiles_128, allow_tma)
        } else {
            let n_tiles_64: usize = ns.iter().map(|&n| n.div_ceil(GEMM_SMALL_TILE)).sum();
            let tiles_64 = m.div_ceil(GEMM_SMALL_TILE) * n_tiles_64;
            // `64x64` drops to 1 CTA/SM (50.9 KiB SMEM) and has no split-K. Very low-tile
            // projections (`tiles_64 <= 64`, e.g. `message_gate_down` in batched verify and
            // `hc.down` in 1024-tok prefill) leave most SMs idle on both Ada and Blackwell;
            // `64x32` + split-K (38 KiB SMEM, 2 CTAs/SM) increases active CTAs by 4-12x without
            // doubling `x` loads on wide-N projections (`W_o`, QKV, DFlash 2 `O`/`Down`).
            if tiles_64 <= 64 {
                GemmTile::std(
                    &family.narrow,
                    GEMM_NARROW_M,
                    GEMM_NARROW_N,
                    GEMM_SMALL_THREADS,
                    family.narrow_shared,
                )
            } else {
                GemmTile::std(
                    &family.small,
                    GEMM_SMALL_TILE,
                    GEMM_SMALL_TILE,
                    family.small_threads,
                    family.small_shared,
                )
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "large-tile dispatch dimensions")]
    fn select_large_gemm_tile<'a>(
        &self,
        family: &'a GemmFamily,
        m: usize,
        k: usize,
        ns: &[usize],
        n_tiles_128: usize,
        tiles_128: usize,
        allow_tma: bool,
    ) -> GemmTile<'a> {
        let sms = self.sms.max(1);
        let tiles_med = m.div_ceil(GEMM_MED_M) * n_tiles_128;
        let eff_128 = tiles_128 as f64 / (tiles_128.div_ceil(sms) * sms) as f64;
        let eff_med = tiles_med as f64 / (tiles_med.div_ceil(sms) * sms) as f64;
        #[cfg(not(sm89))]
        if allow_tma {
            let n_tiles_wide: usize = ns.iter().map(|&n| n.div_ceil(TMA_WIDE_N)).sum();
            let tiles_wide = m.div_ceil(GEMM_TILE) * n_tiles_wide;
            let mostly_wide = ns.iter().all(|&n| !(GEMM_TILE..TMA_WIDE_N).contains(&n));
            if k >= 1024 && tiles_wide >= sms && mostly_wide {
                return GemmTile {
                    function: &family.tma_128x192,
                    tile_m: GEMM_TILE,
                    tile_n: TMA_WIDE_N,
                    threads: TMA_THREADS_16P1,
                    shared: family.tma_128x192_shared,
                    use_tma: true,
                };
            }
            return GemmTile {
                function: &family.tma_128x128,
                tile_m: GEMM_TILE,
                tile_n: GEMM_TILE,
                threads: TMA_THREADS_16P1,
                shared: family.tma_128x128_shared,
                use_tma: true,
            };
        }
        #[cfg(sm89)]
        {
            let _ = allow_tma;
            if family.large_splitk.is_some()
                && m >= 1024
                && k >= 4096
                && tiles_128 > 0
                && tiles_128 <= 32
            {
                return GemmTile::std(
                    &family.large,
                    GEMM_TILE,
                    GEMM_TILE,
                    family.large_threads,
                    family.large_shared,
                );
            }
            if let Some(wide_fn) = family.wide.as_ref() {
                let n_tiles_wide: usize = ns.iter().map(|&n| n.div_ceil(GEMM_WIDE_SM89_N)).sum();
                let tiles_wide = m.div_ceil(GEMM_TILE) * n_tiles_wide;
                let eff_wide = tiles_wide as f64 / (tiles_wide.div_ceil(sms) * sms) as f64;
                if tiles_wide >= sms
                    && ns.iter().all(|&n| n >= GEMM_WIDE_SM89_N)
                    && eff_wide + 0.05 >= eff_128
                {
                    return GemmTile::std(
                        wide_fn,
                        GEMM_TILE,
                        GEMM_WIDE_SM89_N,
                        GEMM_FP8_LARGE_THREADS,
                        GEMM_WIDE_SM89_SHARED,
                    );
                }
            }
        }
        let med_eff_cutoff = if cfg!(sm89) { 0.70 } else { 0.80 };
        if eff_128 < med_eff_cutoff && eff_med >= eff_128 + 0.10 {
            GemmTile::std(
                &family.med,
                GEMM_MED_M,
                GEMM_MED_N,
                GEMM_THREADS,
                family.med_shared,
            )
        } else {
            GemmTile::std(
                &family.large,
                GEMM_TILE,
                GEMM_TILE,
                family.large_threads,
                family.large_shared,
            )
        }
    }

    /// Launches the TMA warp-specialized GEMM, split-K GEMM, or standard GEMM.
    fn dispatch_gemm(
        &self,
        family: &GemmFamily,
        stream: &CudaStream,
        batch: &GemmBatch,
        tiles: usize,
        tile: &GemmTile<'_>,
    ) -> anyhow::Result<()> {
        let pdl = batch.pdl != 0;
        #[cfg(not(sm89))]
        if tile.use_tma {
            return self.dispatch_tma_gemm(stream, batch, tiles, tile, pdl);
        }
        let &GemmTile {
            function,
            tile_m,
            tile_n,
            threads,
            shared,
            use_tma,
        } = tile;
        let _ = use_tma;
        let steps = usize::try_from(batch.k)? / GEMM_K;
        #[cfg(sm89)]
        let large_sk = if tile_m == GEMM_TILE && tile_n == GEMM_TILE && tiles <= 32 && steps >= 16 {
            family.large_splitk.as_ref()
        } else {
            None
        };
        #[cfg(not(sm89))]
        let large_sk: Option<&CudaFunction> = None;
        let splitk_fn = if tile_m == GEMM_THIN_M && tile_n == GEMM_THIN_N {
            Some(&family.thin_splitk)
        } else if tile_m == GEMM_NARROW_M && tile_n == GEMM_NARROW_N {
            Some(&family.narrow_splitk)
        } else {
            large_sk
        };
        let split_k = if splitk_fn.is_some() && tiles > 0 && tiles <= SPLITK_MAX_TILES {
            let target_ctas = if tile_m == GEMM_TILE {
                self.sms
            } else {
                2 * self.sms
            };
            let desired = target_ctas / tiles;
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

    #[cfg(not(sm89))]
    fn dispatch_tma_gemm(
        &self,
        stream: &CudaStream,
        batch: &GemmBatch,
        tiles: usize,
        tile: &GemmTile<'_>,
        pdl: bool,
    ) -> anyhow::Result<()> {
        let (partials, _) = self.streamk_partials.device_ptr(stream);
        let (flags, _) = self.streamk_flags.device_ptr(stream);
        let count = usize::try_from(batch.count)?;
        let m = usize::try_from(batch.m)?;
        let k = usize::try_from(batch.k)?;
        let k_iters = k / GEMM_K;
        let pure_streamk = tiles < self.sms && tiles >= 32 && tiles * k_iters >= self.sms * 4;
        let num_ctas = if pure_streamk {
            self.sms.max(1)
        } else {
            self.sms.max(1).min(tiles).max(1)
        };
        let rem = tiles % num_ctas;
        let wave_eff = tiles as f64 / (tiles.div_ceil(num_ctas) * num_ctas) as f64;
        // Hybrid DP + Stream-K: run full waves with zero split overhead; Stream-K a moderate
        // tail (`rem >= 32` -> at most ~3 helpers/owner), last `1.x` waves when `wave_eff < 0.80`,
        // or pure Stream-K (`dp_tiles = 0`) for tall-K/narrow-N shapes (e.g. `4096x256x8192`).
        let dp_tiles = if pure_streamk {
            0
        } else if rem == 0 {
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
        let box_m = u32::try_from(tile.tile_m)?;
        let box_n = u32::try_from(tile.tile_n)?;
        for i in 0..count {
            let p = batch.p[i];
            let n = usize::try_from(p.n)?;
            tma.tmap_w[i] = encode_tma_2d(p.w, n, k, box_n)?;
            tma.tmap_x[i] = encode_tma_2d(p.x, m, k, box_m)?;
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(num_ctas)?, 1, 1),
            block_dim: (tile.threads, 1, 1),
            shared_mem_bytes: tile.shared,
        };
        // SAFETY: `tma` matches `gemm8::TmaBatch`; every `tmap_w[i]` / `tmap_x[i]` encodes
        // validated 16B-aligned `[n, k]` / `[m, k]` device buffers with `SWIZZLE_64B`;
        // `num_ctas <= sms` so `partials` and `flags` hold at least one slot per CTA and
        // flags self-reset to 0 before completion.
        unsafe { launch_by_value(stream, tile.function, config, &tma, pdl) }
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
                Ok(RawQuantizedProduct {
                    w: p.weight.weight_slice(stream)?,
                    x_offset: p.x_offset,
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
        self.launch_gemm_quantized(&self.gemm, stream, &mut raw, m, 0, scratch)
    }

    /// [`Self::gemm_quantized`] for separate E4M3 weight values `[rows, k]` and per-row F32
    /// scales `[rows]` (`Qwen4` FP8 dense projections), reading pre-quantized MXFP8 activations
    /// directly from `scratch`.
    pub fn gemm_raw_quantized(
        &self,
        stream: &CudaStream,
        products: &mut [Fp8RawGemmQuantized<'_>],
        m: usize,
        scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        let mut raw: Vec<RawQuantizedProduct<'_>> = products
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
                Ok(RawQuantizedProduct {
                    w: WeightSlice {
                        w_ptr,
                        w_scale_ptr,
                        rows: p.rows,
                        k: p.k,
                    },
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
                let mut w = p.weight.weight_slice(stream)?;
                w.w_ptr += u64::try_from(w_col_offset)?;
                w.k = slice_k;
                Ok(RawQuantizedProduct {
                    w,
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
                Ok(RawQuantizedProduct {
                    w: p.weight.weight_slice(stream)?,
                    x_offset: p.x_offset,
                    out: p.out.slice_mut(..),
                })
            })
            .collect::<anyhow::Result<_>>()?;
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
        let n_rows: Vec<usize> = products.iter().map(|p| p.w.rows).collect();
        let k = products.first().map_or(0, |p| p.w.k);
        let mut builder = self.start_gemm_batch(
            family,
            stream,
            &n_rows,
            GemmDims { m, k, w_stride },
            scratch,
        )?;
        for (i, p) in products.iter_mut().enumerate() {
            ensure!(
                p.x_offset.is_multiple_of(32) && p.x_offset + m * k <= scratch.values.len(),
                "product {i}: x_offset {} + {} exceeds scratch capacity {}",
                p.x_offset,
                m * k,
                scratch.values.len()
            );
            builder.push(i, stream, &p.w, p.x_offset, &mut p.out)?;
        }
        self.dispatch_gemm(family, stream, &builder.batch, builder.tiles, &builder.tile)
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
        #[cfg(sm89)]
        let func = &self.quantize_rows_fp8;
        #[cfg(not(sm89))]
        let func = &self.quantize_rows;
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
        launch_gemv(
            &self.entries,
            "FP8",
            stream,
            products.iter_mut().map(|p| GemvRef {
                data: &p.weight.data,
                rows: p.weight.rows,
                padded_rows: p.weight.padded_rows(),
                k: p.weight.k,
                x: &p.x,
                out: &mut p.out,
            }),
            start,
        )
    }

    /// Runs every MXFP8 block-32 product in one launch: BF16 inputs and outputs, F32
    /// accumulation, with each 32-element UE8M0 block scale applied as weights accumulate.
    pub fn gemv_mxfp8(
        &self,
        stream: &CudaStream,
        products: &mut [Mxfp8Gemv<'_>],
        start: Start,
    ) -> anyhow::Result<()> {
        launch_gemv(
            &self.mxfp8_entries,
            "MXFP8 GEMV",
            stream,
            products.iter_mut().map(|p| GemvRef {
                data: &p.weight.data,
                rows: p.weight.rows,
                padded_rows: p.weight.padded_rows(),
                k: p.weight.k,
                x: &p.x,
                out: &mut p.out,
            }),
            start,
        )
    }
}

struct GemvRef<'a, 'b> {
    data: &'a CudaSlice<u8>,
    rows: usize,
    padded_rows: usize,
    k: usize,
    x: &'b CudaView<'a, bf16>,
    out: &'b mut CudaViewMut<'a, bf16>,
}

fn launch_gemv<'a: 'b, 'b>(
    entries: &[Entry],
    label: &str,
    stream: &CudaStream,
    products: impl ExactSizeIterator<Item = GemvRef<'a, 'b>>,
    start: Start,
) -> anyhow::Result<()> {
    let count = products.len();
    ensure!(
        (1..=MAX_PRODUCTS).contains(&count),
        "{count} products, expected 1 to {MAX_PRODUCTS}"
    );
    let mut batch = Batch {
        count: i32::try_from(count)?,
        pdl: i32::from(start == Start::Early),
        ..Batch::default()
    };
    let mut resolved: Option<(usize, &Entry)> = None;
    let mut blocks = 0usize;
    for (i, p) in products.enumerate() {
        let (k, _) = if let Some(pair) = resolved {
            pair
        } else {
            let entry = entries
                .iter()
                .find(|e| e.k == p.k)
                .with_context(|| format!("no {label} product for k = {}", p.k))?;
            *resolved.insert((p.k, entry))
        };
        ensure!(p.k == k, "product {i} has k = {}, expected {k}", p.k);
        ensure!(
            p.x.len() == k,
            "product {i}: input has {} elements",
            p.x.len()
        );
        ensure!(
            p.out.len() == p.rows,
            "product {i}: output has {} elements, expected {}",
            p.out.len(),
            p.rows
        );
        // Event tracking is off (see `Gpu`), so the guards do nothing.
        let (w, _) = p.data.device_ptr(stream);
        let (x, _) = p.x.device_ptr(stream);
        let (out, _) = p.out.device_ptr_mut(stream);
        ensure!(
            (w | x).is_multiple_of(16),
            "product {i}: weight and input must be 16-byte aligned"
        );
        blocks += p.rows.div_ceil(ROWS_PER_BLOCK);
        batch.seg[i] = Segment {
            w,
            scale: w + u64::try_from(p.padded_rows * k)?,
            x,
            out,
            rows: i32::try_from(p.rows).context("too many rows")?,
            block_end: i32::try_from(blocks).context("too many rows")?,
        };
    }
    let Some((k, entry)) = resolved else {
        unreachable!("count >= 1 checked above");
    };
    let config = LaunchConfig {
        grid_dim: (u32::try_from(blocks)?, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: u32::try_from(k * size_of::<bf16>())?,
    };
    // SAFETY: `batch` has the kernel's `Batch` layout. Each weight buffer holds `padded_rows` rows
    // of `k` E4M3 bytes followed by its per-row or per-32 block scales, and a segment's blocks
    // cover at most its padded rows; the kernel stores only rows below `rows` and reads `x` only
    // after `pdl_wait`.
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
