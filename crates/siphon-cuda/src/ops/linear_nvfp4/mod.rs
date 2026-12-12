//! Matrix-vector products with NVFP4 (E2M1) weights for decode (`src/ops/linear_nvfp4/linear_nvfp4.cu`).
//!
//! [`LinearNvfp4::quantize`] / [`LinearNvfp4::quantize_any`] turn a BF16 weight into an
//! [`Nvfp4Matrix`]: packed E2M1 pairs, one E4M3 block scale per 16 values (Four Over Six by
//! squared error), and one F32 outer scale per row, `amax / 1536`. [`LinearNvfp4::gemv`]
//! runs a batch of products `out = weight @ x` with BF16 inputs and outputs and F32
//! accumulation, and [`LinearNvfp4::gemv_argmax`] runs a fused greedy LM-head argmax.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    DevicePtrMut as _, LaunchConfig, PushKernelArg as _,
    sys::{CUdevice_attribute, CUfunction_attribute},
};
use half::bf16;

#[cfg(not(sm89))]
use crate::gpu::{TensorMap, encode_tma_2d};
use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, KernelArgs, cubin},
    ops::linear::{Prefetch, Start, launch_by_value},
};

/// Products one launch accepts, `kMaxSegments` in the kernel.
pub const MAX_PRODUCTS: usize = 8;
/// Maximum partial blocks [`LinearNvfp4::gemv_argmax`] writes per launch.
pub const ARGMAX_MAX_BLOCKS: usize = 2048;
/// Threads per block, `kThreads` in the kernel.
const THREADS: u32 = 128;
/// Warps per block, `kWarps` in the kernel.
const WARPS: usize = 4;
/// Rows per tile of `gemv_nvfp4_k2304_argmax` (`kWarps * R = 4 * 4`).
const ARGMAX_TILE_ROWS: usize = 16;
/// Rows of an [`Nvfp4Matrix`] round up to a multiple of this, which every entry point's
/// block height divides, so no load leaves the matrix.
const ROW_PAD: usize = 32;
/// M-tile height of `gemm_nvfp4_64x128_argmax`.
const GEMM_ARGMAX_BM: usize = 64;
/// N-tile width of `gemm_nvfp4_64x128_argmax` (vocab columns per partial).
pub const GEMM_ARGMAX_BN: usize = 128;
/// Dynamic shared memory for `gemm_nvfp4_64x128[_argmax]`:
/// - `sm_89`: 2 W chunks x 16,384 B + 2 scale slots x 2,048 B + 2 X stages x 4,096 B +
///   1,408 B table = 46,464 B (2 CTAs/SM with 100% carveout).
/// - `sm_120a`: 3 stages x 13,824 B = 41,472 B (2 CTAs/SM).
const GEMM_ARGMAX_SMEM: u32 = if cfg!(sm89) {
    2 * 16_384 + 2 * 2_048 + 2 * 4_096 + 176 * 8
} else {
    3 * 13_824
};
/// Blackwell `sm_120a` TMA warp-specialized NVFP4 GEMM constants:
/// - `128x192`: `2x6+1` warps (416 threads), 4 stages x 23,040 B + 128 B mbarriers + 6,144 B
///   warp-local STG.128 epilogue = 98,432 B dynamic SMEM (1 CTA/SM).
/// - `128x128`: `4x4+1` warps (544 threads), 5 stages x 18,432 B + 128 B mbarriers + 8,192 B
///   warp-local STG.128 epilogue = 100,480 B dynamic SMEM (1 CTA/SM).
#[cfg(not(sm89))]
const TMA_BM: usize = 128;
#[cfg(not(sm89))]
const TMA_BN_128: usize = 128;
#[cfg(not(sm89))]
const TMA_BN_192: usize = 192;
#[cfg(not(sm89))]
const TMA_THREADS_128: u32 = 544;
#[cfg(not(sm89))]
const TMA_THREADS_192: u32 = 416;
#[cfg(not(sm89))]
const TMA_128X128_SMEM: u32 = 5 * ((128 + 128) * 64 + (128 + 128) * 8) + 128 + 16 * 512;
#[cfg(not(sm89))]
const TMA_128X192_SMEM: u32 = 4 * ((128 + 192) * 64 + (128 + 192) * 8) + 128 + 12 * 512;
/// Minimum Split-K tile-counter capacity and partial-slot capacity pre-allocated in
/// [`Nvfp4Rows::new_dynamic`] on `sm_120a` (`512 * 64 * 128 = 4,194,304` floats = 16 MiB, also
/// covering `sms * 128 * 192` Stream-K partials on RTX 5090).
#[cfg(not(sm89))]
const SPLITK_MAX_TILES: usize = 128;
#[cfg(not(sm89))]
const SPLITK_MIN_SLOTS: usize = 512;

/// Scratch for quantized activation rows (`[rows, k]`), consumed by [`LinearNvfp4::gemm`] and
/// [`LinearNvfp4::gemm_argmax`]. Holds NVFP4 activations on `sm_120a` and paired E4M3 activations
/// on `sm_89`.
#[derive(Debug)]
pub struct Nvfp4Rows {
    values: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    outer: CudaSlice<f32>,
    /// Shared F32 partial workspace for `sm_120a` Stream-K TMA and Split-K GEMMs
    /// (pre-allocated in [`Self::new_dynamic`] for 100% CUDA-graph safety).
    #[cfg(not(sm89))]
    gemm_partials: Option<CudaSlice<f32>>,
    /// Self-resetting per-CTA / per-tile flags and split counters (`0` before/after each launch).
    #[cfg(not(sm89))]
    gemm_flags: Option<CudaSlice<u32>>,
    rows: usize,
    k: usize,
}

impl Nvfp4Rows {
    /// Allocates quantized activation scratch sized for up to `max_rows` rows and up to
    /// `max_elems` total input elements (allowing variable `k` multiples of 128 across calls).
    /// On `sm_120a`, also pre-allocates Stream-K / Split-K F32 partial and flag workspaces so
    /// [`LinearNvfp4::gemm_raw_quantized`] is allocation-free and CUDA-graph-safe.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn new_dynamic(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<Self> {
        let cap_rows = max_rows.max(1);
        let cap_elems = max_elems.max(128).next_multiple_of(128);
        let (values_len, scales_len) = if cfg!(sm89) {
            (cap_elems, 1)
        } else {
            (cap_elems / 2, cap_elems / 16)
        };
        #[cfg(not(sm89))]
        let (gemm_partials, gemm_flags) = {
            let sms = usize::try_from(
                stream
                    .context()
                    .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            )?
            .max(1);
            let partials_floats =
                (sms * TMA_BM * TMA_BN_192).max(SPLITK_MIN_SLOTS * GEMM_ARGMAX_BM * GEMM_ARGMAX_BN);
            let flags_len = sms.max(SPLITK_MAX_TILES);
            (
                Some(stream.alloc_zeros::<f32>(partials_floats)?),
                Some(stream.alloc_zeros::<u32>(flags_len)?),
            )
        };
        Ok(Self {
            values: stream.alloc_zeros::<u8>(values_len)?,
            scales: stream.alloc_zeros::<u8>(scales_len)?,
            outer: stream.alloc_zeros::<f32>(cap_rows)?,
            #[cfg(not(sm89))]
            gemm_partials,
            #[cfg(not(sm89))]
            gemm_flags,
            rows: cap_rows,
            k: 0,
        })
    }

    /// Allocates quantized activation scratch for up to `rows` rows of width `k` (a multiple of
    /// 128).
    pub fn new(stream: &Arc<CudaStream>, rows: usize, k: usize) -> anyhow::Result<Self> {
        ensure!(
            k > 0 && k.is_multiple_of(128),
            "NVFP4 activation scratch requires k multiple of 128, got {k}"
        );
        let cap = rows.max(1);
        let (values_len, scales_len) = if cfg!(sm89) {
            (cap * k, 1)
        } else {
            (cap * (k / 2), cap * (k / 16))
        };
        Ok(Self {
            values: stream.alloc_zeros::<u8>(values_len)?,
            scales: stream.alloc_zeros::<u8>(scales_len)?,
            outer: stream.alloc_zeros::<f32>(cap)?,
            #[cfg(not(sm89))]
            gemm_partials: None,
            #[cfg(not(sm89))]
            gemm_flags: None,
            rows,
            k,
        })
    }
}

/// A weight `[rows, k]` as packed E2M1 bytes `[padded_rows, k / 2]`, E4M3 block scales
/// `[padded_rows, k / 16]` and one F32 outer scale per padded row, in one device buffer.
/// Padding rows are zero.
#[derive(Debug)]
pub struct Nvfp4Matrix {
    data: CudaSlice<u8>,
    rows: usize,
    k: usize,
}

impl Nvfp4Matrix {
    /// Allocates a zero-initialized [`Nvfp4Matrix`] of `[rows, k]` (for incremental
    /// population via [`LinearNvfp4::quantize_indexed`]).
    pub fn alloc_zeros(stream: &Arc<CudaStream>, rows: usize, k: usize) -> anyhow::Result<Self> {
        ensure!(rows > 0, "weight has no rows");
        ensure!(
            k > 0 && k.is_multiple_of(32),
            "NVFP4 quantization requires k multiple of 32, got {k}"
        );
        let padded = rows.next_multiple_of(ROW_PAD);
        let values_bytes = padded * (k / 2);
        let scales_bytes = padded * (k / 16);
        let outer_bytes = 4 * padded;
        let data = stream.alloc_zeros::<u8>(values_bytes + scales_bytes + outer_bytes)?;
        Ok(Self { data, rows, k })
    }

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

    fn values_bytes(&self) -> usize {
        self.padded_rows() * (self.k / 2)
    }

    fn scales_bytes(&self) -> usize {
        self.padded_rows() * (self.k / 16)
    }

    /// The whole buffer: values, block scales and outer scales.
    #[must_use]
    pub fn buffer(&self) -> &CudaSlice<u8> {
        &self.data
    }

    /// Device bytes the matrix takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The packed E2M1 values `[rows, k / 2]`, as bytes.
    #[must_use]
    pub fn values(&self) -> CudaView<'_, u8> {
        self.data.slice(..self.rows * (self.k / 2))
    }

    /// The E4M3 block scales `[rows, k / 16]`, as bytes.
    #[must_use]
    pub fn scales(&self) -> CudaView<'_, u8> {
        let start = self.values_bytes();
        self.data.slice(start..start + self.rows * (self.k / 16))
    }

    /// The F32 outer scales `[rows]`, as little-endian bytes.
    #[must_use]
    pub fn outer(&self) -> CudaView<'_, u8> {
        let start = self.values_bytes() + self.scales_bytes();
        self.data.slice(start..start + 4 * self.rows)
    }
}

/// One product `out = weight @ x` of a batch.
pub struct Nvfp4Gemv<'a> {
    weight: &'a Nvfp4Matrix,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> Nvfp4Gemv<'a> {
    /// `x` has `weight.k()` elements and `out` `weight.rows()`.
    pub fn new(
        weight: &'a Nvfp4Matrix,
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
    outer: u64,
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

/// Kernel parameter for `gemm_nvfp4_tma_{128x128,128x192}`, matching `Nvfp4TmaParams`.
#[cfg(not(sm89))]
#[repr(C, align(128))]
#[derive(Clone, Copy, Default)]
struct Nvfp4TmaParams {
    tmap_w: TensorMap,
    tmap_x: TensorMap,
    w_scales: u64,
    global_scale: u64,
    x_scales: u64,
    x_outer: u64,
    out: u64,
    partials: u64,
    flags: u64,
    m: i32,
    n: i32,
    ld: i32,
    k: i32,
    total_tiles: i32,
    dp_tiles: i32,
}
#[cfg(not(sm89))]
const _: () = assert!(size_of::<Nvfp4TmaParams>() == 384);

/// One entry point, the `k` it serves, and the output rows one block covers.
#[derive(Debug)]
struct Entry {
    k: usize,
    rows_per_block: usize,
    function: CudaFunction,
}

/// CUDA entry points for NVFP4 weight conversion and matrix products.
#[derive(Debug)]
pub struct LinearNvfp4 {
    entries: Vec<Entry>,
    argmax_k2304: CudaFunction,
    argmax_max_blocks: usize,
    quantize: CudaFunction,
    quantize_indexed: CudaFunction,
    quantize_acts: CudaFunction,
    gemm_64x128: CudaFunction,
    gemm_argmax_64x128: CudaFunction,
    #[cfg(not(sm89))]
    gemm_64x128_splitk: CudaFunction,
    #[cfg(not(sm89))]
    gemm_tma_128x128: CudaFunction,
    #[cfg(not(sm89))]
    gemm_tma_128x192: CudaFunction,
    #[cfg(not(sm89))]
    sms: usize,
}

impl LinearNvfp4 {
    /// Loads the NVFP4 linear kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "linear_nvfp4", cubin!("linear_nvfp4"))?;
        let load_fn = |name: &str| cubins.load_function(ctx, &module, name);
        let entry = |k, rows_per_block, name: &str| -> anyhow::Result<Entry> {
            Ok(Entry {
                k,
                rows_per_block,
                function: load_fn(name)?,
            })
        };
        let argmax_k2304 = load_fn("gemv_nvfp4_k2304_argmax")?;
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let smem = 2304 * size_of::<bf16>();
        let resident = usize::try_from(
            argmax_k2304.occupancy_max_active_blocks_per_multiprocessor(THREADS, smem, None)?,
        )?;
        // One exact resident wave avoids partial-wave tail imbalance and redundant x_smem
        // reloads across the persistent tile loop.
        let argmax_max_blocks = (sms * resident).clamp(1, ARGMAX_MAX_BLOCKS);
        let gemm_64x128 = load_fn("gemm_nvfp4_64x128")?;
        let gemm_argmax_64x128 = load_fn("gemm_nvfp4_64x128_argmax")?;
        #[cfg(not(sm89))]
        let (gemm_64x128_splitk, gemm_tma_128x128, gemm_tma_128x192) = {
            let splitk = load_fn("gemm_nvfp4_64x128_splitk")?;
            let tma_128 = load_fn("gemm_nvfp4_tma_128x128")?;
            cubins.set_default_dynamic_smem(
                "gemm_nvfp4_tma_128x128",
                &tma_128,
                usize::try_from(TMA_128X128_SMEM)?,
            )?;
            let tma_192 = load_fn("gemm_nvfp4_tma_128x192")?;
            cubins.set_default_dynamic_smem(
                "gemm_nvfp4_tma_128x192",
                &tma_192,
                usize::try_from(TMA_128X192_SMEM)?,
            )?;
            (splitk, tma_128, tma_192)
        };
        if cfg!(sm89) {
            for f in [&gemm_64x128, &gemm_argmax_64x128] {
                f.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
            }
        }
        Ok(Self {
            entries: vec![
                entry(2304, 16, "gemv_nvfp4_k2304")?,
                entry(3072, 8, "gemv_nvfp4_k3072")?,
            ],
            argmax_k2304,
            argmax_max_blocks,
            quantize: load_fn("quantize_nvfp4_rows")?,
            quantize_indexed: load_fn("quantize_nvfp4_rows_indexed")?,
            quantize_acts: load_fn("quantize_nvfp4_acts")?,
            gemm_64x128,
            gemm_argmax_64x128,
            #[cfg(not(sm89))]
            gemm_64x128_splitk,
            #[cfg(not(sm89))]
            gemm_tma_128x128,
            #[cfg(not(sm89))]
            gemm_tma_128x192,
            #[cfg(not(sm89))]
            sms: sms.max(1),
        })
    }

    /// Whether [`Self::gemv`] takes products with input length `k`.
    #[must_use]
    pub fn supports(&self, k: usize) -> bool {
        self.entries.iter().any(|e| e.k == k)
    }

    /// Quantizes a BF16 weight `[rows, k]` to an [`Nvfp4Matrix`], checking that `k` is
    /// supported by [`Self::gemv`].
    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        weight: &impl DeviceIn<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Nvfp4Matrix> {
        ensure!(
            self.supports(k),
            "no NVFP4 product for k = {k}; use quantize_any for other multiples of 32"
        );
        self.quantize_any(stream, weight, rows, k)
    }

    /// Quantizes a BF16 weight `[rows, k]` to an [`Nvfp4Matrix`] for any `k` that is a
    /// positive multiple of 32 (e.g. draft projections served by `LinearRows`).
    pub fn quantize_any(
        &self,
        stream: &Arc<CudaStream>,
        weight: &impl DeviceIn<bf16>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<Nvfp4Matrix> {
        let weight = weight.view();
        ensure!(rows > 0, "weight has no rows");
        ensure!(
            k > 0 && k.is_multiple_of(32),
            "NVFP4 quantization requires k multiple of 32, got {k}"
        );
        ensure!(
            weight.len() == rows * k,
            "weight has {} elements, expected {rows} x {k}",
            weight.len()
        );
        let mut mat = Nvfp4Matrix::alloc_zeros(stream, rows, k)?;
        let values_bytes = mat.values_bytes();
        let scales_bytes = mat.scales_bytes();
        {
            let (mut values, mut rest) = mat.data.split_at_mut(values_bytes);
            let (mut scales, mut outer) = rest.split_at_mut(scales_bytes);
            let config = LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(WARPS))?, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let rows_arg = i32::try_from(rows)?;
            let k_arg = i32::try_from(k)?;
            let mut launch = stream.launch_builder(&self.quantize);
            launch
                .arg(&weight)
                .arg(&rows_arg)
                .arg(&k_arg)
                .arg(&mut values)
                .arg(&mut scales)
                .arg(&mut outer);
            // SAFETY: one warp per row reads the row's k BF16 weights and writes k / 2
            // value bytes, k / 16 scale bytes and one F32 outer scale; the sections start
            // at multiples of 64 bytes, so all stores are aligned and in bounds.
            unsafe { launch.launch(config) }?;
        }
        Ok(mat)
    }

    /// Quantizes indexed rows `ids[0..ids.len()]` of BF16 `src` (`[_, dst.k()]`) into
    /// rows `dst_offset..dst_offset + ids.len()` of `dst` (for dynamic draft shortlists).
    pub fn quantize_indexed(
        &self,
        stream: &CudaStream,
        src: &impl DeviceIn<bf16>,
        ids: &CudaView<'_, i32>,
        dst_offset: usize,
        dst: &mut Nvfp4Matrix,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let rows = ids.len();
        if rows == 0 {
            return Ok(());
        }
        let k = dst.k();
        ensure!(
            src.len().is_multiple_of(k),
            "source weight has {} elements, not whole rows of {k}",
            src.len()
        );
        ensure!(
            dst_offset + rows <= dst.rows(),
            "indexed range {}..{} exceeds destination rows {}",
            dst_offset,
            dst_offset + rows,
            dst.rows()
        );
        let values_bytes = dst.values_bytes();
        let scales_bytes = dst.scales_bytes();
        let (mut values, mut rest) = dst.data.split_at_mut(values_bytes);
        let (mut scales, mut outer) = rest.split_at_mut(scales_bytes);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(WARPS))?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_arg = i32::try_from(rows)?;
        let k_arg = i32::try_from(k)?;
        let offset_arg = i32::try_from(dst_offset)?;
        let mut launch = stream.launch_builder(&self.quantize_indexed);
        launch
            .arg(&src)
            .arg(ids)
            .arg(&rows_arg)
            .arg(&k_arg)
            .arg(&offset_arg)
            .arg(&mut values)
            .arg(&mut scales)
            .arg(&mut outer);
        // SAFETY: one warp per indexed row reads `src[ids[r]]` and writes `dst_offset + r`
        // into `values`, `scales` and `outer`, validated in bounds above.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Runs every product in one launch: BF16 inputs and outputs, F32 accumulation, and
    /// each row's outer scale applied once before rounding to nearest even. All weights
    /// must share `k`, one [`Self::supports`].
    pub fn gemv(
        &self,
        stream: &CudaStream,
        products: &mut [Nvfp4Gemv<'_>],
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
            .with_context(|| format!("no NVFP4 product for k = {k}"))?;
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
            blocks += rows.div_ceil(entry.rows_per_block);
            let (w, _) = p.weight.data.device_ptr(stream);
            let (x, _) = p.x.device_ptr(stream);
            let (out, _) = p.out.device_ptr_mut(stream);
            ensure!(
                (w | x).is_multiple_of(16),
                "product {i}: weight and input must be 16-byte aligned"
            );
            let values_bytes = u64::try_from(p.weight.values_bytes())?;
            let scales_bytes = u64::try_from(p.weight.scales_bytes())?;
            batch.seg[i] = Segment {
                w,
                scale: w + values_bytes,
                outer: w + values_bytes + scales_bytes,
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
        // SAFETY: `batch` matches the kernel's `Batch` layout. Each matrix buffer holds
        // `padded_rows` rows of values, scales and outer scales, and a segment's blocks
        // cover at most its padded rows. The kernel stores only rows below `rows` and
        // reads `x` only after `pdl_wait`.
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

    /// Fused greedy `B = 1` LM head for `k = 2304`: computes each row's BF16-rounded logit
    /// over `0..vocab`, reduces per block into `(partial_vals, partial_idxs)`, and returns
    /// the number of partials written (`<= ARGMAX_MAX_BLOCKS`) for `Misc::argmax_partials`.
    ///
    /// Matches `LinearNvfp4::gemv -> logit_softcap -> argmax_wide_f32` bit for bit (0-ULP)
    /// for all logits in the strictly monotonic range of softcap.
    #[expect(
        clippy::too_many_arguments,
        reason = "weight, input, vocab and partials"
    )]
    pub fn gemv_argmax(
        &self,
        stream: &CudaStream,
        weight: &Nvfp4Matrix,
        x: &impl DeviceIn<bf16>,
        vocab: usize,
        partial_vals: &mut impl DeviceOut<f32>,
        partial_idxs: &mut impl DeviceOut<i32>,
        start: Start,
    ) -> anyhow::Result<usize> {
        let (x, mut partial_vals, mut partial_idxs) =
            (x.view(), partial_vals.view_mut(), partial_idxs.view_mut());
        ensure!(
            weight.k == 2304,
            "gemv_argmax supports k = 2304, got {}",
            weight.k
        );
        ensure!(
            x.len() == 2304,
            "input has {} elements, expected 2304",
            x.len()
        );
        ensure!(
            vocab > 0 && vocab <= weight.rows,
            "vocab {vocab} out of range 1..={}",
            weight.rows
        );
        let total_tiles = vocab.div_ceil(ARGMAX_TILE_ROWS);
        let blocks = total_tiles.min(self.argmax_max_blocks);
        ensure!(
            partial_vals.len() >= blocks && partial_idxs.len() >= blocks,
            "partial buffers ({}, {}) need at least {blocks} elements",
            partial_vals.len(),
            partial_idxs.len()
        );
        let (w, _) = weight.data.device_ptr(stream);
        let (x_ptr, _) = x.device_ptr(stream);
        ensure!(
            (w | x_ptr).is_multiple_of(16),
            "weight and input must be 16-byte aligned"
        );
        let values_bytes = u64::try_from(weight.values_bytes())?;
        let scales_bytes = u64::try_from(weight.scales_bytes())?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks)?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(2304 * size_of::<bf16>())?,
        };
        let mut args = KernelArgs::default();
        args.u64(w)
            .u64(w + values_bytes)
            .u64(w + values_bytes + scales_bytes)
            .u64(x_ptr)
            .ptr_mut(&mut partial_vals, stream)
            .ptr_mut(&mut partial_idxs, stream)
            .i32(i32::try_from(vocab).context("vocab too large")?)
            .i32(i32::from(start == Start::Early));
        // SAFETY: arguments match `gemv_nvfp4_k2304_argmax(const u8*, const u8*, const float*,
        // const bf16*, float*, int*, int, int)`. `weight` has `padded_rows` (multiple of 32 >=
        // total_tiles * 16), partial buffers hold at least `blocks` entries, and only weights
        // are read before `pdl_wait`.
        unsafe {
            if start == Start::Early {
                args.launch_pdl(stream, &self.argmax_k2304, config)?;
            } else {
                args.launch(stream, &self.argmax_k2304, config)?;
            }
        }
        Ok(blocks)
    }

    /// Quantizes `m` rows of BF16 `x` (`[m, weight.k()]`) into `scratch` and runs the native
    /// Blackwell `mxf4nvf4` Tensor Core fused tile-argmax GEMM (`64 x 128` tiles), writing
    /// `tiles_n = ceil(vocab / 128)` partials per row into `(partial_vals, partial_idxs)`.
    ///
    /// Returns `tiles_n` for `Misc::argmax_partials`.
    #[expect(
        clippy::too_many_arguments,
        reason = "stream, weight, input, vocab, quant scratch, partials, and row count"
    )]
    pub fn gemm_argmax(
        &self,
        stream: &CudaStream,
        weight: &Nvfp4Matrix,
        x: &impl DeviceIn<bf16>,
        vocab: usize,
        scratch: &mut Nvfp4Rows,
        partial_vals: &mut impl DeviceOut<f32>,
        partial_idxs: &mut impl DeviceOut<i32>,
        m: usize,
    ) -> anyhow::Result<usize> {
        let (x, mut partial_vals, mut partial_idxs) =
            (x.view(), partial_vals.view_mut(), partial_idxs.view_mut());
        ensure!(
            vocab > 0 && vocab <= weight.rows,
            "vocab {vocab} out of range 1..={}",
            weight.rows
        );
        let (tiles_n, g_config) = gemm_config(m, vocab)?;
        ensure!(
            partial_vals.len() >= m * tiles_n && partial_idxs.len() >= m * tiles_n,
            "partial buffers ({}, {}) need at least {} elements",
            partial_vals.len(),
            partial_idxs.len(),
            m * tiles_n
        );

        let mut g_args = self.prepare_and_quantize_acts(stream, weight, &x, scratch, m)?;
        g_args
            .ptr_mut(&mut partial_vals, stream)
            .ptr_mut(&mut partial_idxs, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(weight.k)?)
            .i32(1);
        // SAFETY: arguments match `gemm_nvfp4_64x128_argmax(...)`. Read-only `weight` and
        // `scales` are preloaded before `pdl_wait()`, activation buffers `scratch.*` are read
        // only after `pdl_wait()`, and outputs cover `m * tiles_n` entries.
        unsafe { g_args.launch_pdl(stream, &self.gemm_argmax_64x128, g_config)? };

        Ok(tiles_n)
    }

    /// Quantizes `m` rows of BF16 `x` (`[m, weight.k()]`) into `scratch` and runs the native
    /// Blackwell `mxf4nvf4` Tensor Core `64 x 128` GEMM, writing `n` BF16 output columns per
    /// row with row stride `ld` (`out` length `>= m * ld`, `ld` even).
    #[expect(
        clippy::too_many_arguments,
        reason = "stream, weight, input, output, column count, stride, quant scratch, and row count"
    )]
    pub fn gemm(
        &self,
        stream: &CudaStream,
        weight: &Nvfp4Matrix,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        n: usize,
        ld: usize,
        scratch: &mut Nvfp4Rows,
        m: usize,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        ensure!(
            n > 0 && n <= weight.rows && n <= ld && ld.is_multiple_of(2),
            "invalid output shape n={n}, ld={ld} for weight rows {}",
            weight.rows
        );
        ensure!(
            out.len() >= m * ld,
            "output has {} elements, need at least {}",
            out.len(),
            m * ld
        );
        let (out_ptr, _) = out.device_ptr_mut(stream);
        ensure!(out_ptr.is_multiple_of(4), "output must be 4-byte aligned");

        let mut g_args = self.prepare_and_quantize_acts(stream, weight, &x, scratch, m)?;
        let (_, g_config) = gemm_config(m, n)?;
        g_args
            .u64(out_ptr)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(n)?)
            .i32(i32::try_from(ld)?)
            .i32(i32::try_from(weight.k)?)
            .i32(1);
        // SAFETY: arguments match `gemm_nvfp4_64x128(...)`. Read-only `weight` and `scales`
        // are preloaded before `pdl_wait()`, activation buffers `scratch.*` are read only after
        // `pdl_wait()`, and `out` holds at least `m * ld` 4-byte-aligned BF16 elements.
        unsafe { g_args.launch_pdl(stream, &self.gemm_64x128, g_config)? };
        Ok(())
    }

    /// Quantizes `[m, k]` BF16 activations at raw device pointer `x_ptr` into `scratch` (PDL).
    ///
    /// # Safety
    ///
    /// `x_ptr` must point to at least `m * k` valid BF16 elements on `stream`, 16-byte aligned.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes, alignment, or scratch capacity are invalid or launch fails.
    pub unsafe fn quantize_acts_raw(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        m: usize,
        k: usize,
        scratch: &mut Nvfp4Rows,
    ) -> anyhow::Result<()> {
        ensure!(
            k > 0 && k.is_multiple_of(128),
            "NVFP4 GEMM requires k multiple of 128, got {k}"
        );
        let need_vals = if cfg!(sm89) { m * k } else { m * (k / 2) };
        let need_scales = if cfg!(sm89) { 0 } else { m * (k / 16) };
        ensure!(
            m > 0
                && m <= scratch.outer.len()
                && scratch.values.len() >= need_vals
                && scratch.scales.len() >= need_scales,
            "NVFP4 scratch too small for {m} x {k}"
        );
        ensure!(x_ptr.is_multiple_of(16), "input must be 16-byte aligned");
        let q_config = LaunchConfig {
            grid_dim: (u32::try_from(m)?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut q_args = KernelArgs::default();
        q_args
            .u64(x_ptr)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?)
            .ptr_mut(&mut scratch.values, stream)
            .ptr_mut(&mut scratch.scales, stream)
            .ptr_mut(&mut scratch.outer, stream)
            .i32(1);
        // SAFETY: caller guarantees `x_ptr` validity; `scratch` capacity validated above.
        unsafe { q_args.launch_pdl(stream, &self.quantize_acts, q_config)? };
        Ok(())
    }

    /// Runs the native `mxf4nvf4` (`sm_120a`) / FP8 (`sm_89`) Tensor Core GEMM against
    /// separately stored NVFP4 weight buffers `(w_ptr, w_scales_ptr, w_outer_ptr)` using
    /// activations already quantized in `scratch` via [`Self::quantize_acts_raw`].
    ///
    /// On Blackwell `sm_120a`, automatically dispatches:
    /// - `m >= 256 && n >= 256 && k >= 512` -> persistent Hybrid DP + Stream-K TMA warp-specialized
    ///   `128 x 192` / `128 x 128` kernel (`gemm_nvfp4_tma_{128x192,128x128}`);
    /// - `64 <= m < 256` with `tiles_64x128 < 96 && k >= 1024` (when `scratch` has pre-allocated
    ///   Split-K partials) -> deterministic Split-K `64 x 128` kernel (`gemm_nvfp4_64x128_splitk`);
    /// - otherwise -> standard `64 x 128` PDL kernel (`gemm_nvfp4_64x128`).
    ///
    /// # Safety
    ///
    /// Weight pointers must point to valid `[n, k/2]`, `[n, k/16]`, and `[n]` device buffers
    /// (16-byte aligned, `n` multiple of 32), and `out_ptr` must point to at least `m * ld`
    /// 4-byte-aligned BF16 elements.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes or alignment are invalid or kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw-pointer NVFP4 GEMM kernel arguments"
    )]
    pub unsafe fn gemm_raw_quantized(
        &self,
        stream: &CudaStream,
        w_ptr: u64,
        w_scales_ptr: u64,
        w_outer_ptr: u64,
        scratch: &Nvfp4Rows,
        out_ptr: u64,
        m: usize,
        n: usize,
        ld: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            m > 0 && k > 0 && k.is_multiple_of(128) && n > 0 && n <= ld && ld.is_multiple_of(2),
            "invalid NVFP4 raw GEMM shape m={m}, n={n}, ld={ld}, k={k}"
        );
        ensure!(
            (w_ptr | w_scales_ptr).is_multiple_of(16) && out_ptr.is_multiple_of(4),
            "misaligned NVFP4 raw GEMM pointers"
        );
        #[cfg(not(sm89))]
        {
            if m >= 256 && n >= 256 && k >= 512 {
                // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
                return unsafe {
                    self.gemm_raw_quantized_tma(
                        stream,
                        w_ptr,
                        w_scales_ptr,
                        w_outer_ptr,
                        scratch,
                        out_ptr,
                        m,
                        n,
                        ld,
                        k,
                    )
                };
            }
            let tiles_64x128 = m.div_ceil(GEMM_ARGMAX_BM) * n.div_ceil(GEMM_ARGMAX_BN);
            if (64..256).contains(&m)
                && tiles_64x128 < 96
                && k >= 1024
                && let (Some(partials), Some(flags)) = (&scratch.gemm_partials, &scratch.gemm_flags)
                && tiles_64x128 <= flags.len()
            {
                let stages = k / 128;
                let max_by_buf =
                    (partials.len() / (GEMM_ARGMAX_BM * GEMM_ARGMAX_BN)) / tiles_64x128;
                let max_by_stages = stages / 2;
                let desired = (2 * self.sms) / tiles_64x128;
                let split_k = desired.min(max_by_stages).min(max_by_buf).clamp(1, 8);
                if split_k >= 2 {
                    // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
                    return unsafe {
                        self.gemm_raw_quantized_splitk(
                            stream,
                            w_ptr,
                            w_scales_ptr,
                            w_outer_ptr,
                            scratch,
                            out_ptr,
                            m,
                            n,
                            ld,
                            k,
                            split_k,
                        )
                    };
                }
            }
        }
        // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
        unsafe {
            self.launch_gemm_64x128_raw(
                stream,
                w_ptr,
                w_scales_ptr,
                w_outer_ptr,
                scratch,
                out_ptr,
                m,
                n,
                ld,
                k,
            )
        }
    }

    /// Launches the Blackwell `sm_120a` Persistent Hybrid DP + Stream-K TMA warp-specialized NVFP4
    /// GEMM (`gemm_nvfp4_tma_128x192` or `gemm_nvfp4_tma_128x128`), falling back to `64 x 128` on
    /// `sm_89`.
    ///
    /// # Safety
    ///
    /// Weight pointers must point to valid `[n, k/2]`, `[n, k/16]`, and `[n]` device buffers
    /// (16-byte aligned), `scratch` must hold `[m, k]` activations quantized via
    /// [`Self::quantize_acts_raw`], and `out_ptr` must hold at least `m * ld` 4-byte-aligned BF16
    /// elements.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes, alignment, or TMA descriptor encoding fail or launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw-pointer NVFP4 TMA GEMM kernel arguments"
    )]
    pub unsafe fn gemm_raw_quantized_tma(
        &self,
        stream: &CudaStream,
        w_ptr: u64,
        w_scales_ptr: u64,
        w_outer_ptr: u64,
        scratch: &Nvfp4Rows,
        out_ptr: u64,
        m: usize,
        n: usize,
        ld: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            m > 0 && k >= 128 && k.is_multiple_of(128) && n > 0 && n <= ld && ld.is_multiple_of(2),
            "invalid NVFP4 TMA GEMM shape m={m}, n={n}, ld={ld}, k={k}"
        );
        ensure!(
            (w_ptr | w_scales_ptr).is_multiple_of(16) && out_ptr.is_multiple_of(4),
            "misaligned NVFP4 TMA GEMM pointers"
        );
        #[cfg(sm89)]
        {
            // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
            unsafe {
                self.launch_gemm_64x128_raw(
                    stream,
                    w_ptr,
                    w_scales_ptr,
                    w_outer_ptr,
                    scratch,
                    out_ptr,
                    m,
                    n,
                    ld,
                    k,
                )
            }
        }
        #[cfg(not(sm89))]
        {
            ensure!(
                m <= scratch.outer.len()
                    && scratch.values.len() >= m * (k / 2)
                    && scratch.scales.len() >= m * (k / 16),
                "NVFP4 scratch too small for TMA GEMM {m} x {k}"
            );
            let k_iters = k / 128;
            let tiles_m = m.div_ceil(TMA_BM);
            let tiles_192 = tiles_m * n.div_ceil(TMA_BN_192);
            let use_192 = (n >= 1536 || (n >= 384 && n.is_multiple_of(TMA_BN_192)))
                && (tiles_192 * k_iters >= self.sms);
            let (func, tile_n, threads, shared) = if use_192 {
                (
                    &self.gemm_tma_128x192,
                    TMA_BN_192,
                    TMA_THREADS_192,
                    TMA_128X192_SMEM,
                )
            } else {
                (
                    &self.gemm_tma_128x128,
                    TMA_BN_128,
                    TMA_THREADS_128,
                    TMA_128X128_SMEM,
                )
            };
            let tiles = tiles_m * n.div_ceil(tile_n);
            let (partials_ptr, flags_ptr, max_sk_ctas) = if let (Some(partials), Some(flags)) =
                (&scratch.gemm_partials, &scratch.gemm_flags)
            {
                let (p_ptr, _) = partials.device_ptr(stream);
                let (f_ptr, _) = flags.device_ptr(stream);
                let cap = (partials.len() / (TMA_BM * tile_n)).min(flags.len());
                (p_ptr, f_ptr, cap)
            } else {
                (0u64, 0u64, 0usize)
            };
            let (num_ctas, dp_tiles) = tma_streamk_schedule(tiles, k_iters, self.sms, max_sk_ctas);

            let (x_vals_ptr, _) = scratch.values.device_ptr(stream);
            let (x_scales_ptr, _) = scratch.scales.device_ptr(stream);
            let (x_outer_ptr, _) = scratch.outer.device_ptr(stream);
            let tmap_w = encode_tma_2d(w_ptr, n, k / 2, u32::try_from(tile_n)?)?;
            let tmap_x = encode_tma_2d(x_vals_ptr, m, k / 2, u32::try_from(TMA_BM)?)?;
            let params = Nvfp4TmaParams {
                tmap_w,
                tmap_x,
                w_scales: w_scales_ptr,
                global_scale: w_outer_ptr,
                x_scales: x_scales_ptr,
                x_outer: x_outer_ptr,
                out: out_ptr,
                partials: partials_ptr,
                flags: flags_ptr,
                m: i32::try_from(m)?,
                n: i32::try_from(n)?,
                ld: i32::try_from(ld)?,
                k: i32::try_from(k)?,
                total_tiles: i32::try_from(tiles)?,
                dp_tiles: i32::try_from(dp_tiles)?,
            };
            let config = LaunchConfig {
                grid_dim: (u32::try_from(num_ctas)?, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: shared,
            };
            // SAFETY: `params` matches `Nvfp4TmaParams`; `tmap_w` / `tmap_x` encode validated
            // 16B-aligned `[n, k/2]` / `[m, k/2]` buffers with `SWIZZLE_64B`; when `dp_tiles <
            // tiles`, `num_ctas <= max_sk_ctas <= sms` so `partials` and `flags` hold at least
            // one slot per CTA and flags self-reset to 0 before completion.
            unsafe { launch_by_value(stream, func, config, &params, false) }
        }
    }

    /// Launches the deterministic Split-K `64 x 128` Blackwell `mxf4nvf4` GEMM
    /// (`gemm_nvfp4_64x128_splitk`) across `split_k` K-slices (`grid = (tiles_m, tiles_n, split_k)`),
    /// using the pre-allocated F32 partial and counter workspace in `scratch`. Falls back to
    /// standard `gemm_nvfp4_64x128` when `split_k <= 1` or on `sm_89`.
    ///
    /// # Safety
    ///
    /// Weight pointers must point to valid `[n, k/2]`, `[n, k/16]`, and `[n]` device buffers
    /// (16-byte aligned), `scratch` must hold `[m, k]` activations quantized via
    /// [`Self::quantize_acts_raw`] plus Split-K scratch from [`Nvfp4Rows::new_dynamic`], and
    /// `out_ptr` must hold at least `m * ld` 4-byte-aligned BF16 elements.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes, alignment, `split_k`, or partial buffer capacity are invalid or
    /// kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw-pointer NVFP4 Split-K GEMM kernel arguments"
    )]
    pub unsafe fn gemm_raw_quantized_splitk(
        &self,
        stream: &CudaStream,
        w_ptr: u64,
        w_scales_ptr: u64,
        w_outer_ptr: u64,
        scratch: &Nvfp4Rows,
        out_ptr: u64,
        m: usize,
        n: usize,
        ld: usize,
        k: usize,
        split_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            m > 0 && k > 0 && k.is_multiple_of(128) && n > 0 && n <= ld && ld.is_multiple_of(2),
            "invalid NVFP4 Split-K GEMM shape m={m}, n={n}, ld={ld}, k={k}"
        );
        ensure!(
            (w_ptr | w_scales_ptr).is_multiple_of(16) && out_ptr.is_multiple_of(4),
            "misaligned NVFP4 Split-K GEMM pointers"
        );
        #[cfg(sm89)]
        {
            let _ = split_k;
            // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
            unsafe {
                self.launch_gemm_64x128_raw(
                    stream,
                    w_ptr,
                    w_scales_ptr,
                    w_outer_ptr,
                    scratch,
                    out_ptr,
                    m,
                    n,
                    ld,
                    k,
                )
            }
        }
        #[cfg(not(sm89))]
        {
            if split_k <= 1 {
                // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
                return unsafe {
                    self.launch_gemm_64x128_raw(
                        stream,
                        w_ptr,
                        w_scales_ptr,
                        w_outer_ptr,
                        scratch,
                        out_ptr,
                        m,
                        n,
                        ld,
                        k,
                    )
                };
            }
            let stages = k / 128;
            ensure!(
                split_k <= stages,
                "split_k={split_k} exceeds k/128 stages={stages}"
            );
            let tiles_m = m.div_ceil(GEMM_ARGMAX_BM);
            let tiles_n = n.div_ceil(GEMM_ARGMAX_BN);
            let tiles = tiles_m * tiles_n;
            let (Some(partials), Some(flags)) = (&scratch.gemm_partials, &scratch.gemm_flags)
            else {
                anyhow::bail!("NVFP4 Split-K GEMM requires Nvfp4Rows::new_dynamic scratch");
            };
            let need_floats = tiles * split_k * GEMM_ARGMAX_BM * GEMM_ARGMAX_BN;
            ensure!(
                tiles <= flags.len() && need_floats <= partials.len(),
                "NVFP4 Split-K workspace too small for tiles={tiles}, split_k={split_k}"
            );
            let g_config = LaunchConfig {
                grid_dim: (
                    u32::try_from(tiles_m)?,
                    u32::try_from(tiles_n)?,
                    u32::try_from(split_k)?,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: GEMM_ARGMAX_SMEM,
            };
            let mut g_args = KernelArgs::default();
            g_args
                .u64(w_ptr)
                .u64(w_scales_ptr)
                .u64(w_outer_ptr)
                .ptr(&scratch.values, stream)
                .ptr(&scratch.scales, stream)
                .ptr(&scratch.outer, stream)
                .u64(out_ptr)
                .ptr(partials, stream)
                .ptr(flags, stream)
                .i32(i32::try_from(m)?)
                .i32(i32::try_from(n)?)
                .i32(i32::try_from(ld)?)
                .i32(i32::try_from(k)?)
                .i32(1);
            // SAFETY: arguments match `gemm_nvfp4_64x128_splitk(...)`. Read-only `weight` and
            // `scales` preload before `pdl_wait()`; `scratch`, `partials`, and `counters` are
            // accessed only after `pdl_wait()` with bounds validated above and counters
            // self-resetting to 0 before the last split exits.
            unsafe { g_args.launch_pdl(stream, &self.gemm_64x128_splitk, g_config)? };
            Ok(())
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw-pointer NVFP4 64x128 GEMM kernel arguments"
    )]
    unsafe fn launch_gemm_64x128_raw(
        &self,
        stream: &CudaStream,
        w_ptr: u64,
        w_scales_ptr: u64,
        w_outer_ptr: u64,
        scratch: &Nvfp4Rows,
        out_ptr: u64,
        m: usize,
        n: usize,
        ld: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let (_, g_config) = gemm_config(m, n)?;
        let mut g_args = KernelArgs::default();
        g_args
            .u64(w_ptr)
            .u64(w_scales_ptr)
            .u64(w_outer_ptr)
            .ptr(&scratch.values, stream)
            .ptr(&scratch.scales, stream)
            .ptr(&scratch.outer, stream)
            .u64(out_ptr)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(n)?)
            .i32(i32::try_from(ld)?)
            .i32(i32::try_from(k)?)
            .i32(1);
        // SAFETY: caller guarantees device buffer validity and prior `quantize_acts_raw`.
        unsafe { g_args.launch_pdl(stream, &self.gemm_64x128, g_config)? };
        Ok(())
    }

    /// Quantizes `[m, k]` BF16 `x` into `scratch` and runs the native `64 x 128` fused tile-argmax
    /// GEMM against separately stored NVFP4 LM-head buffers `(w_ptr, w_scales_ptr, w_outer_ptr)`.
    /// Returns `tiles_n = ceil(vocab / 128)`.
    ///
    /// # Safety
    ///
    /// Weight pointers must point to valid `[vocab, k/2]`, `[vocab, k/16]`, and `[vocab]` buffers
    /// (16-byte aligned, `vocab` multiple of 32).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes, alignment, or partial buffer lengths are invalid or launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors raw-pointer NVFP4 fused argmax GEMM arguments"
    )]
    pub unsafe fn gemm_argmax_raw(
        &self,
        stream: &CudaStream,
        w_ptr: u64,
        w_scales_ptr: u64,
        w_outer_ptr: u64,
        x: &impl DeviceIn<bf16>,
        vocab: usize,
        k: usize,
        scratch: &mut Nvfp4Rows,
        partial_vals: &mut impl DeviceOut<f32>,
        partial_idxs: &mut impl DeviceOut<i32>,
        m: usize,
    ) -> anyhow::Result<usize> {
        let (x, mut partial_vals, mut partial_idxs) =
            (x.view(), partial_vals.view_mut(), partial_idxs.view_mut());
        ensure!(
            x.len() >= m * k && vocab > 0 && vocab.is_multiple_of(ROW_PAD),
            "invalid NVFP4 raw argmax GEMM shape m={m}, vocab={vocab}, k={k}"
        );
        let (tiles_n, g_config) = gemm_config(m, vocab)?;
        ensure!(
            partial_vals.len() >= m * tiles_n && partial_idxs.len() >= m * tiles_n,
            "partial buffers ({}, {}) need at least {} elements",
            partial_vals.len(),
            partial_idxs.len(),
            m * tiles_n
        );
        let (x_ptr, _) = x.device_ptr(stream);
        // SAFETY: `x` has at least `m * k` BF16 elements on `stream`.
        unsafe { self.quantize_acts_raw(stream, x_ptr, m, k, scratch)? };
        let mut g_args = KernelArgs::default();
        g_args
            .u64(w_ptr)
            .u64(w_scales_ptr)
            .u64(w_outer_ptr)
            .ptr(&scratch.values, stream)
            .ptr(&scratch.scales, stream)
            .ptr(&scratch.outer, stream)
            .ptr_mut(&mut partial_vals, stream)
            .ptr_mut(&mut partial_idxs, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(k)?)
            .i32(1);
        // SAFETY: caller guarantees weight pointers; `scratch` and partials validated above.
        unsafe { g_args.launch_pdl(stream, &self.gemm_argmax_64x128, g_config)? };
        Ok(tiles_n)
    }

    /// Validates `(weight, x, scratch, m)`, launches `quantize_nvfp4_acts` with PDL, and returns
    /// [`KernelArgs`] pre-populated with `(w, w_scales, w_outer, x_vals, x_scales, x_outer)`.
    fn prepare_and_quantize_acts(
        &self,
        stream: &CudaStream,
        weight: &Nvfp4Matrix,
        x: &CudaView<'_, bf16>,
        scratch: &mut Nvfp4Rows,
        m: usize,
    ) -> anyhow::Result<KernelArgs> {
        let k = weight.k;
        ensure!(
            k > 0 && k.is_multiple_of(128),
            "NVFP4 GEMM requires k multiple of 128, got {k}"
        );
        ensure!(
            m > 0 && m <= scratch.rows && scratch.k == k,
            "NVFP4 scratch ({} x {}) cannot hold {m} x {k}",
            scratch.rows,
            scratch.k
        );
        ensure!(
            x.len() == m * k,
            "input has {} elements, expected {m} x {k}",
            x.len()
        );
        let (w_ptr, _) = weight.data.device_ptr(stream);
        let (x_ptr, _) = x.device_ptr(stream);
        ensure!(
            (w_ptr | x_ptr).is_multiple_of(16),
            "weight and input must be 16-byte aligned"
        );
        let values_bytes = u64::try_from(weight.values_bytes())?;
        let scales_bytes = u64::try_from(weight.scales_bytes())?;

        // 1. Quantize BF16 activations `[m, k]` -> NVFP4 (1 CTA per row, PDL).
        let q_config = LaunchConfig {
            grid_dim: (u32::try_from(m)?, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut q_args = KernelArgs::default();
        q_args
            .u64(x_ptr)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?)
            .ptr_mut(&mut scratch.values, stream)
            .ptr_mut(&mut scratch.scales, stream)
            .ptr_mut(&mut scratch.outer, stream)
            .i32(1);
        // SAFETY: `quantize_nvfp4_acts` reads `m * k` BF16 values after `pdl_wait()` and
        // writes `m * (k/2)` value bytes, `m * (k/16)` scale bytes, and `m` outer scales into
        // `scratch`, validated in bounds above.
        unsafe { q_args.launch_pdl(stream, &self.quantize_acts, q_config)? };

        let mut g_args = KernelArgs::default();
        g_args
            .u64(w_ptr)
            .u64(w_ptr + values_bytes)
            .u64(w_ptr + values_bytes + scales_bytes)
            .ptr(&scratch.values, stream)
            .ptr(&scratch.scales, stream)
            .ptr(&scratch.outer, stream);
        Ok(g_args)
    }
}

#[cfg(not(sm89))]
fn tma_streamk_schedule(
    tiles: usize,
    k_iters: usize,
    sms: usize,
    max_sk_ctas: usize,
) -> (usize, usize) {
    if max_sk_ctas == 0 {
        return (sms.min(tiles).max(1), tiles);
    }
    if tiles < sms {
        let max_by_work = (tiles * k_iters) / 2;
        let ctas = sms
            .min(max_by_work)
            .min(max_sk_ctas)
            .max(tiles.min(sms))
            .max(1);
        let dp = if ctas > tiles { 0 } else { tiles };
        return (ctas, dp);
    }
    let ctas = sms.min(max_sk_ctas).max(1);
    let rem = tiles % ctas;
    let wave_cap = tiles.div_ceil(ctas) * ctas;
    // Exact integer wave efficiency checks (`< 0.80` and `< 0.92`).
    let dp = if rem == 0 {
        tiles
    } else if 5 * tiles < 4 * wave_cap {
        let base = (tiles / ctas).saturating_sub(1) * ctas;
        if (tiles - base) * k_iters >= ctas {
            base
        } else {
            tiles
        }
    } else if 25 * tiles < 23 * wave_cap && rem >= 32 && rem * k_iters >= 2 * ctas {
        tiles - rem
    } else {
        tiles
    };
    (ctas, dp)
}

fn gemm_config(m: usize, cols: usize) -> anyhow::Result<(usize, LaunchConfig)> {
    let tiles_n = cols.div_ceil(GEMM_ARGMAX_BN);
    let tiles_m = m.div_ceil(GEMM_ARGMAX_BM);
    let config = LaunchConfig {
        grid_dim: (u32::try_from(tiles_m * tiles_n)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: GEMM_ARGMAX_SMEM,
    };
    Ok((tiles_n, config))
}

impl Prefetch for Nvfp4Matrix {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        self.data.device_bytes(stream)
    }
}
