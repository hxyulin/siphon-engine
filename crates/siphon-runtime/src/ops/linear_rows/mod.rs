//! Dense products of 1 to 256 rows with BF16, FP8 or NVFP4 weights (`src/ops/linear_rows/linear_rows.cu`
//! and `src/ops/linear_rows/linear_nvfp4_rows.cu`).
//!
//! [`LinearRows::run`] computes `out [m, n] = x [m, k] @ weight [n, k]^T` for a batch of
//! products that share `k` and the weight format, streaming each weight from DRAM once for
//! all `m` rows. It serves the projections of a step of a few rows (speculative verify,
//! batched decode, DFlash 2 draft) with BF16 weights, FP8 copies, or NVFP4 copies.
//!
//! Each output row depends on its input row only, bit for bit: it is the same for every
//! `m` from 1 to 256, whatever the other rows hold. The sums run on tensor cores in F32, in
//! an order that differs from the decode GEMVs' and the prefill GEMM's.

mod linear_nvfp4_rows;

use std::sync::Arc;

use linear_nvfp4_rows::{NVFP4_STAGE_K, target_warps_nvfp4};

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    DevicePtrMut as _, LaunchConfig, sys::CUfunction_attribute,
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, KernelArgs, cubin},
    ops::{
        linear::{Start, launch_by_value},
        linear_fp8::{Fp8Matrix, Mxfp8Matrix},
        linear_nvfp4::Nvfp4Matrix,
    },
};

/// Products one launch accepts, `kMaxSegments` in the kernel.
pub const MAX_PRODUCTS: usize = 8;
/// Rows of one column tile: the 8 columns of an `m16n8k16` product.
const TILE_COLUMNS: usize = 8;
/// Most column tiles one block runs, `NT` of the kernel's entry points.
const MAX_TILES: usize = 4;
/// Rows one block covers at most (`TILE_COLUMNS * MAX_TILES`).
const CHUNK_ROWS: usize = TILE_COLUMNS * MAX_TILES;
/// Most rows one launch takes (32-row chunks along `gridDim.x` for larger inputs).
pub const MAX_ROWS: usize = 512;
/// Weight rows per block, `kTileRows` in the kernel.
const TILE_ROWS: usize = 16;
/// Most warps per block, `kMaxWarps` in the kernel.
const MAX_WARPS: usize = 8;
/// Shared memory per warp for BF16/FP8: `kSlots` slots of 16 rows x 256 bytes.
const WARP_SMEM: usize = 3 * TILE_ROWS * 256;
/// Bytes of each BF16/FP8 weight row one stage reads, `kStageBytes` in `linear_rows.cu`.
const STAGE_BYTES: usize = 256;
/// Warps a launch aims for, by weight format: tiles split their k range over warps until
/// the grid has this many. On one step's projections, 2048 beat 512 and 1024 with BF16
/// weights (1.15 ms per step for the input projections against 1.24 and 1.21), and 1024
/// beat 512 and 2048 with FP8 weights (0.68 ms against 0.74 and 0.71).
fn target_warps_bf16() -> usize {
    if crate::gpu::is_sm89_mode() {
        512
    } else {
        2048
    }
}
fn target_warps_fp8() -> usize {
    if crate::gpu::is_sm89_mode() {
        512
    } else {
        1024
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightKind {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

/// The weight of one product.
pub enum RowsWeight<'a> {
    /// BF16 `[n, k]`, row-major.
    Bf16(CudaView<'a, bf16>),
    /// E4M3 with one F32 scale per row.
    Fp8(&'a Fp8Matrix),
    /// E4M3 values `[rows, k]` and F32 scales `[rows]` in separate buffers (e.g. draft weights).
    Fp8Raw {
        /// Row-major E4M3 weight bytes.
        values: CudaView<'a, u8>,
        /// One F32 scale per weight row.
        scales: CudaView<'a, f32>,
        /// Number of weight rows.
        rows: usize,
        /// Number of values per weight row.
        k: usize,
    },
    /// E4M3 with one UE8M0 scale per 32 weights.
    Mxfp8(&'a Mxfp8Matrix),
    /// NVFP4 (E2M1 + E4M3 block scales per 16 + F32 outer scale per row).
    Nvfp4(&'a Nvfp4Matrix),
}

impl RowsWeight<'_> {
    fn kind(&self) -> WeightKind {
        match self {
            Self::Bf16(_) => WeightKind::Bf16,
            Self::Fp8(_) | Self::Fp8Raw { .. } => WeightKind::Fp8,
            Self::Mxfp8(_) => WeightKind::Mxfp8,
            Self::Nvfp4(_) => WeightKind::Nvfp4,
        }
    }
}

/// One product `out = x @ weight^T` of a batch, over `m` rows.
pub struct RowsProduct<'a> {
    weight: RowsWeight<'a>,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> RowsProduct<'a> {
    /// `weight` is `[n, k]`, `x` `[m, k]` and `out` `[m, n]`, all row-major; the launch
    /// passes `m`.
    pub fn bf16(
        weight: &'a impl DeviceIn<bf16>,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight: RowsWeight::Bf16(weight.view()),
            x: x.view(),
            out: out.view_mut(),
        }
    }

    /// As [`Self::bf16`] with an FP8 weight of `weight.rows()` rows of `weight.k()`.
    pub fn fp8(
        weight: &'a Fp8Matrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight: RowsWeight::Fp8(weight),
            x: x.view(),
            out: out.view_mut(),
        }
    }

    /// As [`Self::fp8`] with separate E4M3 values `[rows, k]` and F32 scales `[rows]`.
    pub fn fp8_raw(
        values: CudaView<'a, u8>,
        scales: CudaView<'a, f32>,
        rows: usize,
        k: usize,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight: RowsWeight::Fp8Raw {
                values,
                scales,
                rows,
                k,
            },
            x: x.view(),
            out: out.view_mut(),
        }
    }

    /// As [`Self::bf16`] with an MXFP8 weight of `weight.rows()` rows of `weight.k()`.
    pub fn mxfp8(
        weight: &'a Mxfp8Matrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight: RowsWeight::Mxfp8(weight),
            x: x.view(),
            out: out.view_mut(),
        }
    }

    /// As [`Self::bf16`] with an NVFP4 weight of `weight.rows()` rows of `weight.k()`.
    pub fn nvfp4(
        weight: &'a Nvfp4Matrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            weight: RowsWeight::Nvfp4(weight),
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Kernel parameter: one segment per BF16/FP8 product, as `Segment` in `linear_rows.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Segment {
    w: u64,
    scale: u64,
    x: u64,
    out: u64,
    n: i32,
    tile_end: i32,
    pair_end: i32,
}

/// Kernel parameter, as `Batch` in `linear_rows.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Batch {
    seg: [Segment; MAX_PRODUCTS],
    count: i32,
    m: i32,
    pdl: i32,
}

/// Validated segment pointers and tile bounds packed into either [`Batch`] or
/// [`linear_nvfp4_rows::Nvfp4Batch`].
#[derive(Clone, Copy)]
pub(super) struct ValidatedSegment {
    pub(super) w: u64,
    pub(super) scale: u64,
    pub(super) outer: u64,
    pub(super) x: u64,
    pub(super) out: u64,
    pub(super) n: i32,
    pub(super) tile_end: i32,
    pub(super) pair_end: i32,
}

pub(super) trait RowsBatch: Default {
    fn set_header(&mut self, count: i32, m: i32, pdl: i32);
    fn set_segment(&mut self, idx: usize, seg: ValidatedSegment);
}

impl RowsBatch for Batch {
    fn set_header(&mut self, count: i32, m: i32, pdl: i32) {
        self.count = count;
        self.m = m;
        self.pdl = pdl;
    }

    fn set_segment(&mut self, idx: usize, seg: ValidatedSegment) {
        self.seg[idx] = Segment {
            w: seg.w,
            scale: seg.scale,
            x: seg.x,
            out: seg.out,
            n: seg.n,
            tile_end: seg.tile_end,
            pair_end: seg.pair_end,
        };
    }
}

/// One weight format and `k`: its entry point for each count of column tiles, 1 to
/// [`MAX_TILES`], the tile-pair entry points for 3 and 4 column tiles, and the chunked
/// 4-tile entry points for `m > 32`.
#[derive(Debug)]
struct Entry {
    kind: WeightKind,
    k: usize,
    warp_smem: usize,
    functions: Vec<CudaFunction>,
    pairs: Vec<CudaFunction>,
    chunk: CudaFunction,
    chunk_pair: CudaFunction,
}

/// Fewest column tiles that run blocks of two weight tiles. Each block reads its inputs
/// once for both tiles, which halves the input bytes per weight byte: at 3 and 4 column
/// tiles those are 3 and 4 times the FP8 weight bytes and come from L2.
const PAIR_FROM_TILES: usize = 3;

impl Entry {
    fn load(
        ctx: &Arc<CudaContext>,
        cubins: &Cubins<'_>,
        module: &Arc<CudaModule>,
        kind: WeightKind,
        k: usize,
        warp_smem: usize,
        name: &str,
    ) -> anyhow::Result<Entry> {
        let smem = MAX_WARPS * warp_smem;
        let load = |name: String| -> anyhow::Result<CudaFunction> {
            let function = cubins.load_function(ctx, module, &name)?;
            cubins
                .set_default_dynamic_smem(&name, &function, smem)
                .with_context(|| format!("raising the shared memory of {name}"))?;
            // On 100 KiB SMEM/SM GPUs (sm_89 and sm_120a, 64 KiB default carveout), prefer 100%
            // SMEM carveout so 24-48 KiB/CTA tiles achieve full 2-4 CTAs/SM occupancy (8 warps/SM)
            // and 12 KiB/CTA LM-head tiles run 8 CTAs/SM instead of 5.
            function.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            )?;
            Ok(function)
        };
        let functions = (1..=MAX_TILES)
            .map(|tiles| {
                load(if tiles == 1 {
                    name.to_owned()
                } else {
                    format!("{name}_{tiles}")
                })
            })
            .collect::<anyhow::Result<_>>()?;
        let pairs = (PAIR_FROM_TILES..=MAX_TILES)
            .map(|tiles| load(format!("{name}_{tiles}_pair")))
            .collect::<anyhow::Result<_>>()?;
        let chunk = load(format!("{name}_{MAX_TILES}_chunk"))?;
        let chunk_pair = load(format!("{name}_{MAX_TILES}_pair_chunk"))?;
        Ok(Entry {
            kind,
            k,
            warp_smem,
            functions,
            pairs,
            chunk,
            chunk_pair,
        })
    }

    /// The entry point, grid `(x, y)` and shared memory per warp for `m` rows: single-chunk
    /// entry points up to 32 rows, and 32-row chunks along `gridDim.x` above so
    /// sibling chunks share each weight tile in L2.
    fn shape(
        &self,
        m: usize,
        splits: usize,
        tiles: usize,
        pairs: usize,
    ) -> (&CudaFunction, (usize, usize), usize) {
        if m > CHUNK_ROWS {
            let chunks = m.div_ceil(CHUNK_ROWS);
            if 2 * splits <= MAX_WARPS {
                (&self.chunk_pair, (chunks, pairs), 2 * self.warp_smem)
            } else {
                (&self.chunk, (chunks, tiles), self.warp_smem)
            }
        } else {
            let column_tiles = m.div_ceil(TILE_COLUMNS);
            if column_tiles >= PAIR_FROM_TILES && 2 * splits <= MAX_WARPS {
                (
                    &self.pairs[column_tiles - PAIR_FROM_TILES],
                    (pairs, 1),
                    2 * self.warp_smem,
                )
            } else {
                (
                    &self.functions[column_tiles - 1],
                    (tiles, 1),
                    self.warp_smem,
                )
            }
        }
    }
}

/// High-occupancy narrow-N BF16 multi-row kernel (`rows_bf16_narrow_k*`) used when the 16-row
/// Tensor Core tile count would under-fill the GPU.
#[derive(Debug)]
struct NarrowBf16Entry {
    k: usize,
    max_tiles: usize,
    rows_per_cta: usize,
    threads: u32,
    function: CudaFunction,
}

/// CUDA entry points for multi-row dense matrix products.
#[derive(Debug)]
pub struct LinearRows {
    entries: Vec<Entry>,
    narrow_bf16: Vec<NarrowBf16Entry>,
    argmax_entries: Vec<Entry>,
}

/// Validates `weight` against `width` and returns `(w_ptr, scale_ptr, outer_ptr, weight_rows)`.
fn resolve_weight(
    stream: &CudaStream,
    weight: &RowsWeight<'_>,
    width: usize,
) -> anyhow::Result<(u64, u64, u64, usize)> {
    match weight {
        RowsWeight::Bf16(w) => {
            ensure!(
                w.len().is_multiple_of(width),
                "weight has {} elements, not whole rows of {width}",
                w.len()
            );
            Ok((w.device_ptr(stream).0, 0u64, 0u64, w.len() / width))
        }
        RowsWeight::Fp8(w) => {
            ensure!(w.k() == width, "weight has k = {}, expected {width}", w.k());
            Ok((
                w.values().device_ptr(stream).0,
                w.scales().device_ptr(stream).0,
                0u64,
                w.rows(),
            ))
        }
        RowsWeight::Fp8Raw {
            values,
            scales,
            rows,
            k,
        } => {
            ensure!(*k == width, "weight has k = {k}, expected {width}");
            ensure!(
                values.len() >= *rows * width && scales.len() >= *rows,
                "FP8 raw buffers too short for {rows} x {width}"
            );
            Ok((
                values.device_ptr(stream).0,
                scales.device_ptr(stream).0,
                0u64,
                *rows,
            ))
        }
        RowsWeight::Mxfp8(w) => {
            ensure!(w.k() == width, "weight has k = {}, expected {width}", w.k());
            Ok((
                w.values().device_ptr(stream).0,
                w.scales().device_ptr(stream).0,
                0u64,
                w.rows(),
            ))
        }
        RowsWeight::Nvfp4(w) => {
            ensure!(w.k() == width, "weight has k = {}, expected {width}", w.k());
            Ok((
                w.values().device_ptr(stream).0,
                w.scales().device_ptr(stream).0,
                w.outer().device_ptr(stream).0,
                w.rows(),
            ))
        }
    }
}

impl LinearRows {
    /// Loads the multi-row linear kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "linear_rows", cubin!("linear_rows"))?;
        let mut entries = Vec::new();
        for (kind, k, name) in [
            (WeightKind::Bf16, 2304, "rows_bf16_k2304"),
            (WeightKind::Fp8, 2304, "rows_fp8_k2304"),
            (WeightKind::Bf16, 3072, "rows_bf16_k3072"),
            (WeightKind::Fp8, 3072, "rows_fp8_k3072"),
            (WeightKind::Mxfp8, 3072, "rows_mxfp8_k3072"),
            (WeightKind::Bf16, 4096, "rows_bf16_k4096"),
            (WeightKind::Fp8, 4096, "rows_fp8_k4096"),
            (WeightKind::Bf16, 4608, "rows_bf16_k4608"),
            (WeightKind::Fp8, 4608, "rows_fp8_k4608"),
            (WeightKind::Bf16, 6912, "rows_bf16_k6912"),
            (WeightKind::Fp8, 6912, "rows_fp8_k6912"),
            (WeightKind::Bf16, 9216, "rows_bf16_k9216"),
            (WeightKind::Fp8, 9216, "rows_fp8_k9216"),
            (WeightKind::Bf16, 256, "rows_bf16_k256"),
            (WeightKind::Fp8, 256, "rows_fp8_k256"),
            (WeightKind::Bf16, 512, "rows_bf16_k512"),
            (WeightKind::Fp8, 512, "rows_fp8_k512"),
            (WeightKind::Bf16, 2048, "rows_bf16_k2048"),
            (WeightKind::Fp8, 2048, "rows_fp8_k2048"),
            (WeightKind::Bf16, 6144, "rows_bf16_k6144"),
            (WeightKind::Fp8, 6144, "rows_fp8_k6144"),
            (WeightKind::Bf16, 8192, "rows_bf16_k8192"),
            (WeightKind::Fp8, 8192, "rows_fp8_k8192"),
            (WeightKind::Bf16, 10240, "rows_bf16_k10240"),
            (WeightKind::Fp8, 10240, "rows_fp8_k10240"),
        ] {
            entries.push(Entry::load(ctx, cubins, &module, kind, k, WARP_SMEM, name)?);
        }
        let nvfp4_argmax = linear_nvfp4_rows::load(ctx, cubins, &mut entries)?;
        let argmax_entries = vec![
            Entry::load(
                ctx,
                cubins,
                &module,
                WeightKind::Bf16,
                2304,
                WARP_SMEM,
                "rows_bf16_k2304_argmax",
            )?,
            Entry::load(
                ctx,
                cubins,
                &module,
                WeightKind::Fp8,
                2304,
                WARP_SMEM,
                "rows_fp8_k2304_argmax",
            )?,
            Entry::load(
                ctx,
                cubins,
                &module,
                WeightKind::Bf16,
                2048,
                WARP_SMEM,
                "rows_bf16_k2048_argmax",
            )?,
            Entry::load(
                ctx,
                cubins,
                &module,
                WeightKind::Fp8,
                2048,
                WARP_SMEM,
                "rows_fp8_k2048_argmax",
            )?,
            nvfp4_argmax,
        ];
        let narrow_bf16 = vec![NarrowBf16Entry {
            k: 8192,
            max_tiles: 64,
            rows_per_cta: 1,
            threads: 256,
            function: cubins.load_function(ctx, &module, "rows_bf16_narrow_k8192")?,
        }];
        Ok(Self {
            entries,
            narrow_bf16,
            argmax_entries,
        })
    }

    /// Whether [`Self::run`] takes products with input length `k`.
    #[must_use]
    pub fn supports(&self, k: usize) -> bool {
        self.entries.iter().any(|e| e.k == k)
    }

    /// Runs every product over `m` rows, 1 to [`MAX_ROWS`], in one launch: BF16 inputs and
    /// outputs, F32 accumulation, and with FP8/NVFP4 weights each row's scale applied once
    /// to its sum. Every output rounds to nearest even once.
    ///
    /// All products share `k`, one [`Self::supports`], and the weight format. Inputs and
    /// weights start 16-byte aligned.
    pub fn run(
        &self,
        stream: &CudaStream,
        products: &mut [RowsProduct<'_>],
        m: usize,
        start: Start,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PRODUCTS).contains(&products.len()),
            "{} products, expected 1 to {MAX_PRODUCTS}",
            products.len()
        );
        ensure!(
            (1..=MAX_ROWS).contains(&m),
            "m is {m}, expected 1 to {MAX_ROWS}"
        );
        let kind = products[0].weight.kind();
        ensure!(
            products[0].x.len().is_multiple_of(m),
            "input 0 has {} elements, not whole rows of {m}",
            products[0].x.len()
        );
        let width = products[0].x.len() / m;
        let entry = self
            .entries
            .iter()
            .find(|e| e.kind == kind && e.k == width)
            .with_context(|| format!("no multi-row {kind:?} product for k = {width}"))?;

        if kind == WeightKind::Nvfp4 {
            launch_rows_batch::<linear_nvfp4_rows::Nvfp4Batch>(stream, entry, products, m, start)
        } else {
            let narrow = if kind == WeightKind::Bf16 {
                self.narrow_bf16.iter().find(|n| n.k == width)
            } else {
                None
            };
            launch_rows_batch_with_narrow::<Batch>(stream, entry, narrow, products, m, start)
        }
    }

    /// Single-product LM head with a fused tile-argmax epilogue: computes `x @ weight^T`
    /// (BF16-rounded per element, masked to `0..vocab`) and writes one `(max_val, max_idx)`
    /// partial per `(row, tile)` into `partial_vals` and `partial_idxs`. Returns the number
    /// of partials written per row (the row stride for `Misc::argmax_partials`).
    ///
    /// Matches `LinearRows::run -> logit_softcap_bf16_f32 -> argmax_f32` bit for bit (0-ULP)
    /// for all logits in the strictly monotonic range of softcap, including tie-breaking and
    /// NaN handling.
    #[expect(
        clippy::too_many_arguments,
        reason = "weight, input, vocab and partials"
    )]
    pub fn run_argmax(
        &self,
        stream: &CudaStream,
        weight: &RowsWeight<'_>,
        x: &impl DeviceIn<bf16>,
        vocab: usize,
        partial_vals: &mut impl DeviceOut<f32>,
        partial_idxs: &mut impl DeviceOut<i32>,
        m: usize,
        start: Start,
    ) -> anyhow::Result<usize> {
        let (x, mut partial_vals, mut partial_idxs) =
            (x.view(), partial_vals.view_mut(), partial_idxs.view_mut());
        ensure!(
            (1..=MAX_ROWS).contains(&m),
            "m is {m}, expected 1 to {MAX_ROWS}"
        );
        ensure!(vocab > 0, "vocab must be positive");
        ensure!(
            x.len().is_multiple_of(m),
            "input has {} elements, not whole rows of {m}",
            x.len()
        );
        let width = x.len() / m;
        let kind = weight.kind();
        ensure!(
            kind != WeightKind::Mxfp8,
            "fused argmax does not take MXFP8 weights"
        );
        let entry = self
            .argmax_entries
            .iter()
            .find(|e| e.kind == kind && e.k == width)
            .with_context(|| {
                format!("no fused argmax multi-row {kind:?} product for k = {width}")
            })?;

        let (w_ptr, scale_ptr, outer_ptr, weight_rows) = resolve_weight(stream, weight, width)?;
        ensure!(
            vocab <= weight_rows,
            "vocab {vocab} exceeds weight rows {weight_rows}"
        );
        let x_ptr = x.device_ptr(stream).0;
        ensure!(
            (w_ptr | x_ptr).is_multiple_of(16),
            "weight and input must be 16-byte aligned"
        );
        if kind == WeightKind::Nvfp4 {
            ensure!(
                scale_ptr.is_multiple_of(16),
                "NVFP4 scales must be 16-byte aligned"
            );
        }

        // Compute `splits` from `weight_rows` (padded vocab) so warp reduction order matches
        // `LinearRows::run` bit for bit, while launching tiles only up to `vocab`.
        let splits = splits_for(kind, width, weight_rows.div_ceil(TILE_ROWS));
        let vocab_tiles = vocab.div_ceil(TILE_ROWS);
        let vocab_pairs = vocab_tiles.div_ceil(2);
        let (function, (grid_x, grid_y), per_warp) =
            entry.shape(m, splits, vocab_tiles, vocab_pairs);
        let partial_stride = if m > CHUNK_ROWS { grid_y } else { grid_x };
        let block_threads = u32::try_from(32 * splits)?;
        let shared_mem_bytes = splits * per_warp;
        ensure!(
            partial_vals.len() >= m * partial_stride && partial_idxs.len() >= m * partial_stride,
            "partial buffers ({}, {}) need at least {} elements ({m} x {partial_stride})",
            partial_vals.len(),
            partial_idxs.len(),
            m * partial_stride
        );
        let config = LaunchConfig {
            grid_dim: (u32::try_from(grid_x)?, u32::try_from(grid_y)?, 1),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes: u32::try_from(shared_mem_bytes)?,
        };
        let mut args = KernelArgs::default();
        args.u64(w_ptr).u64(scale_ptr);
        if kind == WeightKind::Nvfp4 {
            args.u64(outer_ptr);
        }
        args.u64(x_ptr)
            .ptr_mut(&mut partial_vals, stream)
            .ptr_mut(&mut partial_idxs, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(vocab).context("vocab too large")?)
            .i32(i32::try_from(partial_stride).context("partial_stride too large")?)
            .i32(i32::from(start == Start::Early));
        // SAFETY: arguments match `rows_{bf16,fp8}_k2304_argmax*` (9 args) or
        // `rows_nvfp4_k2304_argmax*` (10 args with `outer`). Buffers are validated above,
        // the kernel reads only read-only weights/scales before `pdl_wait`, and writes only
        // `[0..m, 0..partial_stride)`.
        unsafe {
            if start == Start::Early {
                args.launch_pdl(stream, function, config)?;
            } else {
                args.launch(stream, function, config)?;
            }
        }
        Ok(partial_stride)
    }
}

fn splits_for(kind: WeightKind, width: usize, tiles: usize) -> usize {
    let (stages, target) = match kind {
        WeightKind::Bf16 => (width * 2 / STAGE_BYTES, target_warps_bf16()),
        WeightKind::Fp8 | WeightKind::Mxfp8 => (width / STAGE_BYTES, target_warps_fp8()),
        WeightKind::Nvfp4 => (width / NVFP4_STAGE_K, target_warps_nvfp4()),
    };
    let cap = MAX_WARPS.min(stages);
    let raw = target.div_ceil(tiles).clamp(1, cap);
    // Avoid unbalanced per-warp stage counts (e.g. `splits = 3` on `stages = 16`, where warp 0
    // runs 6 stages while warps 1..2 run 5) and 36 KiB SMEM that drops occupancy to 6 warps/SM.
    if raw > 2 && !stages.is_multiple_of(raw) {
        if let Some(d) = (raw + 1..=cap).find(|&d| stages.is_multiple_of(d)) {
            return d;
        }
        if let Some(d) = (1..raw).rev().find(|&d| stages.is_multiple_of(d)) {
            return d;
        }
    }
    raw
}

fn launch_rows_batch<B: RowsBatch>(
    stream: &CudaStream,
    entry: &Entry,
    products: &mut [RowsProduct<'_>],
    m: usize,
    start: Start,
) -> anyhow::Result<()> {
    launch_rows_batch_with_narrow::<B>(stream, entry, None, products, m, start)
}

fn launch_rows_batch_with_narrow<B: RowsBatch>(
    stream: &CudaStream,
    entry: &Entry,
    narrow: Option<&NarrowBf16Entry>,
    products: &mut [RowsProduct<'_>],
    m: usize,
    start: Start,
) -> anyhow::Result<()> {
    let kind = entry.kind;
    let width = entry.k;
    let mut batch = B::default();
    batch.set_header(
        i32::try_from(products.len())?,
        i32::try_from(m)?,
        i32::from(start == Start::Early),
    );
    let mut tiles = 0usize;
    let mut pairs = 0usize;
    let mut narrow_blocks = 0usize;
    let mut validated = [ValidatedSegment {
        w: 0,
        scale: 0,
        outer: 0,
        x: 0,
        out: 0,
        n: 0,
        tile_end: 0,
        pair_end: 0,
    }; MAX_PRODUCTS];
    for (i, p) in products.iter_mut().enumerate() {
        ensure!(
            p.weight.kind() == kind,
            "product {i} has another weight format"
        );
        ensure!(
            p.x.len() == m * width,
            "product {i}: input has {} elements, expected {m} x {width}",
            p.x.len()
        );
        ensure!(
            !p.out.is_empty() && p.out.len().is_multiple_of(m),
            "product {i}: output has {} elements, not whole rows of {m}",
            p.out.len()
        );
        let out_rows = p.out.len() / m;
        let (w, scale, outer, weight_rows) = resolve_weight(stream, &p.weight, width)?;
        ensure!(
            weight_rows == out_rows,
            "product {i}: weight has {weight_rows} rows, expected {out_rows}"
        );
        let x = p.x.device_ptr(stream).0;
        let out = p.out.device_ptr_mut(stream).0;
        let align_mask = if kind == WeightKind::Nvfp4 {
            w | scale | x
        } else {
            w | x
        };
        ensure!(
            align_mask.is_multiple_of(16),
            "product {i}: weight, input (and NVFP4 scales) must be 16-byte aligned"
        );
        tiles += out_rows.div_ceil(TILE_ROWS);
        pairs += out_rows.div_ceil(TILE_ROWS).div_ceil(2);
        if let Some(ne) = narrow {
            narrow_blocks += out_rows.div_ceil(ne.rows_per_cta);
        }
        validated[i] = ValidatedSegment {
            w,
            scale,
            outer,
            x,
            out,
            n: i32::try_from(out_rows).context("too many output rows")?,
            tile_end: i32::try_from(tiles).context("too many tiles")?,
            pair_end: i32::try_from(pairs).context("too many tiles")?,
        };
    }
    if let Some(ne) = narrow
        && tiles <= ne.max_tiles
    {
        let mut block_end = 0usize;
        for (i, seg) in validated.iter_mut().take(products.len()).enumerate() {
            block_end += usize::try_from(seg.n)?.div_ceil(ne.rows_per_cta);
            seg.tile_end = i32::try_from(block_end).context("too many narrow blocks")?;
            batch.set_segment(i, *seg);
        }
        let config = LaunchConfig {
            grid_dim: (u32::try_from(narrow_blocks)?, 1, 1),
            block_dim: (ne.threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `batch` matches `Batch` in `linear_rows.cu`; `rows_bf16_narrow_k*` reads only
        // read-only `seg.w` before `pdl_wait()`, and `m`-invariance holds because the narrow path
        // depends only on `(kind, width, tiles)`, never on `m`.
        return unsafe {
            launch_by_value(stream, &ne.function, config, &batch, start == Start::Early)
        };
    }
    for (i, seg) in validated.iter().take(products.len()).enumerate() {
        batch.set_segment(i, *seg);
    }
    // The split depends on the shapes only, never on m, so each row's sum order is the
    // same for every m.
    let splits = splits_for(kind, width, tiles);
    let (function, (grid_x, grid_y), per_warp) = entry.shape(m, splits, tiles, pairs);
    let config = LaunchConfig {
        grid_dim: (u32::try_from(grid_x)?, u32::try_from(grid_y)?, 1),
        block_dim: (u32::try_from(32 * splits)?, 1, 1),
        shared_mem_bytes: u32::try_from(splits * per_warp)?,
    };
    // SAFETY: `batch` matches the kernel's `Batch` layout (`linear_rows.cu` or
    // `linear_nvfp4_rows.cu`). Each weight is sized [n, k], each input [m, k], and each output
    // [m, n]; the kernel clamps the last tile, reads only weights/scales before `pdl_wait`, and
    // the stream orders the launch before any later use of the buffers.
    unsafe { launch_by_value(stream, function, config, &batch, start == Start::Early) }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod narrow_tests {
    use super::*;
    use crate::Gpu;

    #[test]
    fn narrow_bf16_k8192_matches_f64_and_is_invariant() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let stream = gpu.stream();
        let rows_op = LinearRows::load(gpu.context())?;
        let mut rng = 0x9e37_79b9_u32;
        let mut next_bf16 = || -> bf16 {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (f32::from((rng >> 16) as i16)) / 32768.0 * 0.25;
            bf16::from_f32(v)
        };

        let k = 8192usize;
        let (n0, n1) = (256usize, 4usize);
        let max_m = 32usize;
        let w0_h: Vec<bf16> = (0..n0 * k).map(|_| next_bf16()).collect();
        let w1_h: Vec<bf16> = (0..n1 * k).map(|_| next_bf16()).collect();
        let x0_h: Vec<bf16> = (0..max_m * k).map(|_| next_bf16()).collect();
        let x1_h: Vec<bf16> = (0..max_m * k).map(|_| next_bf16()).collect();
        let w0_d = stream.clone_htod(&w0_h)?;
        let w1_d = stream.clone_htod(&w1_h)?;

        // Run m = 1, 7, 15, 32 with two segments sharing the narrow k=8192 entry point.
        let mut ref_row0_seg0 = Vec::new();
        let mut ref_row0_seg1 = Vec::new();
        for &m in &[1usize, 7, 15, 32] {
            let x0_d = stream.clone_htod(&x0_h[..m * k])?;
            let x1_d = stream.clone_htod(&x1_h[..m * k])?;
            let mut o0_d = stream.alloc_zeros::<bf16>(m * n0)?;
            let mut o1_d = stream.alloc_zeros::<bf16>(m * n1)?;
            let mut prods = [
                RowsProduct::bf16(&w0_d, &x0_d, &mut o0_d),
                RowsProduct::bf16(&w1_d, &x1_d, &mut o1_d),
            ];
            rows_op.run(stream, &mut prods, m, Start::Serial)?;
            let o0 = stream.clone_dtoh(&o0_d)?;
            let o1 = stream.clone_dtoh(&o1_d)?;
            if m == 1 {
                ref_row0_seg0 = o0.clone();
                ref_row0_seg1 = o1.clone();
            } else {
                assert_eq!(&o0[..n0], &ref_row0_seg0[..], "seg0 m={m} not invariant");
                assert_eq!(&o1[..n1], &ref_row0_seg1[..], "seg1 m={m} not invariant");
            }
            for r in [0usize, m / 2, m - 1] {
                for &(w_h, x_h, out_got, n) in &[(&w0_h, &x0_h, &o0, n0), (&w1_h, &x1_h, &o1, n1)] {
                    for col in (0..n).step_by((n / 8).max(1)) {
                        let mut sum = 0.0f64;
                        let mut abs_sum = 0.0f64;
                        for kk in 0..k {
                            let p = f64::from(w_h[col * k + kk].to_f32())
                                * f64::from(x_h[r * k + kk].to_f32());
                            sum += p;
                            abs_sum += p.abs();
                        }
                        let got = f64::from(out_got[r * n + col].to_f32());
                        let err = (got - sum).abs();
                        let bound = (f64::from(bf16::from_f64(sum).to_f32()) - sum).abs()
                            + 1e-3 * abs_sum
                            + 1e-4;
                        assert!(
                            err <= bound,
                            "k8192 narrow err {err} > {bound} at m={m} r={r} col={col} got={got} want={sum}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
