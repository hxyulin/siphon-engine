//! Matrix-vector and matrix-matrix products with BF16 weights (`src/ops/linear/linear.cu`).
//!
//! One launch runs a batch of products that share the input length `k`, each with its own
//! weight, input and output. The runner batches the projections of one layer input this
//! way, so a launch streams tens of megabytes instead of a few. Decode runs [`Gemv`]
//! products, one token at a time; prefill runs [`Gemm`] products over `m` rows at once on
//! tensor cores.
//!
//! [`Linear::prefetch`] pulls weights into L2 on a side stream while the main stream runs
//! latency-bound kernels, so a later product reads them from L2. Inside a graph capture the
//! side stream becomes a parallel branch of the same graph.

use std::{ffi::c_void, ptr, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr as _, DevicePtrMut as _, DeviceRepr, LaunchConfig, PushKernelArg as _,
    sys::{self, CUdevice_attribute, CUfunction_attribute},
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, KernelArgs, cubin},
};

/// `k` must be a multiple of this: one 16-byte vector of BF16 weights.
const K_ALIGN: usize = 8;
/// Products one launch accepts, `kMaxSegments` in the kernel.
pub const MAX_PRODUCTS: usize = 8;
/// Weights one prefetch accepts, `kMaxRanges` in the kernel.
pub const MAX_PREFETCH: usize = 32;
/// Threads per block, `kThreads` in the kernel.
const THREADS: u32 = 256;
/// Largest `k * size_of::<T>()`: the input is staged in shared memory.
const MAX_X_BYTES: usize = 48 << 10;

/// One product `out = weight @ x` of a batch.
pub struct Gemv<'a, T> {
    weight: CudaView<'a, bf16>,
    x: CudaView<'a, T>,
    out: CudaViewMut<'a, T>,
}

impl<'a, T> Gemv<'a, T> {
    /// `weight` is `[out.len(), x.len()]` row-major.
    pub fn new(
        weight: &'a impl DeviceIn<bf16>,
        x: &'a impl DeviceIn<T>,
        out: &'a mut impl DeviceOut<T>,
    ) -> Self {
        Self {
            weight: weight.view(),
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// One product `out = x @ weight^T` of a batch, over `m` rows.
pub struct Gemm<'a, T> {
    weight: CudaView<'a, bf16>,
    x: CudaView<'a, T>,
    out: CudaViewMut<'a, T>,
}

impl<'a, T> Gemm<'a, T> {
    /// `weight` is `[n, k]`, `x` is `[m, k]` and `out` is `[m, n]`, all row-major; the
    /// launch passes `m`.
    pub fn new(
        weight: &'a impl DeviceIn<bf16>,
        x: &'a impl DeviceIn<T>,
        out: &'a mut impl DeviceOut<T>,
    ) -> Self {
        Self {
            weight: weight.view(),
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
    k: i32,
    pdl: i32,
}

/// Kernel parameter: one product of a GEMM batch, as `gemm::Product` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmProduct {
    w: u64,
    x: u64,
    out: u64,
    n: i32,
    tile_end: i32,
}

/// Kernel parameter, as `gemm::Batch` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmBatch {
    p: [GemmProduct; MAX_PRODUCTS],
    count: i32,
    m: i32,
    k: i32,
    splits: i32,
}

/// Kernel parameter of `prefetch_l2`, as `Ranges` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ranges {
    p: [u64; MAX_PREFETCH],
    vecs: [i64; MAX_PREFETCH],
    count: i32,
    rings: i32,
    ring_slot_vecs: i64,
    position: u64,
}

// SAFETY: plain integers with the layout of the kernel's `Ranges`, passed by value.
unsafe impl DeviceRepr for Ranges {}

/// Below this many blocks of whole-warp rows, a batch splits each row over 8 warps.
/// The RTX 5090 has 170 SMs.
const SPLIT_BELOW_BLOCKS: usize = 128;

/// How a block divides its rows: one kernel entry point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `k <= 64`: 8 lanes per row.
    Narrow,
    /// One warp per row with this many loads in flight per lane.
    Wide(usize),
    /// 8 warps per row.
    Split,
}

impl Shape {
    /// The entry point for input length `k` and `rows` output rows in all. Exact fits keep
    /// a row's loads in one batch.
    fn new(k: usize, rows: usize) -> Self {
        let vecs = k / K_ALIGN;
        if vecs <= 8 {
            return Self::Narrow;
        }
        if rows.div_ceil(Self::Wide(0).rows_per_block()) < SPLIT_BELOW_BLOCKS {
            return Self::Split;
        }
        match vecs {
            288 => Self::Wide(9),
            384 => Self::Wide(12),
            _ => Self::Wide(8),
        }
    }

    fn rows_per_block(self) -> usize {
        match self {
            Self::Narrow => 32,
            Self::Wide(_) => 8,
            Self::Split => 1,
        }
    }
}

/// The entry points for one input and output type.
#[derive(Debug)]
struct Kernels {
    narrow: CudaFunction,
    /// `(loads per lane, kernel)` for the `k` values that fill one batch of loads.
    exact: Vec<(usize, CudaFunction)>,
    /// 8 loads per lane, for every other `k`.
    generic: CudaFunction,
    split: CudaFunction,
}

impl Kernels {
    fn get(&self, shape: Shape) -> &CudaFunction {
        match shape {
            Shape::Narrow => &self.narrow,
            Shape::Split => &self.split,
            Shape::Wide(v) => self
                .exact
                .iter()
                .find(|(loads, _)| *loads == v)
                .map_or(&self.generic, |(_, f)| f),
        }
    }
}

/// One GEMM entry point: the template arguments of its `GEMM_ENTRY` line in the kernel.
#[derive(Clone, Copy, Debug)]
struct GemmTile {
    name: &'static str,
    bm: usize,
    bn: usize,
    bk: usize,
    /// Warps along m, n and k.
    warps: [usize; 3],
    stages: usize,
}

impl GemmTile {
    fn threads(&self) -> usize {
        32 * self.warps.iter().product::<usize>()
    }

    /// `Tile::kSmemBytes` in the kernel, for input elements of `x_bytes` bytes: BF16 rows
    /// are swizzled, F32 rows padded by 8 elements.
    fn smem_bytes(&self, x_bytes: usize) -> usize {
        let x_row = if x_bytes == 2 {
            2 * self.bk
        } else {
            x_bytes * (self.bk + 8)
        };
        let stages = self.stages * (self.bm * x_row + self.bn * 2 * self.bk);
        let reduce = (self.warps[2] - 1).max(1) * self.bm * self.bn * 4;
        stages.max(reduce)
    }
}

const fn tile(
    name: &'static str,
    [bm, bn, bk]: [usize; 3],
    warps: [usize; 3],
    stages: usize,
) -> GemmTile {
    GemmTile {
        name,
        bm,
        bn,
        bk,
        warps,
        stages,
    }
}

/// The GEMM tiles of one input type.
struct GemmTiles {
    /// Tiles with the largest `m` each serves; the last serves every larger `m`.
    by_m: &'static [(usize, GemmTile)],
    /// Wider tiles tried in order (largest first) when the last tile of `by_m` is picked
    /// and the wide tile's own tiles fill the GPU.
    wide: &'static [GemmTile],
}

/// Small tiles keep enough blocks streaming weights at small `m`. Measured on the RTX
/// 5090 over the runner's shapes; see `gemm_throughput` in `tests/linear.rs`. At large `m`
/// (prefill chunks), `128x128` with 3 pipeline stages and 8 warps halves weight reads from
/// DRAM/L2 and hides memory latency with `cp_async_wait<1>`.
const GEMM_BF16_TILES: GemmTiles = GemmTiles {
    by_m: &[
        (32, tile("gemm_bf16_16x64", [16, 64, 64], [1, 2, 2], 4)),
        (64, tile("gemm_bf16_32x64", [32, 64, 64], [1, 2, 2], 4)),
        (
            usize::MAX,
            tile("gemm_bf16_64x64", [64, 64, 64], [2, 2, 1], 3),
        ),
    ],
    wide: &[
        tile("gemm_bf16_128x128", [128, 128, 64], [2, 4, 1], 3),
        tile("gemm_bf16_64x128", [64, 128, 64], [2, 2, 1], 2),
    ],
};

const GEMM_F32_TILES: GemmTiles = GemmTiles {
    by_m: &[
        (64, tile("gemm_f32_16x64", [16, 64, 64], [1, 2, 2], 3)),
        (
            usize::MAX,
            tile("gemm_f32_64x64", [64, 64, 32], [2, 2, 1], 3),
        ),
    ],
    wide: &[],
};

/// Most blocks of one tile's split, the portable cluster size limit.
const MAX_SPLITS: usize = 8;

/// One loaded GEMM entry point.
#[derive(Debug)]
struct GemmKernel {
    tile: GemmTile,
    function: CudaFunction,
    /// Blocks the whole GPU holds at once.
    slots: usize,
}

impl GemmKernel {
    fn load(
        ctx: &Arc<CudaContext>,
        cubins: &Cubins<'_>,
        module: &Arc<CudaModule>,
        tile: GemmTile,
        x_bytes: usize,
        sms: usize,
    ) -> anyhow::Result<Self> {
        let function = cubins.load_function(ctx, module, tile.name)?;
        let smem = tile.smem_bytes(x_bytes);
        cubins
            .set_default_dynamic_smem(tile.name, &function, smem)
            .with_context(|| format!("raising the shared memory of {}", tile.name))?;
        let per_sm = function.occupancy_max_active_blocks_per_multiprocessor(
            u32::try_from(tile.threads())?,
            smem,
            None,
        )?;
        ensure!(per_sm > 0, "{} does not fit on an SM", tile.name);
        Ok(Self {
            tile,
            function,
            slots: sms * usize::try_from(per_sm)?,
        })
    }

    /// Tiles of a batch over `m` rows with outputs of `ns` columns.
    fn tiles(&self, m: usize, ns: &[usize]) -> usize {
        m.div_ceil(self.tile.bm) * ns.iter().map(|n| n.div_ceil(self.tile.bn)).sum::<usize>()
    }
}

/// The loaded [`GemmTiles`] of one input type.
#[derive(Debug)]
struct GemmKernels {
    by_m: Vec<(usize, GemmKernel)>,
    wide: Vec<GemmKernel>,
}

impl GemmKernels {
    fn load<T>(
        ctx: &Arc<CudaContext>,
        cubins: &Cubins<'_>,
        module: &Arc<CudaModule>,
        tiles: &GemmTiles,
    ) -> anyhow::Result<Self> {
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let load = |tile| GemmKernel::load(ctx, cubins, module, tile, size_of::<T>(), sms);
        Ok(Self {
            by_m: tiles
                .by_m
                .iter()
                .map(|&(max_m, tile)| Ok((max_m, load(tile)?)))
                .collect::<anyhow::Result<_>>()?,
            wide: tiles
                .wide
                .iter()
                .copied()
                .map(load)
                .collect::<anyhow::Result<_>>()?,
        })
    }

    fn get(&self, m: usize, ns: &[usize]) -> &GemmKernel {
        let last = self.by_m.len() - 1;
        let i = self
            .by_m
            .iter()
            .position(|(max_m, _)| m <= *max_m)
            .unwrap_or(last);
        if i == last {
            for wide in &self.wide {
                if m >= wide.tile.bm && wide.tiles(m, ns) >= wide.slots {
                    return wide;
                }
            }
        }
        &self.by_m[i].1
    }
}

/// A device buffer [`Linear::prefetch`] pulls into L2.
pub trait Prefetch {
    /// The buffer's device address and length in bytes. Event tracking is off (see
    /// [`crate::Gpu`]), so the address needs no guard.
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize);

    /// For a ring of slots that fills one slot per position, such as a sliding KV cache:
    /// the bytes per slot and the device address of the position, a `u32`. The prefetch
    /// reads the position on the device and pulls the ring in only once every slot is
    /// filled. Rings come after every other buffer of a prefetch.
    fn ring(&self, _stream: &CudaStream) -> Option<(usize, u64)> {
        None
    }
}

impl<T: DeviceRepr> Prefetch for CudaSlice<T> {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        (self.device_ptr(stream).0, self.len() * size_of::<T>())
    }
}

/// Asks for the largest shared-memory carveout for `f`. The prefetch kernels need almost
/// no shared memory, so the driver would give their SMs a small carveout, and a main-stream
/// block that needs more cannot start on those SMs until they drain. A message-gate cluster,
/// which needs 16 SMs of one GPC at once, waited up to 13 us for that.
fn max_shared(f: CudaFunction) -> anyhow::Result<CudaFunction> {
    f.set_attribute(
        CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
        100,
    )?;
    Ok(f)
}

/// How [`Linear::prefetch`] pulls weights into L2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pace {
    /// Real loads from a fixed number of blocks, which slow down while other kernels
    /// load from DRAM.
    Loads,
    /// TMA bulk prefetches issued at a fixed rate in TB/s, which leave the SMs and the
    /// L2-to-SM bandwidth to the main stream but keep their rate whatever else reads DRAM.
    Rate(f32),
}

/// Blocks of the L2 prefetch kernel. A decode step took 3.98 ms with 80, 3.90 ms with 88
/// to 112 and 3.95 ms with 128: fewer fetch too slowly, more take SMs from the main stream.
/// Alone, 64 blocks stream 1.38 TB/s and 96 blocks 1.49 TB/s.
const PREFETCH_BLOCKS: u32 = 96;
/// One-warp blocks of the paced prefetch kernel: on Blackwell (`sm_120a`) 16 TMA blocks
/// issued too slowly at 1.6 TB/s (3.681 ms per BF16 step against 3.657), while 32 and 64
/// were equal. On Ada (`sm_89`, no TMA bulk prefetch; scalar 128B line-prefetch loop), 48
/// blocks give enough warp issue slots to hold 0.7 TB/s under main-stream contention
/// (measured on RTX 4090: -11/-23 us on B=1 0/32K and -51/-78 us on verify W=8 32K vs 32;
/// 8/12/16/24 blocks regressed B=1 by +30 to +70 us).
fn paced_blocks() -> u32 {
    if crate::gpu::is_sm89_mode() { 48 } else { 32 }
}

/// Dynamic shared memory sizes for 3-stage `kTileK = 64` INT8 Tensor Core GEMMs.
const INT8_GEMM_128X128_SMEM: u32 = 3 * (128 + 128) * 64;
const INT8_GEMM_64X128_SMEM: u32 = 3 * (64 + 128) * 64;
const INT8_GEMM_64X64_SMEM: u32 = 3 * (64 + 64) * 64;

/// Native INT8 dense quantizer, GEMV, small-M rows, LM-head argmax, and Tensor Core GEMM entry points.
#[derive(Debug)]
struct Int8Kernels {
    quant_w1: CudaFunction,
    quant_w4: CudaFunction,
    gemm_128x128: CudaFunction,
    gemm_64x128: CudaFunction,
    gemm_64x64: CudaFunction,
    gemv_l16_r2: CudaFunction,
    gemv_l32_w4: CudaFunction,
    gemv_s8: CudaFunction,
    gemv_s2: CudaFunction,
    gemv_wide8: CudaFunction,
    gemv_wide32: CudaFunction,
    rows_s8: CudaFunction,
    rows_s2: CudaFunction,
    rows_wide: CudaFunction,
    lm_head_argmax: CudaFunction,
    lm_head_max_blocks: usize,
    sms: usize,
}

/// CUDA entry points for small BF16, F32, and INT8 matrix products.
#[derive(Debug)]
pub struct Linear {
    bf16: Kernels,
    f32: Kernels,
    gemm_bf16: GemmKernels,
    gemm_f32: GemmKernels,
    int8: Int8Kernels,
    prefetch_l2: CudaFunction,
    prefetch_l2_paced: CudaFunction,
    /// Runs prefetches beside the main stream.
    side: Arc<CudaStream>,
    fork: CudaEvent,
    join: CudaEvent,
}

impl Linear {
    /// Loads the dense matrix-vector and small matrix-product kernels.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "linear", cubin!("linear"))?;
        // Thread-block clusters split k for the GEMM. The sm_89 build splits it over plain
        // blocks that meet in global memory.
        ensure!(
            crate::gpu::is_sm89_mode()
                || ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH)? != 0,
            "the device cannot launch thread-block clusters"
        );
        let f = |name: &str| cubins.load_function(ctx, &module, name);
        let load_int8_gemm = |name: &str, smem: u32| -> anyhow::Result<CudaFunction> {
            let func = f(name)?;
            cubins
                .set_default_dynamic_smem(name, &func, usize::try_from(smem)?)
                .with_context(|| format!("raising shared memory of {name}"))?;
            func.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            )?;
            Ok(func)
        };
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let lm_head_argmax = f("int8_lm_head_argmax_1row")?;
        let lm_head_resident = usize::try_from(
            lm_head_argmax.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?,
        )?;
        let lm_head_max_blocks = (sms * lm_head_resident).clamp(1, 2048);
        let int8 = Int8Kernels {
            quant_w1: f("int8_quantize_rows_w1")?,
            quant_w4: f("int8_quantize_rows_w4")?,
            gemm_128x128: load_int8_gemm("int8_gemm_tc_128x128", INT8_GEMM_128X128_SMEM)?,
            gemm_64x128: load_int8_gemm("int8_gemm_tc_64x128", INT8_GEMM_64X128_SMEM)?,
            gemm_64x64: load_int8_gemm("int8_gemm_tc_64x64", INT8_GEMM_64X64_SMEM)?,
            gemv_l16_r2: f("int8_gemv_1row_l16_r2")?,
            gemv_l32_w4: f("int8_gemv_1row_l32_w4")?,
            gemv_s8: f("int8_gemv_1row_s8")?,
            gemv_s2: f("int8_gemv_1row_s2")?,
            gemv_wide8: f("int8_gemv_1row_wide8")?,
            gemv_wide32: f("int8_gemv_1row_wide32")?,
            rows_s8: f("int8_rows_dp4a_s8")?,
            rows_s2: f("int8_rows_dp4a_s2")?,
            rows_wide: f("int8_rows_dp4a_wide")?,
            lm_head_argmax,
            lm_head_max_blocks,
            sms,
        };
        Ok(Self {
            bf16: Kernels {
                narrow: f("gemv_bf16_l8_v1")?,
                exact: vec![(9, f("gemv_bf16_l32_v9")?), (12, f("gemv_bf16_l32_v12")?)],
                generic: f("gemv_bf16_l32_v8")?,
                split: f("gemv_bf16_l32_s8_v4")?,
            },
            f32: Kernels {
                narrow: f("gemv_f32_l8_v1")?,
                exact: Vec::new(),
                generic: f("gemv_f32_l32_v8")?,
                split: f("gemv_f32_l32_s8_v4")?,
            },
            gemm_bf16: GemmKernels::load::<bf16>(ctx, cubins, &module, &GEMM_BF16_TILES)?,
            gemm_f32: GemmKernels::load::<f32>(ctx, cubins, &module, &GEMM_F32_TILES)?,
            int8,
            prefetch_l2: max_shared(f("prefetch_l2")?)?,
            prefetch_l2_paced: max_shared(f("prefetch_l2_paced")?)?,
            side: ctx.new_stream()?,
            fork: ctx.new_event(None)?,
            join: ctx.new_event(None)?,
        })
    }

    /// Starts pulling `weights` into L2, in order, on a side stream at `pace`, once the work
    /// enqueued on `stream` so far is done. Prefetches run one after another; a later
    /// [`Self::join_prefetch`] must rejoin them, also inside a graph capture. They only read,
    /// so they race with nothing. A paced prefetch ends once it has issued its requests,
    /// before the data arrives.
    pub fn prefetch(
        &self,
        stream: &CudaStream,
        weights: &[&dyn Prefetch],
        pace: Pace,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PREFETCH).contains(&weights.len()),
            "{} weights to prefetch, expected 1 to {MAX_PREFETCH}",
            weights.len()
        );
        let mut ranges = Ranges {
            count: i32::try_from(weights.len())?,
            ..Ranges::default()
        };
        for (i, w) in weights.iter().enumerate() {
            let (ptr, bytes) = w.device_bytes(&self.side);
            ensure!(ptr.is_multiple_of(16), "weight {i} is not 16-byte aligned");
            ranges.p[i] = ptr;
            // A trailing partial vector stays out of L2, which costs one load later.
            ranges.vecs[i] = i64::try_from(bytes / 16)?;
            match w.ring(&self.side) {
                Some((slot_bytes, position)) => {
                    let slot_vecs = i64::try_from(slot_bytes / 16)?;
                    ensure!(
                        slot_bytes > 0 && slot_bytes.is_multiple_of(16),
                        "ring {i} has slots of {slot_bytes} bytes, not a positive multiple of 16"
                    );
                    ensure!(
                        ranges.rings == 0
                            || (ranges.position, ranges.ring_slot_vecs) == (position, slot_vecs),
                        "the rings of one prefetch must share their slots and position"
                    );
                    ranges.rings += 1;
                    ranges.ring_slot_vecs = slot_vecs;
                    ranges.position = position;
                }
                None => ensure!(ranges.rings == 0, "rings must come last"),
            }
        }
        self.fork.record(stream)?;
        self.side.wait(&self.fork)?;
        match pace {
            Pace::Loads => {
                let config = LaunchConfig {
                    grid_dim: (PREFETCH_BLOCKS, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.side.launch_builder(&self.prefetch_l2);
                launch.arg(&ranges);
                // SAFETY: `ranges` has the kernel's `Ranges` layout, the kernel reads only
                // the whole 16-byte vectors inside each weight, and a ring's position, if
                // any, is a live `u32`.
                unsafe { launch.launch(config) }?;
            }
            Pace::Rate(tb_per_s) => {
                ensure!(tb_per_s > 0.0, "the prefetch rate must be positive");
                let config = LaunchConfig {
                    grid_dim: (paced_blocks(), 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let bytes_per_ns = tb_per_s * 1000.0;
                let mut launch = self.side.launch_builder(&self.prefetch_l2_paced);
                launch.arg(&ranges).arg(&bytes_per_ns);
                // SAFETY: `ranges` has the kernel's `Ranges` layout, the kernel prefetches
                // only the whole 16-byte vectors inside each weight, a ring's position, if
                // any, is a live `u32`, and the rate is positive.
                unsafe { launch.launch(config) }?;
            }
        }
        self.join.record(&self.side)?;
        Ok(())
    }

    /// Makes `stream` wait for the last [`Self::prefetch`].
    pub fn join_prefetch(&self, stream: &CudaStream) -> anyhow::Result<()> {
        Ok(stream.wait(&self.join)?)
    }

    /// Runs every product in one launch: BF16 inputs and outputs, F32 accumulation.
    ///
    /// All inputs have the same length `k`, a multiple of 8. Each output is rounded to
    /// nearest even from the F32 sum.
    pub fn gemv_bf16(
        &self,
        stream: &CudaStream,
        products: &mut [Gemv<'_, bf16>],
        start: Start,
    ) -> anyhow::Result<()> {
        launch(&self.bf16, stream, products, start)
    }

    /// Runs every product in one launch with F32 inputs and outputs. The BF16 weights widen
    /// exactly, so this matches an F32 product with the widened weights up to sum order.
    pub fn gemv_f32(
        &self,
        stream: &CudaStream,
        products: &mut [Gemv<'_, f32>],
        start: Start,
    ) -> anyhow::Result<()> {
        launch(&self.f32, stream, products, start)
    }

    /// Runs every product over `m` rows in one launch on tensor cores: BF16 inputs and
    /// outputs, F32 accumulation.
    ///
    /// All inputs have the same `k`, a multiple of 8, and every weight, input and output
    /// starts 16-byte aligned. Each output is rounded to nearest even from the F32 sum.
    /// A single row runs as [`Self::gemv_bf16`], which streams the weights faster.
    pub fn gemm_bf16(
        &self,
        stream: &CudaStream,
        products: &mut [Gemm<'_, bf16>],
        m: usize,
    ) -> anyhow::Result<()> {
        if m == 1 && fits_gemv::<bf16>(products) {
            return self.gemv_bf16(stream, &mut as_gemv(products), Start::Serial);
        }
        launch_gemm(&self.gemm_bf16, stream, products, m)
    }

    /// [`Self::gemm_bf16`] on tensor cores for every `m`, a single row included. Up to 16
    /// rows use the same tile and split, so each row sums in the same order for any `m`
    /// from 1 to 16.
    pub fn gemm_bf16_tiled(
        &self,
        stream: &CudaStream,
        products: &mut [Gemm<'_, bf16>],
        m: usize,
    ) -> anyhow::Result<()> {
        launch_gemm(&self.gemm_bf16, stream, products, m)
    }

    /// Runs every product over `m` rows in one launch with F32 inputs and outputs. Each
    /// input value runs as three BF16 parts holding about 24 of its bits, so this matches
    /// an F32 product with the widened weights up to sum order and about 2^-25 of each
    /// `|w x|`. It costs three times the tensor-core work of [`Self::gemm_bf16`]. A single
    /// row runs as [`Self::gemv_f32`].
    pub fn gemm_f32(
        &self,
        stream: &CudaStream,
        products: &mut [Gemm<'_, f32>],
        m: usize,
    ) -> anyhow::Result<()> {
        if m == 1 && fits_gemv::<f32>(products) {
            return self.gemv_f32(stream, &mut as_gemv(products), Start::Serial);
        }
        launch_gemm(&self.gemm_f32, stream, products, m)
    }

    /// Single-pass register-cached BF16 `[rows, k]` -> per-row symmetric INT8 (`[-127, 127]`) +
    /// F32 scales (`k % 8 == 0`), reading global BF16 input once for all `k <= 8192`.
    pub fn int8_quantize_rows(
        &self,
        stream: &CudaStream,
        src: &impl DeviceIn<bf16>,
        dst_q: &mut impl DeviceOut<i8>,
        dst_scale: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(8),
            "int8_quantize_rows requires k % 8 == 0, got {k}"
        );
        let src = src.view();
        let mut dst_q = dst_q.view_mut();
        let mut dst_scale = dst_scale.view_mut();
        ensure!(src.len() >= rows * k && dst_q.len() >= rows * k && dst_scale.len() >= rows);
        let (func, rows_per_cta) = if k > 1024 {
            (&self.int8.quant_w4, 2usize)
        } else {
            (&self.int8.quant_w1, 8usize)
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(rows_per_cta))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&src, stream)
            .ptr_mut(&mut dst_q, stream)
            .ptr_mut(&mut dst_scale, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(k)?);
        // SAFETY: buffer lengths verified above and match `int8_quantize_rows_w{1,4}`.
        unsafe { args.launch(stream, func, cfg) }
    }

    /// Adaptive multi-segment (`1..=4`) `m = 1` native INT8 `dp4a` GEMV with Blackwell PDL
    /// weight preloading, `L2::evict_first` streaming, and single-pass SMEM activation quant.
    ///
    /// # Safety
    ///
    /// Caller guarantees every `(w_ptr, s_ptr, o_ptr, n_rows)` segment and `x_ptr` point to
    /// valid device buffers on `stream` sized for `[n_rows, k]` INT8 weights, `[n_rows]` F32
    /// scales, `[n_rows]` BF16 outputs, and `[k]` BF16 inputs.
    pub unsafe fn int8_gemv_1row(
        &self,
        stream: &CudaStream,
        segs: &[(u64, u64, u64, usize)],
        x_ptr: u64,
        k: usize,
        start: Start,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16) && k <= 8192,
            "int8_gemv_1row unsupported k={k}"
        );
        let total_rows: usize = segs.iter().map(|s| s.3).sum();
        let (func, rows_per_cta, threads) = if k <= 256 {
            (&self.int8.gemv_l16_r2, 32usize, 256u32)
        } else if k <= 512 {
            (&self.int8.gemv_l32_w4, 4usize, 128u32)
        } else if total_rows <= 512 {
            (&self.int8.gemv_s8, 1usize, 256u32)
        } else if total_rows <= 1536 {
            (&self.int8.gemv_s2, 4usize, 256u32)
        } else if total_rows <= 4096 {
            (&self.int8.gemv_wide8, 8usize, 256u32)
        } else {
            (&self.int8.gemv_wide32, 32usize, 256u32)
        };
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(rows_per_cta);
        }
        let pdl = i32::from(start == Start::Early);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_blocks)?, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: u32::try_from(k)?,
        };
        let mut args = KernelArgs::default();
        args.u64(x_ptr)
            .u64(w_ptrs[0])
            .u64(s_ptrs[0])
            .u64(o_ptrs[0])
            .i32(n_rows[0])
            .u64(w_ptrs[1])
            .u64(s_ptrs[1])
            .u64(o_ptrs[1])
            .i32(n_rows[1])
            .u64(w_ptrs[2])
            .u64(s_ptrs[2])
            .u64(o_ptrs[2])
            .i32(n_rows[2])
            .u64(w_ptrs[3])
            .u64(s_ptrs[3])
            .u64(o_ptrs[3])
            .i32(n_rows[3])
            .i32(i32::try_from(segs.len())?)
            .i32(i32::try_from(k)?)
            .i32(pdl);
        // SAFETY: caller upholds pointer/size invariants and `int8_gemv_1row_*` only reads
        // read-only `weight0..3` before `pdl_wait()`.
        unsafe {
            if start == Start::Early {
                args.launch_pdl(stream, func, cfg)
            } else {
                args.launch(stream, func, cfg)
            }
        }
    }

    /// Adaptive multi-segment (`1..=4`) small-M (`m = 1..=15`) native INT8 `dp4a` rows with
    /// Blackwell PDL weight preloading and `L2::evict_first`.
    ///
    /// # Safety
    ///
    /// Caller guarantees every `(w_ptr, s_ptr, o_ptr, n_rows)` segment matches `[n_rows, k]` INT8
    /// weights, `[n_rows]` scales, and `[m, n_rows]` BF16 outputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "multi-segment INT8 rows kernel arguments"
    )]
    pub unsafe fn int8_rows_dp4a(
        &self,
        stream: &CudaStream,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        segs: &[(u64, u64, u64, usize)],
        m: usize,
        k: usize,
        start: Start,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16),
            "int8_rows_dp4a requires k % 16 == 0, got {k}"
        );
        ensure!(x_q.len() >= m * k && x_scale.len() >= m);
        let total_rows: usize = segs.iter().map(|s| s.3).sum();
        let (func, rows_per_cta) = if total_rows <= 512 {
            (&self.int8.rows_s8, 1usize)
        } else if total_rows <= 2048 {
            (&self.int8.rows_s2, 4usize)
        } else {
            (&self.int8.rows_wide, 8usize)
        };
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(rows_per_cta);
        }
        let pdl = i32::from(start == Start::Early);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_blocks)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(x_q, stream)
            .ptr(x_scale, stream)
            .u64(w_ptrs[0])
            .u64(s_ptrs[0])
            .u64(o_ptrs[0])
            .i32(n_rows[0])
            .u64(w_ptrs[1])
            .u64(s_ptrs[1])
            .u64(o_ptrs[1])
            .i32(n_rows[1])
            .u64(w_ptrs[2])
            .u64(s_ptrs[2])
            .u64(o_ptrs[2])
            .i32(n_rows[2])
            .u64(w_ptrs[3])
            .u64(s_ptrs[3])
            .u64(o_ptrs[3])
            .i32(n_rows[3])
            .i32(i32::try_from(segs.len())?)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(k)?)
            .i32(pdl);
        // SAFETY: caller upholds segment invariants and `int8_rows_dp4a_*` only reads
        // read-only `weight0..3` before `pdl_wait()`.
        unsafe {
            if start == Start::Early {
                args.launch_pdl(stream, func, cfg)
            } else {
                args.launch(stream, func, cfg)
            }
        }
    }

    /// High-throughput 3-stage `cp.async` + `ldmatrix.x4` INT8 Tensor Core GEMM
    /// (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) for `k % 64 == 0`.
    #[expect(clippy::too_many_arguments, reason = "GEMM operands and dimensions")]
    pub fn int8_gemm_tc(
        &self,
        stream: &CudaStream,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        w_q: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(64),
            "int8_gemm_tc requires k % 64 == 0, got {k}"
        );
        let mut out = out.view_mut();
        ensure!(
            x_q.len() >= m * k
                && x_scale.len() >= m
                && w_q.len() >= n * k
                && w_scale.len() >= n
                && out.len() >= m * n
        );
        let (func, bm, bn, threads, smem) =
            if m >= 128 && n >= 1024 && m.div_ceil(128) * n.div_ceil(128) >= self.int8.sms {
                (
                    &self.int8.gemm_128x128,
                    128usize,
                    128usize,
                    256u32,
                    INT8_GEMM_128X128_SMEM,
                )
            } else if n <= 512 {
                (
                    &self.int8.gemm_64x64,
                    64usize,
                    64usize,
                    128u32,
                    INT8_GEMM_64X64_SMEM,
                )
            } else {
                (
                    &self.int8.gemm_64x128,
                    64usize,
                    128usize,
                    128u32,
                    INT8_GEMM_64X128_SMEM,
                )
            };
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(n.div_ceil(bn))?,
                u32::try_from(m.div_ceil(bm))?,
                1,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = KernelArgs::default();
        args.ptr(x_q, stream)
            .ptr(x_scale, stream)
            .ptr(w_q, stream)
            .ptr(w_scale, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(m)?)
            .i32(i32::try_from(n)?)
            .i32(i32::try_from(k)?);
        // SAFETY: buffer sizes verified above and arguments match `int8_gemm_tc_*`.
        unsafe { args.launch(stream, func, cfg) }
    }

    /// Persistent-wave PDL B=1 `k = 2048` INT8 `dp4a` LM head + per-CTA argmax partial writer.
    /// Returns the number of partials written (`<= partial_vals.len()`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors lm_head_nvfp4_argmax_1row"
    )]
    pub fn int8_lm_head_argmax_1row(
        &self,
        stream: &CudaStream,
        w: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        vocab: usize,
        start: Start,
    ) -> anyhow::Result<usize> {
        let x = x.view();
        ensure!(x.len() >= 2048, "int8_lm_head_argmax_1row requires K=2048");
        ensure!(w.len() >= vocab * 2048 && w_scale.len() >= vocab);
        let tiles = vocab.div_ceil(8).min(self.int8.lm_head_max_blocks);
        ensure!(partial_vals.len() >= tiles && partial_idxs.len() >= tiles);
        let pdl = i32::from(start == Start::Early);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(w, stream)
            .ptr(w_scale, stream)
            .ptr(&x, stream)
            .ptr_mut(partial_vals, stream)
            .ptr_mut(partial_idxs, stream)
            .i32(i32::try_from(vocab)?)
            .i32(pdl);
        // SAFETY: buffer lengths verified above; `int8_lm_head_argmax_1row` only preloads
        // read-only `weight` before `pdl_wait()`.
        unsafe {
            if start == Start::Early {
                args.launch_pdl(stream, &self.int8.lm_head_argmax, cfg)?;
            } else {
                args.launch(stream, &self.int8.lm_head_argmax, cfg)?;
            }
        }
        Ok(tiles)
    }
}

/// When a GEMV launch may start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Once the previous kernel on the stream has finished.
    Serial,
    /// With programmatic dependent launch, once the previous kernel triggers. The GEMV
    /// issues its first weight loads, then waits for that kernel to finish before it
    /// reads its input. Either way the GEMV triggers once past its wait, so a next kernel
    /// launched with PDL may start early.
    ///
    /// In the BF16 decode step this saved 0.04 ms per step for the output projection,
    /// after the attention step. The projection batch at the start of a visit launched
    /// early cost 0.14 ms: its blocks take the SMs the visit's prefetch needs. With FP8
    /// weights the same early batch saved 0.15 ms. The LM head gained nothing either way.
    Early,
}

fn launch<T>(
    kernels: &Kernels,
    stream: &CudaStream,
    products: &mut [Gemv<'_, T>],
    start: Start,
) -> anyhow::Result<()> {
    ensure!(
        (1..=MAX_PRODUCTS).contains(&products.len()),
        "{} products, expected 1 to {MAX_PRODUCTS}",
        products.len()
    );
    let k = products[0].x.len();
    ensure!(
        k > 0 && k.is_multiple_of(K_ALIGN),
        "k is {k}, not a positive multiple of {K_ALIGN}"
    );
    let x_bytes = k * size_of::<T>();
    ensure!(x_bytes <= MAX_X_BYTES, "k is {k}, too long to stage");
    let rows = products.iter().map(|p| p.out.len()).sum();
    let shape = Shape::new(k, rows);
    let rows_per_block = shape.rows_per_block();

    let mut batch = Batch {
        count: i32::try_from(products.len())?,
        k: i32::try_from(k)?,
        pdl: i32::from(start == Start::Early),
        ..Batch::default()
    };
    let mut blocks = 0usize;
    // The guards order other streams after this launch; the runner uses one stream.
    let mut guards = Vec::with_capacity(3 * products.len());
    for (i, p) in products.iter_mut().enumerate() {
        let n = p.out.len();
        ensure!(n > 0, "product {i} has no output rows");
        ensure!(
            p.x.len() == k,
            "product {i} has k = {}, expected {k}",
            p.x.len()
        );
        ensure!(
            p.weight.len() == n * k,
            "product {i}: weight has {} elements, expected {n} x {k}",
            p.weight.len()
        );
        blocks += n.div_ceil(rows_per_block);
        let (w, w_guard) = p.weight.device_ptr(stream);
        let (x, x_guard) = p.x.device_ptr(stream);
        let (out, out_guard) = p.out.device_ptr_mut(stream);
        guards.extend([w_guard, x_guard, out_guard]);
        ensure!(
            (w | x).is_multiple_of(16),
            "product {i}: weight and input must be 16-byte aligned"
        );
        batch.seg[i] = Segment {
            w,
            x,
            out,
            rows: i32::try_from(n).context("too many rows")?,
            block_end: i32::try_from(blocks).context("too many rows")?,
        };
    }
    let config = LaunchConfig {
        grid_dim: (u32::try_from(blocks)?, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: u32::try_from(x_bytes)?,
    };
    // SAFETY: `batch` has the kernel's `Batch` layout. The checks above size each weight
    // as [rows, k], each input as [k] and each output as [rows]; the kernel reads only
    // rows below `rows` and columns below k, and before `pdl_wait` only weights. The views stay
    // borrowed until the launch is enqueued, and the stream orders the kernel before any
    // later use of the buffers.
    unsafe {
        launch_by_value(
            stream,
            kernels.get(shape),
            config,
            &batch,
            start == Start::Early,
        )
    }?;
    drop(guards);
    Ok(())
}

/// Launches `function`, whose only parameter is `batch` passed by value, with
/// programmatic dependent launch when `pdl` is set, so it may start before the previous
/// kernel on `stream` ends.
///
/// # Safety
///
/// `batch` must match the kernel's only parameter, every pointer in it must stay valid
/// until the kernel finishes, and with `pdl` the kernel must call `pdl_wait()` before it
/// reads anything an earlier kernel writes.
pub(crate) unsafe fn launch_by_value<B>(
    stream: &CudaStream,
    function: &CudaFunction,
    cfg: LaunchConfig,
    batch: &B,
    pdl: bool,
) -> anyhow::Result<()> {
    // SAFETY: zero is a valid bit pattern for the attribute value union.
    let mut value: sys::CUlaunchAttributeValue = unsafe { std::mem::zeroed() };
    value.programmaticStreamSerializationAllowed = i32::from(pdl);
    let mut attr = sys::CUlaunchAttribute {
        id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
        pad: [0; 4],
        value,
    };
    let config = sys::CUlaunchConfig {
        gridDimX: cfg.grid_dim.0,
        gridDimY: cfg.grid_dim.1,
        gridDimZ: cfg.grid_dim.2,
        blockDimX: cfg.block_dim.0,
        blockDimY: cfg.block_dim.1,
        blockDimZ: cfg.block_dim.2,
        sharedMemBytes: cfg.shared_mem_bytes,
        hStream: stream.cu_stream(),
        attrs: &raw mut attr,
        // Ada has no programmatic dependent launch.
        numAttrs: u32::from(!crate::gpu::is_sm89_mode()),
    };
    let mut params = [ptr::from_ref(batch).cast_mut().cast::<c_void>()];
    stream.context().bind_to_thread()?;
    // SAFETY: `params` points at `batch`, which outlives the call that copies it; the
    // caller vouches for its contents and for the kernel.
    unsafe {
        sys::cuLaunchKernelEx(
            &raw const config,
            function.cu_function(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    }
    .result()?;
    Ok(())
}

/// Whether a one-row GEMM batch can run as GEMVs, which stage the input in shared memory.
fn fits_gemv<T>(products: &[Gemm<'_, T>]) -> bool {
    products
        .first()
        .is_some_and(|p| p.x.len() * size_of::<T>() <= MAX_X_BYTES)
}

/// The products of a one-row GEMM batch as GEMV products.
fn as_gemv<'b, T>(products: &'b mut [Gemm<'_, T>]) -> Vec<Gemv<'b, T>> {
    products
        .iter_mut()
        .map(|p| Gemv {
            weight: p.weight.slice(..),
            x: p.x.slice(..),
            out: p.out.slice_mut(..),
        })
        .collect()
}

fn launch_gemm<T: DeviceRepr>(
    kernels: &GemmKernels,
    stream: &CudaStream,
    products: &mut [Gemm<'_, T>],
    m: usize,
) -> anyhow::Result<()> {
    ensure!(
        (1..=MAX_PRODUCTS).contains(&products.len()),
        "{} products, expected 1 to {MAX_PRODUCTS}",
        products.len()
    );
    ensure!(m > 0, "m is 0");
    ensure!(
        products[0].x.len().is_multiple_of(m),
        "input 0 has {} elements, not a multiple of m = {m}",
        products[0].x.len()
    );
    let k = products[0].x.len() / m;
    ensure!(
        k > 0 && k.is_multiple_of(K_ALIGN),
        "k is {k}, not a positive multiple of {K_ALIGN}"
    );
    let ns: Vec<usize> = products.iter().map(|p| p.out.len() / m).collect();
    let kernel = kernels.get(m, &ns);
    let tile = &kernel.tile;
    let tiles_m = m.div_ceil(tile.bm);

    let mut batch = GemmBatch {
        count: i32::try_from(products.len())?,
        m: i32::try_from(m).context("m is too large")?,
        k: i32::try_from(k)?,
        ..GemmBatch::default()
    };
    let mut tiles = 0usize;
    // The guards order other streams after this launch; the runner uses one stream.
    let mut guards = Vec::with_capacity(3 * products.len());
    for (i, p) in products.iter_mut().enumerate() {
        ensure!(
            p.x.len() == m * k,
            "product {i}: input has {} elements, expected {m} x {k}",
            p.x.len()
        );
        ensure!(
            p.out.len().is_multiple_of(m) && !p.out.is_empty(),
            "product {i}: output has {} elements, not a positive multiple of m = {m}",
            p.out.len()
        );
        let n = p.out.len() / m;
        ensure!(
            p.weight.len() == n * k,
            "product {i}: weight has {} elements, expected {n} x {k}",
            p.weight.len()
        );
        tiles += tiles_m * n.div_ceil(tile.bn);
        let (w_ptr, w_guard) = p.weight.device_ptr(stream);
        let (x_ptr, x_guard) = p.x.device_ptr(stream);
        let (out, out_guard) = p.out.device_ptr_mut(stream);
        guards.extend([w_guard, x_guard, out_guard]);
        ensure!(
            (w_ptr | x_ptr | out).is_multiple_of(16),
            "product {i}: weight, input and output must be 16-byte aligned"
        );
        batch.p[i] = GemmProduct {
            w: w_ptr,
            x: x_ptr,
            out,
            n: i32::try_from(n).context("too many output columns")?,
            tile_end: i32::try_from(tiles).context("too many tiles")?,
        };
    }
    // Too few tiles to fill the GPU: split each tile's k steps over a cluster of blocks.
    let k_steps = k.div_ceil(tile.bk);
    let splits = (kernel.slots / tiles).clamp(1, MAX_SPLITS.min(k_steps));
    batch.splits = i32::try_from(splits)?;
    // SAFETY: the checks above size each weight as [n, k], each input as [m, k] and each
    // output as [m, n]; the kernel reads only rows below m and n and columns below k, and
    // writes only rows below m and columns below n. The views stay borrowed until the
    // launch is enqueued, and the stream orders the kernel before any later use of the
    // buffers.
    unsafe { launch_clusters(stream, kernel, &batch, size_of::<T>(), [tiles, splits])? };
    drop(guards);
    Ok(())
}

/// Launches `kernel` over `tiles` clusters of `splits` blocks, with inputs of `x_bytes`
/// bytes per element.
///
/// # Safety
///
/// Every pointer in `batch` must be valid for the rows and columns the kernel touches
/// until it finishes.
unsafe fn launch_clusters(
    stream: &CudaStream,
    kernel: &GemmKernel,
    batch: &GemmBatch,
    x_bytes: usize,
    [tiles, splits]: [usize; 2],
) -> anyhow::Result<()> {
    // SAFETY: zero is a valid bit pattern for the attribute value union.
    let mut value: sys::CUlaunchAttributeValue = unsafe { std::mem::zeroed() };
    value.clusterDim.x = u32::try_from(splits)?;
    value.clusterDim.y = 1;
    value.clusterDim.z = 1;
    let mut cluster = sys::CUlaunchAttribute {
        id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
        pad: [0; 4],
        value,
    };
    let config = sys::CUlaunchConfig {
        gridDimX: u32::try_from(tiles * splits)?,
        gridDimY: 1,
        gridDimZ: 1,
        blockDimX: u32::try_from(kernel.tile.threads())?,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: u32::try_from(kernel.tile.smem_bytes(x_bytes))?,
        hStream: stream.cu_stream(),
        attrs: &raw mut cluster,
        // The sm_89 kernels run the same grid as plain blocks.
        numAttrs: u32::from(!crate::gpu::is_sm89_mode()),
    };
    let mut params = [ptr::from_ref(batch).cast_mut().cast::<c_void>()];
    stream.context().bind_to_thread()?;
    // SAFETY: `batch` has the kernel's `gemm::Batch` layout and is its only parameter; it
    // outlives the call, which copies it. The grid is a whole number of clusters, and the
    // caller vouches for the pointers.
    unsafe {
        sys::cuLaunchKernelEx(
            &raw const config,
            kernel.function.cu_function(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    }
    .result()?;
    Ok(())
}

#[cfg(test)]
mod int8_tests {
    use cudarc::driver::{DevicePtr as _, DevicePtrMut as _};
    use half::bf16;

    use super::{Linear, Start};
    use crate::Gpu;

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn quant_row_cpu(row: &[bf16]) -> (Vec<i8>, f32) {
        let amax = row.iter().fold(0.0f32, |a, v| a.max(v.to_f32().abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let q = row
            .iter()
            .map(|v| (v.to_f32() * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
            .collect();
        (q, scale)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end exact CPU parity across all INT8 kernels"
    )]
    fn int8_kernels_exact_parity() -> anyhow::Result<()> {
        let gpu = Gpu::new(0)?;
        let linear = Linear::load(gpu.context())?;
        let stream = gpu.stream();
        let mut rng = 0x51A0_2026u32;

        // 1. int8_quantize_rows (w1 and w4)
        for &(rows, k) in &[(5usize, 256usize), (7, 2048), (3, 4096), (3, 8192)] {
            let x_h: Vec<bf16> = (0..rows * k)
                .map(|_| {
                    let r = lcg(&mut rng).cast_signed() >> 8;
                    bf16::from_f32((r as f32 / 8_388_608.0) * 2.0)
                })
                .collect();
            let x_d = stream.clone_htod(&x_h)?;
            let mut q_d = stream.alloc_zeros::<i8>(rows * k)?;
            let mut s_d = stream.alloc_zeros::<f32>(rows)?;
            linear.int8_quantize_rows(stream, &x_d, &mut q_d, &mut s_d, rows, k)?;
            let q_got = stream.clone_dtoh(&q_d)?;
            let s_got = stream.clone_dtoh(&s_d)?;
            for r in 0..rows {
                let (q_ref, s_ref) = quant_row_cpu(&x_h[r * k..(r + 1) * k]);
                assert_eq!(
                    s_got[r].to_bits(),
                    s_ref.to_bits(),
                    "scale mismatch {rows}x{k}"
                );
                assert_eq!(
                    &q_got[r * k..(r + 1) * k],
                    &q_ref[..],
                    "q mismatch {rows}x{k}"
                );
            }
        }

        // 2. int8_gemm_tc across 64x64, 64x128, 128x128 (including non-multiples)
        for &(m, n, k) in &[
            (25usize, 256usize, 256usize),
            (25, 1030, 512),
            (193, 2050, 256),
            (128, 4096, 128),
        ] {
            let x_quant_h: Vec<i8> = (0..m * k)
                .map(|_| ((lcg(&mut rng) >> 24) % 255) as i8 - 127)
                .collect();
            let x_scale_h: Vec<f32> = (0..m)
                .map(|_| 0.005 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
                .collect();
            let w_quant_h: Vec<i8> = (0..n * k)
                .map(|_| ((lcg(&mut rng) >> 24) % 255) as i8 - 127)
                .collect();
            let w_scale_h: Vec<f32> = (0..n)
                .map(|_| 0.005 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
                .collect();
            let x_quant_d = stream.clone_htod(&x_quant_h)?;
            let x_scale_d = stream.clone_htod(&x_scale_h)?;
            let w_quant_d = stream.clone_htod(&w_quant_h)?;
            let w_scale_d = stream.clone_htod(&w_scale_h)?;
            let mut out_d = stream.alloc_zeros::<bf16>(m * n)?;
            linear.int8_gemm_tc(
                stream, &x_quant_d, &x_scale_d, &w_quant_d, &w_scale_d, &mut out_d, m, n, k,
            )?;
            let got = stream.clone_dtoh(&out_d)?;
            for row in [0usize, 1, m / 2, m - 1] {
                for col in (0..n).step_by((n / 37).max(1)) {
                    let mut sum = 0i32;
                    for kk in 0..k {
                        sum +=
                            i32::from(x_quant_h[row * k + kk]) * i32::from(w_quant_h[col * k + kk]);
                    }
                    let want = bf16::from_f32((sum as f32) * (x_scale_h[row] * w_scale_h[col]));
                    assert_eq!(
                        got[row * n + col].to_bits(),
                        want.to_bits(),
                        "gemm_tc mismatch at ({row},{col}) for {m}x{n}x{k}"
                    );
                }
            }
        }

        // 3. int8_gemv_1row across all 6 dispatch geometries (l16_r2, l32_w4, s8, s2, wide8, wide32)
        for &(n, k) in &[
            (270usize, 256usize),
            (130, 512),
            (260, 8192),
            (1024, 2048),
            (2048, 4096),
            (4128, 2048),
        ] {
            let x_h: Vec<bf16> = (0..k)
                .map(|_| bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32) / 8_388_608.0))
                .collect();
            let (x_quant_ref, x_scale_ref) = quant_row_cpu(&x_h);
            let w_quant_h: Vec<i8> = (0..n * k)
                .map(|_| ((lcg(&mut rng) >> 24) % 255) as i8 - 127)
                .collect();
            let w_scale_h: Vec<f32> = (0..n)
                .map(|_| 0.005 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
                .collect();
            let x_d = stream.clone_htod(&x_h)?;
            let w_quant_d = stream.clone_htod(&w_quant_h)?;
            let w_scale_d = stream.clone_htod(&w_scale_h)?;
            let mut out_d = stream.alloc_zeros::<bf16>(n)?;
            let seg = [(
                w_quant_d.device_ptr(stream).0,
                w_scale_d.device_ptr(stream).0,
                out_d.device_ptr_mut(stream).0,
                n,
            )];
            // SAFETY: test buffers match `[n, k]` weight and `[k]` input.
            unsafe {
                linear.int8_gemv_1row(stream, &seg, x_d.device_ptr(stream).0, k, Start::Serial)?;
            }
            let got = stream.clone_dtoh(&out_d)?;
            for col in (0..n).step_by((n / 31).max(1)) {
                let mut sum = 0i32;
                for kk in 0..k {
                    sum += i32::from(x_quant_ref[kk]) * i32::from(w_quant_h[col * k + kk]);
                }
                let want = bf16::from_f32((sum as f32) * (x_scale_ref * w_scale_h[col]));
                assert_eq!(
                    got[col].to_bits(),
                    want.to_bits(),
                    "gemv_1row mismatch at row {col} for {n}x{k}"
                );
            }
        }

        // 4. int8_lm_head_argmax_1row (K=2048)
        let vocab = 10_005usize;
        let k = 2048usize;
        let x_h: Vec<bf16> = (0..k)
            .map(|_| bf16::from_f32(((lcg(&mut rng).cast_signed() >> 8) as f32) / 8_388_608.0))
            .collect();
        let (x_quant_ref, x_scale_ref) = quant_row_cpu(&x_h);
        let w_quant_h: Vec<i8> = (0..vocab * k)
            .map(|_| ((lcg(&mut rng) >> 24) % 255) as i8 - 127)
            .collect();
        let w_scale_h: Vec<f32> = (0..vocab)
            .map(|_| 0.005 + 0.01 * ((lcg(&mut rng) & 1023) as f32 / 1024.0))
            .collect();
        let x_d = stream.clone_htod(&x_h)?;
        let w_quant_d = stream.clone_htod(&w_quant_h)?;
        let w_scale_d = stream.clone_htod(&w_scale_h)?;
        let mut pvals = stream.alloc_zeros::<f32>(2048)?;
        let mut pidxs = stream.alloc_zeros::<i32>(2048)?;
        let tiles = linear.int8_lm_head_argmax_1row(
            stream,
            &w_quant_d,
            &w_scale_d,
            &x_d,
            &mut pvals,
            &mut pidxs,
            vocab,
            Start::Serial,
        )?;
        let pv = stream.clone_dtoh(&pvals)?;
        let pi = stream.clone_dtoh(&pidxs)?;
        let (mut gpu_best_v, mut gpu_best_i) = (f32::NEG_INFINITY, i32::MAX);
        for t in 0..tiles {
            if pv[t] > gpu_best_v || (pv[t].to_bits() == gpu_best_v.to_bits() && pi[t] < gpu_best_i)
            {
                gpu_best_v = pv[t];
                gpu_best_i = pi[t];
            }
        }
        let (mut cpu_best_v, mut cpu_best_i) = (f32::NEG_INFINITY, i32::MAX);
        for row in 0..vocab {
            let mut sum = 0i32;
            for kk in 0..k {
                sum += i32::from(x_quant_ref[kk]) * i32::from(w_quant_h[row * k + kk]);
            }
            let val = (sum as f32) * (x_scale_ref * w_scale_h[row]);
            let ri = i32::try_from(row)?;
            if val > cpu_best_v || (val.to_bits() == cpu_best_v.to_bits() && ri < cpu_best_i) {
                cpu_best_v = val;
                cpu_best_i = ri;
            }
        }
        assert_eq!(gpu_best_i, cpu_best_i, "lm_head argmax idx mismatch");
        assert_eq!(
            gpu_best_v.to_bits(),
            cpu_best_v.to_bits(),
            "lm_head argmax val mismatch"
        );
        Ok(())
    }
}
