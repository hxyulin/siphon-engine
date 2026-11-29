//! CUDA launch parameters and entry points for `linear_nvfp4_rows.cu`.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaContext, CudaStream, DevicePtr as _, DevicePtrMut as _, LaunchConfig};

use crate::gpu::{Cubins, cubin};

use super::{
    Entry, MAX_PRODUCTS, MAX_WARPS, RowsProduct, Start, TILE_ROWS, WeightKind, launch_by_value,
    resolve_weight,
};

/// Shared memory per warp for NVFP4: `kSlots` slots of 16 rows x (128 value + 16 scale bytes).
const NVFP4_WARP_SMEM: usize = 3 * TILE_ROWS * (128 + 16);
/// Elements of `k` one NVFP4 stage reads, `kKPerStage` in `linear_nvfp4_rows.cu`.
pub(super) const NVFP4_STAGE_K: usize = 256;
pub(super) const TARGET_WARPS_NVFP4: usize = if cfg!(sm89) { 512 } else { 1024 };

/// Kernel parameter: one segment per NVFP4 product, as `Segment` in `linear_nvfp4_rows.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Nvfp4Segment {
    w: u64,
    scale: u64,
    outer: u64,
    x: u64,
    out: u64,
    n: i32,
    tile_end: i32,
    pair_end: i32,
    _pad: i32,
}

/// Kernel parameter, as `Batch` in `linear_nvfp4_rows.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Nvfp4Batch {
    seg: [Nvfp4Segment; MAX_PRODUCTS],
    count: i32,
    m: i32,
    pdl: i32,
}

pub(super) fn load(
    ctx: &Arc<CudaContext>,
    cubins: &Cubins<'_>,
    entries: &mut Vec<Entry>,
) -> anyhow::Result<Entry> {
    let nvfp4_module = cubins.load(ctx, "linear_nvfp4_rows", cubin!("linear_nvfp4_rows"))?;
    for (k, name) in [
        (2304, "rows_nvfp4_k2304"),
        (3072, "rows_nvfp4_k3072"),
        (4096, "rows_nvfp4_k4096"),
        (4608, "rows_nvfp4_k4608"),
        (6912, "rows_nvfp4_k6912"),
        (9216, "rows_nvfp4_k9216"),
    ] {
        entries.push(Entry::load(
            &nvfp4_module,
            WeightKind::Nvfp4,
            k,
            NVFP4_WARP_SMEM,
            name,
        )?);
    }
    Entry::load(
        &nvfp4_module,
        WeightKind::Nvfp4,
        2304,
        NVFP4_WARP_SMEM,
        "rows_nvfp4_k2304_argmax",
    )
}

pub(super) fn run(
    stream: &CudaStream,
    entry: &Entry,
    products: &mut [RowsProduct<'_>],
    m: usize,
    width: usize,
    start: Start,
) -> anyhow::Result<()> {
    let mut batch = Nvfp4Batch {
        count: i32::try_from(products.len())?,
        m: i32::try_from(m)?,
        pdl: i32::from(start == Start::Early),
        ..Nvfp4Batch::default()
    };
    let mut tiles = 0usize;
    let mut pairs = 0usize;
    for (i, p) in products.iter_mut().enumerate() {
        ensure!(
            p.weight.kind() == WeightKind::Nvfp4,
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
        ensure!(
            (w | scale | x).is_multiple_of(16),
            "product {i}: weight, scales and input must be 16-byte aligned"
        );
        tiles += out_rows.div_ceil(TILE_ROWS);
        pairs += out_rows.div_ceil(TILE_ROWS).div_ceil(2);
        batch.seg[i] = Nvfp4Segment {
            w,
            scale,
            outer,
            x,
            out,
            n: i32::try_from(out_rows).context("too many output rows")?,
            tile_end: i32::try_from(tiles).context("too many tiles")?,
            pair_end: i32::try_from(pairs).context("too many tiles")?,
            _pad: 0,
        };
    }
    let stages = width / NVFP4_STAGE_K;
    let splits = TARGET_WARPS_NVFP4
        .div_ceil(tiles)
        .clamp(1, MAX_WARPS.min(stages));
    let (function, (grid_x, grid_y), per_warp) = entry.shape(m, splits, tiles, pairs);
    let config = LaunchConfig {
        grid_dim: (u32::try_from(grid_x)?, u32::try_from(grid_y)?, 1),
        block_dim: (u32::try_from(32 * splits)?, 1, 1),
        shared_mem_bytes: u32::try_from(splits * per_warp)?,
    };
    // SAFETY: `batch` has `linear_nvfp4_rows.cu`'s `Batch` layout, buffers are validated
    // above, and before `pdl_wait` only read-only weight values and block scales are read.
    unsafe { launch_by_value(stream, function, config, &batch, start == Start::Early) }
}
