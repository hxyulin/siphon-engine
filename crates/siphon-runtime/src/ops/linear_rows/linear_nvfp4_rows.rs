//! CUDA launch parameters and entry points for `linear_nvfp4_rows.cu`.

use std::sync::Arc;

use cudarc::driver::CudaContext;

use crate::gpu::{Cubins, cubin};

use super::{Entry, MAX_PRODUCTS, RowsBatch, TILE_ROWS, ValidatedSegment, WeightKind};

/// Shared memory per warp for NVFP4: `kSlots` slots of 16 rows x (128 value + 16 scale bytes).
const NVFP4_WARP_SMEM: usize = 3 * TILE_ROWS * (128 + 16);
/// Elements of `k` one NVFP4 stage reads, `kKPerStage` in `linear_nvfp4_rows.cu`.
pub(super) const NVFP4_STAGE_K: usize = 256;
pub(super) fn target_warps_nvfp4() -> usize {
    if crate::gpu::is_sm89_mode() {
        512
    } else {
        1024
    }
}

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
pub(super) struct Nvfp4Batch {
    seg: [Nvfp4Segment; MAX_PRODUCTS],
    count: i32,
    m: i32,
    pdl: i32,
}

impl RowsBatch for Nvfp4Batch {
    fn set_header(&mut self, count: i32, m: i32, pdl: i32) {
        self.count = count;
        self.m = m;
        self.pdl = pdl;
    }

    fn set_segment(&mut self, idx: usize, seg: ValidatedSegment) {
        self.seg[idx] = Nvfp4Segment {
            w: seg.w,
            scale: seg.scale,
            outer: seg.outer,
            x: seg.x,
            out: seg.out,
            n: seg.n,
            tile_end: seg.tile_end,
            pair_end: seg.pair_end,
            _pad: 0,
        };
    }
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
            ctx,
            cubins,
            &nvfp4_module,
            WeightKind::Nvfp4,
            k,
            NVFP4_WARP_SMEM,
            name,
        )?);
    }
    Entry::load(
        ctx,
        cubins,
        &nvfp4_module,
        WeightKind::Nvfp4,
        2304,
        NVFP4_WARP_SMEM,
        "rows_nvfp4_k2304_argmax",
    )
}
