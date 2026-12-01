//! The expert MLP of 1 to 256 rows (`src/ops/experts_rows/experts_rows.cu`).
//!
//! [`ExpertsRows::expert_mlp_rows`] runs, for every (row, slot) pair, the routed expert's
//! `w13`, the softcapped SwiGLU and `w2`, as [`crate::ops::experts::Experts::expert_mlp`]
//! does for one row. Up to 32 rows it groups the pairs in shared memory in one kernel;
//! above 32 rows a 1-block pre-group kernel writes the grouped pairs into the tail of
//! `sync` and the resident MLP kernel reads them from L2. Each distinct expert's weights
//! stream from DRAM once for all its rows. Nothing depends on the host knowing the
//! routing, so the call can be captured in a CUDA graph.
//!
//! Each pair's results are the same, bit for bit, for every row count and whatever the
//! other rows route to. They differ from `expert_mlp`'s by F32 summation order.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    sys::{CUdevice_attribute, CUfunction_attribute},
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, KernelArgs, cubin},
    ops::{
        experts::{ExpertWeights, SplitExpertWeights, push_split_weight_args, push_weight_args},
        set_max_dynamic_smem,
    },
};

/// Most rows one call takes.
pub const MAX_ROWS: usize = 512;
/// Most rows the 8-pair single-group inline kernel takes (`kSingleMaxRows` in the kernel).
const INLINE_MAX_ROWS: usize = 8;
/// `u32` words of `ExpertRowsMeta`'s fixed header (`offsetof(ExpertRowsMeta, pair_list) / 4`).
const META_HEADER_U32: usize = 2056 / 4;
/// Pairs per chunk for the BF16 wide path (`m = 9..=32`) and `wide64` path (`m > 32`).
const WIDE_BF16_CHUNK_CAP: i32 = 32;
const WIDE64_BF16_CHUNK_CAP: i32 = 64;
/// Experts each row routes to.
const SLOTS: usize = 8;
/// Routed experts.
const EXPERTS: usize = 128;
/// `w13` is `[experts, 2 * K2, K13]` and `w2` `[experts, N2, K2]`.
const K13: usize = 2304;
const K2: usize = 1152;
const N2: usize = 2304;
/// Warps per block, `kWarps` in the kernel.
const WARPS: usize = 4;
/// Ring slots per warp of the two kernels of each format: the deeper 4-slot ring for up to
/// [`DEEP_RING_ROWS`] rows (where 2 blocks/SM avoids `w2` sync-wait spinning when few experts are
/// active), and the 3-slot ring for `m >= 4` (3 blocks/SM on `sm_89`, 4 blocks/SM on `sm_120a`).
const RINGS: [usize; 2] = [3, 4];
const DEEP_RING_ROWS: usize = 3;
/// Dynamic shared memory per block for `nvfp4` (8-bit scales) and `mxfp8`: `kWarps` warps of
/// `ring` slots with per-slot scales (`16 * (128 + 16) B`) loaded via `cp.async.ca.L2::evict_first`,
/// avoiding unpipelined per-stage `ld.global` stalls and L2 cache eviction (`27,648 B` at `ring = 3`,
/// fitting 3 blocks/SM in 100 KiB SMEM on both `sm_89` and `sm_120a`).
const fn smem(ring: usize) -> usize {
    WARPS * ring * 16 * (128 + 16)
}
/// Dynamic shared memory per block for 4-bit offset scales (`nvfp4_s4`): each warp adds a
/// contiguous `16 * 72 B` tile-scale buffer loaded once in stage 0 via coalesced
/// `cp.async.cg.L2::evict_first` (`29,184 B` at `ring = 3`, fitting 3 blocks/SM in 100 KiB SMEM).
const fn smem_s4(ring: usize) -> usize {
    WARPS * (ring * 16 * 128 + 16 * 72)
}
/// Dynamic shared memory per block for MXFP6 (lo4 128 B + hi2 64 B + scales 16 B per row).
const fn smem_mxfp6(ring: usize) -> usize {
    WARPS * ring * 16 * (128 + 64 + 16)
}
/// Dynamic shared memory per block by format index (`0 = nvfp4`, `1 = mxfp8`, `2 = nvfp4_s4`,
/// `3 = mxfp6`) and ring depth.
const fn smem_for(format: usize, ring: usize) -> usize {
    match format {
        2 => smem_s4(ring),
        3 => smem_mxfp6(ring),
        _ => smem(ring),
    }
}

/// CUDA entry points for multi-row mixture-of-experts blocks.
#[derive(Debug)]
pub struct ExpertsRows {
    /// By ring ([`RINGS`]), then format (`0 = nvfp4`, `1 = mxfp8`, `2 = nvfp4_s4`, for `m <= 8`).
    kernels: [[CudaFunction; 3]; 2],
    /// Blocks of each single-group kernel that fit on the GPU at once.
    blocks: [[usize; 3]; 2],
    /// 1-block grouping kernel for `m > 8`.
    group: CudaFunction,
    /// Resident wide MLP kernels (`m = 9..=32`, 32 pairs/chunk).
    wide_kernels: [CudaFunction; 3],
    /// Blocks of each wide kernel that fit on the GPU at once.
    wide_blocks: [usize; 3],
    /// Resident wide64 MLP kernels (`m > 32`, 64 pairs/chunk, `0 = nvfp4`, `1 = mxfp8`, `2 = nvfp4_s4`).
    wide64_kernels: [CudaFunction; 3],
    /// Blocks of each wide64 kernel that fit on the GPU at once.
    wide64_blocks: [usize; 3],
    /// MXFP6 E2M3 single-group (`m <= 8`) and wide (`> 8`) kernels.
    mxfp6_kernel: CudaFunction,
    mxfp6_blocks: usize,
    mxfp6_wide: CudaFunction,
    mxfp6_wide_blocks: usize,
    /// Split/offloaded single-group (`m <= 8`) and wide (`m > 8`) kernels using `ld.global`
    /// for host-mapped experts (`0 = nvfp4`, `1 = mxfp8`, `2 = nvfp4_s4`, `3 = mxfp6`).
    split_kernels: [CudaFunction; 4],
    split_blocks: [usize; 4],
    wide_split_kernels: [CudaFunction; 4],
    wide_split_blocks: [usize; 4],
    /// Multiprocessor count for capping PCIe-bound offload grid sizes.
    sms: usize,
}

impl ExpertsRows {
    /// Minimum `sync` length in `u32` words for calls of up to `max_rows` rows.
    #[must_use]
    pub const fn sync_len(max_rows: usize) -> usize {
        let pairs = max_rows * SLOTS;
        let groups = if pairs < EXPERTS { pairs } else { EXPERTS } + max_rows;
        if max_rows <= INLINE_MAX_ROWS {
            1 + groups
        } else {
            let counters = (2 + groups).next_multiple_of(2);
            counters + META_HEADER_U32 + pairs.div_ceil(2)
        }
    }

    /// Loads the fused multi-row expert kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if a CUDA module or kernel cannot load or its launch attributes
    /// cannot be queried or set.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "loads all format variants and split/wide kernel tables"
    )]
    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "experts_rows", cubin!("experts_rows"))?;
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let load = |name: &str, smem: usize| -> anyhow::Result<(CudaFunction, usize)> {
            let function = module.load_function(name)?;
            set_max_dynamic_smem(&function, smem)?;
            if smem > 20_480 {
                // On 100 KiB SMEM/SM GPUs (sm_89 and sm_120a, 64 KiB default carveout), prefer
                // 100% SMEM carveout so 27-29 KiB/CTA kernels run 3 CTAs/SM without carveout
                // throttling.
                function.set_attribute(
                    CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )?;
            }
            let per_sm = function.occupancy_max_active_blocks_per_multiprocessor(
                u32::try_from(WARPS * 32)?,
                smem,
                None,
            )?;
            let per_sm = usize::try_from(per_sm)?;
            ensure!(per_sm > 0, "{name} does not fit on an SM");
            Ok((function, per_sm * sms))
        };
        let load_ring = |ring: usize| -> anyhow::Result<([CudaFunction; 3], [usize; 3])> {
            let (nvfp4, nvfp4_blocks) = load(&format!("expert_mlp_rows_nvfp4_{ring}"), smem(ring))?;
            let (mxfp8, mxfp8_blocks) = load(&format!("expert_mlp_rows_mxfp8_{ring}"), smem(ring))?;
            let (nvfp4_s4, nvfp4_s4_blocks) =
                load(&format!("expert_mlp_rows_nvfp4_s4_{ring}"), smem_s4(ring))?;
            Ok((
                [nvfp4, mxfp8, nvfp4_s4],
                [nvfp4_blocks, mxfp8_blocks, nvfp4_s4_blocks],
            ))
        };
        let (shallow, shallow_blocks) = load_ring(RINGS[0])?;
        let (deep, deep_blocks) = load_ring(RINGS[1])?;
        let group = module.load_function("expert_group_rows")?;
        let (wide_nvfp4, wide_nvfp4_blocks) = load("expert_mlp_rows_wide_nvfp4_3", smem(RINGS[0]))?;
        let (wide_mxfp8, wide_mxfp8_blocks) = load("expert_mlp_rows_wide_mxfp8_3", smem(RINGS[0]))?;
        let (wide64_nvfp4, wide64_nvfp4_blocks) =
            load("expert_mlp_rows_wide64_nvfp4_3", smem(RINGS[0]))?;
        let (wide64_mxfp8, wide64_mxfp8_blocks) =
            load("expert_mlp_rows_wide64_mxfp8_3", smem(RINGS[0]))?;
        let (wide64_nvfp4_s4, wide64_nvfp4_s4_blocks) =
            load("expert_mlp_rows_wide64_nvfp4_s4_3", smem_s4(RINGS[0]))?;
        let (wide_nvfp4_s4, wide_nvfp4_s4_blocks) =
            load("expert_mlp_rows_wide_nvfp4_s4_3", smem_s4(RINGS[0]))?;
        let (mxfp6_kernel, mxfp6_blocks) = load("expert_mlp_rows_mxfp6_3", smem_mxfp6(RINGS[0]))?;
        let (mxfp6_wide, mxfp6_wide_blocks) =
            load("expert_mlp_rows_wide_mxfp6_3", smem_mxfp6(RINGS[0]))?;
        let (split_nvfp4, split_nvfp4_blocks) =
            load("expert_mlp_rows_split_nvfp4", smem(RINGS[0]))?;
        let (split_mxfp8, split_mxfp8_blocks) =
            load("expert_mlp_rows_split_mxfp8", smem(RINGS[0]))?;
        let (split_nvfp4_s4, split_nvfp4_s4_blocks) =
            load("expert_mlp_rows_split_nvfp4_s4", smem_s4(RINGS[0]))?;
        let (split_mxfp6, split_mxfp6_blocks) =
            load("expert_mlp_rows_split_mxfp6", smem_mxfp6(RINGS[0]))?;
        let (wide_split_nvfp4, wide_split_nvfp4_blocks) =
            load("expert_mlp_rows_wide_split_nvfp4", smem(RINGS[0]))?;
        let (wide_split_mxfp8, wide_split_mxfp8_blocks) =
            load("expert_mlp_rows_wide_split_mxfp8", smem(RINGS[0]))?;
        let (wide_split_nvfp4_s4, wide_split_nvfp4_s4_blocks) =
            load("expert_mlp_rows_wide_split_nvfp4_s4", smem_s4(RINGS[0]))?;
        let (wide_split_mxfp6, wide_split_mxfp6_blocks) =
            load("expert_mlp_rows_wide_split_mxfp6", smem_mxfp6(RINGS[0]))?;
        Ok(Self {
            kernels: [shallow, deep],
            blocks: [shallow_blocks, deep_blocks],
            group,
            wide_kernels: [wide_nvfp4, wide_mxfp8, wide_nvfp4_s4],
            wide_blocks: [wide_nvfp4_blocks, wide_mxfp8_blocks, wide_nvfp4_s4_blocks],
            wide64_kernels: [wide64_nvfp4, wide64_mxfp8, wide64_nvfp4_s4],
            wide64_blocks: [
                wide64_nvfp4_blocks,
                wide64_mxfp8_blocks,
                wide64_nvfp4_s4_blocks,
            ],
            mxfp6_kernel,
            mxfp6_blocks,
            mxfp6_wide,
            mxfp6_wide_blocks,
            split_kernels: [split_nvfp4, split_mxfp8, split_nvfp4_s4, split_mxfp6],
            split_blocks: [
                split_nvfp4_blocks,
                split_mxfp8_blocks,
                split_nvfp4_s4_blocks,
                split_mxfp6_blocks,
            ],
            wide_split_kernels: [
                wide_split_nvfp4,
                wide_split_mxfp8,
                wide_split_nvfp4_s4,
                wide_split_mxfp6,
            ],
            wide_split_blocks: [
                wide_split_nvfp4_blocks,
                wide_split_mxfp8_blocks,
                wide_split_nvfp4_s4_blocks,
                wide_split_mxfp6_blocks,
            ],
            sms,
        })
    }

    /// The expert MLP of `m` rows, 1 to [`MAX_ROWS`]: for row `r` and slot `s`, with
    /// `e = indices[r][s]`, `act[8 r + s] = softcapped_swiglu(x[r] @ w13[e]^T)` and
    /// `out[8 r + s] = act[8 r + s] @ w2[e]^T`.
    ///
    /// - `x`: BF16 `[m, 2304]`; `indices`: `[m, 8]` expert ids, in range and distinct within
    ///   each row, as the router writes them;
    /// - `w13`, `w2`: one layer's projections, both NVFP4 or both MXFP8, with `w13` of
    ///   `2304` interleaved gate and up rows of input width 2304 and `w2` of 2304 rows of
    ///   input width 1152;
    /// - `act`: BF16 `[m * 8, 1152]` and `out`: BF16 `[m * 8, 2304]`, written;
    /// - `sync`: at least `1 + 9 m` zeros, which the kernel leaves zero.
    ///
    /// Launches with programmatic dependent launch; the kernel reads nothing before the
    /// previous kernel ends.
    #[expect(
        clippy::too_many_arguments,
        reason = "the MLP's inputs, validation, and inline/wide launch"
    )]
    pub fn expert_mlp_rows(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        indices: &impl DeviceIn<i32>,
        w13: &ExpertWeights<'_>,
        w2: &ExpertWeights<'_>,
        act: &mut impl DeviceOut<bf16>,
        out: &mut impl DeviceOut<bf16>,
        sync: &mut impl DeviceOut<u32>,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let (x, indices, mut act, mut out, mut sync) = (
            x.view(),
            indices.view(),
            act.view_mut(),
            out.view_mut(),
            sync.view_mut(),
        );
        let (m, groups) =
            validate_rows_buffers(indices.len(), x.len(), act.len(), out.len(), sync.len())?;
        ensure!(
            w13.k == K13 && w13.n == 2 * K2 && w2.k == K2 && w2.n == N2,
            "w13 must be {} x {K13} and w2 {N2} x {K2}, not {} x {} and {} x {}",
            2 * K2,
            w13.n,
            w13.k,
            w2.n,
            w2.k
        );
        let format = w13.format.index();
        ensure!(
            format == w2.format.index(),
            "w13 and w2 must share a format"
        );
        let s13 = w13.check(x.len(), indices.len(), 2 * act.len())?;
        let s2 = w2.check(act.len(), indices.len(), out.len())?;
        ensure!(
            s13.experts == s2.experts,
            "w13 has {} experts and w2 {}",
            s13.experts,
            s2.experts
        );

        let mut args = KernelArgs::default();
        args.ptr(&x, stream);
        let (kernel, grid_blocks, smem_bytes, sync_end) = if m > INLINE_MAX_ROWS {
            // On sm_89, NVFP4 wide64 uses 209 regs (2 CTAs/SM) vs 168 regs (3 CTAs/SM) for wide;
            // keeping 32-pair wide through m <= 256 saves 0.34-0.62 ms at M=64..256. MXFP8 fits
            // 3 CTAs/SM in both wide (124 regs) and wide64 (158 regs), so it keeps > 32.
            let wide64_min = if cfg!(sm89) && format != 1 { 256 } else { 32 };
            let use_wide64 = m > wide64_min && format != 3;
            let chunk_cap = if use_wide64 {
                WIDE64_BF16_CHUNK_CAP
            } else {
                WIDE_BF16_CHUNK_CAP
            };
            let sync_end =
                self.launch_group_rows(stream, &indices, m, chunk_cap, &mut sync, groups)?;
            let (wide_kernel, wide_blocks) = if format == 3 {
                (&self.mxfp6_wide, self.mxfp6_wide_blocks)
            } else if use_wide64 {
                (&self.wide64_kernels[format], self.wide64_blocks[format])
            } else {
                (&self.wide_kernels[format], self.wide_blocks[format])
            };
            (
                wide_kernel,
                wide_blocks,
                smem_for(format, RINGS[0]),
                Some(sync_end),
            )
        } else {
            args.ptr(&indices, stream);
            let (inline_kernel, inline_blocks, ring) = if format == 3 {
                (&self.mxfp6_kernel, self.mxfp6_blocks, RINGS[0])
            } else {
                let ring_idx = usize::from(m <= DEEP_RING_ROWS);
                (
                    &self.kernels[ring_idx][format],
                    self.blocks[ring_idx][format],
                    RINGS[ring_idx],
                )
            };
            (inline_kernel, inline_blocks, smem_for(format, ring), None)
        };
        args.i32(i32::try_from(m)?);
        push_weight_args(&mut args, w13, stream);
        push_weight_args(&mut args, w2, stream);
        args.ptr_mut(&mut act, stream)
            .ptr_mut(&mut out, stream)
            .f32(gate_softcap)
            .f32(up_softcap)
            .ptr_mut(&mut sync, stream);
        if let Some(sync_end) = sync_end {
            args.i32(sync_end);
        }
        let config = mlp_rows_config(grid_blocks, smem_bytes)?;
        // SAFETY: arguments match `expert_mlp_rows[_wide[64]]_*`. Buffers and weights are validated
        // above; for `m > INLINE_MAX_ROWS`, `expert_group_rows` wrote metadata at `sync + sync_end`
        // before `pdl_wait`, and all grid blocks fit on the GPU at once.
        unsafe { args.launch_pdl(stream, kernel, config) }
    }

    /// Split/offloaded form of [`Self::expert_mlp_rows`] for layers with `0 <= gpu_experts < 128`:
    /// GPU-resident experts (`e < gpu_experts`) stream via `cp.async`, and host-mapped experts
    /// (`e >= gpu_experts`) stream via `ld.global` (`tile_product[_wide]_host`) with PCIe-optimal
    /// grid concurrency (~24 GB/s PCIe 4.0 / ~51 GB/s PCIe 5.0).
    #[expect(
        clippy::too_many_arguments,
        reason = "the MLP's inputs, validation, and split inline/wide launch"
    )]
    pub fn expert_mlp_rows_split(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        indices: &impl DeviceIn<i32>,
        w13: &SplitExpertWeights<'_>,
        w2: &SplitExpertWeights<'_>,
        act: &mut impl DeviceOut<bf16>,
        out: &mut impl DeviceOut<bf16>,
        sync: &mut impl DeviceOut<u32>,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let (x, indices, mut act, mut out, mut sync) = (
            x.view(),
            indices.view(),
            act.view_mut(),
            out.view_mut(),
            sync.view_mut(),
        );
        let (m, groups) =
            validate_rows_buffers(indices.len(), x.len(), act.len(), out.len(), sync.len())?;
        ensure!(
            w13.k == K13 && w13.n == 2 * K2 && w2.k == K2 && w2.n == N2,
            "expert_mlp_rows_split weight shape mismatch"
        );
        w13.check()?;
        w2.check()?;
        let format = w13.format.index();
        ensure!(
            format == w2.format.index(),
            "w13 and w2 must share a format"
        );
        ensure!(
            w13.total_experts == EXPERTS
                && w2.total_experts == EXPERTS
                && w13.gpu_experts == w2.gpu_experts,
            "expert_mlp_rows_split requires {EXPERTS} experts and matching gpu_experts"
        );
        let smem_bytes = smem_for(format, RINGS[0]);
        let pcie_cap = if w13.gpu_experts == 0 {
            (self.sms / 2).max(1)
        } else {
            self.sms.max(1)
        };

        let mut args = KernelArgs::default();
        args.ptr(&x, stream);
        let (kernel, max_blocks, sync_end) = if m > INLINE_MAX_ROWS {
            let sync_end = self.launch_group_rows(
                stream,
                &indices,
                m,
                WIDE_BF16_CHUNK_CAP,
                &mut sync,
                groups,
            )?;
            (
                &self.wide_split_kernels[format],
                self.wide_split_blocks[format],
                Some(sync_end),
            )
        } else {
            args.ptr(&indices, stream);
            (&self.split_kernels[format], self.split_blocks[format], None)
        };
        args.i32(i32::try_from(m)?);
        push_split_weight_args(&mut args, w13, stream);
        push_split_weight_args(&mut args, w2, stream);
        args.i32(i32::try_from(w13.gpu_experts)?)
            .ptr_mut(&mut act, stream)
            .ptr_mut(&mut out, stream)
            .f32(gate_softcap)
            .f32(up_softcap)
            .ptr_mut(&mut sync, stream);
        if let Some(sync_end) = sync_end {
            args.i32(sync_end);
        }
        let config = mlp_rows_config(pcie_cap.min(max_blocks), smem_bytes)?;
        // SAFETY: arguments match `expert_mlp_rows[_wide]_split_*`; all pointers and lengths are
        // checked above, metadata was written by `expert_group_rows` when `m > INLINE_MAX_ROWS`,
        // all blocks fit on the GPU at once, and the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, kernel, config) }
    }

    /// Launches `expert_group_rows` to pack routed pairs into `sync + sync_end` and returns
    /// `sync_end` (in `u32` words, 8-byte aligned).
    fn launch_group_rows(
        &self,
        stream: &CudaStream,
        indices: &CudaView<'_, i32>,
        m: usize,
        chunk_cap: i32,
        sync: &mut CudaViewMut<'_, u32>,
        groups: usize,
    ) -> anyhow::Result<i32> {
        let sync_end = i32::try_from((2 + groups).next_multiple_of(2))?;
        let mut gargs = KernelArgs::default();
        gargs
            .ptr(indices, stream)
            .i32(i32::try_from(m)?)
            .i32(chunk_cap)
            .ptr_mut(sync, stream)
            .i32(sync_end);
        let gcfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (u32::try_from(WARPS * 32)?, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `expert_group_rows(const int*, int, int, unsigned*, int)` writes
        // `ExpertRowsMeta` into `sync + sync_end` (8-byte aligned), which has at least
        // `META_HEADER_U32 + ceil(8*m / 2)` words as checked above, and reads `indices`
        // only after `pdl_wait`.
        unsafe { gargs.launch_pdl(stream, &self.group, gcfg) }?;
        Ok(sync_end)
    }
}

fn validate_rows_buffers(
    indices_len: usize,
    x_len: usize,
    act_len: usize,
    out_len: usize,
    sync_len: usize,
) -> anyhow::Result<(usize, usize)> {
    ensure!(
        indices_len.is_multiple_of(SLOTS),
        "indices has {indices_len} ids, not whole rows of {SLOTS}"
    );
    let m = indices_len / SLOTS;
    ensure!(
        (1..=MAX_ROWS).contains(&m),
        "{m} rows, expected 1 to {MAX_ROWS}"
    );
    ensure!(
        x_len == m * K13,
        "x has {x_len} values, expected {m} x {K13}"
    );
    ensure!(
        act_len == m * SLOTS * K2 && out_len == m * SLOTS * N2,
        "act has {act_len} and out {out_len} values, expected {m} x 8 x {K2} and x {N2}"
    );
    // One counter per column group of up to 8 pairs, plus grouped routing metadata above
    // `INLINE_MAX_ROWS` (`ExpertsRows::sync_len(m)`).
    let groups = (m * SLOTS).min(EXPERTS) + m;
    let sync_needed = ExpertsRows::sync_len(m);
    ensure!(
        sync_len >= sync_needed,
        "sync has {sync_len} words, expected at least {sync_needed}"
    );
    Ok((m, groups))
}

fn mlp_rows_config(grid_blocks: usize, smem_bytes: usize) -> anyhow::Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(grid_blocks).context("grid")?, 1, 1),
        block_dim: (u32::try_from(WARPS * 32)?, 1, 1),
        shared_mem_bytes: u32::try_from(smem_bytes)?,
    })
}
