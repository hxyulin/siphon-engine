//! PDL-native fused & low-latency `B = 1` decode kernels (`src/ops/megakernel/megakernel.cu`).
//!
//! 1. `depth_gate_mlp_zerogather_fp8_2304` & `depth_gate_pre_zerogather_fp8_2304`: 16-CTA
//!    zero-gather FP8 depth-gate clusters eliminating the 512-store gather DSMEM hop and
//!    explicit `conv_state` cluster barrier, with swizzled `x_down` SMEM and pre-converted
//!    F16x2 weights.
//! 2. `depth_attn_c4_{pre,conv}_2304`: 4-CTA cluster fast single-row depth attention
//!    replacing `depth_attention_step_2304` across all 48 single-row visits.
//! 3. `decode_step_wg3_split_{bf16,fp8,fp4,fp4_g32}`: 3-warp-group (384-thread, 1 WG per
//!    query head) decode attention with dead-CTA-free split grids, 3× parallel head combine,
//!    tight partial-tile score/V loops, and a zero-`cp.async` `n == 1` fast path.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
#[cfg(cluster16)]
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    LaunchConfig, sys::CUdevice_attribute,
};
use half::bf16;

use crate::{
    gpu::{Cubins, KernelArgs, cubin},
    ops::{
        attention::{DecodeStep, HEAD_DIM, HEADS, KV_HEADS, KvCache, KvData, REL_DIM},
        linear_fp8::Fp8Matrix,
        norm::KvConvWeights,
    },
};

/// Hidden dimension supported by the megakernel decode ops.
pub const HIDDEN: usize = 2304;
/// Position threshold below which the compact short-context step graph is used.
pub const SHORT_ATTN_MAX_POSITION: usize = 256;
/// Split count for short-context (`pos < SHORT_ATTN_MAX_POSITION`) attention (`32` CTAs).
pub const SHORT_ATTN_SPLITS: u32 = 4;
/// Maximum split count for sliding-window attention at `pos >= SHORT_ATTN_MAX_POSITION`
/// (`128` CTAs, 1 wave on 128+ SM GPUs; scaled down by SM count on smaller Blackwell GPUs).
pub const SLIDING_ATTN_SPLITS: u32 = 16;

/// Cluster size (16 CTAs) for zero-gather FP8 depth-gate kernels.
const GATE_CLUSTER: u32 = 16;
/// Threads per CTA of the zero-gather depth-gate kernels.
const GATE_THREADS: u32 = 288;
/// Grid size for fast single-row depth-attention kernels (`1` CTA zero-mailbox on `sm_89`,
/// `4`-CTA cluster on Blackwell).
const DA_GRID: u32 = if cfg!(sm89) { 1 } else { 4 };
/// Threads per CTA of `depth_attn_c{1,4}_{pre,conv}_2304` (`576` on `sm_89`, `160` on Blackwell).
const DA_THREADS: u32 = if cfg!(sm89) { 576 } else { 160 };
/// Maximum block states (`nb <= 5`) supported by depth-attention kernels.
const MAX_BLOCKS: usize = 5;
/// Softmax scale `HEAD_DIM^-0.5`, matching `ops/attention.rs`.
const ATTN_SCALE: f32 = 0.088_388_346;
/// Max splits supported by `decode_step_wg3_split_*` (`kMaxSplits` in `megakernel.cu`).
const MAX_SPLITS: usize = 64;
/// Threads per CTA of `decode_step_wg3_split_*` (3 warp-groups × 4 warps = 384 threads).
const DECODE_THREADS: u32 = 384;

fn cluster16_function(
    ctx: &Arc<CudaContext>,
    module: &Arc<CudaModule>,
    name: &str,
) -> anyhow::Result<CudaFunction> {
    let f = module.load_function(name)?;
    #[cfg(cluster16)]
    {
        f.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            1,
        )?;
        crate::gpu::check_cluster16_support(ctx, &f, name, GATE_THREADS, 0)?;
    }
    #[cfg(not(cluster16))]
    let _ = ctx;
    Ok(f)
}

/// Partial-split scratch buffers for `decode_step_wg3_split_*` (~800 KiB total).
#[derive(Debug)]
pub struct MegaAttnScratch {
    out: CudaSlice<f32>,
    max: CudaSlice<f32>,
    sum: CudaSlice<f32>,
    counters: CudaSlice<u32>,
}

impl MegaAttnScratch {
    /// Allocates partial-split scratch for `decode_step_wg3_split_*`.
    pub fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        let rows = HEADS * MAX_SPLITS;
        Ok(Self {
            out: stream.alloc_zeros(rows * HEAD_DIM)?,
            max: stream.alloc_zeros(rows)?,
            sum: stream.alloc_zeros(rows)?,
            counters: stream.alloc_zeros(KV_HEADS)?,
        })
    }
}

/// Loaded `src/ops/megakernel/megakernel.cu` module and device capability flag.
#[derive(Debug)]
pub struct Megakernel {
    depth_gate_mlp_zg_fp8: CudaFunction,
    depth_gate_pre_zg_fp8: CudaFunction,
    da_pre: CudaFunction,
    da_conv: CudaFunction,
    decode_wg3_split_bf16: CudaFunction,
    decode_wg3_split_fp8: CudaFunction,
    decode_wg3_split_fp4: CudaFunction,
    decode_wg3_split_fp4_g32: CudaFunction,
    supported: bool,
    sliding_splits: u32,
}

impl Megakernel {
    /// Loads `megakernel.cu` and checks Ada (`sm_89`) / Blackwell (`sm_120+`) support.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "megakernel", cubin!("megakernel"))?;
        let depth_gate_mlp_zg_fp8 =
            cluster16_function(ctx, &module, "depth_gate_mlp_zerogather_fp8_2304")?;
        let depth_gate_pre_zg_fp8 =
            cluster16_function(ctx, &module, "depth_gate_pre_zerogather_fp8_2304")?;
        let da_pre = module.load_function(if cfg!(sm89) {
            "depth_attn_c1_pre_2304"
        } else {
            "depth_attn_c4_pre_2304"
        })?;
        let da_conv = module.load_function(if cfg!(sm89) {
            "depth_attn_c1_conv_2304"
        } else {
            "depth_attn_c4_conv_2304"
        })?;
        let decode_wg3_split_bf16 = module.load_function("decode_step_wg3_split_bf16")?;
        let decode_wg3_split_fp8 = module.load_function("decode_step_wg3_split_fp8")?;
        let decode_wg3_split_fp4 = module.load_function("decode_step_wg3_split_fp4")?;
        let decode_wg3_split_fp4_g32 = module.load_function("decode_step_wg3_split_fp4_g32")?;

        let cc_major =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let cc_minor =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let supported = (cc_major >= 12
            || (cfg!(sm89) && (cc_major > 8 || (cc_major == 8 && cc_minor >= 9))))
            && sms >= GATE_CLUSTER as usize;
        // `decode_step_wg3_split_*` uses 384 threads / ~160 regs (1 CTA/SM on sm_89 and sm_120):
        // fit 1 exact wave (`<= sms` CTAs) across 8 KV heads, keeping 16 on 128+ SM GPUs.
        let sliding_splits = u32::try_from(
            (sms / KV_HEADS).clamp(SHORT_ATTN_SPLITS as usize, SLIDING_ATTN_SPLITS as usize),
        )?;
        Ok(Self {
            depth_gate_mlp_zg_fp8,
            depth_gate_pre_zg_fp8,
            da_pre,
            da_conv,
            decode_wg3_split_bf16,
            decode_wg3_split_fp8,
            decode_wg3_split_fp4,
            decode_wg3_split_fp4_g32,
            supported,
            sliding_splits,
        })
    }

    /// Returns whether the current build and device support the megakernel decode path.
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        self.supported
    }

    /// Wave-sized sliding-window split count for `decode_step_wg3_split_*` on this GPU.
    #[must_use]
    pub const fn sliding_attn_splits(&self) -> u32 {
        self.sliding_splits
    }

    /// Runs `depth_gate_mlp_zerogather_fp8_2304` (16-CTA zero-gather FP8 post-attn depth-gate MLP).
    #[expect(clippy::too_many_arguments, reason = "mirrors CUDA kernel signature")]
    pub fn depth_gate_mlp_zg_fp8(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_x: &CudaView<'_, bf16>,
        conv_weight: &CudaSlice<bf16>,
        mut conv_state: CudaViewMut<'_, f32>,
        conv_hidden: Option<&CudaView<'_, bf16>>,
        mut residual: CudaViewMut<'_, f32>,
        query: &CudaView<'_, f32>,
        gate_fp8: &[Fp8Matrix; 3],
        input_msg: &CudaView<'_, bf16>,
        m: &CudaView<'_, f32>,
        norm_weight: &CudaSlice<bf16>,
        mlp_x: &mut CudaSlice<bf16>,
        eps: f32,
    ) -> anyhow::Result<()> {
        ensure!(
            self.supported,
            "depth_gate_mlp_zerogather_fp8_2304 requires Ada or Blackwell with >= 16 SMs"
        );
        ensure!(blocks.len().is_multiple_of(HIDDEN));
        let nb = blocks.len() / HIDDEN;
        ensure!(nb <= MAX_BLOCKS, "nb={nb} exceeds {MAX_BLOCKS}");

        let [down, forget, gain] = gate_fp8;
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, 1, 1),
            block_dim: (GATE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(blocks, stream)
            .i32(i32::try_from(nb)?)
            .ptr(partial_x, stream)
            .ptr(conv_weight, stream)
            .ptr_mut(&mut conv_state, stream)
            .opt(conv_hidden, stream)
            .ptr_mut(&mut residual, stream)
            .ptr(query, stream)
            .ptr(&down.values(), stream)
            .ptr(&down.scales(), stream)
            .ptr(input_msg, stream)
            .ptr(&forget.values(), stream)
            .ptr(&forget.scales(), stream)
            .ptr(&gain.values(), stream)
            .ptr(&gain.scales(), stream)
            .ptr(m, stream)
            .ptr(norm_weight, stream)
            .ptr_mut(mlp_x, stream)
            .f32(eps)
            .f32((HIDDEN as f32).sqrt().recip());
        // SAFETY: arguments match `depth_gate_mlp_zerogather_fp8_2304`, grid is a 16-CTA cluster,
        // and all pre-wait loads touch only read-only weight buffers.
        unsafe { args.launch_pdl(stream, &self.depth_gate_mlp_zg_fp8, config) }
    }

    /// Runs `depth_gate_pre_zerogather_fp8_2304` (16-CTA × 3-gate zero-gather FP8 pre-attn gate).
    #[expect(clippy::too_many_arguments, reason = "mirrors CUDA kernel signature")]
    pub fn depth_gate_pre_zg_fp8(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_x: &CudaView<'_, bf16>,
        mut normed_partial: Option<CudaViewMut<'_, f32>>,
        queries: &CudaView<'_, f32>,
        q_stride: usize,
        gates_fp8: [&[Fp8Matrix; 3]; 3],
        inputs_msg: [CudaView<'_, bf16>; 3],
        m: &CudaView<'_, f32>,
        norm_weights: [&CudaSlice<bf16>; 3],
        normed: [&mut CudaSlice<bf16>; 3],
        eps: f32,
    ) -> anyhow::Result<()> {
        ensure!(
            self.supported,
            "depth_gate_pre_zerogather_fp8_2304 requires Ada or Blackwell with >= 16 SMs"
        );
        ensure!(blocks.len().is_multiple_of(HIDDEN));
        let nb = blocks.len() / HIDDEN;
        ensure!(nb <= MAX_BLOCKS, "nb={nb} exceeds {MAX_BLOCKS}");

        let [g0, g1, g2] = gates_fp8;
        let [i0, i1, i2] = inputs_msg;
        let [nw0, nw1, nw2] = norm_weights;
        let [n0, n1, n2] = normed;
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, 3, 1),
            block_dim: (GATE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(blocks, stream)
            .i32(i32::try_from(nb)?)
            .ptr(partial_x, stream)
            .opt_mut(normed_partial.as_mut(), stream)
            .ptr(queries, stream)
            .i32(i32::try_from(q_stride)?)
            .ptr(&g0[0].values(), stream)
            .ptr(&g1[0].values(), stream)
            .ptr(&g2[0].values(), stream)
            .ptr(&g0[0].scales(), stream)
            .ptr(&g1[0].scales(), stream)
            .ptr(&g2[0].scales(), stream)
            .ptr(&i0, stream)
            .ptr(&i1, stream)
            .ptr(&i2, stream)
            .ptr(&g0[1].values(), stream)
            .ptr(&g1[1].values(), stream)
            .ptr(&g2[1].values(), stream)
            .ptr(&g0[1].scales(), stream)
            .ptr(&g1[1].scales(), stream)
            .ptr(&g2[1].scales(), stream)
            .ptr(&g0[2].values(), stream)
            .ptr(&g1[2].values(), stream)
            .ptr(&g2[2].values(), stream)
            .ptr(&g0[2].scales(), stream)
            .ptr(&g1[2].scales(), stream)
            .ptr(&g2[2].scales(), stream)
            .ptr(m, stream)
            .ptr(nw0, stream)
            .ptr(nw1, stream)
            .ptr(nw2, stream)
            .ptr_mut(n0, stream)
            .ptr_mut(n1, stream)
            .ptr_mut(n2, stream)
            .f32(eps)
            .f32((HIDDEN as f32).sqrt().recip());
        // SAFETY: arguments match `depth_gate_pre_zerogather_fp8_2304`, grid is (16, 3, 1) with
        // 16-CTA clusters, and all pre-wait loads touch only read-only weight buffers.
        unsafe { args.launch_pdl(stream, &self.depth_gate_pre_zg_fp8, config) }
    }

    /// 4-CTA cluster fast single-row pre-attention or final depth attention (`nq == 1` or `nq == 3`).
    #[expect(clippy::too_many_arguments, reason = "mirrors CUDA kernel signature")]
    pub fn depth_attn_fast_pre(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_x: &CudaView<'_, bf16>,
        mut normed_partial: Option<CudaViewMut<'_, f32>>,
        queries: &CudaView<'_, f32>,
        nq: usize,
        dsts: [&mut CudaSlice<bf16>; 3],
        weights: [Option<&CudaSlice<bf16>>; 3],
        eps: f32,
    ) -> anyhow::Result<()> {
        ensure!(
            self.supported,
            "depth_attn_fast_pre requires Ada or Blackwell with >= 16 SMs"
        );
        ensure!(blocks.len().is_multiple_of(HIDDEN));
        let nb = blocks.len() / HIDDEN;
        ensure!(nb <= MAX_BLOCKS, "nb={nb} exceeds {MAX_BLOCKS}");
        ensure!(nq == 1 || nq == 3, "nq={nq} must be 1 or 3");

        let [d0, d1, d2] = dsts;
        let [w0, w1, w2] = weights;
        let mut args = KernelArgs::default();
        args.ptr(blocks, stream)
            .i32(i32::try_from(nb)?)
            .ptr(partial_x, stream)
            .opt_mut(normed_partial.as_mut(), stream)
            .ptr(queries, stream)
            .i32(i32::try_from(nq)?)
            .ptr_mut(d0, stream)
            .ptr_mut(d1, stream)
            .ptr_mut(d2, stream)
            .opt(w0, stream)
            .opt(w1, stream)
            .opt(w2, stream)
            .f32(eps)
            .f32((HIDDEN as f32).sqrt().recip());
        let config = LaunchConfig {
            grid_dim: (DA_GRID, 1, 1),
            block_dim: (DA_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: arguments match `depth_attn_c{1,4}_pre_2304`, and all pre-wait loads touch only
        // read-only query and norm-weight buffers.
        unsafe { args.launch_pdl(stream, &self.da_pre, config) }
    }

    /// Fast single-row post-attention conv + residual + depth attention (`nq == 1`).
    #[expect(clippy::too_many_arguments, reason = "mirrors CUDA kernel signature")]
    pub fn depth_attn_fast_conv(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_x: &CudaView<'_, bf16>,
        conv_weight: &CudaSlice<bf16>,
        mut conv_state: CudaViewMut<'_, f32>,
        conv_hidden: Option<&CudaView<'_, bf16>>,
        mut residual: CudaViewMut<'_, f32>,
        query: &CudaView<'_, f32>,
        dst0: &mut CudaSlice<bf16>,
        weight0: &CudaSlice<bf16>,
        eps: f32,
    ) -> anyhow::Result<()> {
        ensure!(
            self.supported,
            "depth_attn_fast_conv requires Ada or Blackwell with >= 16 SMs"
        );
        ensure!(blocks.len().is_multiple_of(HIDDEN));
        let nb = blocks.len() / HIDDEN;
        ensure!(nb <= MAX_BLOCKS, "nb={nb} exceeds {MAX_BLOCKS}");

        let mut args = KernelArgs::default();
        args.ptr(blocks, stream)
            .i32(i32::try_from(nb)?)
            .ptr(partial_x, stream)
            .ptr(conv_weight, stream)
            .ptr_mut(&mut conv_state, stream)
            .opt(conv_hidden, stream)
            .ptr_mut(&mut residual, stream)
            .ptr(query, stream)
            .ptr_mut(dst0, stream)
            .ptr(weight0, stream)
            .f32(eps)
            .f32((HIDDEN as f32).sqrt().recip());
        let config = LaunchConfig {
            grid_dim: (DA_GRID, 1, 1),
            block_dim: (DA_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: arguments match `depth_attn_c{1,4}_conv_2304`, and all pre-wait loads touch only
        // read-only query, conv_weight, and norm-weight buffers.
        unsafe { args.launch_pdl(stream, &self.da_conv, config) }
    }

    /// Runs `decode_step_wg3_split_{bf16,fp8,fp4,fp4_g32}` with an explicit split count `splits`.
    pub fn decode_step_wg3(
        &self,
        stream: &CudaStream,
        cache: &mut KvCache,
        position: &CudaSlice<u32>,
        scratch: &mut MegaAttnScratch,
        s: &mut DecodeStep<'_>,
        splits: u32,
    ) -> anyhow::Result<()> {
        ensure!(
            self.supported,
            "decode_step_wg3_split requires Ada or Blackwell with >= 16 SMs"
        );
        ensure!(
            splits >= 1 && (splits as usize) <= MAX_SPLITS,
            "splits={splits} must be 1..={MAX_SPLITS}"
        );
        let extent = u32::try_from(s.table.len() / REL_DIM).context("bias table too wide")?;
        let slots = u32::try_from(cache.slots())?;
        let window = u32::try_from(cache.window().unwrap_or(0)).context("window too large")?;

        let mut args = KernelArgs::default();
        args.ptr(s.k_raw, stream).ptr(s.v_raw, stream);
        match &s.conv {
            KvConvWeights::Static { k, v } => {
                args.ptr(*k, stream)
                    .ptr(*v, stream)
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u64(0);
            }
            KvConvWeights::Dynamic {
                k_dynamic,
                v_dynamic,
                k_static,
                v_static,
            } => {
                args.u64(0)
                    .u64(0)
                    .ptr(k_dynamic, stream)
                    .ptr(v_dynamic, stream)
                    .ptr(*k_static, stream)
                    .ptr(*v_static, stream);
            }
        }
        args.ptr_mut(s.k_state, stream)
            .ptr_mut(s.v_state, stream)
            .ptr(s.q_raw, stream)
            .ptr(s.q_scale, stream)
            .ptr(s.r_raw, stream)
            .ptr(s.r_scale, stream)
            .ptr(s.table, stream)
            .ptr(s.sinks, stream)
            .ptr(s.gate, stream);
        let func = match cache.data_mut() {
            KvData::Bf16 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
                &self.decode_wg3_split_bf16
            }
            KvData::Fp8 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
                &self.decode_wg3_split_fp8
            }
            KvData::Nvfp4 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
                &self.decode_wg3_split_fp4
            }
            KvData::Nvfp4G32 { keys, values } => {
                args.ptr_mut(keys, stream).ptr_mut(values, stream);
                &self.decode_wg3_split_fp4_g32
            }
        };
        let (log_scale, alpha, n_floor) = match s.log_scale {
            Some((alpha, n_floor)) => (1, alpha, n_floor),
            None => (0, 0.0, 1.0),
        };
        args.ptr_mut(&mut scratch.out, stream)
            .ptr_mut(&mut scratch.max, stream)
            .ptr_mut(&mut scratch.sum, stream)
            .ptr_mut(&mut scratch.counters, stream)
            .ptr_mut(s.out, stream)
            .ptr(position, stream)
            .u32(slots)
            .u32(window)
            .u32(extent)
            .i32(log_scale)
            .f32(alpha)
            .f32(n_floor)
            .f32(s.qk_threshold)
            .f32(s.rel_threshold)
            .f32(s.eps)
            .f32(ATTN_SCALE);
        let config = LaunchConfig {
            grid_dim: (KV_HEADS as u32, splits, 1),
            block_dim: (DECODE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: arguments match `decode_step_wg3_split_*`, all pre-wait loads touch only
        // read-only weight buffers (`q_scale`, `r_scale`, `k_weight`/`v_weight` or
        // `k_static`/`v_static`), and `position` is read after `pdl_wait()`.
        unsafe { args.launch_pdl(stream, func, config) }
    }
}
