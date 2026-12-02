//! RMS normalization and L2 clipping (`src/ops/norm/norm.cu`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg as _,
};
use half::bf16;

use crate::{
    gpu::{Cubins, DeviceIn, DeviceOut, KernelArgs, cubin},
    ops::{
        QuantDest,
        spec::{BATCH_STATE_WORDS, BatchRows, PACKED_SLICE_WORDS, PackedRows},
    },
};

/// Hidden width of the model.
const HIDDEN: usize = 2304;
/// Width of one attention head.
const HEAD_DIM: usize = 128;
/// Width of one head of relative-position states.
const REL_DIM: usize = 16;
/// Elements each thread of a row or head kernel owns, as in MLX.
const VEC: usize = 4;
/// Key/value heads, query heads, and conv taps of the attention projections.
const KV_HEADS: usize = 8;
const Q_HEADS: usize = 24;
const CONV_TAPS: usize = 4;
/// Blocks and threads of `attention_post_rows*`: one warp per key, value and query head,
/// and one more block for the relative-position heads.
const POST_THREADS: u32 = 128;
const POST_BLOCKS: u32 = ((2 * KV_HEADS + Q_HEADS) / 4 + 1) as u32;
/// Blocks per row of `attention_post_rows_bf16` that compute the relative bias,
/// `kBiasBlocks` in the kernel.
const BIAS_BLOCKS: u32 = 24;
/// Rows per tile of `attention_post_rows_tiled_bf16`, `kPostTileRows` in the kernel.
const POST_TILE_ROWS: usize = 8;

/// The key and value convolutions of [`Norm::attention_post_rows`].
pub enum KvConvWeights<'a> {
    /// `ShortConvolution` weights, BF16 `[1024, 4]`.
    Static {
        k: &'a CudaSlice<bf16>,
        v: &'a CudaSlice<bf16>,
    },
    /// `DynamicShortConvolution`: each row's BF16 taps `[rows, 8 heads * 4]` and the F32
    /// static weights `[4, 1024]`.
    Dynamic {
        k_dynamic: CudaView<'a, bf16>,
        v_dynamic: CudaView<'a, bf16>,
        k_static: &'a CudaSlice<f32>,
        v_static: &'a CudaSlice<f32>,
    },
}

/// Inputs and outputs of [`Norm::attention_post_rows`] for the `rows` rows of a chunk.
pub struct AttentionPostRows<'a> {
    pub k_raw: CudaView<'a, bf16>,
    pub v_raw: CudaView<'a, bf16>,
    pub conv: KvConvWeights<'a>,
    /// Conv states, F32 `[3, 1024]`, only read.
    pub k_state: &'a CudaSlice<f32>,
    pub v_state: &'a CudaSlice<f32>,
    pub q_raw: CudaView<'a, bf16>,
    pub q_scale: &'a CudaSlice<bf16>,
    pub r_raw: CudaView<'a, bf16>,
    pub r_scale: &'a CudaSlice<bf16>,
    pub k: CudaViewMut<'a, bf16>,
    pub v: CudaViewMut<'a, bf16>,
    pub q: CudaViewMut<'a, bf16>,
    pub r: CudaViewMut<'a, bf16>,
    /// For full attention, the position of row 0 (one value), alpha and n_floor.
    pub log_scale: Option<(CudaView<'a, u32>, f32, f32)>,
    pub qk_threshold: f32,
    pub rel_threshold: f32,
    pub eps: f32,
    /// The layer's relative bias table `[16, extent]` and the bias `[rows, 24, extent]` to
    /// compute from the rows' relative states, as `Attention::relative_bias_rows` does.
    pub bias: Option<(&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>)>,
    /// For a batched step, each row's conv states and position: every row is then the first
    /// of its own chunk, `k_state` and `v_state` go unread, and the log scale takes the
    /// row's position instead of `start + row`.
    pub batch: Option<&'a BatchRows<'a>>,
}

/// Inputs and outputs of [`Norm::attention_post_rows_packed`] for a ragged packed prefill:
/// all `rows` packed rows across `packed.num_slices` variable-length slices in one launch.
pub struct AttentionPostRowsPacked<'a> {
    pub k_raw: CudaView<'a, bf16>,
    pub v_raw: CudaView<'a, bf16>,
    pub conv: KvConvWeights<'a>,
    pub q_raw: CudaView<'a, bf16>,
    pub q_scale: &'a CudaSlice<bf16>,
    pub r_raw: CudaView<'a, bf16>,
    pub r_scale: &'a CudaSlice<bf16>,
    pub k: CudaViewMut<'a, bf16>,
    pub v: CudaViewMut<'a, bf16>,
    pub q: CudaViewMut<'a, bf16>,
    pub r: CudaViewMut<'a, bf16>,
    /// For full attention, `(alpha, n_floor)` of the query log scaling; per-slice starting
    /// positions come from `packed.slices`.
    pub log_scale: Option<(f32, f32)>,
    pub qk_threshold: f32,
    pub rel_threshold: f32,
    pub eps: f32,
    /// Optional fused relative bias table `[16, extent]` and output `[rows, 24, extent]`.
    pub bias: Option<(&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>)>,
    /// Per-visit state pointer table and slice metadata for all packed slices.
    pub packed: &'a PackedRows<'a>,
}

#[derive(Debug)]
pub struct Norm {
    rms_norm_bf16_2304: CudaFunction,
    rms_norm_quant_bf16_2304: CudaFunction,
    unweighted_rms_norm_bf16_f32_2304: CudaFunction,
    unweighted_rms_norm_bf16_bf16_2304: CudaFunction,
    attention_post_rows_bf16: CudaFunction,
    attention_post_rows_tiled_bf16: CudaFunction,
    attention_post_rows_batch_tiled_bf16: CudaFunction,
    attention_post_rows_packed_bf16: CudaFunction,
    attention_post_rows_tree_bf16: CudaFunction,
}

/// The extent of a relative bias table `[16, extent]`, after checking that the bias holds
/// `rows` rows of 24 heads of it; 0 without one.
fn bias_extent(
    bias: Option<&(&CudaSlice<bf16>, CudaViewMut<'_, bf16>)>,
    rows: usize,
) -> anyhow::Result<usize> {
    let Some((table, bias)) = bias else {
        return Ok(0);
    };
    ensure!(
        table.len().is_multiple_of(4 * REL_DIM) && !table.is_empty(),
        "table has {} elements, not [16, a multiple of 4]",
        table.len()
    );
    let extent = table.len() / REL_DIM;
    ensure!(
        bias.len() == rows * Q_HEADS * extent,
        "bias has {} elements, expected {rows} x {Q_HEADS} x {extent}",
        bias.len()
    );
    Ok(extent)
}

/// Row count of `x` as a grid dimension, after checking that `x` holds whole rows of `width`.
fn rows(len: usize, width: usize) -> anyhow::Result<u32> {
    ensure!(
        len.is_multiple_of(width),
        "x has {len} elements, not a multiple of {width}"
    );
    u32::try_from(len / width).context("too many rows")
}

fn check_out(out: usize, x: usize) -> anyhow::Result<()> {
    ensure!(out == x, "out has {out} elements, x has {x}");
    Ok(())
}

fn check_weight(weight: usize) -> anyhow::Result<()> {
    ensure!(
        weight == HIDDEN,
        "weight has {weight} elements, expected {HIDDEN}"
    );
    Ok(())
}

/// One block of `HIDDEN / VEC` threads per row.
fn row_config(rows: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows, 1, 1),
        block_dim: ((HIDDEN / VEC) as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Norm {
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "norm", cubin!("norm"))?;
        Ok(Self {
            rms_norm_bf16_2304: module.load_function("rms_norm_bf16_2304")?,
            rms_norm_quant_bf16_2304: module.load_function("rms_norm_quant_bf16_2304")?,
            unweighted_rms_norm_bf16_f32_2304: module
                .load_function("unweighted_rms_norm_bf16_f32_2304")?,
            unweighted_rms_norm_bf16_bf16_2304: module
                .load_function("unweighted_rms_norm_bf16_bf16_2304")?,
            attention_post_rows_bf16: module.load_function("attention_post_rows_bf16")?,
            attention_post_rows_tiled_bf16: module
                .load_function("attention_post_rows_tiled_bf16")?,
            attention_post_rows_batch_tiled_bf16: module
                .load_function("attention_post_rows_batch_tiled_bf16")?,
            attention_post_rows_packed_bf16: module
                .load_function("attention_post_rows_packed_bf16")?,
            attention_post_rows_tree_bf16: module.load_function("attention_post_rows_tree_bf16")?,
        })
    }

    /// Weighted RMSNorm of each BF16 row of `x` (shape `[rows, 2304]`) into `out`.
    pub fn rms_norm(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        check_weight(weight.len())?;
        let rows = rows(x.len(), HIDDEN)?;
        check_out(out.len(), x.len())?;
        let mut launch = stream.launch_builder(&self.rms_norm_bf16_2304);
        launch.arg(&x).arg(weight).arg(&mut out).arg(&eps);
        // SAFETY: the arguments match `rms_norm_bf16_2304(const bf16*, const bf16*, bf16*, float)`,
        // and the checks above keep every row inside `x` and `out`.
        unsafe { launch.launch(row_config(rows)) }?;
        Ok(())
    }

    /// Weighted RMSNorm of each BF16 row of `x` (`[rows, 2304]`) with fused MXFP8 or NVFP4
    /// activation quantization directly from registers into `quant` (plus optional BF16 `out`
    /// when still needed downstream). Matches [`Self::rms_norm`] followed by the standalone
    /// quantizer bit for bit.
    pub fn rms_norm_quant(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        mut out: Option<CudaViewMut<'_, bf16>>,
        mut quant: QuantDest<'_>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        check_weight(weight.len())?;
        let rows_u32 = rows(x.len(), HIDDEN)?;
        let n_rows = x.len() / HIDDEN;
        if let Some(o) = &out {
            check_out(o.len(), x.len())?;
        }
        quant.check(n_rows, HIDDEN)?;
        if n_rows == 0 {
            return Ok(());
        }
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .opt_mut(out.as_mut(), stream)
            .ptr_mut(&mut quant.values, stream)
            .ptr_mut(&mut quant.scales, stream)
            .opt_mut(quant.outer.as_mut(), stream)
            .i32(quant.format.mode())
            .f32(eps);
        // SAFETY: the arguments match `rms_norm_quant_bf16_2304(const bf16*, const bf16*,
        // bf16*, u8*, u8*, float*, int, float)`, all buffers hold `n_rows` rows as checked
        // above, and the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.rms_norm_quant_bf16_2304, row_config(rows_u32)) }
    }

    /// Unweighted RMSNorm of each BF16 row of `x` (shape `[rows, 2304]`), computed in and
    /// written as F32.
    pub fn unweighted_rms_norm_bf16(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<f32>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        let rows = rows(x.len(), HIDDEN)?;
        check_out(out.len(), x.len())?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream).ptr_mut(&mut out, stream).f32(eps);
        // SAFETY: the arguments match `unweighted_rms_norm_bf16_f32_2304(const bf16*, float*,
        // float)`, the checks above keep every row inside `x` and `out`, and the kernel reads
        // nothing before `pdl_wait`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.unweighted_rms_norm_bf16_f32_2304,
                row_config(rows),
            )
        }
    }

    /// Unweighted RMSNorm of each BF16 row of `x` (shape `[rows, 2304]`), computed in F32
    /// and written as BF16 for non-invariant prefill block/bank states.
    pub fn unweighted_rms_norm_bf16_to_bf16(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        let rows = rows(x.len(), HIDDEN)?;
        check_out(out.len(), x.len())?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream).ptr_mut(&mut out, stream).f32(eps);
        // SAFETY: the arguments match `unweighted_rms_norm_bf16_bf16_2304(const bf16*, bf16*,
        // float)`, the checks above keep every row inside `x` and `out`, and the kernel reads
        // nothing before `pdl_wait`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.unweighted_rms_norm_bf16_bf16_2304,
                row_config(rows),
            )
        }
    }

    /// Everything between attention's projections and the KV append for each of the `rows` rows
    /// of a chunk, whose row 0 sits at the position in `log_scale`: the key and value convs,
    /// the key L2 clip, the value head norm, the query and relative-position L2 clips, optional
    /// full-attention log scaling, and optional fused relative bias. Row `t`'s convs read rows
    /// `t - 3 ..= t` of `k_raw` and `v_raw`, reaching into the states before row 0. The states
    /// are only read: the caller shifts `k_raw` and `v_raw` into them afterwards with
    /// [`Conv::shift_state`](crate::ops::conv::Conv::shift_state).
    pub fn attention_post_rows(
        &self,
        stream: &CudaStream,
        a: AttentionPostRows<'_>,
        rows: usize,
    ) -> anyhow::Result<()> {
        self.attention_post_rows_rounded(stream, a, rows, 0)
    }

    /// [`Self::attention_post_rows`] with optional fused in-register NVFP4 (`kv_round_mode == 1`)
    /// or NVFP4-G32 (`kv_round_mode == 4`) rounding on `k` and `v` across standard, tiled
    /// prefill, and batch-tiled paths, eliminating a separate `kv_round_bf16` launch.
    #[expect(
        clippy::too_many_lines,
        reason = "checks and pushes every kernel argument"
    )]
    pub fn attention_post_rows_rounded(
        &self,
        stream: &CudaStream,
        a: AttentionPostRows<'_>,
        rows: usize,
        kv_round_mode: i32,
    ) -> anyhow::Result<()> {
        let kv = KV_HEADS * HEAD_DIM;
        let check = |name: &str, len: usize, want: usize| {
            ensure!(len == want, "{name} has {len} elements, expected {want}");
            Ok(())
        };
        ensure!(rows > 0, "no rows");
        for (name, len) in [
            ("k_raw", a.k_raw.len()),
            ("v_raw", a.v_raw.len()),
            ("k", a.k.len()),
            ("v", a.v.len()),
        ] {
            check(name, len, rows * kv)?;
        }
        check("k_state", a.k_state.len(), (CONV_TAPS - 1) * kv)?;
        check("v_state", a.v_state.len(), (CONV_TAPS - 1) * kv)?;
        check("q_raw", a.q_raw.len(), rows * Q_HEADS * HEAD_DIM)?;
        check("q", a.q.len(), rows * Q_HEADS * HEAD_DIM)?;
        check("q_scale", a.q_scale.len(), Q_HEADS * HEAD_DIM)?;
        check("r_raw", a.r_raw.len(), rows * Q_HEADS * REL_DIM)?;
        check("r", a.r.len(), rows * Q_HEADS * REL_DIM)?;
        check("r_scale", a.r_scale.len(), Q_HEADS * REL_DIM)?;
        let extent = bias_extent(a.bias.as_ref(), rows)?;
        let tiled = a.batch.is_none() && a.bias.is_none();
        let batch_tiled = a
            .batch
            .is_some_and(|b| b.rows_per_seq > 1 && b.rows_per_seq <= POST_TILE_ROWS);
        let grid_y = if tiled {
            rows.div_ceil(POST_TILE_ROWS)
        } else if let Some(batch) = a.batch.filter(|_| batch_tiled) {
            ensure!(
                rows.is_multiple_of(batch.rows_per_seq),
                "{rows} rows is not a positive multiple of rows_per_seq {}",
                batch.rows_per_seq
            );
            rows / batch.rows_per_seq
        } else {
            rows
        };
        let config = LaunchConfig {
            grid_dim: (
                POST_BLOCKS + if a.bias.is_some() { BIAS_BLOCKS } else { 0 },
                u32::try_from(grid_y).context("too many rows")?,
                1,
            ),
            block_dim: (POST_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&a.k_raw, stream).ptr(&a.v_raw, stream);
        match &a.conv {
            KvConvWeights::Static { k, v } => {
                check("k conv weight", k.len(), kv * CONV_TAPS)?;
                check("v conv weight", v.len(), kv * CONV_TAPS)?;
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
                check("k_dynamic", k_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("v_dynamic", v_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("k_static", k_static.len(), CONV_TAPS * kv)?;
                check("v_static", v_static.len(), CONV_TAPS * kv)?;
                args.u64(0)
                    .u64(0)
                    .ptr(k_dynamic, stream)
                    .ptr(v_dynamic, stream)
                    .ptr(*k_static, stream)
                    .ptr(*v_static, stream);
            }
        }
        let (start, log_scale, alpha, n_floor) = match a.log_scale {
            Some((start, alpha, n_floor)) => {
                check("start", start.len(), 1)?;
                (Some(start), 1, alpha, n_floor)
            }
            None => (None, 0, 0.0, 1.0),
        };
        let (mut k_out, mut v_out, mut q_out, mut r_out) = (a.k, a.v, a.q, a.r);
        let (table, mut bias) = a.bias.unzip();
        if batch_tiled && let Some(batch) = a.batch {
            let rows_per_seq = batch.rows_per_seq;
            let seqs = rows / rows_per_seq;
            check("states", batch.states.len(), seqs * BATCH_STATE_WORDS)?;
            check("positions", batch.positions.len(), seqs)?;
            args.ptr(&a.q_raw, stream)
                .ptr(a.q_scale, stream)
                .ptr(&a.r_raw, stream)
                .ptr(a.r_scale, stream)
                .ptr_mut(&mut k_out, stream)
                .ptr_mut(&mut v_out, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut r_out, stream)
                .i32(log_scale)
                .f32(alpha)
                .f32(n_floor)
                .f32(a.qk_threshold)
                .f32(a.rel_threshold)
                .f32(a.eps)
                .opt(table, stream)
                .opt_mut(bias.as_mut(), stream)
                .i32(i32::try_from(extent)?)
                .ptr(&batch.states, stream)
                .ptr(&batch.positions, stream)
                .i32(i32::try_from(rows_per_seq)?)
                .i32(kv_round_mode);
            // SAFETY: matches `attention_post_rows_batch_tiled_bf16`'s signature; each
            // `blockIdx.y` handles one sequence's `rows_per_seq` (`2..=8`) consecutive rows,
            // every buffer has the length checked above, each sequence's words 2 and 3 in
            // `states` are live `[3, 1024]` F32 conv states, and only read-only weights/scales
            // are read before `pdl_wait`.
            return unsafe {
                args.launch_pdl(stream, &self.attention_post_rows_batch_tiled_bf16, config)
            };
        }
        args.ptr(a.k_state, stream)
            .ptr(a.v_state, stream)
            .ptr(&a.q_raw, stream)
            .ptr(a.q_scale, stream)
            .ptr(&a.r_raw, stream)
            .ptr(a.r_scale, stream)
            .ptr_mut(&mut k_out, stream)
            .ptr_mut(&mut v_out, stream)
            .ptr_mut(&mut q_out, stream)
            .ptr_mut(&mut r_out, stream)
            .opt(start.as_ref(), stream)
            .i32(log_scale)
            .f32(alpha)
            .f32(n_floor)
            .f32(a.qk_threshold)
            .f32(a.rel_threshold)
            .f32(a.eps);
        if tiled {
            args.i32(i32::try_from(rows).context("too many rows")?)
                .i32(kv_round_mode);
            // SAFETY: the arguments match `attention_post_rows_tiled_bf16`'s signature, every
            // per-row buffer holds `rows` rows as checked above, the grid covers `rows` in tiles
            // of `POST_TILE_ROWS` (the kernel stops at `min(r0 + 8, rows)`), no null pointer is
            // read, and the kernel reads only read-only weights/scales before `pdl_wait`.
            return unsafe {
                args.launch_pdl(stream, &self.attention_post_rows_tiled_bf16, config)
            };
        }
        args.opt(table, stream)
            .opt_mut(bias.as_mut(), stream)
            .i32(i32::try_from(extent)?);
        if let Some(batch) = a.batch {
            let rows_per_seq = batch.rows_per_seq;
            ensure!(
                rows_per_seq > 0 && rows.is_multiple_of(rows_per_seq),
                "{rows} rows is not a positive multiple of rows_per_seq {rows_per_seq}"
            );
            let seqs = rows / rows_per_seq;
            check("states", batch.states.len(), seqs * BATCH_STATE_WORDS)?;
            check("positions", batch.positions.len(), seqs)?;
            args.ptr(&batch.states, stream)
                .ptr(&batch.positions, stream)
                .i32(i32::try_from(rows_per_seq)?)
                .i32(kv_round_mode);
        } else {
            args.u64(0).u64(0).i32(1).i32(kv_round_mode);
        }
        // SAFETY: the arguments match `attention_post_rows_bf16`'s signature, including `start`,
        // the bias table/output/extent, and the batch's state table and positions (null outside a
        // batch, and then the kernel reads neither); in a batch, each row's words 2 and 3 name live
        // `[3, 1024]` F32 states. Every per-row buffer holds `rows` rows as checked above and the grid
        // has one y index per row, and bias blocks only with a table and a bias of `rows` x
        // 24 x extent; the kernel reads no null pointer (the static conv weights only
        // without dynamic taps, `start` only with log scaling), writes no state, and reads
        // nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.attention_post_rows_bf16, config) }
    }

    /// Ragged packed multi-slice form of [`Norm::attention_post_rows`]: processes all
    /// `rows` packed rows across `a.packed.num_slices` slices in one launch. Each slice's
    /// K/V conv reads only within its own row range and its own K/V conv state (words 2 and
    /// 3 of `a.packed.states`), and FullAttention log scaling uses each slice's own
    /// `kv_start`. Every output equals per-slice [`Norm::attention_post_rows`] bit for bit.
    pub fn attention_post_rows_packed(
        &self,
        stream: &CudaStream,
        a: AttentionPostRowsPacked<'_>,
        rows: usize,
    ) -> anyhow::Result<()> {
        self.attention_post_rows_packed_rounded(stream, a, rows, 0)
    }

    /// [`Self::attention_post_rows_packed`] with optional fused in-register NVFP4
    /// (`kv_round_mode == 1`) or NVFP4-G32 (`kv_round_mode == 4`) rounding on `k` and `v`.
    pub fn attention_post_rows_packed_rounded(
        &self,
        stream: &CudaStream,
        a: AttentionPostRowsPacked<'_>,
        rows: usize,
        kv_round_mode: i32,
    ) -> anyhow::Result<()> {
        let kv = KV_HEADS * HEAD_DIM;
        let check = |name: &str, len: usize, want: usize| {
            ensure!(len == want, "{name} has {len} elements, expected {want}");
            Ok(())
        };
        ensure!(
            rows > 0 && a.packed.num_slices > 0,
            "no rows or packed slices"
        );
        check(
            "slices",
            a.packed.slices.len(),
            a.packed.num_slices * PACKED_SLICE_WORDS,
        )?;
        ensure!(
            !a.packed.states.is_empty() && a.packed.states.len().is_multiple_of(BATCH_STATE_WORDS),
            "states has {} elements, not a positive multiple of {BATCH_STATE_WORDS}",
            a.packed.states.len()
        );
        for (name, len, want) in [
            ("k_raw", a.k_raw.len(), rows * kv),
            ("v_raw", a.v_raw.len(), rows * kv),
            ("k", a.k.len(), rows * kv),
            ("v", a.v.len(), rows * kv),
            ("q_raw", a.q_raw.len(), rows * Q_HEADS * HEAD_DIM),
            ("q", a.q.len(), rows * Q_HEADS * HEAD_DIM),
            ("q_scale", a.q_scale.len(), Q_HEADS * HEAD_DIM),
            ("r_raw", a.r_raw.len(), rows * Q_HEADS * REL_DIM),
            ("r", a.r.len(), rows * Q_HEADS * REL_DIM),
            ("r_scale", a.r_scale.len(), Q_HEADS * REL_DIM),
        ] {
            check(name, len, want)?;
        }
        let extent = bias_extent(a.bias.as_ref(), rows)?;
        let config = LaunchConfig {
            grid_dim: (
                POST_BLOCKS + if a.bias.is_some() { BIAS_BLOCKS } else { 0 },
                u32::try_from(rows).context("too many rows")?,
                1,
            ),
            block_dim: (POST_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&a.k_raw, stream).ptr(&a.v_raw, stream);
        match &a.conv {
            KvConvWeights::Static { k, v } => {
                check("k conv weight", k.len(), kv * CONV_TAPS)?;
                check("v conv weight", v.len(), kv * CONV_TAPS)?;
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
                check("k_dynamic", k_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("v_dynamic", v_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("k_static", k_static.len(), CONV_TAPS * kv)?;
                check("v_static", v_static.len(), CONV_TAPS * kv)?;
                args.u64(0)
                    .u64(0)
                    .ptr(k_dynamic, stream)
                    .ptr(v_dynamic, stream)
                    .ptr(*k_static, stream)
                    .ptr(*v_static, stream);
            }
        }
        let (log_scale, alpha, n_floor) = a.log_scale.map_or((0, 0.0, 1.0), |(al, fl)| (1, al, fl));
        let (mut k_out, mut v_out, mut q_out, mut r_out) = (a.k, a.v, a.q, a.r);
        let (table, mut bias) = a.bias.unzip();
        args.ptr(&a.q_raw, stream)
            .ptr(a.q_scale, stream)
            .ptr(&a.r_raw, stream)
            .ptr(a.r_scale, stream)
            .ptr_mut(&mut k_out, stream)
            .ptr_mut(&mut v_out, stream)
            .ptr_mut(&mut q_out, stream)
            .ptr_mut(&mut r_out, stream)
            .i32(log_scale)
            .f32(alpha)
            .f32(n_floor)
            .f32(a.qk_threshold)
            .f32(a.rel_threshold)
            .f32(a.eps)
            .opt(table, stream)
            .opt_mut(bias.as_mut(), stream)
            .i32(i32::try_from(extent)?)
            .ptr(&a.packed.states, stream)
            .ptr(&a.packed.slices, stream)
            .i32(i32::try_from(a.packed.num_slices)?)
            .i32(kv_round_mode);
        // SAFETY: the arguments match `attention_post_rows_packed_bf16`'s signature. Every
        // per-row buffer holds `rows` rows as checked above, `slices` holds `num_slices`
        // sorted `PackedSlice` entries covering `0..rows`, each entry's `state_idx` indexes a
        // live `[3, 1024]` K/V conv state pair in `states` (words 2 and 3), the kernel writes
        // no conv state, and before `pdl_wait` it reads only read-only weights.
        unsafe { args.launch_pdl(stream, &self.attention_post_rows_packed_bf16, config) }
    }

    /// Tree-verify variant of [`Self::attention_post_rows`]: row `r` sits at sequence
    /// position `*start + depth[r]` (for full-attention log scaling) and convolves its K/V
    /// windows from its 4 tree ancestors `conv_anc[r * 4 .. r * 4 + 4]`. Leaves `k_state`
    /// and `v_state` intact.
    pub fn attention_post_rows_tree(
        &self,
        stream: &CudaStream,
        a: AttentionPostRows<'_>,
        conv_anc: &CudaSlice<i32>,
        depth: &CudaSlice<u32>,
        rows: usize,
    ) -> anyhow::Result<()> {
        self.attention_post_rows_tree_rounded(stream, a, conv_anc, depth, rows, 0)
    }

    /// [`Self::attention_post_rows_tree`] with optional fused in-register NVFP4
    /// (`kv_round_mode == 1`) or NVFP4-G32 (`kv_round_mode == 4`) rounding on `k` and `v`.
    #[expect(
        clippy::too_many_lines,
        reason = "checks and pushes every kernel argument"
    )]
    pub fn attention_post_rows_tree_rounded(
        &self,
        stream: &CudaStream,
        a: AttentionPostRows<'_>,
        conv_anc: &CudaSlice<i32>,
        depth: &CudaSlice<u32>,
        rows: usize,
        kv_round_mode: i32,
    ) -> anyhow::Result<()> {
        let kv = KV_HEADS * HEAD_DIM;
        let check = |name: &str, len: usize, want: usize| {
            ensure!(len == want, "{name} has {len} elements, expected {want}");
            Ok(())
        };
        ensure!(rows > 0, "no rows");
        ensure!(
            a.batch.is_none(),
            "tree attention_post does not take a batch"
        );
        ensure!(
            conv_anc.len() >= rows * CONV_TAPS,
            "conv_anc has {} elements, need at least {}",
            conv_anc.len(),
            rows * CONV_TAPS
        );
        ensure!(
            depth.len() >= rows,
            "depth has {} elements, need at least {rows}",
            depth.len()
        );
        for (name, len) in [
            ("k_raw", a.k_raw.len()),
            ("v_raw", a.v_raw.len()),
            ("k", a.k.len()),
            ("v", a.v.len()),
        ] {
            check(name, len, rows * kv)?;
        }
        check("k_state", a.k_state.len(), (CONV_TAPS - 1) * kv)?;
        check("v_state", a.v_state.len(), (CONV_TAPS - 1) * kv)?;
        check("q_raw", a.q_raw.len(), rows * Q_HEADS * HEAD_DIM)?;
        check("q", a.q.len(), rows * Q_HEADS * HEAD_DIM)?;
        check("q_scale", a.q_scale.len(), Q_HEADS * HEAD_DIM)?;
        check("r_raw", a.r_raw.len(), rows * Q_HEADS * REL_DIM)?;
        check("r", a.r.len(), rows * Q_HEADS * REL_DIM)?;
        check("r_scale", a.r_scale.len(), Q_HEADS * REL_DIM)?;
        let extent = bias_extent(a.bias.as_ref(), rows)?;
        let config = LaunchConfig {
            grid_dim: (
                POST_BLOCKS + if a.bias.is_some() { BIAS_BLOCKS } else { 0 },
                u32::try_from(rows).context("too many rows")?,
                1,
            ),
            block_dim: (POST_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&a.k_raw, stream).ptr(&a.v_raw, stream);
        match &a.conv {
            KvConvWeights::Static { k, v } => {
                check("k conv weight", k.len(), kv * CONV_TAPS)?;
                check("v conv weight", v.len(), kv * CONV_TAPS)?;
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
                check("k_dynamic", k_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("v_dynamic", v_dynamic.len(), rows * KV_HEADS * CONV_TAPS)?;
                check("k_static", k_static.len(), CONV_TAPS * kv)?;
                check("v_static", v_static.len(), CONV_TAPS * kv)?;
                args.u64(0)
                    .u64(0)
                    .ptr(k_dynamic, stream)
                    .ptr(v_dynamic, stream)
                    .ptr(*k_static, stream)
                    .ptr(*v_static, stream);
            }
        }
        let (start, log_scale, alpha, n_floor) = match a.log_scale {
            Some((start, alpha, n_floor)) => {
                check("start", start.len(), 1)?;
                (Some(start), 1, alpha, n_floor)
            }
            None => (None, 0, 0.0, 1.0),
        };
        let (mut k_out, mut v_out, mut q_out, mut r_out) = (a.k, a.v, a.q, a.r);
        let (table, mut bias) = a.bias.unzip();
        args.ptr(a.k_state, stream)
            .ptr(a.v_state, stream)
            .ptr(&a.q_raw, stream)
            .ptr(a.q_scale, stream)
            .ptr(&a.r_raw, stream)
            .ptr(a.r_scale, stream)
            .ptr_mut(&mut k_out, stream)
            .ptr_mut(&mut v_out, stream)
            .ptr_mut(&mut q_out, stream)
            .ptr_mut(&mut r_out, stream)
            .opt(start.as_ref(), stream)
            .i32(log_scale)
            .f32(alpha)
            .f32(n_floor)
            .f32(a.qk_threshold)
            .f32(a.rel_threshold)
            .f32(a.eps)
            .opt(table, stream)
            .opt_mut(bias.as_mut(), stream)
            .i32(i32::try_from(extent)?)
            .ptr(conv_anc, stream)
            .ptr(depth, stream)
            .i32(kv_round_mode);
        // SAFETY: matches `attention_post_rows_tree_bf16`; every buffer is checked for
        // `rows` rows, `conv_anc` holds 4 valid ancestor indices per row (in `-3..rows`),
        // `depth` holds `rows` tree depths, and the kernel reads nothing non-weight before
        // `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.attention_post_rows_tree_bf16, config) }
    }
}
