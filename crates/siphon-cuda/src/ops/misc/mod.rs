//! Message-gate combine, casts and argmax (`src/ops/misc/misc.cu`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr as _, DevicePtrMut as _, LaunchConfig, PushKernelArg as _,
    sys::{CUdevice_attribute, CUfunction_attribute},
};
use half::bf16;

use crate::{
    gpu::{Cubins, DeviceIn, DeviceOut, KernelArgs, cubin},
    ops::{
        QuantDest, QuantFormat, linear::launch_by_value, linear_fp8::Fp8Matrix,
        routing::FUSED_MAX_CANDIDATES,
    },
};

/// Threads per block for the elementwise kernels.
const BLOCK: u32 = 256;
/// Upper bound on blocks for the grid-stride kernels.
const MAX_BLOCKS: usize = 1 << 16;
/// Threads per block of the argmax kernel, one block per row.
const ARGMAX_THREADS: u32 = 1024;
/// Threads per block of `argmax_partials`, one block per row.
const ARGMAX_PARTIALS_THREADS: u32 = 256;
/// Hidden width and message-gate rank of the model.
const HIDDEN: usize = 2304;
const GATE_RANK: usize = 64;
/// Blocks and threads of `message_gate_out_2304`: 72 output rows per block.
const GATE_OUT_BLOCKS: u32 = (HIDDEN / 72) as u32;
const GATE_OUT_THREADS: u32 = 288;
/// Blocks per gate of `message_gate_step` and `message_gate_rows`, `kGateCluster`.
const GATE_CLUSTER: u32 = 16;
/// Tile of `message_gate_out_rows_2304`: rows by output columns, with 256 threads.
const GATE_TILE_ROWS: usize = 64;
const GATE_TILE_COLS: usize = 64;
const GATE_TILE_THREADS: u32 = 256;

/// Block states a message rebuilt by [`Misc::message_gate_out_rows`] can mix.
const GATE_MAX_BLOCKS: usize = 5;
/// Rows of one cluster of [`Misc::message_gate_rows`], `gate_rows::kMaxRows` in the kernel.
const GATE_CLUSTER_ROWS: usize = 8;
/// Most rows of [`Misc::message_gate_rows`]: 32 clusters per gate.
pub const GATE_ROWS_MAX: usize = 32 * GATE_CLUSTER_ROWS;
/// Dynamic shared memory of `message_gate_rows_2304` (BF16: 2x5 down stages + forget/gain)
/// and `message_gate_rows_fp8_2304` (FP8: 2x3 down stages; forget/gain live in registers).
const GATE_ROWS_SMEM_BF16: u32 = 2 * 5 * 4096 + 2 * 144 * 64 * 2;
const GATE_ROWS_SMEM_FP8: u32 = 2 * 3 * 4096;
/// Gates [`Misc::message_gate_out`] runs in one launch.
pub const GATE_SLOTS: usize = 3;
const _: () = assert!(
    GATE_SLOTS == 3,
    "siphon::memory counts 3 gate outputs per verify launch"
);
/// Threads, values per thread and most blocks of `argmax_wide_f32`.
const ARGMAX_WIDE_THREADS: u32 = 256;
const ARGMAX_WIDE_PER_THREAD: usize = 2;
const ARGMAX_WIDE_BLOCKS: usize = 256;

/// One gate of [`Misc::message_gate_out`]: its forget and gain weights, and optionally the
/// weight of the norm after it and the normalized output.
pub struct GateSlot<'a> {
    /// Forget projection weight, BF16 `[2304, 64]`.
    pub forget: &'a CudaSlice<bf16>,
    /// Gain projection weight, BF16 `[2304, 64]`.
    pub gain: &'a CudaSlice<bf16>,
    /// Optional trailing RMS normalization weight and BF16 destination.
    pub norm: Option<(&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>)>,
}

/// One gate of [`Misc::message_gate_step`]: its weights, its down projection's input, and
/// optionally the weight of the norm after it and the normalized output.
pub struct GateStep<'a> {
    /// `[64, 4608]`, required when `fp8` is `None`.
    pub down_weight: Option<&'a CudaSlice<bf16>>,
    /// The normalized state and message side by side, BF16 `[4608]`.
    pub input: CudaView<'a, bf16>,
    /// Forget projection weight, BF16 `[2304, 64]`.
    pub forget: &'a CudaSlice<bf16>,
    /// Gain projection weight, BF16 `[2304, 64]`.
    pub gain: &'a CudaSlice<bf16>,
    /// FP8 copies of the down, forget and gain weights, which the gate then reads instead.
    /// Every gate of a launch has them or none does.
    pub fp8: Option<&'a [Fp8Matrix; 3]>,
    /// Optional trailing RMS normalization weight and BF16 destination.
    pub norm: Option<(&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>)>,
}

/// One gate of [`Misc::message_gate_rows`].
pub struct GateRowsSlot<'a> {
    /// `[64, 4608]`, required when `fp8` is `None`.
    pub down: Option<&'a CudaSlice<bf16>>,
    /// FP8 copies of `[down, forget, gain]`, which the gate reads instead. Every gate of a
    /// launch has them or none does.
    pub fp8: Option<&'a [Fp8Matrix; 3]>,
    /// `[2304, 64]` each (used when `fp8` is `None`).
    pub forget: &'a CudaSlice<bf16>,
    /// Gain projection weight, BF16 `[2304, 64]` (used when `fp8` is `None`).
    pub gain: &'a CudaSlice<bf16>,
    /// The down projection's input: the normalized state and the normalized message, BF16
    /// rows of 2304 with the row strides of [`Misc::message_gate_rows`].
    pub x_state: CudaView<'a, bf16>,
    /// Normalized message rows with the launch's input stride.
    pub x_message: CudaView<'a, bf16>,
    /// The gate's state, rows `h_stride` apart.
    pub h: CudaView<'a, f32>,
    /// Each row's message weights, as in [`MessageMix`].
    pub probs: CudaView<'a, f32>,
    /// The norm weight and the normalized output, `[rows, 2304]`.
    pub norm: (&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>),
    /// Optional pre-norm F32 output `[rows, 2304]` (required for BF16; optional for FP8).
    pub out: Option<CudaViewMut<'a, f32>>,
}

/// The launch shape [`GateRowsSlot::push`] checks a gate's buffers against.
struct GateRowsShape {
    rows: usize,
    nb: usize,
    probs_stride: usize,
    x_strides: [usize; 2],
    h_stride: usize,
}

impl GateRowsSlot<'_> {
    /// Checks the gate's buffers against `shape` and writes their pointers into slot `k`
    /// of `args`.
    fn push(
        &mut self,
        args: &mut GateRowsArgs,
        k: usize,
        shape: &GateRowsShape,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        let GateRowsShape {
            rows,
            nb,
            probs_stride,
            x_strides,
            h_stride,
        } = *shape;
        if self.fp8.is_none() {
            let down = self.down.context("BF16 down weight missing")?;
            check_len("down weight", down.len(), GATE_RANK * 2 * HIDDEN)?;
            check_len("forget", self.forget.len(), HIDDEN * GATE_RANK)?;
            check_len("gain", self.gain.len(), HIDDEN * GATE_RANK)?;
            ensure!(self.out.is_some(), "BF16 message_gate_rows requires out");
        }
        for (name, x, stride) in [
            ("x_state", &self.x_state, x_strides[0]),
            ("x_message", &self.x_message, x_strides[1]),
        ] {
            ensure!(
                x.len() >= (rows - 1) * stride + HIDDEN,
                "{name} has {} elements, too few for {rows} rows {stride} apart",
                x.len()
            );
        }
        ensure!(
            self.h.len() >= (rows - 1) * h_stride + HIDDEN,
            "h has {} elements, too few for {rows} rows {h_stride} apart",
            self.h.len()
        );
        ensure!(
            self.probs.len() > (rows - 1) * probs_stride + nb,
            "probs has {} elements, too few for {rows} rows {probs_stride} apart",
            self.probs.len()
        );
        check_len("norm weight", self.norm.0.len(), HIDDEN)?;
        check_len("normed", self.norm.1.len(), rows * HIDDEN)?;
        let out_ptr = match self.out.as_mut() {
            Some(out) => {
                check_len("out", out.len(), rows * HIDDEN)?;
                out.device_ptr_mut(stream).0
            }
            None => 0,
        };
        let (down, down_scale, forget, forget_scale, gain, gain_scale) = match self.fp8 {
            Some([d, f, g]) => {
                ensure!(
                    (d.rows(), d.k()) == (GATE_RANK, 2 * HIDDEN),
                    "FP8 down weight shape"
                );
                ensure!(
                    (f.rows(), f.k()) == (HIDDEN, GATE_RANK),
                    "FP8 forget weight shape"
                );
                ensure!(
                    (g.rows(), g.k()) == (HIDDEN, GATE_RANK),
                    "FP8 gain weight shape"
                );
                (
                    d.values().device_ptr(stream).0,
                    d.scales().device_ptr(stream).0,
                    f.values().device_ptr(stream).0,
                    f.scales().device_ptr(stream).0,
                    g.values().device_ptr(stream).0,
                    g.scales().device_ptr(stream).0,
                )
            }
            None => (
                self.down
                    .context("BF16 down weight missing")?
                    .device_ptr(stream)
                    .0,
                0,
                self.forget.device_ptr(stream).0,
                0,
                self.gain.device_ptr(stream).0,
                0,
            ),
        };
        let x_state = self.x_state.device_ptr(stream).0;
        let x_message = self.x_message.device_ptr(stream).0;
        ensure!(
            (down | forget | gain | x_state | x_message).is_multiple_of(16),
            "the gate weights and x must be 16-byte aligned"
        );
        args.g[k] = GateRowsGate {
            down,
            down_scale,
            forget,
            forget_scale,
            gain,
            gain_scale,
            x_state,
            x_message,
            h: self.h.device_ptr(stream).0,
            probs: self.probs.device_ptr(stream).0,
            norm_weight: self.norm.0.device_ptr(stream).0,
            normed: self.norm.1.device_ptr_mut(stream).0,
            out: out_ptr,
        };
        Ok(())
    }
}

/// One gate of [`GateRowsArgs`], as `gate_rows::Gate` in the kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateRowsGate {
    down: u64,
    down_scale: u64,
    forget: u64,
    forget_scale: u64,
    gain: u64,
    gain_scale: u64,
    x_state: u64,
    x_message: u64,
    h: u64,
    probs: u64,
    norm_weight: u64,
    normed: u64,
    out: u64,
}

/// Kernel parameter of `message_gate_rows_2304`, as `gate_rows::GateRowsArgs` in the
/// kernel.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateRowsArgs {
    g: [GateRowsGate; GATE_SLOTS],
    m: u64,
    blocks: u64,
    x_state_stride: i32,
    x_message_stride: i32,
    h_stride: i32,
    m_stride: i32,
    block_stride: i32,
    nb: i32,
    probs_stride: i32,
    rows: i32,
    eps: f32,
}

/// The partial results of [`Misc::argmax_wide_f32`].
pub struct ArgmaxScratch {
    vals: CudaSlice<f32>,
    idxs: CudaSlice<i32>,
    /// The kernel's block counter, 0 between launches.
    counter: CudaSlice<u32>,
}

impl ArgmaxScratch {
    /// Allocates partial values, indices, and a counter for wide argmax.
    ///
    /// # Errors
    ///
    /// Returns an error if allocating CUDA scratch fails.
    pub fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        Ok(Self {
            vals: stream.alloc_zeros(ARGMAX_WIDE_BLOCKS)?,
            idxs: stream.alloc_zeros(ARGMAX_WIDE_BLOCKS)?,
            counter: stream.alloc_zeros(1)?,
        })
    }
}

/// A message that [`Misc::message_gate_out_rows`] rebuilds from its depth-attention
/// candidates and the weights that [`crate::ops::routing::DepthRows::probs`] received:
/// the `nb` block states of `[rows, 2304]` each, one after another, and the weights of
/// each row `probs_stride` elements apart. The partial candidate is the `m` argument.
pub struct MessageMix<'a> {
    /// Consecutive F32 block states, each with shape `[rows, 2304]`.
    pub blocks: CudaView<'a, f32>,
    /// F32 weights for the block states followed by the partial candidate.
    pub probs: CudaView<'a, f32>,
    /// Stride between weight rows, in F32 elements.
    pub probs_stride: usize,
}

/// BF16-state counterpart of [`MessageMix`] for non-invariant prefill.
pub struct MessageMixBf16<'a> {
    /// Consecutive BF16 block states, each with shape `[rows, 2304]`.
    pub blocks: CudaView<'a, bf16>,
    /// F32 weights for the block states followed by the partial candidate.
    pub probs: CudaView<'a, f32>,
    /// Stride between weight rows, in F32 elements.
    pub probs_stride: usize,
}

/// The norm of [`Misc::message_gate_out_rows`]: its weight and the normalized rows.
pub type GateNorm<'a> = (&'a CudaSlice<bf16>, &'a mut dyn DeviceOut<bf16>);

/// Fused norm + quantization epilogue of [`Misc::message_gate_out_rows_quant`]: optional
/// BF16 normalized rows (skip when only quantized rows are read downstream) and the
/// quantized destination.
pub struct GateNormQuant<'a> {
    /// RMS normalization weight, BF16 `[2304]`.
    pub weight: &'a CudaSlice<bf16>,
    /// Optional destination for a BF16 copy of the normalized rows.
    pub normed: Option<CudaViewMut<'a, bf16>>,
    /// Destination for the quantized normalized rows.
    pub quant: QuantDest<'a>,
}

/// One gate of [`Misc::depth_gate_step`] or [`Misc::depth_gate_mlp_step`]: its weights,
/// the precomputed normalized message half (`[2304]` BF16) of its down projection's input,
/// and its trailing weighted RMSNorm weight and output (`[2304]` BF16).
pub struct DepthGateSlot<'a> {
    /// `[64, 4608]`, required when `fp8` is `None`.
    pub down_weight: Option<&'a CudaSlice<bf16>>,
    /// Precomputed normalized message half, BF16 `[2304]`.
    pub input_msg: CudaView<'a, bf16>,
    /// Forget projection weight, BF16 `[2304, 64]`.
    pub forget: &'a CudaSlice<bf16>,
    /// Gain projection weight, BF16 `[2304, 64]`.
    pub gain: &'a CudaSlice<bf16>,
    /// FP8 copies of the down, forget and gain weights.
    pub fp8: Option<&'a [Fp8Matrix; 3]>,
    /// Trailing RMS normalization weight, BF16 `[2304]`.
    pub norm_weight: &'a CudaSlice<bf16>,
    /// Destination for the normalized BF16 output.
    pub normed: CudaViewMut<'a, bf16>,
}

/// One slot of [`Misc::message_gate_out_rows_3`].
pub struct GateOut3Slot<'a> {
    /// The gate's down projection, BF16 `[rows, 64]`.
    pub down: CudaView<'a, bf16>,
    /// Forget projection weight, BF16 `[2304, 64]`.
    pub forget: &'a CudaSlice<bf16>,
    /// Gain projection weight, BF16 `[2304, 64]`.
    pub gain: &'a CudaSlice<bf16>,
    /// Weights for reconstructing the message, when block states are supplied.
    pub probs: Option<CudaView<'a, f32>>,
    /// Trailing RMS normalization weight, BF16 `[2304]`.
    pub norm_weight: &'a CudaSlice<bf16>,
    /// Destination for the normalized BF16 output.
    pub normed: Option<CudaViewMut<'a, bf16>>,
    /// Destination for quantized activation bytes.
    pub q_values: Option<CudaViewMut<'a, u8>>,
    /// Destination for quantized block-scale bytes.
    pub q_scales: Option<CudaViewMut<'a, u8>>,
}

/// State (`h`) and F32 intermediate scratch (`out`) layout for [`Misc::message_gate_out_rows_3`].
pub enum GateOut3Buffers<'a> {
    /// Sliding layers: all 3 slots share `h` (`[rows, 2304]`) and write to 3 disjoint
    /// `[rows, 2304]` F32 scratch slices (reusing `t.out` + `attention_inputs[mh..3*mh]`).
    Shared {
        /// Read-only state shared across the gates in each row.
        h: CudaView<'a, f32>,
        /// One pre-normalization F32 destination per gate.
        out: [CudaViewMut<'a, f32>; GATE_SLOTS],
    },
    /// Global layers: `h_and_out` (`[rows, 3, 2304]`, stride `3 * 2304`) holds each slot's
    /// input `h` and is overwritten in-place element-by-element by each thread with `out`.
    InPlace {
        /// Interleaved per-gate state, updated with the pre-normalization output.
        h_and_out: CudaViewMut<'a, f32>,
    },
}

/// BF16-state counterpart of [`GateOut3Buffers`] for non-invariant prefill.
pub enum GateOut3BuffersBf16<'a> {
    /// Sliding layers: all 3 slots share BF16 `h` (`[rows, 2304]`) and write to 3 disjoint
    /// `[rows, 2304]` BF16 scratch slices.
    Shared {
        /// Read-only BF16 state shared across the gates in each row.
        h: CudaView<'a, bf16>,
        /// One pre-normalization BF16 destination per gate.
        out: [CudaViewMut<'a, bf16>; GATE_SLOTS],
    },
    /// Global layers: `h_and_out` (`[rows, 3, 2304]` BF16) holds each slot's input `h`
    /// and is overwritten in-place with `out`.
    InPlace {
        /// Interleaved per-gate BF16 state, updated with the pre-normalization output.
        h_and_out: CudaViewMut<'a, bf16>,
    },
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateOut3KernelSlot {
    down: u64,
    forget: u64,
    gain: u64,
    h: u64,
    probs: u64,
    out: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateOut3Args {
    g: [GateOut3KernelSlot; GATE_SLOTS],
    m: u64,
    blocks: u64,
    h_stride: i32,
    m_stride: i32,
    out_stride: i32,
    block_stride: i32,
    nb: i32,
    probs_stride: i32,
    rows: i32,
    h_shared: i32,
    down_bias: [u64; GATE_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateNorm3KernelSlot {
    out: u64,
    norm_weight: u64,
    normed: u64,
    q_values: u64,
    q_scales: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GateNorm3Args {
    g: [GateNorm3KernelSlot; GATE_SLOTS],
    out_stride: i32,
    q_mode: i32,
    eps: f32,
}

/// Row-strip height for non-invariant BF16 message-gate out + norm pairs. Full-chunk
/// dispatch (`usize::MAX`) minimizes wave-tail drain across the 36x40 CTA grid on RTX 5090.
const GATE_STRIP_ROWS: usize = usize::MAX;

/// CUDA entry points for embeddings, message gates, and reductions.
#[derive(Debug)]
pub struct Misc {
    message_gate_combine_f32: CudaFunction,
    cast_f32_to_bf16: CudaFunction,
    cast_bf16_to_f32: CudaFunction,
    argmax_f32: CudaFunction,
    argmax_partials: CudaFunction,
    message_gate_out_2304: CudaFunction,
    message_gate_out_rows_2304: CudaFunction,
    message_gate_out_rows_bf16_2304: CudaFunction,
    message_gate_out_rows_3_2304: CudaFunction,
    message_gate_out_rows_3_bf16_2304: CudaFunction,
    message_gate_norm_rows_2304: CudaFunction,
    message_gate_norm_rows_bf16_2304: CudaFunction,
    message_gate_norm_quant_rows_2304: CudaFunction,
    message_gate_norm_quant_rows_bf16_2304: CudaFunction,
    message_gate_norm_rows_3_2304: CudaFunction,
    message_gate_norm_rows_3_bf16_2304: CudaFunction,
    argmax_wide_f32: CudaFunction,
    message_gate_step_2304: CudaFunction,
    message_gate_step_fp8_2304: CudaFunction,
    depth_gate_step_2304: CudaFunction,
    depth_gate_step_fp8_2304: CudaFunction,
    depth_gate_mlp_step_2304: CudaFunction,
    depth_gate_mlp_step_fp8_2304: CudaFunction,
    message_gate_rows_2304: CudaFunction,
    message_gate_rows_fp8_2304: CudaFunction,
    decode_prologue_2304: CudaFunction,
    sms: usize,
}

/// Launch shape for a grid-stride loop over `n` elements.
fn grid_stride(n: usize) -> LaunchConfig {
    let blocks = n.div_ceil(BLOCK as usize).clamp(1, MAX_BLOCKS);
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Loads a kernel compiled with a cluster of 16 blocks, above the portable limit of 8.
/// Builds without `cluster16` (`sm_89` or `SIPHON_CLUSTER16=0`) compile it without clusters.
fn cluster_function(
    ctx: &Arc<CudaContext>,
    module: &Arc<CudaModule>,
    name: &str,
    smem: u32,
) -> anyhow::Result<CudaFunction> {
    let f = module.load_function(name)?;
    if smem > 0 {
        f.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            i32::try_from(smem)?,
        )
        .with_context(|| format!("raising the shared memory of {name}"))?;
    }
    #[cfg(cluster16)]
    {
        f.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            1,
        )?;
        crate::gpu::check_cluster16_support(ctx, &f, name, GATE_OUT_THREADS, smem)?;
    }
    #[cfg(not(cluster16))]
    let _ = ctx;
    Ok(f)
}

fn check_len(name: &str, len: usize, want: usize) -> anyhow::Result<()> {
    ensure!(len == want, "{name} has {len} elements, expected {want}");
    Ok(())
}

impl Misc {
    /// Loads the miscellaneous kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "misc", cubin!("misc"))?;
        let sms = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        ensure!(
            sms >= GATE_CLUSTER as usize,
            "CUDA device has {sms} SMs; message-gate clusters require at least {GATE_CLUSTER}"
        );
        Ok(Self {
            message_gate_combine_f32: module.load_function("message_gate_combine_f32")?,
            cast_f32_to_bf16: module.load_function("cast_f32_to_bf16")?,
            cast_bf16_to_f32: module.load_function("cast_bf16_to_f32")?,
            argmax_f32: module.load_function("argmax_f32")?,
            argmax_partials: module.load_function("argmax_partials")?,
            message_gate_out_2304: module.load_function("message_gate_out_2304")?,
            message_gate_out_rows_2304: module.load_function("message_gate_out_rows_2304")?,
            message_gate_out_rows_bf16_2304: module
                .load_function("message_gate_out_rows_bf16_2304")?,
            message_gate_out_rows_3_2304: module.load_function("message_gate_out_rows_3_2304")?,
            message_gate_out_rows_3_bf16_2304: module
                .load_function("message_gate_out_rows_3_bf16_2304")?,
            message_gate_norm_rows_2304: module.load_function("message_gate_norm_rows_2304")?,
            message_gate_norm_rows_bf16_2304: module
                .load_function("message_gate_norm_rows_bf16_2304")?,
            message_gate_norm_quant_rows_2304: module
                .load_function("message_gate_norm_quant_rows_2304")?,
            message_gate_norm_quant_rows_bf16_2304: module
                .load_function("message_gate_norm_quant_rows_bf16_2304")?,
            message_gate_norm_rows_3_2304: module.load_function("message_gate_norm_rows_3_2304")?,
            message_gate_norm_rows_3_bf16_2304: module
                .load_function("message_gate_norm_rows_3_bf16_2304")?,
            argmax_wide_f32: module.load_function("argmax_wide_f32")?,
            message_gate_step_2304: cluster_function(ctx, &module, "message_gate_step_2304", 0)?,
            message_gate_step_fp8_2304: cluster_function(
                ctx,
                &module,
                "message_gate_step_fp8_2304",
                0,
            )?,
            depth_gate_step_2304: cluster_function(ctx, &module, "depth_gate_step_2304", 0)?,
            depth_gate_step_fp8_2304: cluster_function(
                ctx,
                &module,
                "depth_gate_step_fp8_2304",
                0,
            )?,
            depth_gate_mlp_step_2304: cluster_function(
                ctx,
                &module,
                "depth_gate_mlp_step_2304",
                0,
            )?,
            depth_gate_mlp_step_fp8_2304: cluster_function(
                ctx,
                &module,
                "depth_gate_mlp_step_fp8_2304",
                0,
            )?,
            message_gate_rows_2304: cluster_function(
                ctx,
                &module,
                "message_gate_rows_2304",
                GATE_ROWS_SMEM_BF16,
            )?,
            message_gate_rows_fp8_2304: cluster_function(
                ctx,
                &module,
                "message_gate_rows_fp8_2304",
                GATE_ROWS_SMEM_FP8,
            )?,
            decode_prologue_2304: module.load_function("decode_prologue_2304")?,
            sms,
        })
    }

    /// `out = (1 - tanh(f_pre)) * h + tanh(g_pre) * m`, the last step of `MessageGate`.
    ///
    /// All five slices have the same length, normally `[rows, 2304]`. `f_pre` and `g_pre`
    /// are the forget and gain projections before their tanh.
    pub fn message_gate_combine(
        &self,
        stream: &CudaStream,
        h: &impl DeviceIn<f32>,
        m: &impl DeviceIn<f32>,
        f_pre: &CudaSlice<f32>,
        g_pre: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> anyhow::Result<()> {
        let (h, m) = (h.view(), m.view());
        let n = h.len();
        check_len("m", m.len(), n)?;
        check_len("f_pre", f_pre.len(), n)?;
        check_len("g_pre", g_pre.len(), n)?;
        check_len("out", out.len(), n)?;
        let mut launch = stream.launch_builder(&self.message_gate_combine_f32);
        launch
            .arg(&h)
            .arg(&m)
            .arg(f_pre)
            .arg(g_pre)
            .arg(out)
            .arg(&n);
        // SAFETY: the arguments match `message_gate_combine_f32(const float*, const float*,
        // const float*, const float*, float*, size_t)`, and every slice holds `n` elements.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// Rounds each F32 value of `x` to BF16 in `out`, as MLX's `astype(mx.bfloat16)` does.
    pub fn cast_f32_to_bf16(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<bf16>,
    ) -> anyhow::Result<()> {
        let n = x.len();
        check_len("out", out.len(), n)?;
        let mut launch = stream.launch_builder(&self.cast_f32_to_bf16);
        launch.arg(x).arg(out).arg(&n);
        // SAFETY: the arguments match `cast_f32_to_bf16(const float*, uint16_t*, size_t)`; BF16
        // is passed as its 16 bits, and both slices hold `n` elements.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// Widens each BF16 value of `x` to F32 in `out`.
    pub fn cast_bf16_to_f32(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<bf16>,
        out: &mut CudaSlice<f32>,
    ) -> anyhow::Result<()> {
        let n = x.len();
        check_len("out", out.len(), n)?;
        let mut launch = stream.launch_builder(&self.cast_bf16_to_f32);
        launch.arg(x).arg(out).arg(&n);
        // SAFETY: the arguments match `cast_bf16_to_f32(const uint16_t*, float*, size_t)`; BF16
        // is passed as its 16 bits, and both slices hold `n` elements.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// Writes the index of the largest value in each row of `x` (shape `[rows, n]`) to `out`
    /// (shape `[rows]`). Ties go to the first index and NaN counts as the largest value, as in
    /// `mx.argmax`. Vectorized and launched with PDL.
    pub fn argmax_f32(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<i32>,
        n: usize,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        ensure!(n > 0, "n must be positive");
        ensure!(
            x.len().is_multiple_of(n),
            "x has {} elements, not a multiple of {n}",
            x.len()
        );
        let rows = x.len() / n;
        check_len("out", out.len(), rows)?;
        if rows == 0 {
            return Ok(());
        }
        let n_arg = i32::try_from(n).context("n too large")?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (ARGMAX_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream).ptr_mut(&mut out, stream).i32(n_arg);
        // SAFETY: the arguments match `argmax_f32(const float*, int*, int)`. `x` holds `rows`
        // rows of `n`, `out` holds `rows` elements, one per block, and the kernel reads
        // nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.argmax_f32, config) }
    }

    /// Second stage of the fused LM head greedy argmax: reduces `n` `(val, idx)` partials
    /// per row (row stride `stride`) into `out` (`[rows]`), launched with PDL.
    pub fn argmax_partials(
        &self,
        stream: &CudaStream,
        vals: &impl DeviceIn<f32>,
        idxs: &impl DeviceIn<i32>,
        out: &mut impl DeviceOut<i32>,
        n: usize,
        stride: usize,
    ) -> anyhow::Result<()> {
        let (vals, idxs, mut out) = (vals.view(), idxs.view(), out.view_mut());
        ensure!(n > 0, "n must be positive");
        ensure!(stride >= n, "stride {stride} < n {n}");
        let rows = out.len();
        ensure!(rows > 0, "no rows");
        ensure!(
            vals.len() >= rows * stride && idxs.len() >= rows * stride,
            "partials ({}, {}) need at least {} elements ({rows} x {stride})",
            vals.len(),
            idxs.len(),
            rows * stride
        );
        let n_arg = i32::try_from(n).context("n too large")?;
        let stride_arg = i32::try_from(stride).context("stride too large")?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (ARGMAX_PARTIALS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&vals, stream)
            .ptr(&idxs, stream)
            .ptr_mut(&mut out, stream)
            .i32(n_arg)
            .i32(stride_arg);
        // SAFETY: the arguments match `argmax_partials(const float*, const int*, int*, int,
        // int)`. `vals` and `idxs` hold at least `rows * stride` elements, `out` holds `rows`
        // elements, and the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.argmax_partials, config) }
    }

    /// The end of `MessageGate` for one row from its BF16 down projection: the forget and
    /// gain projections (BF16 weights `[2304, 64]` with an F32 input) and the combine into
    /// `out`, as [`Misc::message_gate_combine`] after the F32 GEMVs. Each row sums in the
    /// order of MLX's GEMV for k = 64; tanh is CUDA's `tanhf`.
    ///
    /// Runs up to three gates in one launch, one per entry of `slots`. Gate `s` reads
    /// `down[64 s..]`, `h[s * h_stride..]` and `m[2304 s..]`, and writes `out[2304 s..]`.
    /// With a norm, it also writes `normed = bf16(rms_norm(out) * weight)`, using
    /// `counter[s]`, which must hold 0; the kernel leaves it at 0.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn message_gate_out(
        &self,
        stream: &CudaStream,
        down: &impl DeviceIn<bf16>,
        slots: &mut [GateSlot<'_>],
        h: &impl DeviceIn<f32>,
        h_stride: usize,
        m: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<f32>,
        counter: &mut CudaSlice<u32>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let (down, h, m, mut out) = (down.view(), h.view(), m.view(), out.view_mut());
        let n = slots.len();
        ensure!(
            (1..=GATE_SLOTS).contains(&n),
            "{n} gates; one launch takes 1 to {GATE_SLOTS}"
        );
        check_len("down", down.len(), n * GATE_RANK)?;
        ensure!(
            h.len() >= (n - 1) * h_stride + HIDDEN,
            "h has {} elements, too few for {n} rows {h_stride} apart",
            h.len()
        );
        check_len("m", m.len(), n * HIDDEN)?;
        check_len("out", out.len(), n * HIDDEN)?;
        ensure!(counter.len() >= n, "counter needs {n} elements");
        for slot in &*slots {
            check_len("forget", slot.forget.len(), HIDDEN * GATE_RANK)?;
            check_len("gain", slot.gain.len(), HIDDEN * GATE_RANK)?;
            if let Some((weight, normed)) = &slot.norm {
                check_len("norm weight", weight.len(), HIDDEN)?;
                check_len("normed", normed.len(), HIDDEN)?;
            }
        }
        let config = LaunchConfig {
            grid_dim: (GATE_OUT_BLOCKS, u32::try_from(n)?, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&down, stream);
        for k in 0..GATE_SLOTS {
            args.ptr(slots[k.min(n - 1)].forget, stream);
        }
        for k in 0..GATE_SLOTS {
            args.ptr(slots[k.min(n - 1)].gain, stream);
        }
        args.ptr(&h, stream)
            .i32(i32::try_from(h_stride).context("h_stride too large")?)
            .ptr(&m, stream)
            .ptr_mut(&mut out, stream);
        for k in 0..GATE_SLOTS {
            args.opt(
                slots.get(k).and_then(|s| s.norm.as_ref()).map(|n| n.0),
                stream,
            );
        }
        for k in 0..GATE_SLOTS {
            args.opt_mut(
                slots
                    .get_mut(k)
                    .and_then(|s| s.norm.as_mut())
                    .map(|n| &mut n.1),
                stream,
            );
        }
        args.ptr_mut(counter, stream).f32(eps);
        // SAFETY: the arguments match `message_gate_out_2304`'s signature, every buffer has
        // the length checked above for the `n` gates of the grid's y dimension, a null
        // `normed` makes a gate skip the norm, and the kernel reads only weights before
        // `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.message_gate_out_2304, config) }
    }

    /// The whole `MessageGate` for one row and up to three gates in one launch: the down
    /// projection of each gate's input, rounded to BF16, then the end of
    /// [`Misc::message_gate_out`] from it. The down projection sums in another order than
    /// [`crate::ops::linear::Linear::gemv_bf16`], and the norm's sum of squares in another
    /// order than [`Misc::message_gate_out`]'s.
    ///
    /// Gate `k` reads `h[k * h_stride..]` and `m[2304 k..]` and writes `out[2304 k..]`.
    /// `down`, if given, receives the BF16 down projections, `[gates, 64]`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn message_gate_step(
        &self,
        stream: &CudaStream,
        gates: &mut [GateStep<'_>],
        h: &impl DeviceIn<f32>,
        h_stride: usize,
        m: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<f32>,
        down: Option<&mut CudaSlice<bf16>>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let (h, m, mut out) = (h.view(), m.view(), out.view_mut());
        let n = gates.len();
        ensure!(
            (1..=GATE_SLOTS).contains(&n),
            "{n} gates; one launch takes 1 to {GATE_SLOTS}"
        );
        ensure!(
            h.len() >= (n - 1) * h_stride + HIDDEN,
            "h has {} elements, too few for {n} rows {h_stride} apart",
            h.len()
        );
        check_len("m", m.len(), n * HIDDEN)?;
        check_len("out", out.len(), n * HIDDEN)?;
        if let Some(down) = &down {
            check_len("down", down.len(), n * GATE_RANK)?;
        }
        for gate in &*gates {
            if gate.fp8.is_none() {
                let down = gate.down_weight.context("BF16 down weight missing")?;
                check_len("down weight", down.len(), GATE_RANK * 2 * HIDDEN)?;
            }
            check_len("input", gate.input.len(), 2 * HIDDEN)?;
            check_len("forget", gate.forget.len(), HIDDEN * GATE_RANK)?;
            check_len("gain", gate.gain.len(), HIDDEN * GATE_RANK)?;
            if let Some([down, forget, gain]) = gate.fp8 {
                ensure!(
                    (down.rows(), down.k()) == (GATE_RANK, 2 * HIDDEN)
                        && [forget, gain]
                            .iter()
                            .all(|m| (m.rows(), m.k()) == (HIDDEN, GATE_RANK)),
                    "FP8 gate weight shapes"
                );
            }
            if let Some((weight, normed)) = &gate.norm {
                check_len("norm weight", weight.len(), HIDDEN)?;
                check_len("normed", normed.len(), HIDDEN)?;
            }
        }
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, u32::try_from(n)?, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        let fp8 = push_gate_weights(&mut args, gates, stream)?;
        args.ptr(&h, stream)
            .i32(i32::try_from(h_stride).context("h_stride too large")?)
            .ptr(&m, stream)
            .ptr_mut(&mut out, stream);
        for k in 0..GATE_SLOTS {
            args.opt(
                gates.get(k).and_then(|g| g.norm.as_ref()).map(|n| n.0),
                stream,
            );
        }
        for k in 0..GATE_SLOTS {
            args.opt_mut(
                gates
                    .get_mut(k)
                    .and_then(|g| g.norm.as_mut())
                    .map(|n| &mut n.1),
                stream,
            );
        }
        args.opt_mut(down, stream).f32(eps);
        let function = if fp8 {
            &self.message_gate_step_fp8_2304
        } else {
            &self.message_gate_step_2304
        };
        // SAFETY: the arguments match `message_gate_step_2304`'s signature, or with FP8
        // weights `message_gate_step_fp8_2304`'s, every buffer has the length checked above
        // for the `n` gates of the grid's y dimension, the grid is one cluster of 16 blocks
        // per gate as the kernel is compiled, a null `normed` makes a gate skip the norm, and
        // the kernel reads only weights before `pdl_wait`.
        unsafe { args.launch_pdl(stream, function, config) }
    }

    /// Fused pre-attention depth attention + 3 message gates (Q, K, V) + weighted RMSNorms
    /// for B=1 decode, in one `(16, 3, 1)` cluster launch. Eliminates the intermediate global
    /// writes/reads of `attention_inputs`, the state halves of `gate.inputs`, and `gated`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused kernel signature"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "validates buffers and mirrors the kernel signature"
    )]
    pub fn depth_gate_step(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_bf16: &CudaView<'_, bf16>,
        mut normed_partial: Option<CudaViewMut<'_, f32>>,
        queries: &CudaView<'_, f32>,
        q_stride: usize,
        gates: &mut [DepthGateSlot<'_>; GATE_SLOTS],
        m: &impl DeviceIn<f32>,
        mut out: Option<CudaViewMut<'_, f32>>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let m = m.view();
        ensure!(
            blocks.len().is_multiple_of(HIDDEN),
            "blocks has {} elements, not a multiple of {HIDDEN}",
            blocks.len()
        );
        let nb = blocks.len() / HIDDEN;
        ensure!(
            nb < FUSED_MAX_CANDIDATES,
            "{nb} blocks; at most {} fit",
            FUSED_MAX_CANDIDATES - 1
        );
        check_len("partial_bf16", partial_bf16.len(), HIDDEN)?;
        if let Some(np) = &normed_partial {
            check_len("normed_partial", np.len(), HIDDEN)?;
        }
        ensure!(
            queries.len() >= (GATE_SLOTS - 1) * q_stride + HIDDEN,
            "queries has {} elements, too few for {GATE_SLOTS} slots {q_stride} apart",
            queries.len()
        );
        check_len("m", m.len(), GATE_SLOTS * HIDDEN)?;
        if let Some(out) = &out {
            check_len("out", out.len(), GATE_SLOTS * HIDDEN)?;
        }
        let fp8 = gates[0].fp8.is_some();
        for gate in gates.iter() {
            ensure!(
                gate.fp8.is_some() == fp8,
                "every gate of a launch has FP8 weights or none does"
            );
            if !fp8 {
                let down = gate.down_weight.context("BF16 down weight missing")?;
                check_len("down weight", down.len(), GATE_RANK * 2 * HIDDEN)?;
            }
            check_len("input_msg", gate.input_msg.len(), HIDDEN)?;
            check_len("forget", gate.forget.len(), HIDDEN * GATE_RANK)?;
            check_len("gain", gate.gain.len(), HIDDEN * GATE_RANK)?;
            check_len("norm weight", gate.norm_weight.len(), HIDDEN)?;
            check_len("normed", gate.normed.len(), HIDDEN)?;
            if let Some([down, forget, gain]) = gate.fp8 {
                ensure!(
                    (down.rows(), down.k()) == (GATE_RANK, 2 * HIDDEN)
                        && [forget, gain]
                            .iter()
                            .all(|w| (w.rows(), w.k()) == (HIDDEN, GATE_RANK)),
                    "FP8 gate weight shapes"
                );
            }
        }
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, GATE_SLOTS as u32, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(blocks, stream)
            .i32(i32::try_from(nb)?)
            .ptr(partial_bf16, stream)
            .opt_mut(normed_partial.as_mut(), stream)
            .ptr(queries, stream)
            .i32(i32::try_from(q_stride)?);
        if fp8 {
            for matrix in 0..3 {
                for g in gates.iter() {
                    args.ptr(&g.fp8.context("FP8 gate")?[matrix].values(), stream);
                }
                for g in gates.iter() {
                    args.ptr(&g.fp8.context("FP8 gate")?[matrix].scales(), stream);
                }
                if matrix == 0 {
                    for g in gates.iter() {
                        args.ptr(&g.input_msg, stream);
                    }
                }
            }
        } else {
            for g in gates.iter() {
                args.ptr(g.down_weight.context("BF16 down weight missing")?, stream);
            }
            for g in gates.iter() {
                args.ptr(&g.input_msg, stream);
            }
            for g in gates.iter() {
                args.ptr(g.forget, stream);
            }
            for g in gates.iter() {
                args.ptr(g.gain, stream);
            }
        }
        args.ptr(&m, stream).opt_mut(out.as_mut(), stream);
        for g in gates.iter() {
            args.ptr(g.norm_weight, stream);
        }
        for g in gates.iter_mut() {
            args.ptr_mut(&mut g.normed, stream);
        }
        args.f32(eps).f32((HIDDEN as f32).sqrt().recip());
        let function = if fp8 {
            &self.depth_gate_step_fp8_2304
        } else {
            &self.depth_gate_step_2304
        };
        // SAFETY: the arguments match `depth_gate_step[_fp8]_2304`, every buffer has the
        // length checked above, the grid is 3 clusters of 16 blocks, and the kernel reads
        // only read-only weights before `pdl_wait`.
        unsafe { args.launch_pdl(stream, function, config) }
    }

    /// Fused pre-MLP micro-chain for gated B=1 decode visits WITHOUT router:
    /// post-attention `short_conv_residual`, 1-query depth attention, MLP message gate, and
    /// weighted RMSNorm into `gate.normed` (`mlp_x`) in one 16-block cluster, leaving
    /// `moe_router_step_2304` separate so its router weight loads overlap via PDL.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused kernel signature"
    )]
    pub fn depth_gate_mlp_step(
        &self,
        stream: &CudaStream,
        blocks: &CudaView<'_, f32>,
        partial_x: &CudaView<'_, bf16>,
        conv_weight: &CudaSlice<bf16>,
        mut conv_state: CudaViewMut<'_, f32>,
        conv_hidden: Option<&CudaView<'_, bf16>>,
        mut residual: CudaViewMut<'_, f32>,
        query: &CudaView<'_, f32>,
        gate: &mut DepthGateSlot<'_>,
        m: &impl DeviceIn<f32>,
        mut out: Option<CudaViewMut<'_, f32>>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let m = m.view();
        ensure!(
            blocks.len().is_multiple_of(HIDDEN),
            "blocks has {} elements, not a multiple of {HIDDEN}",
            blocks.len()
        );
        let nb = blocks.len() / HIDDEN;
        ensure!(
            nb < FUSED_MAX_CANDIDATES,
            "{nb} blocks; at most {} fit",
            FUSED_MAX_CANDIDATES - 1
        );
        check_len("partial_x", partial_x.len(), HIDDEN)?;
        check_len("conv_weight", conv_weight.len(), 4 * HIDDEN)?;
        check_len("conv_state", conv_state.len(), 3 * HIDDEN)?;
        if let Some(h) = conv_hidden {
            check_len("conv_hidden", h.len(), HIDDEN)?;
        }
        check_len("residual", residual.len(), HIDDEN)?;
        check_len("query", query.len(), HIDDEN)?;
        if gate.fp8.is_none() {
            let down = gate.down_weight.context("BF16 down weight missing")?;
            check_len("down weight", down.len(), GATE_RANK * 2 * HIDDEN)?;
        }
        check_len("input_msg", gate.input_msg.len(), HIDDEN)?;
        check_len("forget", gate.forget.len(), HIDDEN * GATE_RANK)?;
        check_len("gain", gate.gain.len(), HIDDEN * GATE_RANK)?;
        check_len("norm weight", gate.norm_weight.len(), HIDDEN)?;
        check_len("normed", gate.normed.len(), HIDDEN)?;
        check_len("m", m.len(), HIDDEN)?;
        if let Some(out) = &out {
            check_len("out", out.len(), HIDDEN)?;
        }
        if let Some([down, forget, gain]) = gate.fp8 {
            ensure!(
                (down.rows(), down.k()) == (GATE_RANK, 2 * HIDDEN)
                    && [forget, gain]
                        .iter()
                        .all(|w| (w.rows(), w.k()) == (HIDDEN, GATE_RANK)),
                "FP8 gate weight shapes"
            );
        }
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, 1, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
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
            .ptr(query, stream);
        let fp8 = gate.fp8.is_some();
        if let Some([down, forget, gain]) = gate.fp8 {
            args.ptr(&down.values(), stream)
                .ptr(&down.scales(), stream)
                .ptr(&gate.input_msg, stream)
                .ptr(&forget.values(), stream)
                .ptr(&forget.scales(), stream)
                .ptr(&gain.values(), stream)
                .ptr(&gain.scales(), stream);
        } else {
            args.ptr(
                gate.down_weight.context("BF16 down weight missing")?,
                stream,
            )
            .ptr(&gate.input_msg, stream)
            .ptr(gate.forget, stream)
            .ptr(gate.gain, stream);
        }
        args.ptr(&m, stream)
            .opt_mut(out.as_mut(), stream)
            .ptr(gate.norm_weight, stream)
            .ptr_mut(&mut gate.normed, stream)
            .f32(eps)
            .f32((HIDDEN as f32).sqrt().recip());
        let function = if fp8 {
            &self.depth_gate_mlp_step_fp8_2304
        } else {
            &self.depth_gate_mlp_step_2304
        };
        // SAFETY: the arguments match `depth_gate_mlp_step[_fp8]_2304`, every buffer has the
        // length checked above, the grid is one cluster of 16 blocks, and the kernel reads
        // only read-only weights before `pdl_wait`.
        unsafe { args.launch_pdl(stream, function, config) }
    }

    /// The start of a decode step in one launch: the embedding row of token `ids[0]` from
    /// `table` (`[vocab, 2304]`; a zero row for an id outside it), its RMS norm with
    /// `embed_norm` into `hidden`, and from `hidden` the first layer's attention inputs: its
    /// unweighted RMS norm into `normed` (F32) and its RMS norm with `input_norm` into
    /// `input`. Equals `Elementwise::embedding`, then `Norm::rms_norm`,
    /// `Norm::unweighted_rms_norm_bf16` and `Norm::rms_norm` again, bit for bit.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn decode_prologue(
        &self,
        stream: &CudaStream,
        ids: &CudaSlice<i32>,
        table: &CudaSlice<bf16>,
        embed_norm: &CudaSlice<bf16>,
        input_norm: &CudaSlice<bf16>,
        hidden: &mut CudaSlice<bf16>,
        normed: &mut impl DeviceOut<f32>,
        input: &mut CudaSlice<bf16>,
        eps: f32,
    ) -> anyhow::Result<()> {
        let mut normed = normed.view_mut();
        ensure!(!ids.is_empty(), "no token id");
        ensure!(
            table.len().is_multiple_of(HIDDEN) && !table.is_empty(),
            "table has {} elements, not whole rows of {HIDDEN}",
            table.len()
        );
        let vocab = i32::try_from(table.len() / HIDDEN).context("table has too many rows")?;
        for (name, len) in [
            ("embed_norm", embed_norm.len()),
            ("input_norm", input_norm.len()),
            ("hidden", hidden.len()),
            ("normed", normed.len()),
            ("input", input.len()),
        ] {
            check_len(name, len, HIDDEN)?;
        }
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: ((HIDDEN / 4) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(ids, stream)
            .ptr(table, stream)
            .i32(vocab)
            .ptr(embed_norm, stream)
            .ptr(input_norm, stream)
            .ptr_mut(hidden, stream)
            .ptr_mut(&mut normed, stream)
            .ptr_mut(input, stream)
            .f32(eps);
        // SAFETY: the arguments match `decode_prologue_2304(const int*, const bf16*, int, const
        // bf16*, const bf16*, bf16*, float*, bf16*, float)`, every buffer has the length
        // checked above, the kernel reads only rows of `table` below `vocab`, and it reads
        // only the norm weights before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.decode_prologue_2304, config) }
    }

    /// The index of the largest of the values of one long F32 row `x`, as
    /// [`Misc::argmax_f32`] with one row, over many blocks.
    pub fn argmax_wide_f32(
        &self,
        stream: &CudaStream,
        x: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<i32>,
        scratch: &mut ArgmaxScratch,
    ) -> anyhow::Result<()> {
        let (x, mut out) = (x.view(), out.view_mut());
        ensure!(!x.is_empty(), "x is empty");
        check_len("out", out.len(), 1)?;
        let n = i32::try_from(x.len()).context("x too long")?;
        let blocks = x
            .len()
            .div_ceil(4 * ARGMAX_WIDE_PER_THREAD * ARGMAX_WIDE_THREADS as usize)
            .min(ARGMAX_WIDE_BLOCKS);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks)?, 1, 1),
            block_dim: (ARGMAX_WIDE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .i32(n)
            .ptr_mut(&mut scratch.vals, stream)
            .ptr_mut(&mut scratch.idxs, stream)
            .ptr_mut(&mut scratch.counter, stream)
            .ptr_mut(&mut out, stream);
        // SAFETY: the arguments match `argmax_wide_f32(const float*, int, float*, int*,
        // unsigned*, int*)`, the scratch holds a partial for each of the at most 256 blocks,
        // a fresh buffer is 256-byte aligned, and the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.argmax_wide_f32, config) }
    }

    /// The whole `MessageGate` for the `rows` rows (1 to [`GATE_ROWS_MAX`]) of a chunk and
    /// 1 to 3 gates in one launch: each gate's down projection of its state and message
    /// side by side (their rows `x_state_stride` and `x_message_stride` apart), its outputs with the
    /// message rebuilt from `mix` (`m` being the partial candidate, rows `m_stride` apart),
    /// and their norm. It sums as the multi-row down product of
    /// [`crate::ops::linear_rows::LinearRows`] followed by [`Misc::message_gate_out_rows`]
    /// with its norm, so the results are the same bit for bit, and each row's result
    /// depends on that row only.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn message_gate_rows(
        &self,
        stream: &CudaStream,
        gates: &mut [GateRowsSlot<'_>],
        [x_state_stride, x_message_stride]: [usize; 2],
        h_stride: usize,
        (m, m_stride): (&impl DeviceIn<f32>, usize),
        blocks: &CudaView<'_, f32>,
        probs_stride: usize,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let m = m.view();
        let n = gates.len();
        ensure!(
            (1..=GATE_SLOTS).contains(&n),
            "{n} gates; one launch takes 1 to {GATE_SLOTS}"
        );
        ensure!(
            (1..=GATE_ROWS_MAX).contains(&rows),
            "{rows} rows, expected 1 to {GATE_ROWS_MAX}"
        );
        let fp8 = gates[0].fp8.is_some();
        let block_len = rows * HIDDEN;
        ensure!(
            blocks.len().is_multiple_of(block_len),
            "blocks has {} elements, not a multiple of {rows} x {HIDDEN}",
            blocks.len()
        );
        let nb = blocks.len() / block_len;
        ensure!(
            nb <= GATE_MAX_BLOCKS,
            "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
        );
        ensure!(
            m_stride >= HIDDEN
                && m_stride.is_multiple_of(2)
                && m.len() >= (rows - 1) * m_stride + HIDDEN,
            "m has {} elements, too few for {rows} even rows {m_stride} apart",
            m.len()
        );
        ensure!(
            h_stride >= HIDDEN && h_stride.is_multiple_of(2),
            "h_stride {h_stride} is odd or below {HIDDEN}"
        );
        ensure!(
            probs_stride > nb,
            "probs_stride {probs_stride} holds no {} weights",
            nb + 1
        );
        ensure!(
            [x_state_stride, x_message_stride]
                .iter()
                .all(|&s| s >= HIDDEN && s.is_multiple_of(8)),
            "x strides must be multiples of 8, at least {HIDDEN}"
        );
        let mut args = GateRowsArgs {
            m: m.device_ptr(stream).0,
            blocks: blocks.device_ptr(stream).0,
            x_state_stride: i32::try_from(x_state_stride)?,
            x_message_stride: i32::try_from(x_message_stride)?,
            h_stride: i32::try_from(h_stride)?,
            m_stride: i32::try_from(m_stride)?,
            block_stride: i32::try_from(block_len)?,
            nb: i32::try_from(nb)?,
            probs_stride: i32::try_from(probs_stride)?,
            rows: i32::try_from(rows)?,
            eps,
            ..GateRowsArgs::default()
        };
        let shape = GateRowsShape {
            rows,
            nb,
            probs_stride,
            x_strides: [x_state_stride, x_message_stride],
            h_stride,
        };
        for (k, gate) in gates.iter_mut().enumerate() {
            ensure!(
                gate.fp8.is_some() == fp8,
                "every gate of a launch has FP8 weights or none does"
            );
            gate.push(&mut args, k, &shape, stream)?;
        }
        let (function, smem) = if fp8 {
            (&self.message_gate_rows_fp8_2304, GATE_ROWS_SMEM_FP8)
        } else {
            (&self.message_gate_rows_2304, GATE_ROWS_SMEM_BF16)
        };
        let total_groups = rows.div_ceil(GATE_CLUSTER_ROWS);
        let wave_clusters = (self.sms / GATE_CLUSTER as usize).max(1);
        let cap_z = if n == 3 { 3 } else { 8 / n };
        let max_z = (wave_clusters / n).clamp(1, cap_z);
        let grid_z = total_groups.min(max_z);
        let config = LaunchConfig {
            grid_dim: (GATE_CLUSTER, u32::try_from(n)?, u32::try_from(grid_z)?),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: smem,
        };
        // SAFETY: `args` has the layout of `gate_rows::GateRowsArgs`. The checks above size every
        // buffer for `rows` rows of the `n` gates of the grid's y dimension, the message
        // weights for `nb` block states, and the grid is one cluster of 16 blocks per gate
        // and 8 rows as the kernel is compiled, with its dynamic shared memory. The kernel reads only
        // weights before `pdl_wait`.
        unsafe { launch_by_value(stream, function, config, &args, true) }
    }

    /// Launches `message_gate_out_rows_2304` (without the trailing RMSNorm).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    fn launch_message_gate_out_rows(
        &self,
        stream: &CudaStream,
        down: &CudaView<'_, bf16>,
        down_bias: Option<&CudaView<'_, bf16>>,
        forget: &CudaSlice<bf16>,
        gain: &CudaSlice<bf16>,
        (h, h_stride): (&CudaView<'_, f32>, usize),
        (m, m_stride): (&CudaView<'_, f32>, usize),
        mix: Option<&MessageMix<'_>>,
        out: &mut CudaViewMut<'_, f32>,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(rows > 0, "no rows");
        check_len("down", down.len(), rows * GATE_RANK)?;
        if let Some(bias) = down_bias {
            check_len("down_bias", bias.len(), rows * GATE_RANK)?;
        }
        check_len("forget", forget.len(), HIDDEN * GATE_RANK)?;
        check_len("gain", gain.len(), HIDDEN * GATE_RANK)?;
        for (name, len, stride) in [("h", h.len(), h_stride), ("m", m.len(), m_stride)] {
            ensure!(
                stride >= HIDDEN && len >= (rows - 1) * stride + HIDDEN,
                "{name} has {len} elements, too few for {rows} rows {stride} apart"
            );
            // The kernel reads pairs of floats.
            ensure!(stride.is_multiple_of(2), "{name} stride {stride} is odd");
        }
        check_len("out", out.len(), rows * HIDDEN)?;
        let block_len = rows * HIDDEN;
        if let Some(mix) = mix {
            ensure!(
                !mix.blocks.is_empty() && mix.blocks.len().is_multiple_of(block_len),
                "blocks has {} elements, not a positive multiple of {rows} x {HIDDEN}",
                mix.blocks.len()
            );
            let nb = mix.blocks.len() / block_len;
            ensure!(
                nb <= GATE_MAX_BLOCKS,
                "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
            );
            ensure!(
                mix.probs_stride > nb && mix.probs.len() > (rows - 1) * mix.probs_stride + nb,
                "probs has {} elements, too few for {rows} rows of {} weights {} apart",
                mix.probs.len(),
                nb + 1,
                mix.probs_stride
            );
        }
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(HIDDEN / GATE_TILE_COLS)?,
                u32::try_from(rows.div_ceil(GATE_TILE_ROWS)).context("too many rows")?,
                1,
            ),
            block_dim: (GATE_TILE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(down, stream)
            .opt(down_bias, stream)
            .ptr(forget, stream)
            .ptr(gain, stream)
            .ptr(h, stream)
            .i32(i32::try_from(h_stride)?)
            .ptr(m, stream)
            .i32(i32::try_from(m_stride)?);
        match mix {
            Some(mix) => args
                .ptr(&mix.blocks, stream)
                .i32(i32::try_from(block_len)?)
                .i32(i32::try_from(mix.blocks.len() / block_len)?)
                .ptr(&mix.probs, stream)
                .i32(i32::try_from(mix.probs_stride)?),
            None => args.u64(0).i32(0).i32(0).u64(0).i32(0),
        };
        args.ptr_mut(out, stream)
            .i32(i32::try_from(rows).context("too many rows")?);
        // SAFETY: the arguments match `message_gate_out_rows_2304(const bf16*, const bf16*,
        // const bf16*, const bf16*, const float*, int, const float*, int, const float*, int, int,
        // const float*, int, float*, int)`, every buffer holds `rows` rows as checked above, a
        // null `probs` leaves `blocks` unread, the grid covers the rows in tiles of 64 (the kernel
        // skips rows past `rows`), and it reads only weights before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.message_gate_out_rows_2304, config) }
    }

    /// [`Misc::message_gate_out`] for each of the `rows` rows of a chunk: `down`
    /// `[rows, 64]`, `out` `[rows, 2304]`, and the rows of `h` and `m` `h_stride` and
    /// `m_stride` elements apart. With `norm` set to `(weight, normed)`, `normed` is
    /// `[rows, 2304]`. With `mix`, the message is rebuilt from its candidates, `m` being the
    /// partial one. The products with the down projection run on tensor cores, so results
    /// differ from a single-row call's by F32 rounding.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn message_gate_out_rows(
        &self,
        stream: &CudaStream,
        down: &impl DeviceIn<bf16>,
        down_bias: Option<&CudaView<'_, bf16>>,
        forget: &CudaSlice<bf16>,
        gain: &CudaSlice<bf16>,
        (h, h_stride): (&impl DeviceIn<f32>, usize),
        (m, m_stride): (&impl DeviceIn<f32>, usize),
        mix: Option<&MessageMix<'_>>,
        out: &mut impl DeviceOut<f32>,
        norm: Option<GateNorm<'_>>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let (down, h, m, mut out) = (down.view(), h.view(), m.view(), out.view_mut());
        self.launch_message_gate_out_rows(
            stream,
            &down,
            down_bias,
            forget,
            gain,
            (&h, h_stride),
            (&m, m_stride),
            mix,
            &mut out,
            rows,
        )?;
        let Some((weight, normed)) = norm else {
            return Ok(());
        };
        let mut normed = normed.view_mut();
        check_len("norm weight", weight.len(), HIDDEN)?;
        check_len("normed", normed.len(), rows * HIDDEN)?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&out, stream)
            .ptr(weight, stream)
            .ptr_mut(&mut normed, stream)
            .f32(eps);
        // SAFETY: the arguments match `message_gate_norm_rows_2304(const float*, const bf16*,
        // bf16*, float)`, out and normed hold `rows` rows of 2304, the grid has one block per
        // row, and the kernel reads only the norm weight before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.message_gate_norm_rows_2304, config) }
    }

    /// [`Misc::message_gate_out_rows`] whose trailing RMSNorm fuses MXFP8 or NVFP4 activation
    /// quantization directly from registers into `norm.quant` (and optionally writes BF16
    /// `norm.normed`). Matches [`Self::message_gate_out_rows`] followed by the standalone
    /// quantizer bit for bit.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    pub fn message_gate_out_rows_quant(
        &self,
        stream: &CudaStream,
        down: &impl DeviceIn<bf16>,
        down_bias: Option<&CudaView<'_, bf16>>,
        forget: &CudaSlice<bf16>,
        gain: &CudaSlice<bf16>,
        (h, h_stride): (&impl DeviceIn<f32>, usize),
        (m, m_stride): (&impl DeviceIn<f32>, usize),
        mix: Option<&MessageMix<'_>>,
        out: &mut impl DeviceOut<f32>,
        mut norm: GateNormQuant<'_>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let (down, h, m, mut out) = (down.view(), h.view(), m.view(), out.view_mut());
        check_len("norm weight", norm.weight.len(), HIDDEN)?;
        if let Some(normed) = &norm.normed {
            check_len("normed", normed.len(), rows * HIDDEN)?;
        }
        norm.quant.check(rows, HIDDEN)?;
        self.launch_message_gate_out_rows(
            stream,
            &down,
            down_bias,
            forget,
            gain,
            (&h, h_stride),
            (&m, m_stride),
            mix,
            &mut out,
            rows,
        )?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&out, stream)
            .ptr(norm.weight, stream)
            .opt_mut(norm.normed.as_mut(), stream)
            .ptr_mut(&mut norm.quant.values, stream)
            .ptr_mut(&mut norm.quant.scales, stream)
            .opt_mut(norm.quant.outer.as_mut(), stream)
            .i32(norm.quant.format.mode())
            .f32(eps);
        // SAFETY: the arguments match `message_gate_norm_quant_rows_2304(const float*, const
        // bf16*, bf16*, u8*, u8*, float*, int, float)`, all buffers hold `rows` rows of 2304
        // as checked above, and the kernel reads only `norm_weight` before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.message_gate_norm_quant_rows_2304, config) }
    }

    /// 3-slot batched `message_gate_out_rows` + `message_gate_norm[_quant]_rows` for the
    /// three attention-side message gates (Q, K, V). Reads shared `blocks` and `m` (and `h`
    /// on sliding layers) once across all three slots, pins the F32 intermediates in L2 via
    /// `L2::evict_first` on the inputs, and runs the 3 trailing RMSNorm (+ optional MXFP8)
    /// passes in one grid `(rows, 3, 1)` launch. Bit-identical to 3 sequential calls of
    /// [`Self::message_gate_out_rows`] / [`Self::message_gate_out_rows_quant`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched kernel signature"
    )]
    #[expect(clippy::too_many_lines, reason = "validates and packs 3 gate slots")]
    pub fn message_gate_out_rows_3(
        &self,
        stream: &CudaStream,
        slots: &mut [GateOut3Slot<'_>; GATE_SLOTS],
        down_bias: Option<&[CudaView<'_, bf16>; GATE_SLOTS]>,
        buffers: &mut GateOut3Buffers<'_>,
        (m, m_stride): (&impl DeviceIn<f32>, usize),
        mix_blocks: Option<&CudaView<'_, f32>>,
        probs_stride: usize,
        quant_format: Option<QuantFormat>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(rows > 0, "no rows");
        let m = m.view();
        ensure!(
            m_stride >= HIDDEN
                && m_stride.is_multiple_of(2)
                && m.len() >= (rows - 1) * m_stride + HIDDEN,
            "m has {} elements, too few for {rows} even rows {m_stride} apart",
            m.len()
        );
        let block_len = rows * HIDDEN;
        let (blocks_ptr, nb) = match mix_blocks {
            Some(blocks) => {
                ensure!(
                    !blocks.is_empty() && blocks.len().is_multiple_of(block_len),
                    "blocks has {} elements, not a positive multiple of {rows} x {HIDDEN}",
                    blocks.len()
                );
                let nb = blocks.len() / block_len;
                ensure!(
                    nb <= GATE_MAX_BLOCKS,
                    "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
                );
                ensure!(
                    probs_stride > nb,
                    "probs_stride {probs_stride} holds no {} weights",
                    nb + 1
                );
                (blocks.device_ptr(stream).0, nb)
            }
            None => (0, 0),
        };
        let q_mode = match quant_format {
            None => 0,
            Some(fmt @ (QuantFormat::Mxfp8 | QuantFormat::Mxfp8Paired)) => fmt.mode(),
            Some(QuantFormat::Nvfp4) => {
                anyhow::bail!("3-slot batched message gate supports BF16 or MXFP8 only")
            }
        };
        let (h_ptrs, out_ptrs, h_stride, out_stride, h_shared) = match buffers {
            GateOut3Buffers::Shared { h, out } => {
                check_len("h", h.len(), rows * HIDDEN)?;
                let hp = h.device_ptr(stream).0;
                let mut ops = [0u64; GATE_SLOTS];
                for (k, o) in out.iter_mut().enumerate() {
                    check_len("out", o.len(), rows * HIDDEN)?;
                    ops[k] = o.device_ptr_mut(stream).0;
                }
                ([hp; GATE_SLOTS], ops, HIDDEN, HIDDEN, 1)
            }
            GateOut3Buffers::InPlace { h_and_out } => {
                check_len("h_and_out", h_and_out.len(), rows * GATE_SLOTS * HIDDEN)?;
                let base = h_and_out.device_ptr_mut(stream).0;
                let stride_bytes = (HIDDEN * size_of::<f32>()) as u64;
                let ptrs = [base, base + stride_bytes, base + 2 * stride_bytes];
                (ptrs, ptrs, GATE_SLOTS * HIDDEN, GATE_SLOTS * HIDDEN, 0)
            }
        };
        let mut out_args = GateOut3Args {
            m: m.device_ptr(stream).0,
            blocks: blocks_ptr,
            h_stride: i32::try_from(h_stride)?,
            m_stride: i32::try_from(m_stride)?,
            out_stride: i32::try_from(out_stride)?,
            block_stride: i32::try_from(block_len)?,
            nb: i32::try_from(nb)?,
            probs_stride: i32::try_from(probs_stride)?,
            rows: i32::try_from(rows).context("too many rows")?,
            h_shared,
            ..GateOut3Args::default()
        };
        let mut norm_args = GateNorm3Args {
            out_stride: i32::try_from(out_stride)?,
            q_mode,
            eps,
            ..GateNorm3Args::default()
        };
        let want_values = rows * HIDDEN;
        let want_scales = rows * (HIDDEN / 32);
        for (k, slot) in slots.iter_mut().enumerate() {
            check_len("down", slot.down.len(), rows * GATE_RANK)?;
            check_len("forget", slot.forget.len(), HIDDEN * GATE_RANK)?;
            check_len("gain", slot.gain.len(), HIDDEN * GATE_RANK)?;
            check_len("norm_weight", slot.norm_weight.len(), HIDDEN)?;
            let probs_ptr = match (&slot.probs, mix_blocks) {
                (Some(p), Some(_)) => {
                    ensure!(
                        p.len() > (rows - 1) * probs_stride + nb,
                        "slot {k}: probs has {} elements, too few for {rows} rows",
                        p.len()
                    );
                    p.device_ptr(stream).0
                }
                (None, None) => 0,
                _ => anyhow::bail!("slot {k}: probs and mix_blocks must both be set or both None"),
            };
            let normed_ptr = match slot.normed.as_mut() {
                Some(normed) => {
                    check_len("normed", normed.len(), rows * HIDDEN)?;
                    normed.device_ptr_mut(stream).0
                }
                None => 0,
            };
            let (values_ptr, scales_ptr) =
                match (quant_format, slot.q_values.as_mut(), slot.q_scales.as_mut()) {
                    (Some(_), Some(qv), Some(qs)) => {
                        check_len("q_values", qv.len(), want_values)?;
                        check_len("q_scales", qs.len(), want_scales)?;
                        (qv.device_ptr_mut(stream).0, qs.device_ptr_mut(stream).0)
                    }
                    (None, None, None) => (0, 0),
                    _ => anyhow::bail!("slot {k}: quant_format and q_values/q_scales mismatch"),
                };
            out_args.g[k] = GateOut3KernelSlot {
                down: slot.down.device_ptr(stream).0,
                forget: slot.forget.device_ptr(stream).0,
                gain: slot.gain.device_ptr(stream).0,
                h: h_ptrs[k],
                probs: probs_ptr,
                out: out_ptrs[k],
            };
            out_args.down_bias[k] = match down_bias {
                Some(biases) => {
                    check_len("down_bias", biases[k].len(), rows * GATE_RANK)?;
                    biases[k].device_ptr(stream).0
                }
                None => 0,
            };
            norm_args.g[k] = GateNorm3KernelSlot {
                out: out_ptrs[k],
                norm_weight: slot.norm_weight.device_ptr(stream).0,
                normed: normed_ptr,
                q_values: values_ptr,
                q_scales: scales_ptr,
            };
        }
        let out_config = LaunchConfig {
            grid_dim: (
                u32::try_from(HIDDEN / GATE_TILE_COLS)?,
                u32::try_from(rows.div_ceil(GATE_TILE_ROWS)).context("too many rows")?,
                1,
            ),
            block_dim: (GATE_TILE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `out_args` matches `gate_out3::GateOut3Args`, all slot buffers are validated
        // above, in-place mode updates each thread's own disjoint `(row, d)` element after
        // reading it, and only `forget`/`gain` weights are read before `pdl_wait()`.
        unsafe {
            launch_by_value(
                stream,
                &self.message_gate_out_rows_3_2304,
                out_config,
                &out_args,
                true,
            )
        }?;
        let norm_config = LaunchConfig {
            grid_dim: (
                u32::try_from(rows).context("too many rows")?,
                GATE_SLOTS as u32,
                1,
            ),
            block_dim: (GATE_OUT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `norm_args` matches `gate_out3::GateNorm3Args`, all slot buffers are
        // validated above, and only `norm_weight` is read before `pdl_wait()`.
        unsafe {
            launch_by_value(
                stream,
                &self.message_gate_norm_rows_3_2304,
                norm_config,
                &norm_args,
                true,
            )
        }
    }

    /// Launches `message_gate_out_rows_bf16_2304` for a row strip with explicit `block_stride`
    /// and `nb`, writing into `out_ptr` (`[strip_rows, 2304]`).
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    unsafe fn launch_message_gate_out_rows_bf16_raw(
        &self,
        stream: &CudaStream,
        down_ptr: u64,
        down_bias_ptr: u64,
        forget_ptr: u64,
        gain_ptr: u64,
        h_ptr: u64,
        h_stride: usize,
        m_ptr: u64,
        m_stride: usize,
        blocks_ptr: u64,
        block_stride: usize,
        nb: usize,
        probs_ptr: u64,
        probs_stride: usize,
        out_ptr: u64,
        rows: usize,
    ) -> anyhow::Result<()> {
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(HIDDEN / GATE_TILE_COLS)?,
                u32::try_from(rows.div_ceil(GATE_TILE_ROWS)).context("too many rows")?,
                1,
            ),
            block_dim: (GATE_TILE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.u64(down_ptr)
            .u64(down_bias_ptr)
            .u64(forget_ptr)
            .u64(gain_ptr)
            .u64(h_ptr)
            .i32(i32::try_from(h_stride)?)
            .u64(m_ptr)
            .i32(i32::try_from(m_stride)?)
            .u64(blocks_ptr)
            .i32(i32::try_from(block_stride)?)
            .i32(i32::try_from(nb)?)
            .u64(probs_ptr)
            .i32(i32::try_from(probs_stride)?)
            .u64(out_ptr)
            .i32(i32::try_from(rows).context("too many rows")?);
        // SAFETY: caller validated all buffer bounds for `rows` rows and explicit `block_stride`.
        unsafe { args.launch_pdl(stream, &self.message_gate_out_rows_bf16_2304, config) }
    }

    /// BF16-state counterpart of [`Self::message_gate_out_rows`] for non-invariant prefill,
    /// tiled in L2-resident [`GATE_STRIP_ROWS`] strips when `norm` is `Some`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    #[expect(
        clippy::too_many_lines,
        reason = "validates buffers and dispatches BF16 message-gate out strips"
    )]
    pub fn message_gate_out_rows_bf16(
        &self,
        stream: &CudaStream,
        down: &impl DeviceIn<bf16>,
        down_bias: Option<&CudaView<'_, bf16>>,
        forget: &CudaSlice<bf16>,
        gain: &CudaSlice<bf16>,
        (h, h_stride): (&impl DeviceIn<bf16>, usize),
        (m, m_stride): (&impl DeviceIn<bf16>, usize),
        mix: Option<&MessageMixBf16<'_>>,
        out: &mut impl DeviceOut<bf16>,
        norm: Option<GateNorm<'_>>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let (down, h, m, mut out) = (down.view(), h.view(), m.view(), out.view_mut());
        ensure!(rows > 0, "no rows");
        check_len("down", down.len(), rows * GATE_RANK)?;
        if let Some(bias) = down_bias {
            check_len("down_bias", bias.len(), rows * GATE_RANK)?;
        }
        check_len("forget", forget.len(), HIDDEN * GATE_RANK)?;
        check_len("gain", gain.len(), HIDDEN * GATE_RANK)?;
        for (name, len, stride) in [("h", h.len(), h_stride), ("m", m.len(), m_stride)] {
            ensure!(
                stride >= HIDDEN && len >= (rows - 1) * stride + HIDDEN,
                "{name} has {len} elements, too few for {rows} rows {stride} apart"
            );
            ensure!(stride.is_multiple_of(2), "{name} stride {stride} is odd");
        }
        check_len("out", out.len(), rows * HIDDEN)?;
        let block_len = rows * HIDDEN;
        let (blocks_base, nb, probs_base, probs_stride) = match mix {
            Some(mix) => {
                ensure!(
                    !mix.blocks.is_empty() && mix.blocks.len().is_multiple_of(block_len),
                    "blocks has {} elements, not a positive multiple of {rows} x {HIDDEN}",
                    mix.blocks.len()
                );
                let nb = mix.blocks.len() / block_len;
                ensure!(
                    nb <= GATE_MAX_BLOCKS,
                    "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
                );
                ensure!(
                    mix.probs_stride > nb && mix.probs.len() > (rows - 1) * mix.probs_stride + nb,
                    "probs has {} elements, too few for {rows} rows",
                    mix.probs.len()
                );
                (
                    mix.blocks.device_ptr(stream).0,
                    nb,
                    mix.probs.device_ptr(stream).0,
                    mix.probs_stride,
                )
            }
            None => (0, 0, 0, 0),
        };
        let Some((weight, normed)) = norm else {
            // SAFETY: all buffers are validated above for `rows` rows.
            return unsafe {
                self.launch_message_gate_out_rows_bf16_raw(
                    stream,
                    down.device_ptr(stream).0,
                    down_bias.map_or(0, |b| b.device_ptr(stream).0),
                    forget.device_ptr(stream).0,
                    gain.device_ptr(stream).0,
                    h.device_ptr(stream).0,
                    h_stride,
                    m.device_ptr(stream).0,
                    m_stride,
                    blocks_base,
                    block_len,
                    nb,
                    probs_base,
                    probs_stride,
                    out.device_ptr_mut(stream).0,
                    rows,
                )
            };
        };
        let mut normed = normed.view_mut();
        check_len("norm weight", weight.len(), HIDDEN)?;
        check_len("normed", normed.len(), rows * HIDDEN)?;
        let down_base = down.device_ptr(stream).0;
        let bias_base = down_bias.map_or(0, |b| b.device_ptr(stream).0);
        let forget_ptr = forget.device_ptr(stream).0;
        let gain_ptr = gain.device_ptr(stream).0;
        let h_base = h.device_ptr(stream).0;
        let m_base = m.device_ptr(stream).0;
        let out_ptr = out.device_ptr_mut(stream).0;
        let weight_ptr = weight.device_ptr(stream).0;
        let normed_base = normed.device_ptr_mut(stream).0;
        let bf16_sz = size_of::<bf16>() as u64;
        let f32_sz = size_of::<f32>() as u64;

        let mut r0 = 0usize;
        while r0 < rows {
            #[expect(
                clippy::unnecessary_min_or_max,
                reason = "GATE_STRIP_ROWS is tunable and currently usize::MAX for full-chunk dispatch"
            )]
            let strip = (rows - r0).min(GATE_STRIP_ROWS);
            let r0_u64 = r0 as u64;
            // SAFETY: every strip offset stays within the buffers validated above; `out_ptr`
            // reuses `[0..strip * HIDDEN]` in L2 across strips.
            unsafe {
                self.launch_message_gate_out_rows_bf16_raw(
                    stream,
                    down_base + r0_u64 * (GATE_RANK as u64) * bf16_sz,
                    if bias_base != 0 {
                        bias_base + r0_u64 * (GATE_RANK as u64) * bf16_sz
                    } else {
                        0
                    },
                    forget_ptr,
                    gain_ptr,
                    h_base + r0_u64 * (h_stride as u64) * bf16_sz,
                    h_stride,
                    m_base + r0_u64 * (m_stride as u64) * bf16_sz,
                    m_stride,
                    if blocks_base != 0 {
                        blocks_base + r0_u64 * (HIDDEN as u64) * bf16_sz
                    } else {
                        0
                    },
                    block_len,
                    nb,
                    if probs_base != 0 {
                        probs_base + r0_u64 * (probs_stride as u64) * f32_sz
                    } else {
                        0
                    },
                    probs_stride,
                    out_ptr,
                    strip,
                )?;
            }
            let norm_config = LaunchConfig {
                grid_dim: (u32::try_from(strip).context("too many rows")?, 1, 1),
                block_dim: (GATE_OUT_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut norm_args = KernelArgs::default();
            norm_args
                .u64(out_ptr)
                .u64(weight_ptr)
                .u64(normed_base + r0_u64 * (HIDDEN as u64) * bf16_sz)
                .f32(eps);
            // SAFETY: `out_ptr` holds `strip` rows written just above, and `normed_base` holds
            // `rows` rows of `HIDDEN`.
            unsafe {
                norm_args.launch_pdl(
                    stream,
                    &self.message_gate_norm_rows_bf16_2304,
                    norm_config,
                )?;
            }
            r0 += strip;
        }
        Ok(())
    }

    /// BF16-state counterpart of [`Self::message_gate_out_rows_quant`] for non-invariant prefill,
    /// tiled in L2-resident [`GATE_STRIP_ROWS`] strips reusing `[0..strip * 2304]` of `out`.
    #[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
    #[expect(
        clippy::too_many_lines,
        reason = "validates buffers and dispatches BF16 message-gate out + quant strips"
    )]
    #[expect(
        clippy::similar_names,
        reason = "qv/qs/qo mirror quantized value, scale, and outer-scale buffers"
    )]
    pub fn message_gate_out_rows_quant_bf16(
        &self,
        stream: &CudaStream,
        down: &impl DeviceIn<bf16>,
        down_bias: Option<&CudaView<'_, bf16>>,
        forget: &CudaSlice<bf16>,
        gain: &CudaSlice<bf16>,
        (h, h_stride): (&impl DeviceIn<bf16>, usize),
        (m, m_stride): (&impl DeviceIn<bf16>, usize),
        mix: Option<&MessageMixBf16<'_>>,
        out: &mut impl DeviceOut<bf16>,
        mut norm: GateNormQuant<'_>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        let (down, h, m, mut out) = (down.view(), h.view(), m.view(), out.view_mut());
        ensure!(rows > 0, "no rows");
        check_len("down", down.len(), rows * GATE_RANK)?;
        if let Some(bias) = down_bias {
            check_len("down_bias", bias.len(), rows * GATE_RANK)?;
        }
        check_len("forget", forget.len(), HIDDEN * GATE_RANK)?;
        check_len("gain", gain.len(), HIDDEN * GATE_RANK)?;
        check_len("norm weight", norm.weight.len(), HIDDEN)?;
        if let Some(normed) = &norm.normed {
            check_len("normed", normed.len(), rows * HIDDEN)?;
        }
        norm.quant.check(rows, HIDDEN)?;
        for (name, len, stride) in [("h", h.len(), h_stride), ("m", m.len(), m_stride)] {
            ensure!(
                stride >= HIDDEN && len >= (rows - 1) * stride + HIDDEN,
                "{name} has {len} elements, too few for {rows} rows {stride} apart"
            );
            ensure!(stride.is_multiple_of(2), "{name} stride {stride} is odd");
        }
        check_len("out", out.len(), rows * HIDDEN)?;
        let block_len = rows * HIDDEN;
        let (blocks_base, nb, probs_base, probs_stride) = match mix {
            Some(mix) => {
                ensure!(
                    !mix.blocks.is_empty() && mix.blocks.len().is_multiple_of(block_len),
                    "blocks has {} elements, not a positive multiple of {rows} x {HIDDEN}",
                    mix.blocks.len()
                );
                let nb = mix.blocks.len() / block_len;
                ensure!(
                    nb <= GATE_MAX_BLOCKS,
                    "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
                );
                ensure!(
                    mix.probs_stride > nb && mix.probs.len() > (rows - 1) * mix.probs_stride + nb,
                    "probs has {} elements, too few for {rows} rows",
                    mix.probs.len()
                );
                (
                    mix.blocks.device_ptr(stream).0,
                    nb,
                    mix.probs.device_ptr(stream).0,
                    mix.probs_stride,
                )
            }
            None => (0, 0, 0, 0),
        };
        let down_base = down.device_ptr(stream).0;
        let bias_base = down_bias.map_or(0, |b| b.device_ptr(stream).0);
        let forget_ptr = forget.device_ptr(stream).0;
        let gain_ptr = gain.device_ptr(stream).0;
        let h_base = h.device_ptr(stream).0;
        let m_base = m.device_ptr(stream).0;
        let out_ptr = out.device_ptr_mut(stream).0;
        let weight_ptr = norm.weight.device_ptr(stream).0;
        let normed_base = norm
            .normed
            .as_mut()
            .map_or(0, |n| n.device_ptr_mut(stream).0);
        let qv_base = norm.quant.values.device_ptr_mut(stream).0;
        let qs_base = norm.quant.scales.device_ptr_mut(stream).0;
        let qo_base = norm
            .quant
            .outer
            .as_mut()
            .map_or(0, |o| o.device_ptr_mut(stream).0);
        let bf16_sz = size_of::<bf16>() as u64;
        let f32_sz = size_of::<f32>() as u64;
        let (qv_row_bytes, qs_row_bytes) = match norm.quant.format {
            QuantFormat::Mxfp8 | QuantFormat::Mxfp8Paired => (
                HIDDEN as u64,
                if cfg!(sm89) {
                    f32_sz
                } else {
                    (HIDDEN / 32) as u64
                },
            ),
            QuantFormat::Nvfp4 => ((HIDDEN / 2) as u64, (HIDDEN / 16) as u64),
        };
        let q_mode = norm.quant.format.mode();

        let mut r0 = 0usize;
        while r0 < rows {
            #[expect(
                clippy::unnecessary_min_or_max,
                reason = "GATE_STRIP_ROWS is tunable and currently usize::MAX for full-chunk dispatch"
            )]
            let strip = (rows - r0).min(GATE_STRIP_ROWS);
            let r0_u64 = r0 as u64;
            // SAFETY: every strip offset stays within the buffers validated above; `out_ptr`
            // reuses `[0..strip * HIDDEN]` in L2 across strips.
            unsafe {
                self.launch_message_gate_out_rows_bf16_raw(
                    stream,
                    down_base + r0_u64 * (GATE_RANK as u64) * bf16_sz,
                    if bias_base != 0 {
                        bias_base + r0_u64 * (GATE_RANK as u64) * bf16_sz
                    } else {
                        0
                    },
                    forget_ptr,
                    gain_ptr,
                    h_base + r0_u64 * (h_stride as u64) * bf16_sz,
                    h_stride,
                    m_base + r0_u64 * (m_stride as u64) * bf16_sz,
                    m_stride,
                    if blocks_base != 0 {
                        blocks_base + r0_u64 * (HIDDEN as u64) * bf16_sz
                    } else {
                        0
                    },
                    block_len,
                    nb,
                    if probs_base != 0 {
                        probs_base + r0_u64 * (probs_stride as u64) * f32_sz
                    } else {
                        0
                    },
                    probs_stride,
                    out_ptr,
                    strip,
                )?;
            }
            let norm_config = LaunchConfig {
                grid_dim: (u32::try_from(strip).context("too many rows")?, 1, 1),
                block_dim: (GATE_OUT_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut norm_args = KernelArgs::default();
            norm_args
                .u64(out_ptr)
                .u64(weight_ptr)
                .u64(if normed_base != 0 {
                    normed_base + r0_u64 * (HIDDEN as u64) * bf16_sz
                } else {
                    0
                })
                .u64(qv_base + r0_u64 * qv_row_bytes)
                .u64(qs_base + r0_u64 * qs_row_bytes)
                .u64(if qo_base != 0 {
                    qo_base + r0_u64 * f32_sz
                } else {
                    0
                })
                .i32(q_mode)
                .f32(eps);
            // SAFETY: all strip pointers stay within buffers validated above.
            unsafe {
                norm_args.launch_pdl(
                    stream,
                    &self.message_gate_norm_quant_rows_bf16_2304,
                    norm_config,
                )?;
            }
            r0 += strip;
        }
        Ok(())
    }

    /// BF16-state counterpart of [`Self::message_gate_out_rows_3`] for non-invariant prefill,
    /// tiled in L2-resident [`GATE_STRIP_ROWS`] strips so the 3-slot `gate.out` working set
    /// stays at 8.85 MB in L2 (reused across strips on sliding layers) instead of 35.4 MB.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched kernel signature"
    )]
    #[expect(clippy::too_many_lines, reason = "validates and packs 3 gate slots")]
    #[expect(
        clippy::similar_names,
        reason = "qv_bases/qs_bases mirror quantized value and scale buffers"
    )]
    pub fn message_gate_out_rows_3_bf16(
        &self,
        stream: &CudaStream,
        slots: &mut [GateOut3Slot<'_>; GATE_SLOTS],
        down_bias: Option<&[CudaView<'_, bf16>; GATE_SLOTS]>,
        buffers: &mut GateOut3BuffersBf16<'_>,
        (m, m_stride): (&impl DeviceIn<bf16>, usize),
        mix_blocks: Option<&CudaView<'_, bf16>>,
        probs_stride: usize,
        quant_format: Option<QuantFormat>,
        eps: f32,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(rows > 0, "no rows");
        let m = m.view();
        ensure!(
            m_stride >= HIDDEN
                && m_stride.is_multiple_of(2)
                && m.len() >= (rows - 1) * m_stride + HIDDEN,
            "m has {} elements, too few for {rows} even rows {m_stride} apart",
            m.len()
        );
        let block_len = rows * HIDDEN;
        let (blocks_base, nb) = match mix_blocks {
            Some(blocks) => {
                ensure!(
                    !blocks.is_empty() && blocks.len().is_multiple_of(block_len),
                    "blocks has {} elements, not a positive multiple of {rows} x {HIDDEN}",
                    blocks.len()
                );
                let nb = blocks.len() / block_len;
                ensure!(
                    nb <= GATE_MAX_BLOCKS,
                    "{nb} block states; at most {GATE_MAX_BLOCKS} fit"
                );
                ensure!(
                    probs_stride > nb,
                    "probs_stride {probs_stride} holds no {} weights",
                    nb + 1
                );
                (blocks.device_ptr(stream).0, nb)
            }
            None => (0, 0),
        };
        let q_mode = match quant_format {
            None => 0,
            Some(fmt @ (QuantFormat::Mxfp8 | QuantFormat::Mxfp8Paired)) => fmt.mode(),
            Some(QuantFormat::Nvfp4) => {
                anyhow::bail!("3-slot batched message gate supports BF16 or MXFP8 only")
            }
        };
        let (h_bases, out_bases, h_stride, out_stride, h_shared) = match buffers {
            GateOut3BuffersBf16::Shared { h, out } => {
                check_len("h", h.len(), rows * HIDDEN)?;
                let hp = h.device_ptr(stream).0;
                let mut ops = [0u64; GATE_SLOTS];
                for (k, o) in out.iter_mut().enumerate() {
                    check_len("out", o.len(), rows * HIDDEN)?;
                    ops[k] = o.device_ptr_mut(stream).0;
                }
                ([hp; GATE_SLOTS], ops, HIDDEN, HIDDEN, 1)
            }
            GateOut3BuffersBf16::InPlace { h_and_out } => {
                check_len("h_and_out", h_and_out.len(), rows * GATE_SLOTS * HIDDEN)?;
                let base = h_and_out.device_ptr_mut(stream).0;
                let stride_bytes = (HIDDEN * size_of::<bf16>()) as u64;
                let ptrs = [base, base + stride_bytes, base + 2 * stride_bytes];
                (ptrs, ptrs, GATE_SLOTS * HIDDEN, GATE_SLOTS * HIDDEN, 0)
            }
        };
        let want_values = rows * HIDDEN;
        let want_scales = rows * (HIDDEN / 32);
        let mut down_bases = [0u64; GATE_SLOTS];
        let mut bias_bases = [0u64; GATE_SLOTS];
        let mut forget_ptrs = [0u64; GATE_SLOTS];
        let mut gain_ptrs = [0u64; GATE_SLOTS];
        let mut probs_bases = [0u64; GATE_SLOTS];
        let mut norm_weight_ptrs = [0u64; GATE_SLOTS];
        let mut normed_bases = [0u64; GATE_SLOTS];
        let mut qv_bases = [0u64; GATE_SLOTS];
        let mut qs_bases = [0u64; GATE_SLOTS];
        for (k, slot) in slots.iter_mut().enumerate() {
            check_len("down", slot.down.len(), rows * GATE_RANK)?;
            down_bases[k] = slot.down.device_ptr(stream).0;
            if let Some(biases) = down_bias {
                check_len("down_bias", biases[k].len(), rows * GATE_RANK)?;
                bias_bases[k] = biases[k].device_ptr(stream).0;
            }
            check_len("forget", slot.forget.len(), HIDDEN * GATE_RANK)?;
            forget_ptrs[k] = slot.forget.device_ptr(stream).0;
            check_len("gain", slot.gain.len(), HIDDEN * GATE_RANK)?;
            gain_ptrs[k] = slot.gain.device_ptr(stream).0;
            check_len("norm_weight", slot.norm_weight.len(), HIDDEN)?;
            norm_weight_ptrs[k] = slot.norm_weight.device_ptr(stream).0;
            probs_bases[k] = match (&slot.probs, mix_blocks) {
                (Some(p), Some(_)) => {
                    ensure!(
                        p.len() > (rows - 1) * probs_stride + nb,
                        "slot {k}: probs has {} elements, too few for {rows} rows",
                        p.len()
                    );
                    p.device_ptr(stream).0
                }
                (None, None) => 0,
                _ => anyhow::bail!("slot {k}: probs and mix_blocks must both be set or both None"),
            };
            normed_bases[k] = match slot.normed.as_mut() {
                Some(normed) => {
                    check_len("normed", normed.len(), rows * HIDDEN)?;
                    normed.device_ptr_mut(stream).0
                }
                None => 0,
            };
            let (vp, sp) = match (quant_format, slot.q_values.as_mut(), slot.q_scales.as_mut()) {
                (Some(_), Some(qv), Some(qs)) => {
                    check_len("q_values", qv.len(), want_values)?;
                    check_len("q_scales", qs.len(), want_scales)?;
                    (qv.device_ptr_mut(stream).0, qs.device_ptr_mut(stream).0)
                }
                (None, None, None) => (0, 0),
                _ => anyhow::bail!("slot {k}: quant_format and q_values/q_scales mismatch"),
            };
            qv_bases[k] = vp;
            qs_bases[k] = sp;
        }
        let m_base = m.device_ptr(stream).0;
        let bf16_sz = size_of::<bf16>() as u64;
        let f32_sz = size_of::<f32>() as u64;

        let mut r0 = 0usize;
        while r0 < rows {
            #[expect(
                clippy::unnecessary_min_or_max,
                reason = "GATE_STRIP_ROWS is tunable and currently usize::MAX for full-chunk dispatch"
            )]
            let strip = (rows - r0).min(GATE_STRIP_ROWS);
            let r0_u64 = r0 as u64;
            let mut out_args = GateOut3Args {
                m: m_base + r0_u64 * (m_stride as u64) * bf16_sz,
                blocks: if blocks_base != 0 {
                    blocks_base + r0_u64 * (HIDDEN as u64) * bf16_sz
                } else {
                    0
                },
                h_stride: i32::try_from(h_stride)?,
                m_stride: i32::try_from(m_stride)?,
                out_stride: i32::try_from(out_stride)?,
                block_stride: i32::try_from(block_len)?,
                nb: i32::try_from(nb)?,
                probs_stride: i32::try_from(probs_stride)?,
                rows: i32::try_from(strip).context("too many rows")?,
                h_shared,
                ..GateOut3Args::default()
            };
            let mut norm_args = GateNorm3Args {
                out_stride: i32::try_from(out_stride)?,
                q_mode,
                eps,
                ..GateNorm3Args::default()
            };
            for k in 0..GATE_SLOTS {
                let h_ptr = h_bases[k] + r0_u64 * (h_stride as u64) * bf16_sz;
                // On sliding layers (`h_shared == 1`), reuse `out_bases[k][0..strip * HIDDEN]`
                // across strips so the same 8.85 MB L2 lines are overwritten in place.
                // On global layers (`h_shared == 0`, in-place), advance with `r0`.
                let out_ptr = if h_shared != 0 {
                    out_bases[k]
                } else {
                    out_bases[k] + r0_u64 * (out_stride as u64) * bf16_sz
                };
                out_args.g[k] = GateOut3KernelSlot {
                    down: down_bases[k] + r0_u64 * (GATE_RANK as u64) * bf16_sz,
                    forget: forget_ptrs[k],
                    gain: gain_ptrs[k],
                    h: h_ptr,
                    probs: if probs_bases[k] != 0 {
                        probs_bases[k] + r0_u64 * (probs_stride as u64) * f32_sz
                    } else {
                        0
                    },
                    out: out_ptr,
                };
                out_args.down_bias[k] = if bias_bases[k] != 0 {
                    bias_bases[k] + r0_u64 * (GATE_RANK as u64) * bf16_sz
                } else {
                    0
                };
                norm_args.g[k] = GateNorm3KernelSlot {
                    out: out_ptr,
                    norm_weight: norm_weight_ptrs[k],
                    normed: if normed_bases[k] != 0 {
                        normed_bases[k] + r0_u64 * (HIDDEN as u64) * bf16_sz
                    } else {
                        0
                    },
                    q_values: if qv_bases[k] != 0 {
                        qv_bases[k] + r0_u64 * (HIDDEN as u64)
                    } else {
                        0
                    },
                    q_scales: if qs_bases[k] != 0 {
                        qs_bases[k]
                            + r0_u64
                                * if cfg!(sm89) {
                                    f32_sz
                                } else {
                                    (HIDDEN / 32) as u64
                                }
                    } else {
                        0
                    },
                };
            }
            let out_config = LaunchConfig {
                grid_dim: (
                    u32::try_from(HIDDEN / GATE_TILE_COLS)?,
                    u32::try_from(strip.div_ceil(GATE_TILE_ROWS)).context("too many rows")?,
                    1,
                ),
                block_dim: (GATE_TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `out_args` matches `gate_out3::GateOut3Args` with BF16 pointers validated
            // above for `strip` rows.
            unsafe {
                launch_by_value(
                    stream,
                    &self.message_gate_out_rows_3_bf16_2304,
                    out_config,
                    &out_args,
                    true,
                )?;
            }
            let norm_config = LaunchConfig {
                grid_dim: (
                    u32::try_from(strip).context("too many rows")?,
                    GATE_SLOTS as u32,
                    1,
                ),
                block_dim: (GATE_OUT_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `norm_args` matches `gate_out3::GateNorm3Args` for `strip` rows.
            unsafe {
                launch_by_value(
                    stream,
                    &self.message_gate_norm_rows_3_bf16_2304,
                    norm_config,
                    &norm_args,
                    true,
                )?;
            }
            r0 += strip;
        }
        Ok(())
    }
}

/// The weight and input arguments of `message_gate_step_2304`, or of
/// `message_gate_step_fp8_2304` if the gates have FP8 weights, which it returns. Slots past
/// the last gate repeat it.
fn push_gate_weights(
    args: &mut KernelArgs,
    gates: &[GateStep<'_>],
    stream: &CudaStream,
) -> anyhow::Result<bool> {
    let n = gates.len();
    let fp8 = gates[0].fp8.is_some();
    ensure!(
        gates.iter().all(|g| g.fp8.is_some() == fp8),
        "every gate of a launch has FP8 weights or none does"
    );
    let slot = |k: usize| &gates[k.min(n - 1)];
    if fp8 {
        // Each matrix's E4M3 values, then its row scales; the inputs follow the down
        // projection's.
        for matrix in 0..3 {
            for k in 0..GATE_SLOTS {
                args.ptr(&slot(k).fp8.context("FP8 gate")?[matrix].values(), stream);
            }
            for k in 0..GATE_SLOTS {
                args.ptr(&slot(k).fp8.context("FP8 gate")?[matrix].scales(), stream);
            }
            if matrix == 0 {
                for k in 0..GATE_SLOTS {
                    args.ptr(&slot(k).input, stream);
                }
            }
        }
    } else {
        for k in 0..GATE_SLOTS {
            args.ptr(
                slot(k).down_weight.context("BF16 down weight missing")?,
                stream,
            );
        }
        for k in 0..GATE_SLOTS {
            args.ptr(&slot(k).input, stream);
        }
        for k in 0..GATE_SLOTS {
            args.ptr(slot(k).forget, stream);
        }
        for k in 0..GATE_SLOTS {
            args.ptr(slot(k).gain, stream);
        }
    }
    Ok(fp8)
}
