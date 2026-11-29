//! Embedding gather, activations, gates, residual adds and the logit softcap
//! (`src/ops/elementwise/elementwise.cu`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg as _,
};
use half::bf16;

use crate::gpu::{Cubins, DeviceIn, DeviceOut, KernelArgs, cubin};

/// Hidden width of the model.
const HIDDEN: usize = 2304;
/// Elements each embedding thread copies with one 16-byte access.
const EMBEDDING_VEC: usize = 8;
/// Width of one expert's activation, half the interleaved gate/up width.
const EXPERT_WIDTH: usize = 1152;
/// Query heads times head dimension: the width of the attention output and its gate.
const ATTENTION_WIDTH: usize = 24 * 128;
/// Experts each token is routed to.
const TOP_K: usize = 8;
/// LM head width, padded past the tokenizer's vocabulary.
const PADDED_VOCAB: usize = 201_024;
/// Logits the model returns per row; the padding columns are dropped.
const VOCAB: usize = 200_058;
/// Threads per block for the elementwise kernels.
const BLOCK: u32 = 256;
/// Upper bound on blocks for the grid-stride kernels.
const MAX_BLOCKS: usize = 1 << 16;

/// CUDA entry points for pointwise activations, gates, and conversions.
#[derive(Debug)]
pub struct Elementwise {
    embedding_bf16_2304: CudaFunction,
    softcapped_swiglu_bf16: CudaFunction,
    attention_gate_bf16: CudaFunction,
    attention_gate_quant_mxfp8: CudaFunction,
    log_scale_bf16: CudaFunction,
    add_bf16_bf16_f32: CudaFunction,
    add_f32_bf16_bf16: CudaFunction,
    moe_combine_bf16: CudaFunction,
    logit_softcap_bf16_f32: CudaFunction,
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

/// Fails unless `len` is a whole number of `width`-element rows.
fn ensure_rows(name: &str, len: usize, width: usize) -> anyhow::Result<usize> {
    ensure!(
        len.is_multiple_of(width),
        "{name} has {len} elements, not a multiple of {width}"
    );
    Ok(len / width)
}

impl Elementwise {
    /// Loads the elementwise kernels for this CUDA context.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot load the module or a kernel entry point.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "elementwise", cubin!("elementwise"))?;
        Ok(Self {
            embedding_bf16_2304: module.load_function("embedding_bf16_2304")?,
            softcapped_swiglu_bf16: module.load_function("softcapped_swiglu_bf16")?,
            attention_gate_bf16: module.load_function("attention_gate_bf16")?,
            attention_gate_quant_mxfp8: module.load_function("attention_gate_quant_mxfp8")?,
            log_scale_bf16: module.load_function("log_scale_bf16")?,
            add_bf16_bf16_f32: module.load_function("add_bf16_bf16_f32")?,
            add_f32_bf16_bf16: module.load_function("add_f32_bf16_bf16")?,
            moe_combine_bf16: module.load_function("moe_combine_bf16")?,
            logit_softcap_bf16_f32: module.load_function("logit_softcap_bf16_f32")?,
        })
    }

    /// Copies row `ids[t]` of `table` (shape `[vocab, 2304]`) to row `t` of `out`.
    /// An ID outside the table gives a zero row.
    pub fn embedding(
        &self,
        stream: &CudaStream,
        ids: &impl DeviceIn<i32>,
        table: &CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        let (ids, mut out) = (ids.view(), out.view_mut());
        let vocab = ensure_rows("table", table.len(), HIDDEN)?;
        let vocab = i32::try_from(vocab).context("table has too many rows")?;
        ensure!(
            out.len() == ids.len() * HIDDEN,
            "out has {} elements, expected {} ids x {HIDDEN}",
            out.len(),
            ids.len()
        );
        if ids.is_empty() {
            return Ok(());
        }
        let tokens = u32::try_from(ids.len()).context("too many ids")?;
        let config = LaunchConfig {
            grid_dim: (tokens, 1, 1),
            block_dim: ((HIDDEN / EMBEDDING_VEC) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.embedding_bf16_2304);
        launch.arg(&ids).arg(table).arg(&mut out).arg(&vocab);
        // SAFETY: the arguments match `embedding_bf16_2304(const int*, const bf16*, bf16*, int)`.
        // `out` holds one row per id, and the kernel bounds-checks each id against `vocab`.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Softcapped SwiGLU of the interleaved expert projection `gate_up` (shape
    /// `[rows, 2 * 1152]`, gate at even columns, up at odd) into `out` (`[rows, 1152]`).
    pub fn softcapped_swiglu(
        &self,
        stream: &CudaStream,
        gate_up: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> anyhow::Result<()> {
        let (gate_up, mut out) = (gate_up.view(), out.view_mut());
        ensure_rows("gate_up", gate_up.len(), 2 * EXPERT_WIDTH)?;
        ensure!(
            gate_up.len() == 2 * out.len(),
            "gate_up has {} elements, out has {}; expected twice as many",
            gate_up.len(),
            out.len()
        );
        let n = out.len();
        let mut args = KernelArgs::default();
        args.ptr(&gate_up, stream)
            .ptr_mut(&mut out, stream)
            .u64(n as u64)
            .f32(gate_softcap)
            .f32(up_softcap);
        // SAFETY: the arguments match `softcapped_swiglu_bf16(const bf162*, bf16*, size_t,
        // float, float)`, `gate_up` holds `n` BF16 pairs for the `n` outputs, and the kernel
        // reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.softcapped_swiglu_bf16, grid_stride(n)) }
    }

    /// `out = attn * sigmoid(gate)` over `[rows, 24 * 128]` BF16 matrices.
    pub fn attention_gate(
        &self,
        stream: &CudaStream,
        attn: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
    ) -> anyhow::Result<()> {
        let (attn, gate, mut out) = (attn.view(), gate.view(), out.view_mut());
        ensure_rows("attn", attn.len(), ATTENTION_WIDTH)?;
        ensure!(
            gate.len() == attn.len() && out.len() == attn.len(),
            "attn, gate and out have {}, {} and {} elements",
            attn.len(),
            gate.len(),
            out.len()
        );
        let n = attn.len();
        let mut args = KernelArgs::default();
        args.ptr(&attn, stream)
            .ptr(&gate, stream)
            .ptr_mut(&mut out, stream)
            .u64(u64::try_from(n)?);
        // SAFETY: the arguments match `attention_gate_bf16(const bf16*, const bf16*, bf16*,
        // size_t)`, all three buffers hold `n` elements, a multiple of 8 (whole rows of
        // 3072), cudarc allocations are 256-byte aligned and rows keep 16-byte alignment, and
        // the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.attention_gate_bf16, grid_stride(n / 8)) }
    }

    /// Fused [`Self::attention_gate`] + dense FP8 activation quantization directly into
    /// `(values, scales)` (`[rows, 3072]` E4M3 and `[rows, 96]` UE8M0 on Blackwell or `[rows]`
    /// F32 scales inside the `[rows, 96]` byte slice on Ada `sm_89`), skipping the BF16
    /// intermediate and standalone quantizer. Bit-for-bit identical.
    pub fn attention_gate_quant_mxfp8(
        &self,
        stream: &CudaStream,
        attn: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        values: &mut impl DeviceOut<u8>,
        scales: &mut impl DeviceOut<u8>,
    ) -> anyhow::Result<()> {
        let (attn, gate) = (attn.view(), gate.view());
        let (mut values, mut scales) = (values.view_mut(), scales.view_mut());
        let rows = ensure_rows("attn", attn.len(), ATTENTION_WIDTH)?;
        let n = attn.len();
        ensure!(
            gate.len() == n,
            "attn and gate have {n} and {} elements",
            gate.len()
        );
        ensure!(
            values.len() == n && scales.len() == n / 32,
            "values/scales have {}/{} bytes, expected {n}/{}",
            values.len(),
            scales.len(),
            n / 32
        );
        if rows == 0 {
            return Ok(());
        }
        let (count_arg, config) = if cfg!(sm89) {
            (
                i32::try_from(rows).context("too many rows")?,
                LaunchConfig {
                    grid_dim: (u32::try_from(rows).context("too many rows")?, 1, 1),
                    block_dim: ((ATTENTION_WIDTH / 8) as u32, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        } else {
            let total_blocks32 = n / 32;
            let blocks = total_blocks32.div_ceil(32);
            (
                i32::try_from(total_blocks32).context("too many blocks")?,
                LaunchConfig {
                    grid_dim: (u32::try_from(blocks).context("too many blocks")?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        };
        let mut args = KernelArgs::default();
        args.ptr(&attn, stream)
            .ptr(&gate, stream)
            .ptr_mut(&mut values, stream)
            .ptr_mut(&mut scales, stream)
            .i32(count_arg);
        // SAFETY: the arguments match `attention_gate_quant_mxfp8(const bf16*, const bf16*,
        // u8*, u8*, int)`, `attn` and `gate` hold `rows * 3072` elements (16-byte aligned for
        // every row and 8-element thread vector), `values` holds `n` bytes and `scales`
        // `n / 32` bytes (`96 >= 4` bytes/row), and the kernel reads nothing before `pdl_wait`.
        unsafe { args.launch_pdl(stream, &self.attention_gate_quant_mxfp8, config) }
    }

    /// Multiplies each `row_width`-element row of `x` in place by the log-scaling factor
    /// of its position. Row `i` is at position `start + i`, where `start` is the one value
    /// in `start_position`, read on the device so a captured graph can replay at any
    /// position. Used on the query states (`row_width` 24 * 128) and relative states
    /// (24 * 16) of full attention.
    pub fn log_scale(
        &self,
        stream: &CudaStream,
        x: &mut CudaSlice<bf16>,
        row_width: usize,
        start_position: &CudaSlice<u32>,
        alpha: f32,
        n_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(row_width > 0, "row_width is zero");
        ensure!(
            start_position.len() == 1,
            "start_position has {} elements, expected 1",
            start_position.len()
        );
        let rows = ensure_rows("x", x.len(), row_width)?;
        if rows == 0 {
            return Ok(());
        }
        let rows = u32::try_from(rows).context("too many rows")?;
        let row_width = u32::try_from(row_width).context("row_width too large")?;
        let config = LaunchConfig {
            grid_dim: (rows, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.log_scale_bf16);
        launch
            .arg(x)
            .arg(&row_width)
            .arg(start_position)
            .arg(&alpha)
            .arg(&n_floor);
        // SAFETY: the arguments match `log_scale_bf16(bf16*, uint32_t, const uint32_t*, float,
        // float)`, `start_position` holds the one value the kernel reads, and `x` holds `rows` rows of `row_width` elements, one block per row.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// `out = f32(a) + f32(b)` for `[rows, 2304]` matrices: the residual add after
    /// attention.
    pub fn add_bf16_to_f32(
        &self,
        stream: &CudaStream,
        a: &CudaSlice<bf16>,
        b: &CudaSlice<bf16>,
        out: &mut CudaSlice<f32>,
    ) -> anyhow::Result<()> {
        ensure_rows("a", a.len(), HIDDEN)?;
        ensure!(
            b.len() == a.len() && out.len() == a.len(),
            "a, b and out have {}, {} and {} elements",
            a.len(),
            b.len(),
            out.len()
        );
        let n = a.len();
        let mut launch = stream.launch_builder(&self.add_bf16_bf16_f32);
        launch.arg(a).arg(b).arg(out).arg(&n);
        // SAFETY: the arguments match `add_bf16_bf16_f32(const bf16*, const bf16*, float*,
        // size_t)`, and all three buffers hold `n` elements.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// `out = bf16(residual + f32(x))` for `[rows, 2304]` matrices: the residual add that
    /// ends a decoder layer.
    pub fn add_to_bf16(
        &self,
        stream: &CudaStream,
        residual: &CudaSlice<f32>,
        x: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
    ) -> anyhow::Result<()> {
        ensure_rows("residual", residual.len(), HIDDEN)?;
        ensure!(
            x.len() == residual.len() && out.len() == residual.len(),
            "residual, x and out have {}, {} and {} elements",
            residual.len(),
            x.len(),
            out.len()
        );
        let n = residual.len();
        let mut launch = stream.launch_builder(&self.add_f32_bf16_bf16);
        launch.arg(residual).arg(x).arg(out).arg(&n);
        // SAFETY: the arguments match `add_f32_bf16_bf16(const float*, const bf16*, bf16*,
        // size_t)`, and all three buffers hold `n` elements.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// Weighted sum of each token's 8 expert outputs: `experts` is `[rows, 8, 2304]`,
    /// `weights` is `[rows, 8]` in the router's slot order, `out` is `[rows, 2304]`.
    pub fn moe_combine(
        &self,
        stream: &CudaStream,
        experts: &CudaSlice<bf16>,
        weights: &CudaSlice<f32>,
        out: &mut CudaSlice<bf16>,
    ) -> anyhow::Result<()> {
        let rows = ensure_rows("out", out.len(), HIDDEN)?;
        ensure!(
            experts.len() == rows * TOP_K * HIDDEN,
            "experts has {} elements, expected {rows} x {TOP_K} x {HIDDEN}",
            experts.len()
        );
        ensure!(
            weights.len() == rows * TOP_K,
            "weights has {} elements, expected {rows} x {TOP_K}",
            weights.len()
        );
        let n = out.len();
        let mut launch = stream.launch_builder(&self.moe_combine_bf16);
        launch.arg(experts).arg(weights).arg(out).arg(&n);
        // SAFETY: the arguments match `moe_combine_bf16(const bf16*, const float*, bf16*,
        // size_t)`, and the checks above size `experts` and `weights` for `n / 2304` rows.
        unsafe { launch.launch(grid_stride(n)) }?;
        Ok(())
    }

    /// `out = tanh(f32(logits) / softcap) * softcap` for BF16 `logits` of shape
    /// `[rows, 201024]`, keeping the first 200058 columns: `out` is `[rows, 200058]` F32.
    /// Vectorized (8-wide BF16 loads -> 2x float4 / 4x float2 stores) and launched with PDL.
    pub fn logit_softcap(
        &self,
        stream: &CudaStream,
        logits: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<f32>,
        softcap: f32,
    ) -> anyhow::Result<()> {
        let (logits, mut out) = (logits.view(), out.view_mut());
        let rows = ensure_rows("logits", logits.len(), PADDED_VOCAB)?;
        ensure!(
            out.len() == rows * VOCAB,
            "out has {} elements, expected {rows} x {VOCAB}",
            out.len()
        );
        if rows == 0 {
            return Ok(());
        }
        let n = out.len();
        let (in_width, out_width) = (PADDED_VOCAB as u32, VOCAB as u32);
        let total_chunks = rows * VOCAB.div_ceil(EMBEDDING_VEC);
        let mut args = KernelArgs::default();
        args.ptr(&logits, stream)
            .ptr_mut(&mut out, stream)
            .u64(u64::try_from(n)?)
            .u32(in_width)
            .u32(out_width)
            .f32(softcap);
        // SAFETY: the arguments match `logit_softcap_bf16_f32(const bf16*, float*, size_t,
        // uint32_t, uint32_t, float)`; `out` holds `n` elements, `logits` holds the same rows
        // at the wider stride, and the kernel reads nothing before `pdl_wait`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.logit_softcap_bf16_f32,
                grid_stride(total_chunks),
            )
        }
    }
}
