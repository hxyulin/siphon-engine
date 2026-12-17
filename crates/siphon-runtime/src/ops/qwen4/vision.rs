//! CUDA operator wrappers for Qwen 4 MoE's vision encoder (emitted from Laminar `stdlib/qwen4_misc_vision.lam`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _,
    LaunchConfig, PushKernelArg as _,
};
use half::bf16;

use crate::gpu::{Cubins, cubin};

pub const DIM: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
pub const HEAD_DIM_PAD: usize = 80;
pub const MLP_DIM: usize = 4304;
pub const MERGER_DIM: usize = 4608;
pub const OUT_DIM: usize = 2048;
pub const PATCH_VALUES: usize = 3 * 2 * 16 * 16; // 1536
pub const POS_GRID_SIDE: usize = 48;
pub const POS_EMBED_COUNT: usize = POS_GRID_SIDE * POS_GRID_SIDE; // 2304
pub const DEPTH: usize = 27;

const ROW_THREADS: u32 = 288;
const ATTN_ROWS: usize = 64;
const ATTN_THREADS: u32 = 128;
const ELEMENTWISE_BLOCKS: u32 = 1024;
const ELEMENTWISE_THREADS: u32 = 256;
const NULL: u64 = 0;

/// Loaded CUDA kernels for Qwen 4's 27-layer vision tower.
#[derive(Debug)]
pub struct Qwen4VisionOps {
    f32_to_bf16: CudaFunction,
    embed: CudaFunction,
    residual_norm: CudaFunction,
    qkv_rope: CudaFunction,
    attention: CudaFunction,
    gelu_tanh: CudaFunction,
    gelu_erf: CudaFunction,
    add_bias: CudaFunction,
}

fn row_config(rows: usize) -> anyhow::Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(rows).context("too many vision rows")?, 1, 1),
        block_dim: (ROW_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn elementwise_config(n: usize) -> LaunchConfig {
    let blocks = n
        .div_ceil(4 * ELEMENTWISE_THREADS as usize)
        .clamp(1, ELEMENTWISE_BLOCKS as usize);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "blocks clamped to ELEMENTWISE_BLOCKS (1024)"
    )]
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (ELEMENTWISE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Qwen4VisionOps {
    /// Loads the `qwen4_vision` cubin onto `ctx`.
    ///
    /// # Errors
    ///
    /// Returns an error if the cubin module or any kernel function cannot be loaded.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        let cubins = Cubins::from_env()?;
        let module = cubins.load(ctx, "qwen4_vision", cubin!("qwen4_vision"))?;
        let f = |name| {
            cubins
                .load_function(ctx, &module, name)
                .with_context(|| format!("loading {name}"))
        };
        Ok(Self {
            f32_to_bf16: f("qwen4_vision_f32_to_bf16")?,
            embed: f("qwen4_vision_embed")?,
            residual_norm: f("qwen4_vision_residual_norm")?,
            qkv_rope: f("qwen4_vision_qkv_rope")?,
            attention: f("qwen4_vision_attention")?,
            gelu_tanh: f("qwen4_vision_gelu_tanh")?,
            gelu_erf: f("qwen4_vision_gelu_erf")?,
            add_bias: f("qwen4_vision_add_bias")?,
        })
    }

    pub fn f32_to_bf16(
        &self,
        stream: &CudaStream,
        input: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, bf16>,
    ) -> anyhow::Result<()> {
        let n = input.len();
        ensure!(out.len() == n && n.is_multiple_of(4));
        if n == 0 {
            return Ok(());
        }
        let n_i64 = i64::try_from(n)?;
        let cfg = elementwise_config(n);
        let mut launch = stream.launch_builder(&self.f32_to_bf16);
        launch.arg(input).arg(out).arg(&n_i64);
        // SAFETY: `input` and `out` have matching length `n` (multiple of 4).
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused patch-bias + pos-interp + LN1"
    )]
    pub fn embed(
        &self,
        stream: &CudaStream,
        patch_emb: &CudaView<'_, bf16>,
        patch_bias: &CudaSlice<bf16>,
        pos_table: &CudaSlice<bf16>,
        ln1_w: &CudaSlice<bf16>,
        ln1_b: &CudaSlice<bf16>,
        rows: usize,
        grid_h: usize,
        grid_w: usize,
        eps: f32,
        x: &mut CudaViewMut<'_, f32>,
        xn: &mut CudaViewMut<'_, bf16>,
    ) -> anyhow::Result<()> {
        ensure!(patch_emb.len() == rows * DIM);
        ensure!(x.len() == rows * DIM && xn.len() == rows * DIM);
        let gh = i32::try_from(grid_h)?;
        let gw = i32::try_from(grid_w)?;
        let cfg = row_config(rows)?;
        let mut launch = stream.launch_builder(&self.embed);
        launch
            .arg(patch_emb)
            .arg(patch_bias)
            .arg(pos_table)
            .arg(ln1_w)
            .arg(ln1_b)
            .arg(&gh)
            .arg(&gw)
            .arg(&eps)
            .arg(x)
            .arg(xn);
        // SAFETY: all slices match `rows * DIM` or weight sizes (`DIM` / `POS_EMBED_COUNT * DIM`).
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused residual + optional LayerNorm"
    )]
    pub fn residual_norm(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, f32>,
        delta: Option<&CudaView<'_, bf16>>,
        bias: Option<&CudaSlice<bf16>>,
        ln: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        rows: usize,
        eps: f32,
        out: &mut CudaViewMut<'_, bf16>,
    ) -> anyhow::Result<()> {
        ensure!(x.len() == rows * DIM && out.len() == rows * DIM);
        let delta_ptr = delta.map_or(NULL, |d| d.device_ptr(stream).0);
        let bias_ptr = bias.map_or(NULL, |b| b.device_ptr(stream).0);
        let (norm_weight_ptr, norm_bias_ptr) = ln.map_or((NULL, NULL), |(w, b)| {
            (w.device_ptr(stream).0, b.device_ptr(stream).0)
        });
        let cfg = row_config(rows)?;
        let mut launch = stream.launch_builder(&self.residual_norm);
        launch
            .arg(x)
            .arg(&delta_ptr)
            .arg(&bias_ptr)
            .arg(&norm_weight_ptr)
            .arg(&norm_bias_ptr)
            .arg(&eps)
            .arg(out);
        // SAFETY: all non-null pointers remain live on `stream` for the duration of the launch.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "splits fused QKV into padded head-major Q/K/V"
    )]
    pub fn qkv_rope(
        &self,
        stream: &CudaStream,
        qkv: &CudaView<'_, bf16>,
        qkv_bias: &CudaSlice<bf16>,
        q_hm: &mut CudaViewMut<'_, bf16>,
        k_hm: &mut CudaViewMut<'_, bf16>,
        v_hm: &mut CudaViewMut<'_, bf16>,
        rows: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> anyhow::Result<()> {
        let frame_seq = grid_h * grid_w;
        ensure!(frame_seq > 0 && rows.is_multiple_of(frame_seq));
        ensure!(qkv.len() == rows * 3 * DIM);
        let hm_len = HEADS * rows * HEAD_DIM_PAD;
        ensure!(q_hm.len() == hm_len && k_hm.len() == hm_len && v_hm.len() == hm_len);
        let s_i32 = i32::try_from(frame_seq)?;
        let gh = i32::try_from(grid_h)?;
        let gw = i32::try_from(grid_w)?;
        let cfg = row_config(rows)?;
        let mut launch = stream.launch_builder(&self.qkv_rope);
        launch
            .arg(qkv)
            .arg(qkv_bias)
            .arg(q_hm)
            .arg(k_hm)
            .arg(v_hm)
            .arg(&s_i32)
            .arg(&gh)
            .arg(&gw);
        // SAFETY: slices have exact validated sizes `[rows, 3*DIM]` and `[B, HEADS, frame_seq, HEAD_DIM_PAD]`.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    pub fn attention(
        &self,
        stream: &CudaStream,
        q_hm: &CudaView<'_, bf16>,
        k_hm: &CudaView<'_, bf16>,
        v_hm: &CudaView<'_, bf16>,
        out: &mut CudaViewMut<'_, bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        self.attention_batched(stream, q_hm, k_hm, v_hm, out, rows, 1)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched multi-frame bidirectional FlashAttention"
    )]
    pub fn attention_batched(
        &self,
        stream: &CudaStream,
        q_hm: &CudaView<'_, bf16>,
        k_hm: &CudaView<'_, bf16>,
        v_hm: &CudaView<'_, bf16>,
        out: &mut CudaViewMut<'_, bf16>,
        frame_seq: usize,
        batch: usize,
    ) -> anyhow::Result<()> {
        ensure!(frame_seq > 0 && batch > 0);
        let rows = frame_seq * batch;
        let hm_len = HEADS * rows * HEAD_DIM_PAD;
        ensure!(q_hm.len() == hm_len && k_hm.len() == hm_len && v_hm.len() == hm_len);
        ensure!(out.len() == rows * DIM);
        let s_i32 = i32::try_from(frame_seq)?;
        let q_tiles = u32::try_from(frame_seq.div_ceil(ATTN_ROWS))?;
        let batch_u32 = u32::try_from(batch)?;
        let cfg = LaunchConfig {
            grid_dim: (q_tiles, u32::try_from(HEADS)?, batch_u32),
            block_dim: (ATTN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.attention);
        launch.arg(q_hm).arg(k_hm).arg(v_hm).arg(out).arg(&s_i32);
        // SAFETY: `q_hm/k_hm/v_hm` are `[batch, HEADS, frame_seq, HEAD_DIM_PAD]` and `out` is `[batch * frame_seq, DIM]`.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    pub fn gelu_tanh(
        &self,
        stream: &CudaStream,
        h: &mut CudaViewMut<'_, bf16>,
        bias: Option<&CudaSlice<bf16>>,
        cols: usize,
    ) -> anyhow::Result<()> {
        let n = h.len();
        ensure!(cols > 0 && cols.is_multiple_of(4) && n.is_multiple_of(cols));
        let bias_ptr = bias.map_or(NULL, |b| b.device_ptr(stream).0);
        let cols_i32 = i32::try_from(cols)?;
        let n_i64 = i64::try_from(n)?;
        let cfg = elementwise_config(n);
        let mut launch = stream.launch_builder(&self.gelu_tanh);
        launch.arg(h).arg(&bias_ptr).arg(&cols_i32).arg(&n_i64);
        // SAFETY: `h` has length `n` (multiple of `cols`), `bias` has length `cols` when non-null.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    pub fn gelu_erf(
        &self,
        stream: &CudaStream,
        h: &mut CudaViewMut<'_, bf16>,
        bias: Option<&CudaSlice<bf16>>,
        cols: usize,
    ) -> anyhow::Result<()> {
        let n = h.len();
        ensure!(cols > 0 && cols.is_multiple_of(4) && n.is_multiple_of(cols));
        let bias_ptr = bias.map_or(NULL, |b| b.device_ptr(stream).0);
        let cols_i32 = i32::try_from(cols)?;
        let n_i64 = i64::try_from(n)?;
        let cfg = elementwise_config(n);
        let mut launch = stream.launch_builder(&self.gelu_erf);
        launch.arg(h).arg(&bias_ptr).arg(&cols_i32).arg(&n_i64);
        // SAFETY: `h` has length `n` (multiple of `cols`), `bias` has length `cols` when non-null.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    pub fn add_bias(
        &self,
        stream: &CudaStream,
        h: &mut CudaViewMut<'_, bf16>,
        bias: &CudaSlice<bf16>,
        cols: usize,
    ) -> anyhow::Result<()> {
        let n = h.len();
        ensure!(cols > 0 && cols.is_multiple_of(4) && n.is_multiple_of(cols) && bias.len() == cols);
        let cols_i32 = i32::try_from(cols)?;
        let n_i64 = i64::try_from(n)?;
        let cfg = elementwise_config(n);
        let mut launch = stream.launch_builder(&self.add_bias);
        launch.arg(h).arg(bias).arg(&cols_i32).arg(&n_i64);
        // SAFETY: `h` has length `n` and `bias` has length `cols`.
        unsafe { launch.launch(cfg) }?;
        Ok(())
    }
}
