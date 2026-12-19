//! Per-visit decode execution, L2 prefetch scheduling, and multi-row `Ctx` helpers for [`Model`].

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut};
use half::bf16;
use siphon::TextConfig;

use super::{
    AttentionTemps, Ctx, GateScratch, MESSAGE_SLOTS, MoeScratch, Scratch, Trace, VisitState,
    VisitTrace, prefill,
};
use crate::{
    DeviceIn,
    ops::{
        Products, QuantFormat,
        attention::{self, DecodeStep, KvCache, MIN_SPLIT_SLOTS, ONE_TILE_SPLIT_SLOTS},
        experts::{self, ExpertActivations, MoeEnd},
        linear::{Gemm, Gemv, Pace, Prefetch, Start},
        linear_fp8::{Fp8Gemm, Fp8Gemv, Fp8Matrix, Fp8Rows, Mxfp8Gemm, Mxfp8Gemv, Mxfp8Matrix},
        linear_rows::{self, RowsProduct},
        megakernel,
        misc::DepthGateSlot,
        norm::KvConvWeights,
        routing::{DepthStep, NormDest, StepPartial},
    },
    weights::{
        ExpertFormat, InputNorms, KvConv, LayerWeights, MessageGateWeights, OutputProjection,
    },
};

/// Where a step copies the draft's feature taps, as prefill and verify record them: the
/// partial block entering each tap visit, then the final normed hidden state.
pub(super) struct StepTaps<'a> {
    pub(super) layout: &'a crate::ops::spec::TapLayout,
    pub(super) taps: Option<&'a mut CudaSlice<bf16>>,
    /// Visits enqueued so far.
    pub(super) visit: usize,
}

impl StepTaps<'_> {
    /// Copies `hidden`, the input of the next visit, if that visit is tapped.
    pub(super) fn visit(&mut self, ctx: &Ctx, hidden: &CudaSlice<bf16>) -> anyhow::Result<()> {
        let index = self.visit;
        self.visit += 1;
        let Some(taps) = self.taps.as_deref_mut() else {
            return Ok(());
        };
        if let Some(tap) = self.layout.visits.iter().position(|&v| v == index) {
            ctx.kernels
                .spec
                .copy_tap(&ctx.stream, hidden, taps, tap, self.layout.len())?;
        }
        Ok(())
    }

    pub(super) fn final_hidden(
        &mut self,
        ctx: &Ctx,
        hidden: &CudaSlice<bf16>,
    ) -> anyhow::Result<()> {
        let count = self.layout.len();
        match self.taps.as_deref_mut() {
            Some(taps) if self.layout.final_hidden => {
                ctx.kernels
                    .spec
                    .copy_tap(&ctx.stream, hidden, taps, count - 1, count)
            }
            _ => Ok(()),
        }
    }
}

/// Bytes of the LM head the last visit prefetches. 32 MiB took a step from 3.865 to 3.853 ms
/// with BF16 weights and from 2.935 to 2.931 ms with FP8 weights; 16 and 48 MiB gained no
/// more.
pub(super) const LM_HEAD_PREFETCH_BYTES: usize = 32 << 20;

/// The rate of the paced prefetches with FP8 weights, in TB/s. Once the expert kernel ended
/// the MoE block and the router ran as one cluster, the chain between prefetches got shorter
/// and a faster pace paid. FP8 cache, ms per step at contexts 0, 32K and 128K: 1.1 took
/// 2.857, 3.374 and 4.356; 1.3 took 2.816, 3.329 and 4.312; 1.4 took 2.795, 3.318 and 4.303;
/// 1.5 took 2.780, 3.315 and 4.298; 1.6 took 2.780, 3.327 and 4.315; 1.7 took 2.810, 3.370
/// and 4.356.
///
/// The RTX 4090 reads DRAM at 1.0 TB/s (10251 MHz / 984 GB/s under compute Force-P2).
/// Measured with native sm_89 FP8/MXFP8/NVFP4 kernels, ms per step at contexts 0 and 32K:
/// 0.6 took 4.485 and 5.048; 0.7 took 4.334 and 4.915 (and beat 0.8 across all verify
/// widths 1..=8 by 0.06 to 0.11 ms); 0.8 took 4.354 and 4.869; 0.9 took 4.487 and 4.946;
/// loads took 4.528 and 4.962; no prefetch took 5.051 and 5.467.
/// Target fraction of theoretical peak DRAM bandwidth for paced FP8 L2 prefetches.
/// Matches ~1.50 TB/s on RTX 5090 (1.792 TB/s * 0.84). On Ada (`sm_89`), enabling the
/// `B = 1` megakernel shortened the chain between prefetches so 0.80 (~0.81 TB/s on RTX
/// 4090) won across contexts 0, 4K and 32K (4.225 / 4.365 / 4.791 ms vs 4.285 / 4.451 /
/// 4.891 at 0.70), while multi-row verify/batch peaks at 0.75 (~0.76 TB/s).
pub(super) fn prefetch_bw_fraction() -> f32 {
    if crate::gpu::is_sm89_mode() {
        0.80
    } else {
        0.84
    }
}
/// Target fraction of theoretical peak DRAM bandwidth for multi-row FP8 L2 prefetches.
pub(super) fn prefetch_rows_bw_fraction() -> f32 {
    if crate::gpu::is_sm89_mode() {
        0.75
    } else {
        0.84
    }
}
/// Upper clamp on paced prefetch rate (TB/s).
pub(super) const PREFETCH_TB_PER_S_MAX: f32 = 2.0;

/// The first bytes of a buffer to prefetch, at most its whole length.
struct PrefetchStart<'a>(&'a dyn Prefetch, usize);

impl Prefetch for PrefetchStart<'_> {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        let (p, n) = self.0.device_bytes(stream);
        (p, n.min(self.1))
    }
}

/// A visit's sliding KV ring, for the prefetch: the key and value buffers, the bytes of one
/// slot, and the device address of the step's position.
#[derive(Clone, Copy)]
pub(super) struct Window {
    pub(super) buffers: [(u64, usize); 2],
    pub(super) slot_bytes: usize,
    pub(super) position: u64,
}

/// The filled slots of one buffer of a [`Window`].
pub(super) struct RingPrefetch {
    ptr: u64,
    bytes: usize,
    slot_bytes: usize,
    position: u64,
}

impl Prefetch for RingPrefetch {
    fn device_bytes(&self, _stream: &CudaStream) -> (u64, usize) {
        (self.ptr, self.bytes)
    }

    fn ring(&self, _stream: &CudaStream) -> Option<(usize, u64)> {
        Some((self.slot_bytes, self.position))
    }
}

impl Window {
    /// The filled slots of the keys and the values.
    pub(super) fn prefetch(self) -> [RingPrefetch; 2] {
        self.buffers.map(|(ptr, bytes)| RingPrefetch {
            ptr,
            bytes,
            slot_bytes: self.slot_bytes,
            position: self.position,
        })
    }
}

/// Which layer a visit runs, and whose weights it prefetches next.
#[derive(Clone, Copy)]
pub(super) struct VisitPlan {
    pub(super) layer: usize,
    /// The layer's index among the looped layers, on passes after the first, which take
    /// messages.
    pub(super) looped: Option<usize>,
    pub(super) next: Upcoming,
    /// Whether large global NVFP4 / NVFP4-G32 caches should use the wide streaming kernel.
    pub(super) wide_fp4: bool,
    /// Whether to use the Blackwell PDL-native fused decode kernels.
    pub(super) use_mega: bool,
    /// Whether `position < SHORT_ATTN_MAX_POSITION` (uses compact 4-split attention grid).
    pub(super) short_ctx: bool,
}

/// Each visit's layer and whether it takes messages, with the visits after it: each visit
/// starts prefetching the next one's weights, which need the visit after that.
pub(super) fn visit_plan(cfg: &TextConfig, passes: usize) -> Vec<((usize, bool), Upcoming)> {
    let (core_start, core_end) = (cfg.loop_config.core_start, cfg.loop_config.core_end);
    let looped = core_end - core_start;
    let plan: Vec<(usize, bool)> = cfg
        .visit_layers(passes)
        .into_iter()
        .enumerate()
        .map(|(v, layer)| {
            (
                layer,
                v >= core_start + looped && v < core_start + passes * looped,
            )
        })
        .collect();
    (0..plan.len())
        .map(|v| {
            (
                plan[v],
                Upcoming {
                    next_window: None,
                    after_window: None,
                    next: plan.get(v + 1).copied(),
                    after: plan.get(v + 2).copied(),
                },
            )
        })
        .collect()
}

/// The visits after one, whose weights it prefetches.
#[derive(Clone, Copy, Default)]
pub(super) struct Upcoming {
    /// The sliding KV rings of the next visit and of the one after it, if they slide.
    pub(super) next_window: Option<Window>,
    pub(super) after_window: Option<Window>,
    /// The next visit's layer and whether it takes messages.
    pub(super) next: Option<(usize, bool)>,
    /// The same for the visit after the next.
    pub(super) after: Option<(usize, bool)>,
}

/// The count of block states in use, the leading rows of `Scratch::blocks`.
pub(super) struct Blocks {
    pub(super) len: usize,
    pub(super) max: usize,
}

impl Blocks {
    /// The block states in use, F32 `[len, hidden]`.
    pub(super) fn rows<'a>(
        &self,
        states: &'a CudaSlice<f32>,
        hidden: usize,
    ) -> anyhow::Result<CudaView<'a, f32>> {
        ensure!(self.len > 0, "depth attention needs a block state");
        Ok(states.slice(..self.len * hidden))
    }
}

/// One product of [`Ctx::gemm_rows`]: `out [m, n] = x [m, k] @ weight [n, k]^T`.
pub(super) struct RowProduct<'a> {
    /// BF16 weight matrix, or `None` when released because a quantized copy covers every
    /// code path.
    pub(super) weight: Option<&'a CudaSlice<bf16>>,
    /// The weight's per-row FP8 copy, which the multi-row kernel (or FP8 GEMM) reads
    /// instead when every product of a batch has one.
    pub(super) fp8: Option<&'a Fp8Matrix>,
    /// Optional MXFP8 block-32 copy (for `W_o`), preferred by the FP8 tensor-core GEMM
    /// when `prefill_dense_o == Products::Fp8`.
    pub(super) mxfp8: Option<&'a Mxfp8Matrix>,
    pub(super) x: CudaView<'a, bf16>,
    pub(super) out: CudaViewMut<'a, bf16>,
}

/// What [`Ctx::attention_inputs`] reads and writes.
struct AttentionInputs<'a> {
    /// The visit input.
    x: &'a CudaSlice<bf16>,
    /// The block states so far, F32 `[blocks, hidden]`.
    states: CudaView<'a, f32>,
    /// Receives the normalized visit input.
    normed: CudaViewMut<'a, f32>,
    qkv_in: &'a mut [CudaSlice<bf16>; 3],
    gate: &'a mut GateScratch,
    /// On looped passes after the first: the layer's message gates, its index among the
    /// looped layers, and every looped layer's messages.
    messages: Option<(
        &'a [MessageGateWeights; MESSAGE_SLOTS],
        usize,
        &'a CudaSlice<f32>,
    )>,
}

impl Ctx {
    /// The weights a visit of `layer` reads first: the attention projections and, with
    /// `messages`, the message gates that build their inputs, then the fused attention
    /// step's small weights, which nothing has read since the previous step. The
    /// projections are their FP8 copies when the layer has them. With `rows`, the gates'
    /// matrices are those a verify pass reads.
    pub(super) fn visit_prefetch(
        &self,
        layer: usize,
        messages: bool,
        rows: bool,
    ) -> Vec<&dyn Prefetch> {
        let w = &self.weights.layers[layer];
        let mut weights: Vec<&dyn Prefetch> = Vec::new();
        if let Some(gates) = w.message_gates.as_ref().filter(|_| messages) {
            for g in &gates[..3] {
                weights.extend(if rows {
                    g.rows_matrices()
                } else {
                    g.decode_matrices()
                });
            }
        }
        let a = &w.attention;
        if let Some(fp8) = &w.fp8 {
            weights.extend(fp8.inputs.iter().map(|m| m as &dyn Prefetch));
        } else if let Ok(projs) = a.input_projections() {
            weights.extend(projs.into_iter().map(|m| m as &dyn Prefetch));
        }
        weights
            .extend([&a.q_clip_scale, &a.rel_clip_scale, &a.rel_table].map(|m| m as &dyn Prefetch));
        if let KvConv::Static { k, v } = &a.kv_conv {
            weights.extend([k as &dyn Prefetch, v]);
        }
        weights
    }

    /// Starts prefetching what a visit of `layer` reads after its projections: the output
    /// projection, the MLP message gate if `gated`, then the projections of the visit
    /// after it, `next`, or the start of the LM head after the last visit. With `rows`,
    /// the gates' matrices are those a verify pass reads.
    pub(super) fn prefetch_rest(
        &self,
        layer: usize,
        gated: bool,
        next: Option<(usize, bool)>,
        rows: bool,
        window: Option<Window>,
    ) -> anyhow::Result<()> {
        let w = &self.weights.layers[layer];
        let mut prefetch: Vec<&dyn Prefetch> =
            if let Some(o) = w.fp8.as_ref().and_then(|f| f.o.as_ref()) {
                vec![o]
            } else if self.weights.output == OutputProjection::Mxfp8
                && let Some(o) = w.mxfp8_o.as_ref()
            {
                vec![o]
            } else if let Some(o) = w.attention.o.as_ref() {
                vec![o]
            } else {
                Vec::new()
            };
        if let Some(gates) = w.message_gates.as_ref().filter(|_| gated) {
            prefetch.extend(if rows {
                gates[3].rows_matrices()
            } else {
                gates[3].decode_matrices()
            });
        }
        if rows || w.fp8.is_some() {
            // Prefetch F32 router weights for verify passes and FP8 decode so
            // moe_router_step_2304 hits L2 while overlapping the fused pre-MLP kernel.
            prefetch.push(&w.router);
        }
        let lm_head_start;
        // With FP8 weights, the next visit's sliding KV ring too, once every slot is filled
        // (see `Prefetch::ring`): at 32K its attention took 8.1 us with the window in DRAM.
        let window = window.filter(|_| w.fp8.is_some()).map(Window::prefetch);
        if let Some((layer, messages)) = next {
            prefetch.extend(self.visit_prefetch(layer, messages, rows));
            prefetch.extend(window.iter().flatten().map(|r| r as &dyn Prefetch));
        } else {
            // The last visit's experts leave DRAM bandwidth to spare for the start of the
            // LM head, which the step reads next.
            let lm_head: &dyn Prefetch =
                match (&self.weights.lm_head_nvfp4, &self.weights.lm_head_fp8) {
                    (Some(nvfp4), _) => nvfp4,
                    (_, Some(fp8)) => fp8,
                    (None, None) => self.weights.lm_head.slice(),
                };
            lm_head_start = PrefetchStart(lm_head, self.lm_head_prefetch_bytes);
            prefetch.push(&lm_head_start);
        }
        self.kernels
            .linear
            .prefetch(&self.stream, &prefetch, self.prefetch_pace(layer, rows))
    }

    /// The pace of a prefetch that runs beside a visit of `layer`. With FP8 weights a
    /// visit prefetches half the bytes, so a fixed rate leaves DRAM bandwidth to the main
    /// stream. With BF16 weights the prefetch uses loads, which yield to the main stream:
    /// paced at 1.5 TB/s beside sliding layers, a step took 3.669 instead of 3.767 ms at
    /// context 0 but 4.934 instead of 4.777 ms at 32K, where it slowed the attention's
    /// reads of the window's cache. At 1.2 TB/s it took 3.831 ms at context 0.
    pub(super) fn prefetch_pace(&self, layer: usize, rows: bool) -> Pace {
        if self.weights.layers[layer].fp8.is_some() {
            Pace::Rate(if rows {
                self.prefetch_rows_tb_per_s
            } else {
                self.prefetch_tb_per_s
            })
        } else {
            Pace::Loads
        }
    }

    /// One decoder-layer visit, as MLX-LM's `DecoderLayer.__call__`, from `s.hidden` to
    /// `s.out`; the two then swap.
    #[expect(
        clippy::too_many_lines,
        reason = "follows DecoderLayer.__call__ op by op"
    )]
    pub(super) fn visit(
        &self,
        s: &mut Scratch,
        state: &mut VisitState,
        plan: VisitPlan,
        blocks: &mut Blocks,
        trace: Option<&mut Trace>,
    ) -> anyhow::Result<()> {
        let VisitPlan {
            layer,
            looped,
            next,
            wide_fp4,
            use_mega,
            short_ctx,
        } = plan;
        let w = &self.weights.layers[layer];
        let sliding = self.config.is_sliding(layer);
        let hidden = self.hidden();
        let block_start = layer.is_multiple_of(self.config.n_layers_per_attn_res_block);
        ensure!(
            !block_start || blocks.len < blocks.max,
            "more block states than planned"
        );
        let gates = w.message_gates.as_ref().zip(looped);
        // The previous visit started prefetching this visit's weights once its experts
        // finished, and the step started the first visit's projections. The first visit
        // starts the rest of its own here, and does not wait for its projections: they read
        // from DRAM alongside the prefetch.
        if layer == 0 {
            self.prefetch_rest(layer, gates.is_some(), next.next, false, next.next_window)?;
        }

        // The normalized visit input goes straight into the new block state at a block start.
        let (states, mut rest) = s.blocks.split_at_mut(blocks.len * hidden);
        let normed = if block_start {
            rest.slice_mut(..hidden)
        } else {
            s.normed_residual.as_view_mut()
        };
        let one_input = self.attention_inputs(
            w,
            AttentionInputs {
                x: &s.hidden,
                states: states.slice(..),
                normed,
                qkv_in: &mut s.qkv_in,
                gate: &mut s.gate,
                messages: gates.map(|(g, i)| (g, i, &s.messages)),
            },
            sliding,
            block_start,
            use_mega,
        )?;
        if block_start {
            blocks.len += 1;
        }
        let [q_in, k_in, v_in] = &s.qkv_in;
        let (k_in, v_in) = if one_input {
            (q_in, q_in)
        } else {
            (k_in, v_in)
        };
        self.attention(
            state,
            &mut s.attention,
            &s.position,
            w,
            sliding,
            [q_in, k_in, v_in],
            wide_fp4,
            use_mega,
            short_ctx,
        )?;
        // The post-attention conv and residual add, depth attention for the MLP input,
        // optional MLP message gate, and MoE router.
        let [.., conv_state, _] = &mut state.conv;
        let fused_end = w.fp8.is_some();
        if let Some((gates, i)) = gates {
            let msg_off = (i * MESSAGE_SLOTS + 3) * hidden;
            let msg_in_row = i * 2 * hidden + hidden..i * 2 * hidden + 2 * hidden;
            let g = &gates[3];
            let block_rows = blocks.rows(&s.blocks, hidden)?;
            let proj_view = s.attention.proj.as_view();
            let hid_view = (!block_start).then(|| s.hidden.as_view());
            let mlp_q_view = w.mlp_query.as_view();
            if use_mega && let Some(gfp8) = g.fp8.as_ref() {
                self.kernels.megakernel.depth_gate_mlp_zg_fp8(
                    &self.stream,
                    &block_rows,
                    &proj_view,
                    &w.post_attention_conv,
                    conv_state.as_view_mut(),
                    hid_view.as_ref(),
                    s.residual.as_view_mut(),
                    &mlp_q_view,
                    gfp8,
                    &s.gate.inputs[3].slice(msg_in_row),
                    &s.messages.slice(msg_off..msg_off + hidden),
                    &w.mlp_norm,
                    &mut s.mlp_x,
                    self.eps(),
                )?;
            } else {
                let mut slot = DepthGateSlot {
                    down_weight: g.down.as_ref(),
                    input_msg: s.gate.inputs[3].slice(msg_in_row),
                    forget: &g.forget,
                    gain: &g.gain,
                    fp8: g.fp8.as_ref(),
                    norm_weight: &w.mlp_norm,
                    normed: s.mlp_x.as_view_mut(),
                };
                self.kernels.misc.depth_gate_mlp_step(
                    &self.stream,
                    &block_rows,
                    &proj_view,
                    &w.post_attention_conv,
                    conv_state.as_view_mut(),
                    hid_view.as_ref(),
                    s.residual.as_view_mut(),
                    &mlp_q_view,
                    &mut slot,
                    &s.messages.slice(msg_off..msg_off + hidden),
                    None,
                    self.eps(),
                )?;
            }
        } else if use_mega {
            let block_rows = blocks.rows(&s.blocks, hidden)?;
            let proj_view = s.attention.proj.as_view();
            let hid_view = (!block_start).then(|| s.hidden.as_view());
            let mlp_q_view = w.mlp_query.as_view();
            self.kernels.megakernel.depth_attn_fast_conv(
                &self.stream,
                &block_rows,
                &proj_view,
                &w.post_attention_conv,
                conv_state.as_view_mut(),
                hid_view.as_ref(),
                s.residual.as_view_mut(),
                &mlp_q_view,
                &mut s.mlp_x,
                &w.mlp_norm,
                self.eps(),
            )?;
        } else {
            let mlp_dest = NormDest {
                out: s.mlp_x.as_view_mut(),
                weight: Some(&w.mlp_norm),
            };
            self.kernels.routing.depth_attention_step(
                &self.stream,
                DepthStep {
                    blocks: blocks.rows(&s.blocks, hidden)?,
                    partial: StepPartial::ConvResidual {
                        x: s.attention.proj.as_view(),
                        weight: &w.post_attention_conv,
                        state: conv_state.as_view_mut(),
                        hidden: (!block_start).then(|| s.hidden.as_view()),
                        residual: s.residual.as_view_mut(),
                    },
                    normed_partial: None,
                    queries: w.mlp_query.as_view(),
                    batch: 1,
                    out: None,
                    dests: [None, None, None, Some(mlp_dest)],
                    dst_stride: 0,
                },
                self.eps(),
            )?;
        }
        // With FP8 weights the expert kernel also runs the MoE combine, the post-MLP conv and
        // the residual add into `s.out`, which a separate kernel after it took 2.4 us of: a
        // step took 2.862 instead of 2.883 ms at context 0. With BF16 weights the step waits
        // on the prefetch, which forks after the expert kernel, and the fused end delayed it:
        // 3.752 instead of 3.715 ms.
        let fused = fused_end;
        self.moe(
            w,
            &mut s.moe,
            &s.mlp_x,
            fused.then_some((&mut state.conv[3], &s.residual, &mut s.out)),
        )?;
        // The experts are the visit's last DRAM stream, so the next visit's weights start
        // as soon as they finish, beside the conv and the next visit's depth attention.
        // Forking after a separate conv kernel took a step from 3.767 to 3.829 ms with BF16
        // weights and from 2.883 to 2.897 ms with FP8 weights. Forking before the router, so
        // that the prefetch overlaps the experts, took 4.02 and 3.33 ms. The main stream first
        // waits for this visit's prefetch, which has usually finished by then.
        if let Some((layer, messages)) = next.next {
            self.kernels.linear.join_prefetch(&self.stream)?;
            self.prefetch_rest(layer, messages, next.after, false, next.after_window)?;
        }
        if !fused {
            self.kernels.conv.moe_conv_residual(
                &self.stream,
                &s.moe.down,
                &s.moe.weights,
                &w.post_mlp_conv,
                &mut state.conv[3],
                &s.residual,
                &mut s.out,
            )?;
        }

        if let Some(t) = trace {
            t.visits.push(VisitTrace {
                input: self.stream.clone_dtoh(&s.hidden)?,
                output: self.stream.clone_dtoh(&s.out)?,
                blocks: self.stream.clone_dtoh(&blocks.rows(&s.blocks, hidden)?)?,
            });
        }
        std::mem::swap(&mut s.hidden, &mut s.out);
        Ok(())
    }

    /// The normalized query, key and value inputs of attention into `a.qkv_in`, as
    /// `_self_attention` in MLX-LM's sliding and full decoder layers, and the normalized
    /// visit input into `a.normed`. Returns whether the layer has one shared input, in
    /// `a.qkv_in[0]`.
    #[expect(
        clippy::too_many_lines,
        reason = "fused and unfused attention-input paths"
    )]
    fn attention_inputs(
        &self,
        w: &LayerWeights,
        a: AttentionInputs<'_>,
        sliding: bool,
        block_start: bool,
        use_mega: bool,
    ) -> anyhow::Result<bool> {
        let hidden = self.hidden();
        let norms: [&CudaSlice<bf16>; 3] = match &w.input_norms {
            InputNorms::Shared(norm) => [norm; 3],
            InputNorms::Separate { q, k, v } => [q, k, v],
        };
        let shared = matches!(w.input_norms, InputNorms::Shared(_));
        let Some(query) = &w.attention_query else {
            // Layer 0: no depth attention and no messages, one shared BF16 input. The step's
            // first kernel, `Misc::decode_prologue`, has written its unweighted norm into the
            // first block state, which is `a.normed`, and its normed input into `qkv_in[0]`.
            ensure!(
                a.messages.is_none(),
                "layer without depth attention got messages"
            );
            return Ok(true);
        };
        let count = if sliding { 1 } else { 3 };
        ensure!(
            shared == (count == 1),
            "shared input norms must go with one depth-attention query"
        );
        let [g0, g1, g2, _] = &mut a.gate.inputs;
        let [q0, q1, q2] = &mut *a.qkv_in;
        if let Some((gates, looped, messages)) = a.messages {
            let msg_in_row = looped * 2 * hidden + hidden..looped * 2 * hidden + 2 * hidden;
            let message = looped * MESSAGE_SLOTS * hidden;
            let x_view = a.x.as_view();
            let q_view = query.as_view();
            if use_mega
                && let (Some(f0), Some(f1), Some(f2)) = (
                    gates[0].fp8.as_ref(),
                    gates[1].fp8.as_ref(),
                    gates[2].fp8.as_ref(),
                )
            {
                self.kernels.megakernel.depth_gate_pre_zg_fp8(
                    &self.stream,
                    &a.states,
                    &x_view,
                    block_start.then_some(a.normed),
                    &q_view,
                    if shared { 0 } else { hidden },
                    [f0, f1, f2],
                    [
                        g0.slice(msg_in_row.clone()),
                        g1.slice(msg_in_row.clone()),
                        g2.slice(msg_in_row),
                    ],
                    &messages.slice(message..message + 3 * hidden),
                    norms,
                    [q0, q1, q2],
                    self.eps(),
                )?;
                return Ok(false);
            }
            let mut slots = [
                DepthGateSlot {
                    down_weight: gates[0].down.as_ref(),
                    input_msg: g0.slice(msg_in_row.clone()),
                    forget: &gates[0].forget,
                    gain: &gates[0].gain,
                    fp8: gates[0].fp8.as_ref(),
                    norm_weight: norms[0],
                    normed: q0.as_view_mut(),
                },
                DepthGateSlot {
                    down_weight: gates[1].down.as_ref(),
                    input_msg: g1.slice(msg_in_row.clone()),
                    forget: &gates[1].forget,
                    gain: &gates[1].gain,
                    fp8: gates[1].fp8.as_ref(),
                    norm_weight: norms[1],
                    normed: q1.as_view_mut(),
                },
                DepthGateSlot {
                    down_weight: gates[2].down.as_ref(),
                    input_msg: g2.slice(msg_in_row),
                    forget: &gates[2].forget,
                    gain: &gates[2].gain,
                    fp8: gates[2].fp8.as_ref(),
                    norm_weight: norms[2],
                    normed: q2.as_view_mut(),
                },
            ];
            self.kernels.misc.depth_gate_step(
                &self.stream,
                &a.states,
                &x_view,
                Some(a.normed),
                &q_view,
                if shared { 0 } else { hidden },
                &mut slots,
                &messages.slice(message..message + 3 * hidden),
                None,
                self.eps(),
            )?;
            return Ok(false);
        }
        // Without messages, the depth-attention kernel applies the input norms directly.
        if use_mega {
            let x_view = a.x.as_view();
            let q_view = query.as_view();
            let ws = if shared {
                [Some(norms[0]), None, None]
            } else {
                [Some(norms[0]), Some(norms[1]), Some(norms[2])]
            };
            self.kernels.megakernel.depth_attn_fast_pre(
                &self.stream,
                &a.states,
                &x_view,
                block_start.then_some(a.normed),
                &q_view,
                count,
                [q0, q1, q2],
                ws,
                self.eps(),
            )?;
            return Ok(shared);
        }
        let dests = if shared {
            [
                Some(NormDest {
                    out: q0.as_view_mut(),
                    weight: Some(norms[0]),
                }),
                None,
                None,
            ]
        } else {
            [(q0, norms[0]), (q1, norms[1]), (q2, norms[2])].map(|(q, norm)| {
                Some(NormDest {
                    out: q.as_view_mut(),
                    weight: Some(norm),
                })
            })
        };
        let [d0, d1, d2] = dests;
        self.kernels.routing.depth_attention_step(
            &self.stream,
            DepthStep {
                blocks: a.states,
                partial: StepPartial::Bf16(a.x.as_view()),
                normed_partial: Some(a.normed),
                queries: query.as_view(),
                batch: 1,
                out: None,
                dests: [d0, d1, d2, None],
                dst_stride: 0,
            },
            self.eps(),
        )?;
        Ok(shared)
    }

    /// Attention from the normalized query, key and value inputs to the output projection
    /// in `t.proj`, as MLX-LM's `SlidingAttention` and `FullAttention`.
    #[expect(
        clippy::too_many_lines,
        reason = "follows SlidingAttention and FullAttention op by op"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "layer state, temps, position, weights, inputs and dispatch flags"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "sliding, wide_fp4, use_mega, and short_ctx select attention graph paths"
    )]
    fn attention(
        &self,
        state: &mut VisitState,
        t: &mut AttentionTemps,
        position: &CudaSlice<u32>,
        w: &LayerWeights,
        sliding: bool,
        [q_in, k_in, v_in]: [&CudaSlice<bf16>; 3],
        wide_fp4: bool,
        use_mega: bool,
        short_ctx: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let a = &w.attention;

        // Every projection of the three inputs in one launch, in the order of
        // `input_projections`.
        let mut outs = vec![
            (q_in, &mut t.q_raw),
            (q_in, &mut t.r_raw),
            (q_in, &mut t.gate),
            (q_in, &mut t.sinks),
            (k_in, &mut t.k_raw),
            (v_in, &mut t.v_raw),
        ];
        if matches!(a.kv_conv, KvConv::Dynamic { .. }) {
            outs.push((k_in, &mut t.k_dynamic));
            outs.push((v_in, &mut t.v_dynamic));
        }
        // Early starts measured faster with FP8 weights (2.94 ms per step against 3.08) and
        // slower with BF16 weights (4.00 against 3.87), whose early blocks take the SMs the
        // prefetch at the start of the visit needs.
        if let Some(fp8) = &w.fp8 {
            let mut products: Vec<_> = fp8
                .inputs
                .iter()
                .zip(&mut outs)
                .map(|(weight, (x, out))| Fp8Gemv::new(weight, *x, *out))
                .collect();
            self.kernels
                .linear_fp8
                .gemv(&self.stream, &mut products, Start::Early)?;
        } else {
            let mut products: Vec<_> = a
                .input_projections()?
                .into_iter()
                .zip(&mut outs)
                .map(|(weight, (x, out))| Gemv::new(weight, *x, *out))
                .collect();
            self.kernels
                .linear
                .gemv_bf16(&self.stream, &mut products, Start::Serial)?;
        }

        let conv = match &a.kv_conv {
            KvConv::Static { k, v } => KvConvWeights::Static { k, v },
            KvConv::Dynamic {
                k_static, v_static, ..
            } => KvConvWeights::Dynamic {
                k_dynamic: t.k_dynamic.as_view(),
                v_dynamic: t.v_dynamic.as_view(),
                k_static,
                v_static,
            },
        };
        // Post-processing, relative bias, KV append, attention and output gate in one
        // launch.
        let [k_state, v_state, ..] = &mut state.conv;
        let mut decode_step = DecodeStep {
            k_raw: &t.k_raw,
            v_raw: &t.v_raw,
            conv,
            k_state,
            v_state,
            q_raw: &t.q_raw,
            q_scale: &a.q_clip_scale,
            r_raw: &t.r_raw,
            r_scale: &a.rel_clip_scale,
            table: &a.rel_table,
            sinks: &t.sinks,
            gate: &t.gate,
            log_scale: (!sliding)
                .then_some((cfg.log_scaling_alpha, cfg.log_scaling_n_floor as f32)),
            qk_threshold: cfg.qk_l2_clip_threshold,
            rel_threshold: cfg.rel_l2_clip_threshold,
            eps: self.eps(),
            out: &mut t.gated,
            min_split_slots: if w.fp8.is_some() {
                ONE_TILE_SPLIT_SLOTS
            } else {
                MIN_SPLIT_SLOTS
            },
            prefer_wide: wide_fp4,
        };
        // On Ada (`sm_89`), 128-thread `decode_step_fp8` fits 2 CTAs/SM (32 splits = 256 CTAs =
        // 1 wave of 1-tile splits) and beats 384-thread `decode_step_wg3_split_fp8` (1 CTA/SM,
        // 16 splits = 2 tiles/CTA) on full 2048-token sliding windows (6.9 us vs 10.0 us), while
        // `decode_step_wg3_split_*` still wins at `short_ctx` (`pos < 256`, 4 splits = 32 CTAs).
        let mega_splits = if use_mega {
            if short_ctx {
                Some(megakernel::SHORT_ATTN_SPLITS)
            } else if sliding && !crate::gpu::is_sm89_mode() {
                Some(self.kernels.megakernel.sliding_attn_splits())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(splits) = mega_splits {
            self.kernels.megakernel.decode_step_wg3(
                &self.stream,
                &mut state.kv,
                position,
                &mut t.mega_partials,
                &mut decode_step,
                splits,
            )?;
        } else {
            self.kernels.attention.decode_step(
                &self.stream,
                &mut state.kv,
                position,
                &mut t.partials,
                decode_step,
            )?;
        }
        // decode_step triggers early, and no prefetch starts here.
        if let Some(o) = w.fp8.as_ref().and_then(|f| f.o.as_ref()) {
            self.kernels.linear_fp8.gemv(
                &self.stream,
                &mut [Fp8Gemv::new(o, &t.gated, &mut t.proj)],
                Start::Early,
            )
        } else if self.weights.output == OutputProjection::Mxfp8
            && let Some(o) = w.mxfp8_o.as_ref()
        {
            self.kernels.linear_fp8.gemv_mxfp8(
                &self.stream,
                &mut [Mxfp8Gemv::new(o, &t.gated, &mut t.proj)],
                Start::Early,
            )
        } else {
            let o =
                a.o.as_ref()
                    .context("BF16 W_o was released; quantized copy required")?;
            self.kernels.linear.gemv_bf16(
                &self.stream,
                &mut [Gemv::new(o, &t.gated, &mut t.proj)],
                Start::Early,
            )
        }
    }

    /// MLX-LM's `SparseMoeBlock` for one row from its normalized BF16 input `x`, up to the
    /// expert outputs in `t.down` and their weights in `t.weights`. With `end`, also the
    /// post-MLP conv with that state and the residual add: `hidden = bf16(residual +
    /// conv(moe(x)))`.
    fn moe(
        &self,
        w: &LayerWeights,
        t: &mut MoeScratch,
        x: &CudaSlice<bf16>,
        end: Option<(&mut CudaSlice<f32>, &CudaSlice<f32>, &mut CudaSlice<bf16>)>,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        self.kernels.routing.moe_router_step_pruned(
            &self.stream,
            x,
            &w.router,
            &w.router_bias,
            &mut t.logits,
            &mut t.indices,
            &mut t.weights,
            cfg.route_scale,
            self.moe_pruning,
        )?;

        let end = end.map(|(conv_state, residual, hidden)| MoeEnd {
            weights: &t.weights,
            conv_weight: &w.post_mlp_conv,
            conv_state,
            residual,
            hidden,
        });
        if let Some((w13, w2)) = self.expert_weights_split(w) {
            self.kernels.experts.expert_mlp_split(
                &self.stream,
                x,
                &t.indices,
                &w13,
                &w2,
                &mut t.act,
                &mut t.down,
                &mut t.mlp_sync,
                cfg.mlp_gate_softcap,
                cfg.mlp_up_softcap,
                end,
            )
        } else {
            let (w13, w2) = self.expert_weights(w);
            self.kernels.experts.expert_mlp(
                &self.stream,
                x,
                &t.indices,
                &w13,
                &w2,
                &mut t.act,
                &mut t.down,
                &mut t.mlp_sync,
                cfg.mlp_gate_softcap,
                cfg.mlp_up_softcap,
                end,
            )
        }
    }

    /// The [`QuantFormat`] a fused norm-quant epilogue writes for `w`'s `w13` expert weights.
    pub(super) fn expert_quant_format(&self, w: &LayerWeights) -> QuantFormat {
        let fp8 = self.expert_activations == ExpertActivations::Fp8;
        match (&w.experts.format, fp8) {
            (ExpertFormat::Nvfp4 { .. }, false) => QuantFormat::Nvfp4,
            (ExpertFormat::Nvfp4 { .. }, true) => QuantFormat::Mxfp8Paired,
            (ExpertFormat::Mxfp8, _) => QuantFormat::Mxfp8,
        }
    }

    /// Split/offloaded `w13` and `w2` views when `w` has any experts in mapped host RAM
    /// (`0 <= gpu_experts < total_experts`), or `None` when all experts reside on GPU.
    pub(super) fn expert_weights_split<'a>(
        &self,
        w: &'a LayerWeights,
    ) -> Option<(
        experts::SplitExpertWeights<'a>,
        experts::SplitExpertWeights<'a>,
    )> {
        let e = &w.experts;
        if !e.is_host() {
            return None;
        }
        let (hidden, width) = (self.config.hidden_size, self.config.intermediate_size);
        let total = self.config.n_routed_experts;
        let (w13_format, w2_format) = match &e.format {
            ExpertFormat::Nvfp4 {
                w13_global_scale,
                w2_global_scale,
                w13_scale_base,
                w2_scale_base,
            } => (
                experts::SplitExpertFormat::Nvfp4 {
                    global_scale: w13_global_scale,
                    scale_base: w13_scale_base.as_ref(),
                },
                experts::SplitExpertFormat::Nvfp4 {
                    global_scale: w2_global_scale,
                    scale_base: w2_scale_base.as_ref(),
                },
            ),
            ExpertFormat::Mxfp8 => (
                experts::SplitExpertFormat::Mxfp8,
                experts::SplitExpertFormat::Mxfp8,
            ),
        };
        let w13 = experts::SplitExpertWeights {
            format: w13_format,
            dev_weight: e.w13.device_slice(),
            dev_scales: e.w13_scale.device_slice(),
            host_weight: e.w13.host_slice()?,
            host_scales: e.w13_scale.host_slice()?,
            gpu_experts: e.gpu_experts,
            total_experts: total,
            n: 2 * width,
            k: hidden,
        };
        let w2 = experts::SplitExpertWeights {
            format: w2_format,
            dev_weight: e.w2.device_slice(),
            dev_scales: e.w2_scale.device_slice(),
            host_weight: e.w2.host_slice()?,
            host_scales: e.w2_scale.host_slice()?,
            gpu_experts: e.gpu_experts,
            total_experts: total,
            n: hidden,
            k: width,
        };
        Some((w13, w2))
    }

    /// The layer's all-GPU `w13` and `w2` expert projections as the expert kernels take them.
    pub(super) fn expert_weights<'a>(
        &self,
        w: &'a LayerWeights,
    ) -> (experts::ExpertWeights<'a>, experts::ExpertWeights<'a>) {
        let (hidden, width) = (self.config.hidden_size, self.config.intermediate_size);
        let e = &w.experts;
        let (w13_format, w2_format) = match &e.format {
            ExpertFormat::Nvfp4 {
                w13_global_scale,
                w2_global_scale,
                w13_scale_base,
                w2_scale_base,
            } => (
                experts::ExpertFormat::Nvfp4 {
                    global_scale: w13_global_scale,
                    scale_base: w13_scale_base.as_ref(),
                },
                experts::ExpertFormat::Nvfp4 {
                    global_scale: w2_global_scale,
                    scale_base: w2_scale_base.as_ref(),
                },
            ),
            ExpertFormat::Mxfp8 => (experts::ExpertFormat::Mxfp8, experts::ExpertFormat::Mxfp8),
        };
        let w13 = experts::ExpertWeights {
            format: w13_format,
            weight: e.w13.slice(),
            scales: e.w13_scale.slice(),
            n: 2 * width,
            k: hidden,
        };
        let w2 = experts::ExpertWeights {
            format: w2_format,
            weight: e.w2.slice(),
            scales: e.w2_scale.slice(),
            n: hidden,
            k: width,
        };
        (w13, w2)
    }

    // The three heavy multi-row operations of prefill. Each is one place to swap a fallback
    // built from the decode kernels for a fast multi-row kernel.

    /// `out [m, n] = x [m, k] @ weight [n, k]^T` for every product, all with the same `m`
    /// and `k`, as one batch.
    ///
    /// Runs the tensor-core GEMM, which hands `m = 1` to the batched GEMV, unless
    /// `invariant`. With `invariant`, `m` is at most 32 and the multi-row products of
    /// [`LinearRows`] run: each row's result is the same, bit for bit, for every `m` and
    /// whatever the other rows hold, and the FP8 copies stream when every product has one.
    ///
    /// With [`Products::Fp8`] and `dense` scratch, more than one row, and an FP8 copy of
    /// every weight, it runs [`LinearFp8::gemm`] instead: the inputs round to MXFP8.
    pub(super) fn gemm_rows(
        &self,
        products: &mut [RowProduct<'_>],
        m: usize,
        invariant: bool,
        dense: Option<&mut Fp8Rows>,
    ) -> anyhow::Result<()> {
        ensure!(m > 0, "no rows");
        for (i, p) in products.iter().enumerate() {
            ensure!(
                p.x.len().is_multiple_of(m) && p.out.len().is_multiple_of(m),
                "product {i}: x has {} and out {} elements, not whole rows of {m}",
                p.x.len(),
                p.out.len()
            );
        }
        let use_fp8_gemm = self.prefill_dense == Products::Fp8
            && if invariant {
                m >= prefill::batch_fp8_dense_dispatch_min_rows()
            } else {
                m > 1
            };
        if let Some(scratch) = dense
            && use_fp8_gemm
        {
            if self.prefill_dense_o == Products::Fp8 && products.iter().all(|p| p.mxfp8.is_some()) {
                let mut gemms: Vec<Mxfp8Gemm<'_>> = products
                    .iter_mut()
                    .filter_map(|p| {
                        Some(Mxfp8Gemm {
                            weight: p.mxfp8?,
                            x: p.x.slice(..),
                            out: p.out.slice_mut(..),
                        })
                    })
                    .collect();
                return self
                    .kernels
                    .linear_fp8
                    .gemm_mxfp8(&self.stream, &mut gemms, m, scratch);
            }
            if products.iter().all(|p| p.fp8.is_some()) {
                let mut gemms: Vec<Fp8Gemm<'_>> = products
                    .iter_mut()
                    .filter_map(|p| {
                        Some(Fp8Gemm {
                            weight: p.fp8?,
                            x: p.x.slice(..),
                            out: p.out.slice_mut(..),
                        })
                    })
                    .collect();
                return self
                    .kernels
                    .linear_fp8
                    .gemm(&self.stream, &mut gemms, m, scratch);
            }
        }
        // Under opt-in `--prefill-dense fp8`, BF16 projections without an FP8/MXFP8 copy
        // (such as BF16 `W_o` when `prefill_dense_o == Bf16`) at `m >= 48` dispatch to
        // BF16 tensor-core GEMM (`Linear::gemm_bf16`) instead of `LinearRows`.
        let use_wide_bf16_gemm = invariant
            && self.prefill_dense == Products::Fp8
            && m >= prefill::BATCH_BF16_GEMM_MIN_ROWS;
        let use_linear_rows = (invariant && !use_wide_bf16_gemm)
            || (!invariant
                && m <= linear_rows::MAX_ROWS
                && ((m == 1 && self.prefill_dense == Products::Fp8)
                    || products.iter().any(|p| p.weight.is_none())));
        if use_linear_rows {
            ensure!(
                m <= linear_rows::MAX_ROWS,
                "{m} rows; the invariant products take at most {}",
                linear_rows::MAX_ROWS
            );
            let mxfp8 = self.weights.output == OutputProjection::Mxfp8
                && products.iter().all(|p| p.mxfp8.is_some());
            let fp8 = !mxfp8 && products.iter().all(|p| p.fp8.is_some());
            let mut rows: Vec<RowsProduct<'_>> = products
                .iter_mut()
                .map(|p| match (p.mxfp8, p.fp8) {
                    (Some(q), _) if mxfp8 => Ok(RowsProduct::mxfp8(q, &p.x, &mut p.out)),
                    (_, Some(q)) if fp8 => Ok(RowsProduct::fp8(q, &p.x, &mut p.out)),
                    _ => {
                        let w = p
                            .weight
                            .context("BF16 weight was released; quantized copy required")?;
                        Ok(RowsProduct::bf16(w, &p.x, &mut p.out))
                    }
                })
                .collect::<anyhow::Result<_>>()?;
            return self
                .kernels
                .linear_rows
                .run(&self.stream, &mut rows, m, Start::Early);
        }
        let mut gemms: Vec<Gemm<'_, bf16>> = products
            .iter_mut()
            .map(|p| {
                let w = p
                    .weight
                    .context("BF16 weight was released; quantized copy required")?;
                Ok(Gemm::new(w, &p.x, &mut p.out))
            })
            .collect::<anyhow::Result<_>>()?;
        self.kernels.linear.gemm_bf16(&self.stream, &mut gemms, m)?;
        Ok(())
    }

    /// Groups the routed `indices` `[m, 8]` of `m` rows by expert into `scratch`, for the
    /// [`Ctx::moe_rows`] calls that follow.
    pub(super) fn group_rows(
        &self,
        indices: &CudaView<'_, i32>,
        scratch: &mut experts::ExpertScratch,
        m: usize,
    ) -> anyhow::Result<()> {
        ensure!(indices.len() == m * 8, "indices must hold {m} x 8 ids");
        let experts = &self.kernels.experts;
        let n = self.config.n_routed_experts;
        match self.expert_activations {
            ExpertActivations::Bf16 => experts.expert_group(&self.stream, indices, n, scratch),
            ExpertActivations::Quantized | ExpertActivations::Fp8 => {
                experts.expert_group_quantized(&self.stream, indices, n, scratch)
            }
        }
    }

    /// The expert products of `m` rows: `out` `[m, 8, n]` from `x` `[m, 1, k]` (one input
    /// for all 8 experts) or `[m, 8, k]` (one per expert), routed by the indices that
    /// [`Ctx::group_rows`] grouped into `scratch`.
    ///
    /// With `swiglu`, `weights` is `w13` and `out` `[m, 8, n / 2]` receives the softcapped
    /// SwiGLU of the products instead.
    ///
    /// Runs [`Experts::expert_matmul_grouped`] or [`Experts::expert_matmul_swiglu_grouped`],
    /// which multiply each expert's pairs as one matrix product so each expert's weights are
    /// read once per call. With [`ExpertActivations::Quantized`] or [`ExpertActivations::Fp8`],
    /// it first quantizes `x` into `quantized` (unless `prequantized` is true, when a fused
    /// norm-quant epilogue has already populated `quantized`) and runs the quantized forms
    /// instead.
    #[expect(
        clippy::too_many_arguments,
        reason = "expert projection inputs and flags"
    )]
    pub(super) fn moe_rows(
        &self,
        x: &CudaView<'_, bf16>,
        weights: &experts::ExpertWeights<'_>,
        out: &mut CudaViewMut<'_, bf16>,
        scratch: &experts::ExpertScratch,
        swiglu: bool,
        prequantized: bool,
        quantized: &mut experts::QuantizedRows,
    ) -> anyhow::Result<()> {
        let experts = &self.kernels.experts;
        let caps = (self.config.mlp_gate_softcap, self.config.mlp_up_softcap);
        let stream = &self.stream;
        match (self.expert_activations, swiglu) {
            (ExpertActivations::Bf16, true) => experts
                .expert_matmul_swiglu_grouped(stream, x, weights, out, scratch, caps.0, caps.1),
            (ExpertActivations::Bf16, false) => {
                experts.expert_matmul_grouped(stream, x, weights, out, scratch)
            }
            (activations @ (ExpertActivations::Quantized | ExpertActivations::Fp8), _) => {
                if !prequantized {
                    if activations == ExpertActivations::Fp8 {
                        if crate::runtime_block_scaled_mma() {
                            experts.quantize_rows_fp8(
                                stream,
                                x,
                                weights.k,
                                weights.format,
                                quantized,
                            )?;
                        } else {
                            experts.quantize_rows_fp8_per_row(
                                stream,
                                x,
                                weights.k,
                                weights.format,
                                quantized,
                            )?;
                        }
                    } else {
                        experts.quantize_rows(stream, x, weights.k, weights.format, quantized)?;
                    }
                }
                if swiglu {
                    experts.expert_matmul_quantized_swiglu_grouped(
                        stream, quantized, weights, out, scratch, caps.0, caps.1,
                    )
                } else {
                    experts
                        .expert_matmul_quantized_grouped(stream, quantized, weights, out, scratch)
                }
            }
        }
    }

    /// Appends the keys `k` and values `v` (`[m, 8, 128]`) of `m` rows to `cache` and
    /// attends causally from each row's query (`q` `[m, 24, 128]`) into `out`
    /// (`[m, 24, 128]`). Row `i` sits at position `start + i`, where `start` holds one
    /// value. `bias` `[m, 24, extent]` and `sinks` `[m, 24]` are each row's relative bias
    /// and sink logits. The caller checks that `cache` holds the chunk's last position.
    ///
    /// Runs [`Attention::prefill_attention`], a tensor-core flash attention over the cache
    /// and the chunk. A single row goes to the decode kernels.
    #[expect(
        clippy::too_many_arguments,
        reason = "the attention inputs and outputs"
    )]
    pub(super) fn attention_rows(
        &self,
        q: &CudaView<'_, bf16>,
        k: &CudaView<'_, bf16>,
        v: &CudaView<'_, bf16>,
        cache: &mut KvCache,
        start: &impl DeviceIn<u32>,
        m: usize,
        bias: &CudaView<'_, bf16>,
        sinks: &CudaView<'_, bf16>,
        scratch: &mut attention::PrefillScratch,
        out: &mut CudaViewMut<'_, bf16>,
    ) -> anyhow::Result<()> {
        self.kernels.attention.prefill_attention(
            &self.stream,
            q,
            k,
            v,
            cache,
            start,
            m,
            bias,
            sinks,
            scratch,
            out,
            self.chunk_attention,
        )
    }

    pub(super) fn hidden(&self) -> usize {
        self.config.hidden_size
    }

    pub(super) fn eps(&self) -> f32 {
        self.config.rms_norm_eps
    }
}
