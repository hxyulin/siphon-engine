//! Prompt prefill, decode, and speculative verification on a single CUDA stream.
//!
//! [`Model::prefill`] processes a prompt in chunks. [`Model::step`] advances one token,
//! and captures a CUDA graph on the first untraced call. [`Model::verify`] processes a
//! speculative round, and [`Model::step_batch`] advances multiple sequences in one pass.

mod batch;
mod decode;
mod prefill;
mod prefix;
mod state;
mod verify;

pub use batch::{BATCH_ROWS, BATCH_VERIFY_MAX_ROWS, BatchVerifyTokens, PendingBatchVerify};
use decode::{
    Blocks, LM_HEAD_PREFETCH_BYTES, PREFETCH_TB_PER_S_MAX, RowProduct, StepTaps, Upcoming,
    VisitPlan, Window, prefetch_bw_fraction, prefetch_rows_bw_fraction, visit_plan,
};
pub use prefill::{
    DEFAULT_PREFILL_ATTENTION, DEFAULT_PREFILL_CHUNK, FP8_ATTENTION_KEYS, HybridStepResult,
    HybridVerifyResult, ImageRows, ImageSource, MAX_PREFILL_CHUNK, PREFILL_LONG_CHUNK,
    PackedPrefill, PendingHybridVerify, PrefillAttention, PrefillLogits, TapsCallback,
    recommended_prefill_chunk,
};
pub use prefix::{DeviceSpan, GlobalKv, LocalState};
use state::VisitState;
pub use state::{SavedState, Trace, VisitSnapshot, VisitTrace};
pub use verify::{
    Accept, AcceptTree, PendingTreeVerify, PendingVerify, TreeVerdict, Verdict, VerifyTokens,
    VerifyTreeTokens,
};

pub use crate::ops::{routing::MoePruning, sample::Sampling};

use std::{ops::Range, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, DevicePtr as _, DeviceRepr, ValidAsZeroBits,
};
use half::bf16;
use siphon::TextConfig;

use crate::{
    Gpu,
    gpu::{GraphCache, capture_graph},
    ops::{
        Products,
        attention::{Attention, AttentionScratch, KvCache, KvFormat, RingSlab},
        conv::Conv,
        elementwise::Elementwise,
        experts::{ExpertActivations, Experts},
        experts_rows::ExpertsRows,
        linear::{Gemv, Linear, Prefetch, Start},
        linear_fp8::{Fp8Gemv, LinearFp8},
        linear_nvfp4::{ARGMAX_MAX_BLOCKS as NVFP4_ARGMAX_MAX_BLOCKS, LinearNvfp4, Nvfp4Gemv},
        linear_rows::LinearRows,
        megakernel::{self, MegaAttnScratch, Megakernel},
        misc::{ArgmaxScratch, Misc},
        norm::Norm,
        routing::{DepthStep, NormDest, Routing, StepPartial},
        sample::{Sample, SampleBuffers},
        spec::Spec,
    },
    vmm::PagePool,
    weights::{ExpertFormat, InputNorms, LmHeadFormat, OutputProjection, WeightFormat, Weights},
};

/// Queries, keys, values and the MLP each get a message on looped layers.
const MESSAGE_SLOTS: usize = 4;

#[derive(Debug)]
struct Kernels {
    attention: Attention,
    conv: Conv,
    elementwise: Elementwise,
    experts: Experts,
    experts_rows: ExpertsRows,
    linear: Linear,
    linear_fp8: LinearFp8,
    linear_nvfp4: LinearNvfp4,
    linear_rows: LinearRows,
    megakernel: Megakernel,
    misc: Misc,
    norm: Norm,
    routing: Routing,
    sample: Sample,
    spec: Spec,
}

impl Kernels {
    fn load(
        ctx: &Arc<cudarc::driver::CudaContext>,
        cubins: &crate::gpu::Cubins<'_>,
    ) -> anyhow::Result<Self> {
        let kernels = Self {
            attention: Attention::load_with(ctx, cubins)?,
            conv: Conv::load_with(ctx, cubins)?,
            elementwise: Elementwise::load_with(ctx, cubins)?,
            experts: Experts::load_with(ctx, cubins)?,
            experts_rows: ExpertsRows::load_with(ctx, cubins)?,
            linear: Linear::load_with(ctx, cubins)?,
            linear_fp8: LinearFp8::load_with(ctx, cubins)?,
            linear_nvfp4: LinearNvfp4::load_with(ctx, cubins)?,
            linear_rows: LinearRows::load_with(ctx, cubins)?,
            megakernel: Megakernel::load_with(ctx, cubins)?,
            misc: Misc::load_with(ctx, cubins)?,
            norm: Norm::load_with(ctx, cubins)?,
            routing: Routing::load_with(ctx, cubins)?,
            sample: Sample::load_with(ctx, cubins)?,
            spec: Spec::load_with(ctx, cubins)?,
        };
        cubins.check_all_used()?;
        Ok(kernels)
    }
}

/// Positions a pooled global cache maps at a time, the default prefill chunk. Each step,
/// prefill, verify and batched step maps what it writes before it runs, whatever its
/// chunk (see [`Model::map_slot`]).
pub const MAP_POSITIONS: usize = prefill::DEFAULT_PREFILL_CHUNK;

/// Maps the global caches of `visits` and its shared sliding-ring slab (if any) to hold
/// every position below `end`, rounded up to [`MAP_POSITIONS`]. Does nothing for caches
/// that are not pooled.
fn map_visits(
    visits: &mut [VisitState],
    ring_slab: Option<&mut RingSlab>,
    end: usize,
    stream: &CudaStream,
) -> anyhow::Result<()> {
    let end = end.next_multiple_of(MAP_POSITIONS);
    let more = pages_to(visits, ring_slab.as_deref(), end);
    if more == 0 {
        return Ok(());
    }
    let free = ring_slab
        .as_deref()
        .map(|s| s.pool().free_pages())
        .or_else(|| {
            visits
                .iter()
                .find_map(|v| v.kv.pooled().map(|p| p[0].pool().free_pages()))
        })
        .unwrap_or(0);
    ensure!(
        more <= free,
        "the KV pool is out of pages: {more} more needed to reach {end} positions, {free} free"
    );
    if let Some(slab) = ring_slab
        && slab.pages_needed() > 0
    {
        slab.map(stream)?;
    }
    for v in visits.iter_mut() {
        let positions = if v.kv.window().is_some() {
            v.kv.slots()
        } else {
            end
        };
        v.kv.map(positions, stream)?;
    }
    Ok(())
}

/// Pages that [`map_visits`] of `end` would take: the global caches' to `end`, and the
/// rings' whole, which a slot maps as soon as it holds a sequence.
fn pages_to(visits: &[VisitState], ring_slab: Option<&RingSlab>, end: usize) -> usize {
    let end = end.next_multiple_of(MAP_POSITIONS);
    ring_slab.map_or(0, RingSlab::pages_needed)
        + visits
            .iter()
            .map(|v| {
                if v.kv.window().is_some() {
                    v.kv.pages_to(v.kv.slots())
                } else {
                    v.kv.pages_to(end)
                }
            })
            .sum::<usize>()
}

/// Every intermediate of a step. Names follow the MLX-LM code that produces them.
struct Scratch {
    /// The step's token, uploaded before the step.
    token: CudaSlice<i32>,
    /// The step's position, uploaded before the step and read by the KV append, decode
    /// attention and log scaling.
    position: CudaSlice<u32>,
    /// The greedy next token, read back after the step.
    next: CudaSlice<i32>,
    /// The input of the current visit; `out` is its output, and the two swap after it.
    hidden: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    /// The hidden state after the prelude, the input of every pass.
    prelude_hidden: CudaSlice<bf16>,
    /// Block states for depth attention, F32 `[max_blocks, hidden]`: the normalized residual
    /// at each block boundary. The host counts the rows in use.
    blocks: CudaSlice<f32>,
    /// Every looped layer's message queries, F32 `[core layers, 4, hidden]`, copied from
    /// the weights so one launch can run them all.
    message_queries: CudaSlice<f32>,
    /// Depth attention over the bank for every looped layer, F32 `[core layers, 4, hidden]`.
    messages: CudaSlice<f32>,
    /// The normalized visit input, when it does not start a block state.
    normed_residual: CudaSlice<f32>,
    gate: GateScratch,
    /// Normalized query, key and value inputs of attention. Layer 0 uses only the first.
    qkv_in: [CudaSlice<bf16>; 3],
    attention: AttentionTemps,
    residual: CudaSlice<f32>,
    mlp_x: CudaSlice<bf16>,
    moe: MoeScratch,
    final_hidden: CudaSlice<bf16>,
    logits: CudaSlice<bf16>,
    /// F32 logits after the softcap, `[unpadded_vocab]`.
    capped: CudaSlice<f32>,
    argmax: ArgmaxScratch,
    /// Partials for fused `B = 1` NVFP4 LM-head argmax (`<= NVFP4_ARGMAX_MAX_BLOCKS`).
    nvfp4_partials_vals: CudaSlice<f32>,
    nvfp4_partials_idxs: CudaSlice<i32>,
}

/// Intermediates of `MessageGate`.
struct GateScratch {
    /// For each message slot, every looped layer's normalized state and message side by
    /// side, BF16 `[core layers, 2 * hidden]`: the down projections' inputs. Depth
    /// attention writes both halves, the messages for all layers at the start of a pass.
    inputs: [CudaSlice<bf16>; MESSAGE_SLOTS],
}

/// Intermediates of `SlidingAttention` and `FullAttention`.
struct AttentionTemps {
    k_raw: CudaSlice<bf16>,
    v_raw: CudaSlice<bf16>,
    k_dynamic: CudaSlice<bf16>,
    v_dynamic: CudaSlice<bf16>,
    q_raw: CudaSlice<bf16>,
    r_raw: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    sinks: CudaSlice<bf16>,
    partials: AttentionScratch,
    mega_partials: MegaAttnScratch,
    gated: CudaSlice<bf16>,
    /// The output projection, BF16 `[hidden]`.
    proj: CudaSlice<bf16>,
}

/// Intermediates of `SparseMoeBlock`.
struct MoeScratch {
    logits: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    act: CudaSlice<bf16>,
    down: CudaSlice<bf16>,
    /// The expert MLP kernel's counters.
    mlp_sync: CudaSlice<u32>,
}

fn zeros<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> anyhow::Result<CudaSlice<T>> {
    Ok(stream.alloc_zeros(len)?)
}

impl Scratch {
    fn new(stream: &Arc<CudaStream>, cfg: &TextConfig, max_blocks: usize) -> anyhow::Result<Self> {
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * head_dim;
        let dynamic = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let top_k = cfg.num_experts_per_tok;
        let width = cfg.intermediate_size;
        let looped = cfg.loop_config.core_end - cfg.loop_config.core_start;
        Ok(Self {
            token: zeros(stream, 1)?,
            position: zeros(stream, 1)?,
            next: zeros(stream, 1)?,
            hidden: zeros(stream, hidden)?,
            out: zeros(stream, hidden)?,
            prelude_hidden: zeros(stream, hidden)?,
            blocks: zeros(stream, max_blocks * hidden)?,
            message_queries: zeros(stream, looped * MESSAGE_SLOTS * hidden)?,
            messages: zeros(stream, looped * MESSAGE_SLOTS * hidden)?,
            normed_residual: zeros(stream, hidden)?,
            gate: GateScratch {
                inputs: [
                    zeros(stream, looped * 2 * hidden)?,
                    zeros(stream, looped * 2 * hidden)?,
                    zeros(stream, looped * 2 * hidden)?,
                    zeros(stream, looped * 2 * hidden)?,
                ],
            },
            qkv_in: [
                zeros(stream, hidden)?,
                zeros(stream, hidden)?,
                zeros(stream, hidden)?,
            ],
            attention: AttentionTemps {
                k_raw: zeros(stream, kv_dims)?,
                v_raw: zeros(stream, kv_dims)?,
                k_dynamic: zeros(stream, dynamic)?,
                v_dynamic: zeros(stream, dynamic)?,
                q_raw: zeros(stream, heads * head_dim)?,
                r_raw: zeros(stream, heads * cfg.d_rel)?,
                gate: zeros(stream, heads * head_dim)?,
                sinks: zeros(stream, heads)?,
                partials: AttentionScratch::new(stream)?,
                mega_partials: MegaAttnScratch::new(stream)?,
                gated: zeros(stream, heads * head_dim)?,
                proj: zeros(stream, hidden)?,
            },
            residual: zeros(stream, hidden)?,
            mlp_x: zeros(stream, hidden)?,
            moe: MoeScratch {
                logits: zeros(stream, cfg.n_routed_experts)?,
                indices: zeros(stream, top_k)?,
                weights: zeros(stream, top_k)?,
                act: zeros(stream, top_k * width)?,
                down: zeros(stream, top_k * hidden)?,
                // The pair counters, then one per row tile of `w2` (at most 16 rows).
                mlp_sync: zeros(stream, 1 + top_k + hidden / 16)?,
            },
            final_hidden: zeros(stream, hidden)?,
            logits: zeros(stream, cfg.vocab_size)?,
            capped: zeros(stream, cfg.unpadded_vocab_size)?,
            argmax: ArgmaxScratch::new(stream)?,
            nvfp4_partials_vals: zeros(stream, NVFP4_ARGMAX_MAX_BLOCKS)?,
            nvfp4_partials_idxs: zeros(stream, NVFP4_ARGMAX_MAX_BLOCKS)?,
        })
    }
}

/// Key identifying one captured `B = 1` decode step graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StepKey {
    taps: bool,
    short_ctx: bool,
    /// Ignored when `short_ctx` is true (normalized to `false` by `StepKey::new`).
    wide_fp4: bool,
}

impl StepKey {
    const fn new(taps: bool, short_ctx: bool, wide_fp4: bool) -> Self {
        Self {
            taps,
            short_ctx,
            wide_fp4: !short_ctx && wide_fp4,
        }
    }
}

/// All CUDA graph caches owned by a [`Model`], grouped so invalidation never misses one.
#[derive(Default)]
struct ModelGraphs {
    /// Captured `B = 1` decode steps keyed by `(taps, short_ctx, wide_fp4)`.
    step: GraphCache<StepKey>,
    /// Captured single-sequence verify graphs keyed by row count (`1..=VERIFY_ROWS`).
    verify: GraphCache<usize>,
    /// Captured tree-verify graphs keyed by node count (`1..=VERIFY_ROWS`).
    verify_tree: GraphCache<usize>,
    /// Captured batched step graphs keyed by row count (`1..=BATCH_ROWS`).
    batch: GraphCache<usize>,
    /// Captured batched verify graphs keyed by `(seqs, width)`.
    batch_verify: GraphCache<(usize, usize)>,
}

impl ModelGraphs {
    fn clear_all(&mut self) {
        self.step.clear();
        self.clear_verify();
        self.batch.clear();
    }

    fn clear_verify(&mut self) {
        self.verify.clear();
        self.verify_tree.clear();
        self.batch_verify.clear();
    }

    fn clear_batch_all(&mut self) {
        self.batch.clear();
        self.batch_verify.clear();
    }

    fn clear_non_step(&mut self) {
        self.clear_verify();
        self.batch.clear();
    }

    fn clear_tap_and_non_step(&mut self) {
        self.step.retain(|k| !k.taps);
        self.clear_non_step();
    }
}

/// An Inkling 2 Mini text model with its weights, CUDA stream, and sequence caches.
///
/// A new model starts with one empty sequence in slot 0. Call [`Self::prefill`] with
/// a nonempty slice of checkpoint token IDs, then feed its returned token into
/// [`Self::step`] to continue that sequence. The returned token becomes part of the
/// cache when a later call consumes it. The caller handles tokenization and stop tokens.
///
/// For multiple sequences, allocate slots using [`Self::add_slots`], fill each using
/// [`Self::prefill_slot`], and advance them with [`Self::step_batch`].
/// A [`PagePool`] lets active slots share available KV-cache memory.
pub struct Model {
    ctx: Ctx,
    passes: usize,
    visits: Vec<VisitState>,
    /// Contiguous VMM slab backing slot 0's sliding rings when `kv_pool` is present.
    /// Declared after `visits` so `KvCache::drop` leaks its slices before the slab frees
    /// its virtual address range.
    ring_slab: Option<RingSlab>,
    scratch: Scratch,
    /// Rows of `scratch.blocks` a step can fill.
    max_blocks: usize,
    /// Captured CUDA graphs across decode, verify, tree-verify, batch, and batch-verify.
    graphs: ModelGraphs,
    /// Draft taps recorded by [`Model::step_with_taps`], BF16 `[taps, hidden]`.
    step_taps: Option<CudaSlice<bf16>>,
    /// Position of the next token.
    position: usize,
    /// The sequence slot 0 holds, unique among all slots' sequences: [`Model::reset`],
    /// [`Model::restore_state`] and [`Model::move_slot`] into a slot start a new one (see
    /// [`Model::slot_sequence`]).
    sequence: u64,
    /// The last sequence number handed out.
    sequences: u64,
    /// Buffers of [`Model::prefill`], allocated on its first call.
    prefill: Option<prefill::PrefillScratch>,
    /// Buffers of [`Model::verify`], allocated on its first call.
    verify: Option<prefill::PrefillScratch>,
    /// Rows of the last verify.
    verify_rows: usize,
    /// The feature taps that prefill with taps and verify record for the draft.
    tap_layout: crate::ops::spec::TapLayout,
    /// Sequence slots besides slot 0, the state above.
    slots: Vec<batch::Slot>,
    /// Buffers of [`Model::step_batch`], allocated on its first call.
    batch: Option<prefill::PrefillScratch>,
    /// Buffers of [`Model::verify_batch`], allocated on its first call.
    batch_verify: Option<prefill::PrefillScratch>,
    /// Whether batched steps record each row's taps ([`Model::set_batch_taps`]).
    batch_taps: bool,
    /// How slot 0's next tokens are picked ([`Model::set_sampling`]).
    sampling: Sampling,
    /// Whether the verify and batch heads sample ([`Model::enable_sampling`]).
    sampler: bool,
    /// The settings of a step's or a prefill's draw.
    sample_one: SampleBuffers,
    /// Whether `scratch.capped` holds the last step's/prefill's softcapped logits.
    /// `false` after an untraced `B = 1` step with fused NVFP4 LM-head argmax until
    /// materialized lazily for sampling or [`Model::logits`].
    capped_valid: bool,
    /// The pages that back the global caches of every slot, if they are pooled.
    kv_pool: Option<PagePool>,
}

/// Everything a step reads but does not change.
struct Ctx {
    config: TextConfig,
    weights: Weights,
    kernels: Kernels,
    stream: Arc<CudaStream>,
    /// How prefill's expert products take their activations.
    expert_activations: ExpertActivations,
    /// How prefill's global attention multiplies over an FP8 cache.
    prefill_attention: PrefillAttention,
    /// What `prefill_attention` picks for the chunk being enqueued, set per chunk.
    chunk_attention: Products,
    /// How prefill's (and large batched passes') dense products multiply.
    prefill_dense: Products,
    /// How `W_o` (the attention output projection) multiplies when `prefill_dense == Fp8`:
    /// `Fp8` uses MXFP8 block-32 tensor cores (`mxfp8_o`), `Bf16` keeps BF16 (`Linear::gemm_bf16`).
    prefill_dense_o: Products,
    /// Opt-in MoE dynamic top-k and probability-threshold expert pruning.
    moe_pruning: MoePruning,
    /// Opt-in logit margin for speculative acceptance (`0.0` for exact lossless acceptance).
    accept_margin: f32,
    /// Opt-in beta-relaxed / maximal-coupling rejection sampling parameter (`(0, 1]`).
    /// `None` uses default coupled Gumbel-Max race; `Some(1.0)` is exact lossless
    /// Leviathan/Chen rejection; `Some(0.70..0.95)` is Pareto-optimal controlled-lossy.
    spec_beta: Option<f32>,
    /// Bytes of the LM head prefetched into L2 during the last visit (`<= L2 / 2`, capped at 32 MiB).
    lm_head_prefetch_bytes: usize,
    /// Paced L2 prefetch rate in TB/s for `B = 1` FP8 decode, scaled from peak DRAM bandwidth.
    prefetch_tb_per_s: f32,
    /// Paced L2 prefetch rate in TB/s for multi-row FP8 verify/batch passes.
    prefetch_rows_tb_per_s: f32,
    /// Optional per-layer routing frequency accumulator enabled only during
    /// [`Model::calibrate_offloaded_experts`] (`None` on every normal forward pass).
    route_counts: std::cell::RefCell<Option<Vec<[u32; 128]>>>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("passes", &self.passes)
            .field("position", &self.position)
            .field("graph", &!self.graphs.step.is_empty())
            .finish_non_exhaustive()
    }
}

/// Layers in `layers` that start a block state.
fn block_starts(config: &TextConfig, layers: Range<usize>) -> usize {
    layers
        .filter(|l| l.is_multiple_of(config.n_layers_per_attn_res_block))
        .count()
}

impl Model {
    /// Builds a runner with the looped core run `passes` times and BF16 caches for
    /// `capacity` tokens in the global layers.
    ///
    /// The weights must come from the provided configuration and GPU stream.
    /// Use the checkpoint's configured pass count to reproduce its default model.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA kernel loading, buffer allocation, or weight
    /// preparation fails.
    pub fn new(
        gpu: &Gpu,
        config: TextConfig,
        weights: Weights,
        passes: usize,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        Self::with_kv_format(gpu, config, weights, passes, capacity, KvFormat::Bf16)
    }

    /// [`Model::new`] with the global-layer KV caches in `kv_format`.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot prepare the selected cache format or if
    /// model initialization fails.
    pub fn with_kv_format(
        gpu: &Gpu,
        config: TextConfig,
        weights: Weights,
        passes: usize,
        capacity: usize,
        kv_format: KvFormat,
    ) -> anyhow::Result<Self> {
        Self::with_formats(
            gpu,
            config,
            weights,
            passes,
            capacity,
            kv_format,
            WeightFormat::Bf16,
        )
    }

    /// [`Model::with_kv_format`] with decode reading the attention projections and the LM
    /// head in `weight_format`. [`WeightFormat::Fp8`] quantizes them first, keeping the
    /// BF16 weights for prefill.
    ///
    /// With `SIPHON_KV_POOL_GIB` set, the global caches come from a page pool of that many
    /// GiB ([`Model::with_kv_pool`]), so that tests run pooled memory unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error on model initialization failure or if the environment
    /// setting cannot be parsed or its pool allocated.
    pub fn with_formats(
        gpu: &Gpu,
        config: TextConfig,
        weights: Weights,
        passes: usize,
        capacity: usize,
        kv_format: KvFormat,
        weight_format: WeightFormat,
    ) -> anyhow::Result<Self> {
        let pool = match std::env::var("SIPHON_KV_POOL_GIB") {
            Ok(gib) => {
                let gib: f64 = gib.parse().context("SIPHON_KV_POOL_GIB takes GiB")?;
                let (page, _) = crate::vmm::granularity(gpu.context())?;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a test switch of a few GiB"
                )]
                let pages = (gib * f64::from(1u32 << 30) / page as f64) as usize;
                Some(PagePool::new(gpu.context(), pages)?)
            }
            Err(_) => None,
        };
        Self::with_kv_pool(
            gpu,
            config,
            weights,
            passes,
            capacity,
            kv_format,
            weight_format,
            pool,
        )
    }

    /// Builds a model with explicit cache and weight formats and an optional shared pool.
    ///
    /// Each slot has room for at most `capacity` positions in its global layers.
    /// A pool backs those caches with pages as sequences grow. The pool, weights, and
    /// stream must belong to the same device.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot load the kernels or prepare the model's buffers
    /// and weights.
    #[expect(clippy::too_many_arguments, reason = "the model's formats and memory")]
    #[expect(clippy::too_many_lines, reason = "every buffer of the model")]
    pub fn with_kv_pool(
        gpu: &Gpu,
        config: TextConfig,
        mut weights: Weights,
        passes: usize,
        capacity: usize,
        kv_format: KvFormat,
        weight_format: WeightFormat,
        kv_pool: Option<PagePool>,
    ) -> anyhow::Result<Self> {
        let ctx = gpu.context();
        let stream = Arc::clone(gpu.stream());
        let cubins = crate::gpu::Cubins::for_profile(
            &siphon_kernels::ModelKernelProfile::Inkling2(siphon_kernels::Inkling2Profile {
                hidden_size: config.hidden_size,
                intermediate_size: config.intermediate_size,
                num_experts: config.n_routed_experts,
                top_k: config.num_experts_per_tok,
                head_dim: config.head_dim,
                num_q_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                rms_norm_eps: config.rms_norm_eps,
            }),
        )?;
        let kernels = Kernels::load(ctx, &cubins)?;
        let lm_head_format = weights.lm_head_format.unwrap_or(match weight_format {
            WeightFormat::Bf16 => LmHeadFormat::Bf16,
            WeightFormat::Fp8 => LmHeadFormat::Fp8,
        });
        if weight_format == WeightFormat::Fp8 && weights.layers.iter().any(|l| l.fp8.is_none()) {
            weights.quantize_fp8(&kernels.linear_fp8, &stream)?;
        }
        weights.quantize_lm_head(
            &kernels.linear_fp8,
            &kernels.linear_nvfp4,
            &stream,
            lm_head_format,
        )?;
        let history = config.sconv_kernel_size - 1;
        let kv_dims = config.num_key_value_heads * config.head_dim;
        let hidden = config.hidden_size;
        let sliding_format = kv_format.sliding_format();
        let formats = config.cache_formats(passes, kv_format);
        let visit_layers = config.visit_layers(passes);
        let sliding_count = visit_layers
            .iter()
            .filter(|&&l| config.is_sliding(l))
            .count();
        let ring_slab = match (&kv_pool, sliding_count) {
            (Some(pool), n) if n > 0 => Some(RingSlab::reserve(
                pool,
                n,
                config.sliding_window_size,
                sliding_format,
            )?),
            _ => None,
        };
        let mut ring_idx = 0usize;
        let mut visits: Vec<VisitState> = Vec::new();
        for (v, layer) in visit_layers.into_iter().enumerate() {
            let kv = if config.is_sliding(layer) {
                let window = config.sliding_window_size;
                match ring_slab.as_ref() {
                    Some(slab) => {
                        let idx = ring_idx;
                        ring_idx += 1;
                        KvCache::sliding_in_slab(
                            &stream,
                            window,
                            window,
                            sliding_format,
                            slab,
                            idx,
                        )?
                    }
                    None => {
                        KvCache::sliding_ring_with_format(&stream, window, window, sliding_format)?
                    }
                }
            } else {
                let format = formats[v].context("a global visit has a format")?;
                match &kv_pool {
                    Some(pool) => KvCache::global_pooled(&stream, capacity, format, pool)?,
                    None => KvCache::global_with_format(&stream, capacity, format)?,
                }
            };
            visits.push(VisitState {
                kv,
                conv: [
                    stream.alloc_zeros(history * kv_dims)?,
                    stream.alloc_zeros(history * kv_dims)?,
                    stream.alloc_zeros(history * hidden)?,
                    stream.alloc_zeros(history * hidden)?,
                ],
            });
        }
        let loops = config.loop_config;
        // Each pass starts again from the prelude's block states.
        let max_blocks = block_starts(&config, 0..loops.core_start)
            + block_starts(&config, loops.core_start..loops.core_end)
            + block_starts(&config, loops.core_end..config.num_hidden_layers);
        let mut scratch = Scratch::new(&stream, &config, max_blocks)?;
        ensure!(
            weights.message_queries.len() == loops.core_end - loops.core_start,
            "one set of message queries per looped layer"
        );
        for (i, queries) in weights.message_queries.iter().enumerate() {
            let len = MESSAGE_SLOTS * hidden;
            ensure!(queries.len() == len, "message queries of layer {i}");
            stream.memcpy_dtod(
                queries,
                &mut scratch.message_queries.slice_mut(i * len..(i + 1) * len),
            )?;
        }
        let sample_one = SampleBuffers::new(&stream, 1)?;
        let prefill_dense = if weights.has_bf16_inputs() {
            Products::Bf16
        } else {
            Products::Fp8
        };
        let prefill_dense_o = if prefill_dense == Products::Fp8
            && weights.layers.iter().all(|l| l.mxfp8_o.is_some())
        {
            Products::Fp8
        } else {
            Products::Bf16
        };
        let l2_bytes = gpu.l2_cache_bytes()?;
        let lm_head_prefetch_bytes = if l2_bytes > 0 {
            (l2_bytes / 2).clamp(8 << 20, LM_HEAD_PREFETCH_BYTES)
        } else {
            LM_HEAD_PREFETCH_BYTES
        };
        let peak_tb_per_s = (gpu.dram_bandwidth_bytes_per_sec()? / 1e12) as f32;
        let prefetch_tb_per_s =
            (peak_tb_per_s * prefetch_bw_fraction()).clamp(0.15, PREFETCH_TB_PER_S_MAX);
        let prefetch_rows_tb_per_s =
            (peak_tb_per_s * prefetch_rows_bw_fraction()).clamp(0.15, PREFETCH_TB_PER_S_MAX);
        Ok(Self {
            ctx: Ctx {
                config,
                weights,
                kernels,
                stream,
                expert_activations: ExpertActivations::Bf16,
                prefill_attention: DEFAULT_PREFILL_ATTENTION,
                chunk_attention: Products::Bf16,
                prefill_dense,
                prefill_dense_o,
                moe_pruning: MoePruning::default(),
                accept_margin: 0.0,
                spec_beta: None,
                lm_head_prefetch_bytes,
                prefetch_tb_per_s,
                prefetch_rows_tb_per_s,
                route_counts: std::cell::RefCell::new(None),
            },
            passes,
            visits,
            ring_slab,
            scratch,
            max_blocks,
            graphs: ModelGraphs::default(),
            step_taps: None,
            position: 0,
            sequence: 0,
            sequences: 0,
            prefill: None,
            verify: None,
            verify_rows: 0,
            tap_layout: crate::ops::spec::TapLayout::stock(),
            slots: Vec::new(),
            batch: None,
            batch_verify: None,
            batch_taps: false,
            sampling: Sampling::GREEDY,
            sampler: false,
            sample_one,
            capped_valid: true,
            kv_pool,
        })
    }

    /// Positions each slot's global caches hold at most.
    #[must_use]
    pub fn slot_capacity(&self) -> usize {
        self.visits
            .iter()
            .filter(|v| v.kv.window().is_none())
            .map(|v| v.kv.slots())
            .min()
            .unwrap_or(0)
    }

    /// The page pool of the global caches, if they are pooled.
    #[must_use]
    pub fn kv_pool(&self) -> Option<&PagePool> {
        self.kv_pool.as_ref()
    }

    /// Maps slot `slot`'s global caches to hold every position below `end`, rounded up to
    /// the mapping granularity, from the page pool. The model maps what each step, prefill,
    /// verify and batched step writes before it runs, so callers need this only to keep
    /// memory for a sequence ahead of time, or before copying into a slot. Does nothing
    /// without a pool.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown slot, insufficient pool capacity, or a CUDA
    /// mapping failure.
    pub fn map_slot(&mut self, slot: usize, end: usize) -> anyhow::Result<()> {
        let stream = Arc::clone(&self.ctx.stream);
        if slot == 0 {
            return map_visits(&mut self.visits, self.ring_slab.as_mut(), end, &stream);
        }
        self.slot_state(slot)?;
        let s = &mut self.slots[slot - 1];
        map_visits(&mut s.visits, s.ring_slab.as_mut(), end, &stream)
    }

    /// Estimates the additional pages needed by [`Self::map_slot`] for `end`.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is unknown.
    pub fn slot_pages_to(&self, slot: usize, end: usize) -> anyhow::Result<usize> {
        let (visits, ring_slab) = if slot == 0 {
            (&self.visits, self.ring_slab.as_ref())
        } else {
            let s = self.slot_state(slot)?;
            (&s.visits, s.ring_slab.as_ref())
        };
        Ok(pages_to(visits, ring_slab, end))
    }

    /// Pages of the pool that one slot's rings take while it holds a sequence, and that a
    /// prefix cache entry's copies of them take.
    #[must_use]
    pub fn ring_pages(&self) -> usize {
        self.pages_for(0)
    }

    /// Pages that a sequence of `positions` positions takes from the pool in one slot: its
    /// global caches to that length and its rings.
    #[must_use]
    pub fn pages_for(&self, positions: usize) -> usize {
        let end = positions.next_multiple_of(MAP_POSITIONS);
        self.ring_slab.as_ref().map_or(0, RingSlab::pages_total)
            + self
                .visits
                .iter()
                .map(|v| {
                    let held = if v.kv.window().is_some() {
                        v.kv.slots()
                    } else {
                        end
                    };
                    v.kv.pages_for(held)
                })
                .sum::<usize>()
    }

    /// Pages of the pool that slot `slot`'s global caches and rings hold.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is unknown.
    pub fn slot_pages(&self, slot: usize) -> anyhow::Result<usize> {
        let (visits, ring_slab) = if slot == 0 {
            (&self.visits, self.ring_slab.as_ref())
        } else {
            let s = self.slot_state(slot)?;
            (&s.visits, s.ring_slab.as_ref())
        };
        Ok(ring_slab.map_or(0, RingSlab::held_pages)
            + visits
                .iter()
                .filter_map(|v| v.kv.pooled())
                .map(|p| p.iter().map(|b| b.pages().len()).sum::<usize>())
                .sum::<usize>())
    }

    /// Positions of slot `slot`'s global caches that are mapped: the capacity unless
    /// pooled.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is unknown.
    pub fn slot_mapped(&self, slot: usize) -> anyhow::Result<usize> {
        let visits = if slot == 0 {
            &self.visits
        } else {
            &self.slot_state(slot)?.visits
        };
        Ok(visits
            .iter()
            .filter(|v| v.kv.window().is_none())
            .map(|v| v.kv.mapped())
            .min()
            .unwrap_or(0))
    }

    /// Returns the pages of slot `slot`'s global caches past its first `positions`
    /// positions, and its rings, to the pool, after the model's stream has done its work,
    /// and moves the slot back to `positions` if it was past them. Does nothing without a
    /// pool.
    ///
    /// # Errors
    ///
    /// Returns an error if the slot is unknown or CUDA cannot synchronize or unmap the
    /// memory.
    pub fn unmap_slot_from(&mut self, slot: usize, positions: usize) -> anyhow::Result<()> {
        if self.kv_pool.is_none() {
            return Ok(());
        }
        self.ctx.stream.synchronize()?;
        self.with_slot(slot, |m| {
            let keep = positions.next_multiple_of(MAP_POSITIONS);
            if let Some(slab) = m.ring_slab.as_mut() {
                slab.unmap()?;
            }
            for v in &mut m.visits {
                // A ring is of use only while the slot decodes; an entry keeps a copy.
                let keep = if v.kv.window().is_some() { 0 } else { keep };
                v.kv.unmap_from(keep)?;
            }
            m.position = m.position.min(positions);
            Ok(())
        })
    }

    /// Replaces every sliding-window ring with one of `slots` slots, at least the window,
    /// and starts a new sequence. The kernels still see only the window. Captured graphs
    /// are dropped, since they hold the old rings.
    ///
    /// # Errors
    ///
    /// Returns an error if more than one sequence slot exists, the ring is smaller than
    /// the window, or CUDA cannot prepare or clear the replacement caches.
    pub fn set_ring_slots(&mut self, slots: usize) -> anyhow::Result<()> {
        ensure!(
            self.slots.is_empty(),
            "the ring size changes only without other sequence slots"
        );
        let window = self.ctx.config.sliding_window_size;
        for v in &mut self.visits {
            if v.kv.window().is_some() {
                v.kv = KvCache::sliding_ring_with_format(
                    &self.ctx.stream,
                    window,
                    slots,
                    v.kv.format(),
                )?;
            }
        }
        self.ring_slab = None;
        self.graphs.clear_all();
        self.verify = None;
        self.batch = None;
        self.batch_verify = None;
        self.reset()
    }

    /// The feature taps that [`Model::prefill_with_taps`] and verify passes record for the
    /// draft: by default the bundled draft's ([`crate::ops::spec::TapLayout::stock`]).
    #[must_use]
    pub fn tap_layout(&self) -> &crate::ops::spec::TapLayout {
        &self.tap_layout
    }

    /// Records the taps of `layout` from now on. Drops the verify and batch buffers and
    /// graphs when the layout changes, since they hold the old taps.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty or oversized layout, or when a tap names a visit
    /// beyond this model's configured passes.
    pub fn set_tap_layout(&mut self, layout: crate::ops::spec::TapLayout) -> anyhow::Result<()> {
        let visits = self.visits.len();
        ensure!(
            !layout.is_empty() && layout.len() <= crate::ops::spec::MAX_TAPS,
            "{} taps, expected 1 to {}",
            layout.len(),
            crate::ops::spec::MAX_TAPS
        );
        ensure!(
            layout.visits.iter().all(|&v| v < visits),
            "tap visits {:?} reach past the {visits} visits",
            layout.visits
        );
        if layout != self.tap_layout {
            self.tap_layout = layout;
            self.graphs.clear_tap_and_non_step();
            self.step_taps = None;
            self.verify = None;
            self.batch = None;
            self.batch_verify = None;
        }
        Ok(())
    }

    /// The text-model configuration used to load the weights and allocate caches.
    #[must_use]
    pub fn config(&self) -> &TextConfig {
        &self.ctx.config
    }

    /// The stream every kernel of the model runs on.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.ctx.stream
    }

    /// The target tensors the draft shares: the embedding, `embed_norm` and the LM head.
    #[must_use]
    pub fn draft_shared(&self) -> crate::weights::draft::SharedWeights<'_> {
        crate::weights::draft::SharedWeights {
            kv_pool: self.kv_pool.as_ref(),
            ..crate::weights::draft::SharedWeights::from(&self.ctx.weights)
        }
    }

    /// Makes [`Model::prefill`] run its expert products with `activations`. Decode always
    /// takes BF16 activations.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled kernels lack the requested mode, CUDA cannot
    /// check the scales, or the NVFP4 weights are incompatible with FP8 products.
    pub fn set_expert_activations(&mut self, activations: ExpertActivations) -> anyhow::Result<()> {
        ensure!(
            crate::runtime_block_scaled_mma() || activations != ExpertActivations::Quantized,
            "{activations:?} expert activations need the block-scaled MMA, which this sm_89 build lacks"
        );
        if activations == ExpertActivations::Fp8 {
            for (layer, w) in self.ctx.weights.layers.iter().enumerate() {
                if matches!(
                    w.experts.format,
                    ExpertFormat::Nvfp4 {
                        w13_scale_base: None,
                        ..
                    }
                ) {
                    for scales in [w.experts.w13_scale.slice(), w.experts.w2_scale.slice()] {
                        let bad = self
                            .ctx
                            .kernels
                            .experts
                            .fp8_inexact_scales(&self.ctx.stream, scales)?;
                        ensure!(
                            bad == 0,
                            "layer {layer}: {bad} NVFP4 scales are too far from their block's \
                             other scale for the FP8 expert products"
                        );
                    }
                }
            }
        }
        if self.ctx.expert_activations != activations {
            self.ctx.expert_activations = activations;
            self.prefill = None;
        }
        Ok(())
    }

    /// Makes [`Model::prefill`] run attention over an FP8 or NVFP4 cache as `attention` says
    /// ([`DEFAULT_PREFILL_ATTENTION`] until set). Decode and BF16 caches are unaffected.
    ///
    /// # Errors
    ///
    /// Returns an error if [`PrefillAttention::Fp4`] requires block-scaled instructions
    /// that this build lacks.
    pub fn set_prefill_attention(&mut self, attention: PrefillAttention) -> anyhow::Result<()> {
        ensure!(
            crate::runtime_block_scaled_mma() || attention != PrefillAttention::Fp4,
            "{attention} prefill attention needs the block-scaled MMA, which this sm_89 build lacks"
        );
        self.ctx.prefill_attention = attention;
        Ok(())
    }

    /// Current dense product setting for prefill and wide batched passes (`m >= 48`).
    #[must_use]
    pub fn prefill_dense(&self) -> Products {
        self.ctx.prefill_dense
    }

    /// Makes [`Model::prefill`] — and batched passes ([`Model::step_batch`],
    /// [`Model::verify_batch`]) of at least 48 rows — run their dense products with
    /// `products`: with [`Products::Fp8`], the attention input projections, the attention
    /// output projection (`W_o`, quantized to MXFP8 with block-32 scales), the message
    /// gates' down projections (in prefill), and in batched passes the LM head run on FP8
    /// tensor cores with MXFP8 inputs. It reads the FP8 weight copies, so it needs a model
    /// loaded with [`WeightFormat::Fp8`]; decode and single-sequence verify are unaffected.
    /// Drops the captured batched graphs when changed.
    ///
    /// # Errors
    ///
    /// Returns an error if the format is unsupported, the needed weight copies are
    /// unavailable, or CUDA cannot prepare the FP8 output projection.
    pub fn set_prefill_dense(&mut self, products: Products) -> anyhow::Result<()> {
        ensure!(
            products != Products::Fp4,
            "dense prefill products are bf16 or fp8, not fp4"
        );
        ensure!(
            products != Products::Bf16 || self.ctx.weights.has_bf16_inputs(),
            "BF16 dense prefill products are unavailable: BF16 weights were released on load"
        );
        ensure!(
            products == Products::Bf16 || self.ctx.weights.layers.iter().all(|l| l.fp8.is_some()),
            "FP8 dense products need the FP8 weight copies (WeightFormat::Fp8)"
        );
        let dense_o = products;
        let changed = self.ctx.prefill_dense != products || self.ctx.prefill_dense_o != dense_o;
        if dense_o == Products::Fp8 {
            let hidden = self.ctx.hidden();
            let q_dims = self.ctx.config.num_attention_heads * self.ctx.config.head_dim;
            let mut quantized = false;
            for layer in &mut self.ctx.weights.layers {
                if layer.mxfp8_o.is_none() {
                    let o = layer
                        .attention
                        .o
                        .as_ref()
                        .context("BF16 W_o was released; cannot quantize MXFP8 W_o")?;
                    layer.mxfp8_o = Some(self.ctx.kernels.linear_fp8.quantize_mxfp8(
                        &self.ctx.stream,
                        o,
                        hidden,
                        q_dims,
                    )?);
                    quantized = true;
                }
            }
            if quantized {
                self.ctx.stream.synchronize()?;
            }
        } else if self.ctx.weights.output != OutputProjection::Mxfp8
            && self.ctx.weights.has_bf16_output()
        {
            for layer in &mut self.ctx.weights.layers {
                layer.mxfp8_o = None;
            }
        }
        self.ctx.prefill_dense = products;
        self.ctx.prefill_dense_o = dense_o;
        if changed {
            self.batch = None;
            self.batch_verify = None;
            self.graphs.clear_batch_all();
        }
        Ok(())
    }

    /// Sets the split-K policy used by batched attention (`step_batch`, `verify_batch`),
    /// invalidating cached batched CUDA graphs if the policy changes.
    pub fn set_batch_split_mode(&mut self, mode: crate::ops::attention::BatchSplitMode) {
        if self.ctx.kernels.attention.batch_split_mode() != mode {
            self.ctx.kernels.attention.set_batch_split_mode(mode);
            self.graphs.clear_batch_all();
        }
    }

    /// Overrides the attention output projection (`W_o`) product format under
    /// [`Products::Fp8`] dense dispatch: `Products::Fp8` uses MXFP8 block-32 tensor cores,
    /// while `Products::Bf16` keeps `W_o` in BF16 (using `Linear::gemm_bf16` for prefill
    /// and wide batched passes `m >= 48`). Has no effect when `prefill_dense` is `Bf16`.
    ///
    /// # Errors
    ///
    /// Returns an error if the format is unsupported, the needed output projection is
    /// unavailable, or the CUDA conversion fails.
    pub fn set_prefill_dense_output(&mut self, products: Products) -> anyhow::Result<()> {
        ensure!(
            products != Products::Fp4,
            "dense output projection products are bf16 or fp8, not fp4"
        );
        ensure!(
            products != Products::Bf16
                || self.ctx.weights.has_bf16_output()
                || self
                    .ctx
                    .weights
                    .layers
                    .iter()
                    .all(|l| l.fp8.as_ref().is_some_and(|f| f.o.is_some())),
            "BF16 W_o is unavailable: BF16 output projection was released on load"
        );
        if self.ctx.prefill_dense_o != products {
            if products == Products::Fp8 && self.ctx.prefill_dense == Products::Fp8 {
                let hidden = self.ctx.hidden();
                let q_dims = self.ctx.config.num_attention_heads * self.ctx.config.head_dim;
                for layer in &mut self.ctx.weights.layers {
                    if layer.mxfp8_o.is_none() {
                        let o = layer
                            .attention
                            .o
                            .as_ref()
                            .context("BF16 W_o was released; cannot quantize MXFP8 W_o")?;
                        layer.mxfp8_o = Some(self.ctx.kernels.linear_fp8.quantize_mxfp8(
                            &self.ctx.stream,
                            o,
                            hidden,
                            q_dims,
                        )?);
                    }
                }
                self.ctx.stream.synchronize()?;
            } else if products == Products::Bf16
                && self.ctx.weights.output != OutputProjection::Mxfp8
                && self.ctx.weights.has_bf16_output()
            {
                for layer in &mut self.ctx.weights.layers {
                    layer.mxfp8_o = None;
                }
            }
            self.ctx.prefill_dense_o = products;
            self.graphs.clear_batch_all();
        }
        Ok(())
    }

    /// Current MoE expert pruning configuration.
    #[must_use]
    pub fn moe_pruning(&self) -> MoePruning {
        self.ctx.moe_pruning
    }

    /// Sets MoE dynamic top-k and probability-threshold expert pruning. Drops captured
    /// decode, verify and batched graphs when the setting changes, since they hold the
    /// old router arguments.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested pruning configuration is invalid.
    pub fn set_moe_pruning(&mut self, pruning: MoePruning) -> anyhow::Result<()> {
        pruning.validate()?;
        if pruning != self.ctx.moe_pruning {
            self.ctx.moe_pruning = pruning;
            self.graphs.clear_all();
        }
        Ok(())
    }

    /// Installs a set of replacement cubins and discards captured graphs.
    ///
    /// # Safety
    ///
    /// Each cubin must match this build's kernel ABI, CUDA configuration, and buffer and
    /// launch contracts. The caller must reset and replay any state affected by changed
    /// kernel behavior before using it for correctness comparisons.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA context cannot synchronize or the cubin cannot load.
    /// The current modules stay installed on error. Modules absent from the map use embedded cubins.
    pub unsafe fn reload_kernels(
        &mut self,
        replacements: &std::collections::BTreeMap<String, Vec<u8>>,
    ) -> anyhow::Result<()> {
        let ctx = self.ctx.stream.context();
        ctx.synchronize()?;
        // SAFETY: the caller guarantees the attention kernel and launch contracts.
        let cubins = unsafe { crate::gpu::Cubins::with_replacements(replacements) };
        let candidate = Kernels::load(ctx, &cubins)?;
        self.drop_kernel_graphs();
        self.ctx.kernels = candidate;
        Ok(())
    }

    fn drop_kernel_graphs(&mut self) {
        self.graphs.clear_all();
    }

    /// Clears slot 0's caches and convolution state to start a new sequence at position zero.
    ///
    /// Use [`Self::reset_slot`] to reset another slot. The model retains its allocations
    /// and sampling configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot clear a cache buffer.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        let bulk_rings = if let Some(slab) = self.ring_slab.as_ref() {
            slab.zero(&self.ctx.stream)?;
            true
        } else {
            false
        };
        for visit in &mut self.visits {
            if !(bulk_rings && visit.kv.window().is_some()) {
                visit.kv.clear(&self.ctx.stream)?;
            }
            for state in &mut visit.conv {
                self.ctx.stream.memset_zeros(state)?;
            }
        }
        self.position = 0;
        self.sequence = self.new_sequence();
        Ok(())
    }

    /// A sequence number no slot has held.
    fn new_sequence(&mut self) -> u64 {
        self.sequences += 1;
        self.sequences
    }

    /// Position of the next token.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Moves every cache to `position` without computing the skipped tokens, for decode
    /// benchmarks at long contexts. Outputs after this are not meaningful.
    ///
    /// # Errors
    ///
    /// Returns an error if the position exceeds cache capacity or mapping fails.
    pub fn skip_to_for_benchmark(&mut self, position: usize) -> anyhow::Result<()> {
        ensure!(
            self.visits.iter().all(|v| v.kv.holds(position)),
            "the global KV caches cannot hold position {position}"
        );
        map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            position + 1,
            &Arc::clone(&self.ctx.stream),
        )?;
        self.position = position;
        Ok(())
    }

    /// The F32 logits of the last step after the softcap, `[unpadded_vocab]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the output cannot be computed on the device or copied back.
    pub fn logits(&self) -> anyhow::Result<Vec<f32>> {
        if self.capped_valid {
            return Ok(self.ctx.stream.clone_dtoh(&self.scratch.capped)?);
        }
        let cfg = &self.ctx.config;
        let lm_head = self
            .ctx
            .weights
            .lm_head_nvfp4
            .as_ref()
            .context("NVFP4 LM head missing when materializing lazy step logits")?;
        let mut tmp_logits = zeros::<bf16>(&self.ctx.stream, cfg.vocab_size)?;
        let mut tmp_capped = zeros::<f32>(&self.ctx.stream, cfg.unpadded_vocab_size)?;
        self.ctx.kernels.linear_nvfp4.gemv(
            &self.ctx.stream,
            &mut [Nvfp4Gemv::new(
                lm_head,
                &self.scratch.final_hidden,
                &mut tmp_logits,
            )],
            Start::Serial,
        )?;
        self.ctx.kernels.elementwise.logit_softcap(
            &self.ctx.stream,
            &tmp_logits,
            &mut tmp_capped,
            cfg.final_logit_softcapping,
        )?;
        Ok(self.ctx.stream.clone_dtoh(&tmp_capped)?)
    }

    /// Runs one token and returns the next token, greedy or drawn with [`Self::sampling`].
    /// Fills `trace` if given; otherwise replays the step's CUDA graph, capturing it first
    /// if needed.
    ///
    /// Pass a token ID from the model's vocabulary. The input token advances the
    /// position by one and the returned token is the prediction at the new position.
    ///
    /// # Errors
    ///
    /// Returns an error if the cache is full, the token or position does not fit
    /// the kernel input type, or CUDA cannot run the step.
    pub fn step(&mut self, token: u32, trace: Option<&mut Trace>) -> anyhow::Result<u32> {
        self.run_step(token, trace, false)
    }

    /// [`Self::step`] that also records the token's feature taps for the draft, which
    /// [`Self::step_taps`] returns until the next step. The taps are copies, so the step's
    /// results equal [`Self::step`]'s.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::step`] or a CUDA tap-buffer allocation error.
    pub fn step_with_taps(&mut self, token: u32) -> anyhow::Result<u32> {
        if self.step_taps.is_none() {
            let len = self.tap_layout.len() * self.ctx.hidden();
            self.step_taps = Some(self.ctx.stream.alloc_zeros(len)?);
        }
        self.run_step(token, None, true)
    }

    /// The feature taps of the last [`Self::step_with_taps`], BF16 `[taps, 2304]` in the
    /// order of [`Self::tap_layout`].
    ///
    /// # Errors
    ///
    /// Returns an error if the tap buffer has not been allocated for the current layout.
    pub fn step_taps(&self) -> anyhow::Result<CudaView<'_, bf16>> {
        Ok(self
            .step_taps
            .as_ref()
            .context("no step recorded taps")?
            .as_view())
    }

    fn run_step(
        &mut self,
        token: u32,
        trace: Option<&mut Trace>,
        taps: bool,
    ) -> anyhow::Result<u32> {
        let position = self.position;
        ensure!(
            self.visits.iter().all(|v| v.kv.holds(position)),
            "the global KV caches are full at {position} tokens"
        );
        let stream = Arc::clone(&self.ctx.stream);
        map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            position + 1,
            &stream,
        )?;
        let s = &mut self.scratch;
        stream.memcpy_htod(&[i32::try_from(token)?], &mut s.token)?;
        stream.memcpy_htod(
            &[u32::try_from(position).context("position does not fit the kernels")?],
            &mut s.position,
        )?;
        let wide_fp4 =
            self.has_wide_fp4_global() && position >= crate::ops::attention::wide_min_position();
        let short_ctx = self.can_use_megakernel() && position < megakernel::SHORT_ATTN_MAX_POSITION;
        if let Some(trace) = trace {
            *trace = Trace::default();
            self.enqueue(Some(trace), false, wide_fp4, false)?;
            self.capped_valid = true;
        } else {
            let key = StepKey::new(taps, short_ctx, wide_fp4);
            if !self.graphs.step.contains_key(&key) {
                let stream = Arc::clone(&self.ctx.stream);
                let graph = capture_graph(&stream, "the decode step", || {
                    self.enqueue(None, taps, wide_fp4, short_ctx)
                })?;
                self.graphs.step.insert(key, graph);
            }
            self.graphs.step.launch(&key)?;
            self.capped_valid = self.ctx.weights.lm_head_nvfp4.is_none();
        }
        self.position += 1;
        self.next_token()
    }

    /// How [`Self::step`], [`Self::prefill`] and the verify pick tokens from now on, and,
    /// with sampling on, [`Self::prefill_slot`]. Starts greedy; a reset keeps it.
    pub fn set_sampling(&mut self, sampling: Sampling) {
        self.sampling = sampling;
    }

    /// The sampling parameters used for slot 0's single-sequence decode.
    #[must_use]
    pub fn sampling(&self) -> Sampling {
        self.sampling
    }

    /// Lets the verify pass and batched steps sample: their heads then pick each row's
    /// token with `ops::sample`, which takes the argmax of greedy rows by the same rule,
    /// instead of the argmax kernel. Drops the captured verify and batch graphs. Without
    /// this, the verify and batched steps stay greedy whatever [`Self::set_sampling`] says.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot allocate the sampling or logits buffers.
    pub fn enable_sampling(&mut self) -> anyhow::Result<()> {
        self.sampler = true;
        let stream = Arc::clone(&self.ctx.stream);
        for p in [
            self.verify.as_mut(),
            self.batch.as_mut(),
            self.batch_verify.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            if p.sample.is_none() {
                p.sample = Some(SampleBuffers::new(&stream, p.rows)?);
            }
            if p.head_logits.is_none() {
                p.head_logits = Some(crate::gpu::ArenaBuf::Owned(zeros(
                    &stream,
                    p.rows * self.ctx.config.vocab_size,
                )?));
            }
            p.head_partials = None;
            p.head_fp8 = None;
            if p.rows > 32 && p.head_nvfp4.is_none() {
                p.head_nvfp4 = Some(crate::ops::linear_nvfp4::Nvfp4Rows::new(
                    &stream,
                    p.rows,
                    self.ctx.hidden(),
                )?);
            }
        }
        self.graphs.clear_non_step();
        Ok(())
    }

    /// Whether [`Self::enable_sampling`] was called.
    #[must_use]
    pub fn sampling_enabled(&self) -> bool {
        self.sampler
    }

    /// Sets the opt-in logit margin for speculative acceptance (`0.0` by default, exact
    /// lossless acceptance). When positive, a draft token whose softcapped target logit is
    /// within `margin` of the target's chosen token is accepted as well. Drops any captured
    /// verify and batched-verify graphs when the value changes.
    ///
    /// # Errors
    ///
    /// Returns an error for a negative or non-finite margin, or a positive margin when
    /// beta-relaxed sampling is enabled.
    pub fn set_accept_margin(&mut self, margin: f32) -> anyhow::Result<()> {
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "accept_margin must be finite and non-negative, got {margin}"
        );
        ensure!(
            !(margin > 0.0 && self.ctx.spec_beta.is_some()),
            "accept_margin and spec_beta cannot both be enabled"
        );
        if self.ctx.accept_margin.to_bits() != margin.to_bits() {
            self.ctx.accept_margin = margin;
            self.graphs.clear_verify();
        }
        Ok(())
    }

    /// The logit margin used for speculative acceptance (`0.0` for exact lossless acceptance).
    #[must_use]
    pub fn accept_margin(&self) -> f32 {
        self.ctx.accept_margin
    }

    /// Enables or disables beta-relaxed / maximal-coupling rejection sampling (`0 < beta <= 1`)
    /// for DFlash 2 speculation. `Some(1.0)` is exact lossless Leviathan/Chen maximal-coupling
    /// rejection; `Some(0.70..0.90)` relaxes acceptance with 0% out-of-support mass. Drops any
    /// captured verify and batched-verify graphs when changed.
    ///
    /// # Errors
    ///
    /// Returns an error for a beta outside `(0, 1]`, including non-finite values, or if
    /// a positive acceptance margin is also enabled.
    pub fn set_spec_beta(&mut self, beta: Option<f32>) -> anyhow::Result<()> {
        if let Some(b) = beta {
            ensure!(
                b.is_finite() && b > 0.0 && b <= 1.0,
                "spec_beta must be in (0, 1], got {b}"
            );
            ensure!(
                self.ctx.accept_margin == 0.0,
                "spec_beta and accept_margin cannot both be enabled"
            );
        }
        let changed = self.ctx.spec_beta.map(f32::to_bits) != beta.map(f32::to_bits);
        if changed {
            self.ctx.spec_beta = beta;
            self.graphs.clear_verify();
        }
        Ok(())
    }

    /// Active beta-relaxed / maximal-coupling rejection parameter, or `None` for coupled race.
    #[must_use]
    pub fn spec_beta(&self) -> Option<f32> {
        self.ctx.spec_beta
    }

    /// The token after a step or prefill, whose logits are in the decode buffers: the
    /// argmax the step computed, or a draw with [`Self::sampling`] for the token at the
    /// current position.
    fn next_token(&mut self) -> anyhow::Result<u32> {
        let stream = Arc::clone(&self.ctx.stream);
        if !self.sampling.is_greedy() {
            let s = &mut self.scratch;
            if !self.capped_valid {
                let lm_head = self
                    .ctx
                    .weights
                    .lm_head_nvfp4
                    .as_ref()
                    .context("NVFP4 LM head missing when materializing sampled logits")?;
                self.ctx.kernels.linear_nvfp4.gemv(
                    &stream,
                    &mut [Nvfp4Gemv::new(lm_head, &s.final_hidden, &mut s.logits)],
                    Start::Serial,
                )?;
                self.ctx.kernels.elementwise.logit_softcap(
                    &stream,
                    &s.logits,
                    &mut s.capped,
                    self.ctx.config.final_logit_softcapping,
                )?;
                self.capped_valid = true;
            }
            self.sample_one
                .upload(&stream, &[(self.sampling, self.position)])?;
            self.ctx.kernels.sample.run(
                &stream,
                &s.capped,
                self.ctx.config.unpadded_vocab_size,
                &mut self.sample_one,
                &mut s.next,
            )?;
        }
        let next = stream.clone_dtoh(&self.scratch.next)?[0];
        u32::try_from(next).context("argmax returned a negative index")
    }

    /// Whether any global visit uses a large NVFP4 / NVFP4-G32 cache eligible for
    /// `decode_step_fp4[_g32]_wide` once `position >= WIDE_MIN_POSITION`.
    fn has_wide_fp4_global(&self) -> bool {
        self.visits.iter().any(|v| {
            v.kv.window().is_none()
                && matches!(v.kv.format(), KvFormat::Nvfp4 | KvFormat::Nvfp4G32)
                && v.kv.slots() > crate::ops::attention::WIDE_MIN_CAPACITY
        })
    }

    /// Whether this model configuration and device can use the PDL-native fused decode kernels.
    fn can_use_megakernel(&self) -> bool {
        if !self.ctx.kernels.megakernel.is_supported() {
            return false;
        }
        if std::env::var("SIPHON_NO_MEGAKERNEL").as_deref() == Ok("1") {
            return false;
        }
        let cfg = &self.ctx.config;
        cfg.hidden_size == megakernel::HIDDEN
            && cfg.sconv_kernel_size == 4
            && cfg.n_routed_experts == 128
            && cfg.num_experts_per_tok == 8
            && cfg.loop_config.gate_rank == 64
            && self.max_blocks <= 5
    }

    /// Enqueues one step on the stream, for the token and position already uploaded, and
    /// copies the draft's taps into `step_taps` if `taps`. Synchronizes only to fill
    /// `trace`.
    #[expect(
        clippy::too_many_lines,
        reason = "one step reads top to bottom like _run_loop"
    )]
    fn enqueue(
        &mut self,
        mut trace: Option<&mut Trace>,
        taps: bool,
        wide_fp4: bool,
        short_ctx: bool,
    ) -> anyhow::Result<()> {
        let use_mega = trace.is_none() && self.can_use_megakernel();
        let ctx = &self.ctx;
        let s = &mut self.scratch;
        let mut taps = StepTaps {
            layout: &self.tap_layout,
            taps: if taps { self.step_taps.as_mut() } else { None },
            visit: 0,
        };
        let cfg = &ctx.config;
        let (core_start, core_end) = (cfg.loop_config.core_start, cfg.loop_config.core_end);
        let hidden = ctx.hidden();
        let position = s.position.device_ptr(&ctx.stream).0;
        let windows: Vec<Option<Window>> = self
            .visits
            .iter()
            .map(|v| {
                v.kv.ring_buffers(&ctx.stream)
                    .map(|(buffers, slot_bytes)| Window {
                        buffers,
                        slot_bytes,
                        position,
                    })
            })
            .collect();
        let mut visits = self.visits.iter_mut();
        let mut next_visit = || visits.next().context("fewer visit caches than visits");
        let plan = visit_plan(cfg, self.passes);
        let mut upcoming = plan.iter().enumerate().map(|(v, &(_, u))| Upcoming {
            next_window: windows.get(v + 1).copied().flatten(),
            after_window: windows.get(v + 2).copied().flatten(),
            ..u
        });
        let mut next_plan = || upcoming.next().unwrap_or_default();

        // The embedding, its norm, and the first visit's attention inputs (see
        // `attention_inputs`), which go into the first block state and `qkv_in[0]`.
        let first = &ctx.weights.layers[0];
        let InputNorms::Shared(input_norm) = &first.input_norms else {
            anyhow::bail!("the first layer needs one shared input norm");
        };
        ensure!(
            first.attention_query.is_none() && cfg.is_sliding(0),
            "the first layer must have no depth attention and one shared input"
        );
        ctx.kernels.misc.decode_prologue(
            &ctx.stream,
            &s.token,
            ctx.weights.embed.slice(),
            &ctx.weights.embed_norm,
            input_norm,
            &mut s.hidden,
            &mut s.blocks.slice_mut(..hidden),
            &mut s.qkv_in[0],
            ctx.eps(),
        )?;

        let mut blocks = Blocks {
            len: 0,
            max: self.max_blocks,
        };
        let first_window = windows[0]
            .filter(|_| ctx.weights.layers[plan[0].0.0].fp8.is_some())
            .map(Window::prefetch);
        let mut first = ctx.visit_prefetch(plan[0].0.0, plan[0].0.1, false);
        first.extend(first_window.iter().flatten().map(|r| r as &dyn Prefetch));
        ctx.kernels
            .linear
            .prefetch(&ctx.stream, &first, ctx.prefetch_pace(plan[0].0.0, false))?;
        for layer in 0..core_start {
            taps.visit(ctx, &s.hidden)?;
            ctx.visit(
                s,
                next_visit()?,
                VisitPlan {
                    layer,
                    looped: None,
                    next: next_plan(),
                    wide_fp4,
                    use_mega,
                    short_ctx,
                },
                &mut blocks,
                trace.as_deref_mut(),
            )?;
        }
        // Each pass of the looped layers starts from the prelude's output, which stays in
        // `prelude_hidden`. Instead of copying it into `hidden` before each pass, a graph
        // memcpy node that also stops the next kernel from starting early, the buffers trade
        // roles: the first visit of a pass reads `prelude_hidden` as its input, and the
        // buffer it read becomes `prelude_hidden` again once its output is in `hidden`. With
        // the copies, a step took 5 us longer at context 0 and 23 us longer at 32K.
        std::mem::swap(&mut s.hidden, &mut s.prelude_hidden);
        let prelude_blocks = blocks.len;
        for pass in 0..self.passes {
            if pass > 0 {
                // Every looped layer's messages, and their normalized halves of the gate
                // inputs, in one launch. They attend over the message bank: the block
                // states the previous pass added after its first one, and the normalized
                // hidden state at its end.
                let bank_rows = blocks.len.saturating_sub(prelude_blocks + 1);
                ensure!(bank_rows > 0, "the message bank needs a block state");
                let dests = s.gate.inputs.each_mut().map(|x| {
                    Some(NormDest {
                        out: x.slice_mut(hidden..),
                        weight: None,
                    })
                });
                ctx.kernels.routing.depth_attention_step(
                    &ctx.stream,
                    DepthStep {
                        blocks: s
                            .blocks
                            .slice((prelude_blocks + 1) * hidden..blocks.len * hidden),
                        partial: StepPartial::Bf16(s.hidden.as_view()),
                        normed_partial: None,
                        queries: s.message_queries.as_view(),
                        batch: core_end - core_start,
                        out: Some(s.messages.as_view_mut()),
                        dests,
                        dst_stride: 2 * hidden,
                    },
                    ctx.eps(),
                )?;
                blocks.len = prelude_blocks;
            }
            for (i, layer) in (core_start..core_end).enumerate() {
                if i == 0 {
                    std::mem::swap(&mut s.hidden, &mut s.prelude_hidden);
                }
                taps.visit(ctx, &s.hidden)?;
                ctx.visit(
                    s,
                    next_visit()?,
                    VisitPlan {
                        layer,
                        looped: (pass > 0).then_some(i),
                        next: next_plan(),
                        wide_fp4,
                        use_mega,
                        short_ctx,
                    },
                    &mut blocks,
                    trace.as_deref_mut(),
                )?;
                if i == 0 {
                    // The visit swapped the buffer it read into `out`.
                    std::mem::swap(&mut s.out, &mut s.prelude_hidden);
                }
            }
        }
        for layer in core_end..cfg.num_hidden_layers {
            taps.visit(ctx, &s.hidden)?;
            ctx.visit(
                s,
                next_visit()?,
                VisitPlan {
                    layer,
                    looped: None,
                    next: next_plan(),
                    wide_fp4,
                    use_mega,
                    short_ctx,
                },
                &mut blocks,
                trace.as_deref_mut(),
            )?;
        }

        ctx.kernels.linear.join_prefetch(&ctx.stream)?;
        if use_mega {
            let block_rows = blocks.rows(&s.blocks, hidden)?;
            let hid_view = s.hidden.as_view();
            let q_view = ctx.weights.final_query.as_view();
            let [_, q1, q2] = &mut s.qkv_in;
            ctx.kernels.megakernel.depth_attn_fast_pre(
                &ctx.stream,
                &block_rows,
                &hid_view,
                None,
                &q_view,
                1,
                [&mut s.final_hidden, q1, q2],
                [Some(&ctx.weights.norm), None, None],
                ctx.eps(),
            )?;
        } else {
            ctx.kernels.routing.depth_attention_step(
                &ctx.stream,
                DepthStep {
                    blocks: blocks.rows(&s.blocks, hidden)?,
                    partial: StepPartial::Bf16(s.hidden.as_view()),
                    normed_partial: None,
                    queries: ctx.weights.final_query.as_view(),
                    batch: 1,
                    out: None,
                    dests: [
                        Some(NormDest {
                            out: s.final_hidden.as_view_mut(),
                            weight: Some(&ctx.weights.norm),
                        }),
                        None,
                        None,
                        None,
                    ],
                    dst_stride: 0,
                },
                ctx.eps(),
            )?;
        }
        taps.final_hidden(ctx, &s.final_hidden)?;
        if let Some(lm_head) = &ctx.weights.lm_head_nvfp4 {
            if let Some(t) = trace {
                ctx.kernels.linear_nvfp4.gemv(
                    &ctx.stream,
                    &mut [Nvfp4Gemv::new(lm_head, &s.final_hidden, &mut s.logits)],
                    Start::Serial,
                )?;
                ctx.kernels.elementwise.logit_softcap(
                    &ctx.stream,
                    &s.logits,
                    &mut s.capped,
                    cfg.final_logit_softcapping,
                )?;
                ctx.kernels.misc.argmax_wide_f32(
                    &ctx.stream,
                    &s.capped,
                    &mut s.next,
                    &mut s.argmax,
                )?;
                t.logits = ctx.stream.clone_dtoh(&s.capped)?;
            } else {
                let n_partials = ctx.kernels.linear_nvfp4.gemv_argmax(
                    &ctx.stream,
                    lm_head,
                    &s.final_hidden,
                    cfg.unpadded_vocab_size,
                    &mut s.nvfp4_partials_vals,
                    &mut s.nvfp4_partials_idxs,
                    Start::Early,
                )?;
                ctx.kernels.misc.argmax_partials(
                    &ctx.stream,
                    &s.nvfp4_partials_vals.slice(..n_partials),
                    &s.nvfp4_partials_idxs.slice(..n_partials),
                    &mut s.next,
                    n_partials,
                    n_partials,
                )?;
            }
            return Ok(());
        }
        if let Some(lm_head) = &ctx.weights.lm_head_fp8 {
            ctx.kernels.linear_fp8.gemv(
                &ctx.stream,
                &mut [Fp8Gemv::new(lm_head, &s.final_hidden, &mut s.logits)],
                Start::Serial,
            )?;
        } else {
            ctx.kernels.linear.gemv_bf16(
                &ctx.stream,
                &mut [Gemv::new(
                    ctx.weights.lm_head.slice(),
                    &s.final_hidden,
                    &mut s.logits,
                )],
                Start::Serial,
            )?;
        }
        // Folding the softcap into the FP8 product's epilogue made a step 4 us slower: its
        // F64 tanh holds each block of the product longer.
        ctx.kernels.elementwise.logit_softcap(
            &ctx.stream,
            &s.logits,
            &mut s.capped,
            cfg.final_logit_softcapping,
        )?;
        ctx.kernels
            .misc
            .argmax_wide_f32(&ctx.stream, &s.capped, &mut s.next, &mut s.argmax)?;
        if let Some(t) = trace {
            t.logits = ctx.stream.clone_dtoh(&s.capped)?;
        }
        Ok(())
    }
}
