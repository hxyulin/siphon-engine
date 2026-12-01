//! Chunked prefill: a prompt runs through the model a chunk of rows at a time, every
//! layer visit for the whole chunk before the next visit.
//!
//! Each chunk fills the KV caches and conv states as stepping its tokens one at a time
//! would, so [`Model::step`] continues after it. The small kernels have multi-row forms.
//! Most give the single-row results bit for bit; depth attention, the router logits and
//! the message gates' products sum in their own orders and differ by F32 rounding. The
//! three heavy operations go through [`Ctx::gemm_rows`], [`Ctx::moe_rows`] and
//! [`Ctx::attention_rows`].
//!
//! A chunk's buffers hold `[rows, ...]` per intermediate. The block states of one chunk
//! are `[blocks, rows, 2304]`, so the states in use are one contiguous run.

use std::{fmt, str::FromStr, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr as _};
use half::{bf16, f16};
use siphon::TextConfig;

use super::{
    Accept, BatchVerifyTokens, Blocks, Ctx, MESSAGE_SLOTS, Model, RowProduct, Sampling, Scratch,
    Upcoming, Verdict, VisitState, Window,
    batch::{BatchBuffers, state_words},
    verify::VerifyBuffers,
    visit_plan, zeros,
};
use crate::{
    DeviceIn,
    gpu::{ArenaBuf, ArenaCursor, ArenaSlice, DeviceArena, copy_uva_async},
    ops::{
        Products, QuantDest, QuantFormat,
        attention::{self, KV_HEADS, PREFILL_PACKED_MAX_BLOCKS, prefill_blocks},
        conv::{MOE_CONV_ROWS, MOE_PACKED_MAX_TILES, VisitConvs},
        experts::{self, ExpertActivations, ExpertScratch, QuantizedRows},
        linear::Start,
        linear_fp8::{self, Fp8GemmQuantized, Fp8Matrix, Fp8Rows, Mxfp8GemmQuantized},
        linear_nvfp4::Nvfp4Rows,
        linear_rows::{self, RowsProduct, RowsWeight},
        misc::{
            GATE_SLOTS, GateNormQuant, GateOut3Buffers, GateOut3BuffersBf16, GateOut3Slot,
            GateRowsSlot, MessageMix, MessageMixBf16,
        },
        norm::{AttentionPostRows, AttentionPostRowsPacked, KvConvWeights},
        routing::{
            DepthRows, DepthRowsBf16, DepthRowsQuant, DepthRowsQuantBf16, FUSED_MAX_CANDIDATES,
            NormDest, QuantNormDest, RouterRowsScratch, RowsBatch, RowsPartial,
        },
        sample::SampleBuffers,
        spec::{
            BATCH_ROWS, BATCH_STATE_WORDS, BATCH_VERIFY_MAX_ROWS, BatchRows, PACKED_SLICE_WORDS,
            PackedRows, RESULT_LEN, TapLayout, VERIFY_ROWS, VISIT_CHANNELS,
        },
    },
    weights::{InputNorms, KvConv, LayerWeights, MessageGateWeights},
};

/// Most rows one chunk may hold.
pub const MAX_PREFILL_CHUNK: usize = attention::MAX_PREFILL_ROWS;
const _: () = assert!(MAX_PREFILL_CHUNK == siphon::memory::MAX_PREFILL_CHUNK);
/// The fastest chunk size measured: each expert weight read serves the most rows. Time to
/// first token for 32K tokens was 2.93 s at 512 rows, 2.55 s at 1024 and 2.39 s at 2048.
/// Also matches [`super::MAP_POSITIONS`] and [`siphon::memory::DEFAULT_PREFILL_CHUNK`] so
/// VMM page mapping and prefix-cache boundaries stay power-of-2 aligned.
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
const _: () = assert!(DEFAULT_PREFILL_CHUNK == siphon::memory::DEFAULT_PREFILL_CHUNK);
/// Longer chunk size used for non-prefix-cached long prompts (`>= 2560` tokens) where
/// 2560-row MoE and dense GEMMs amortize weight loads further without changing
/// [`DEFAULT_PREFILL_CHUNK`] or [`super::MAP_POSITIONS`].
pub const PREFILL_LONG_CHUNK: usize = 2560;
const _: () = assert!(PREFILL_LONG_CHUNK <= MAX_PREFILL_CHUNK);

/// Recommended non-cached prefill chunk size for a prompt of `tokens` tokens:
/// [`PREFILL_LONG_CHUNK`] whenever it strictly reduces the chunk count compared to
/// [`DEFAULT_PREFILL_CHUNK`] (e.g., 16K and 32K, leaving 4K/8K at 2048), otherwise
/// [`DEFAULT_PREFILL_CHUNK`].
#[must_use]
pub const fn recommended_prefill_chunk(tokens: usize) -> usize {
    if tokens.div_ceil(PREFILL_LONG_CHUNK) < tokens.div_ceil(DEFAULT_PREFILL_CHUNK) {
        PREFILL_LONG_CHUNK
    } else {
        DEFAULT_PREFILL_CHUNK
    }
}
/// The attention products [`Model::prefill`] runs over an FP8 cache unless
/// [`Model::set_prefill_attention`] says otherwise.
pub const DEFAULT_PREFILL_ATTENTION: PrefillAttention = PrefillAttention::Auto;
/// Keys past which [`PrefillAttention::Auto`] runs a chunk's global attention on FP8 tensor
/// cores. Chunks up to 2,048 keys (including short prompts and the first 2,048 positions
/// where few keys share the rounded softmax weights) stay on BF16 tensor cores, while
/// longer chunks dispatch `prefill_attention_fp8_mma` for a 1.4-3.5% TTFT speedup at
/// 4K-32K tokens on Blackwell.
pub const FP8_ATTENTION_KEYS: usize = 2_048;

/// Which products [`Model::prefill`]'s global attention runs over an FP8 or NVFP4 cache.
/// FP8 passes the quality gate (see `docs/engine.md`) and halves global attention's time,
/// but changes the cache prefill leaves, and with it greedy decode. FP4 (opt-in) runs
/// `Q K^T` on Blackwell's native NVFP4 tensor cores (`m16n8k64`) and `P V` on FP8 tensor
/// cores (`m16n8k32`) over an NVFP4 cache, and uses FP8 tensor cores over an FP8 cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillAttention {
    /// BF16 through [`FP8_ATTENTION_KEYS`] keys and FP8 products for longer contexts.
    Auto,
    /// BF16 products for every context length.
    Bf16,
    /// FP8 tensor-core products over a quantized cache.
    Fp8,
    /// Native NVFP4 query-key products over an NVFP4 cache on Blackwell.
    /// Uses FP8 products over an FP8 cache.
    Fp4,
}

impl PrefillAttention {
    /// The products for a chunk whose last row sits at position `end - 1`.
    fn products(self, end: usize) -> Products {
        match self {
            Self::Auto if end > FP8_ATTENTION_KEYS => Products::Fp8,
            Self::Auto | Self::Bf16 => Products::Bf16,
            Self::Fp8 => Products::Fp8,
            Self::Fp4 => Products::Fp4,
        }
    }
}

impl FromStr for PrefillAttention {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "fp4" => Ok(Self::Fp4),
            _ => anyhow::bail!("unknown prefill attention {s:?}; expected auto, bf16, fp8 or fp4"),
        }
    }
}

impl fmt::Display for PrefillAttention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Fp4 => "fp4",
        })
    }
}
/// Most rows whose visit ends in one kernel that also shifts every conv state
/// (`Conv::moe_conv_residual_step_rows`); larger chunks shift each state separately.
const STEP_ROWS: usize = VERIFY_ROWS;
/// Rows the LM head runs at once when every row's logits are wanted: 32 rows of 201,024
/// logits take 13 MB in BF16 and 26 MB after the F32 softcap.
const HEAD_ROWS: usize = 32;
const _: () = assert!(HEAD_ROWS == siphon::memory::HEAD_ROWS);
/// Smallest batched/invariant row count that allocates FP8/MXFP8 dense scratch (kept in
/// lockstep with `siphon::memory::BATCH_FP8_DENSE_MIN_ROWS` for VRAM planning).
pub(super) const BATCH_FP8_DENSE_MIN_ROWS: usize = 16;
const _: () = assert!(BATCH_FP8_DENSE_MIN_ROWS == siphon::memory::BATCH_FP8_DENSE_MIN_ROWS);
/// Smallest invariant/batched row count that dispatches dense projections to native
/// FP8/MXFP8 tensor-core GEMMs (`LinearFp8::gemm` / `gemm_mxfp8`) under `--prefill-dense fp8`.
/// On `sm_120a`, fused norm-quant avoids extra launches so `m >= 16` wins; on `sm_89`,
/// `LinearRows` is faster and BF16-exact at `B = 16` (no extra per-step quantize graph
/// nodes), while `m >= 24` (`B = 32+`) wins with native FP8 MMA + split-K.
pub(super) const BATCH_FP8_DENSE_DISPATCH_MIN_ROWS: usize = if cfg!(sm89) {
    24
} else {
    BATCH_FP8_DENSE_MIN_ROWS
};
/// Smallest batched/invariant row count that dispatches BF16 dense projections (without an
/// FP8/MXFP8 copy) to BF16 tensor-core GEMMs (`Linear::gemm_bf16`) under `--prefill-dense fp8`.
pub(super) const BATCH_BF16_GEMM_MIN_ROWS: usize = 48;
/// Receives the first position and the device feature taps of each prefill chunk.
///
/// The BF16 view has shape `[rows, taps, hidden]` in [`Model::tap_layout`] order. Work
/// enqueued on the model stream can consume the view before the next chunk reuses it.
pub type TapsCallback<'a> = &'a mut dyn FnMut(usize, CudaView<'_, bf16>) -> anyhow::Result<()>;

/// The embedding rows of one image in a prompt. Prefill writes them over the rows of the
/// image's placeholder tokens after `embed_norm`, as Transformers' Inkling 2 scatters the
/// vision tower's features into `inputs_embeds`, which hold normed embeddings. Positions
/// stay sequential through the image.
#[derive(Clone, Debug)]
pub struct ImageRows {
    /// The prompt position of the image's first placeholder.
    pub position: usize,
    /// BF16 `[placeholders, hidden]`, written on the model's stream or synchronized with it.
    pub rows: Arc<CudaSlice<bf16>>,
}

impl ImageRows {
    /// Placeholders the image covers.
    ///
    /// # Panics
    ///
    /// Panics if `hidden`, the model's hidden width, is zero.
    #[must_use]
    pub fn len(&self, hidden: usize) -> usize {
        self.rows.len() / hidden
    }
}

/// Gives the images whose placeholders overlap prompt positions `start..end`, a chunk that
/// prefill is about to run. Prefill asks once per chunk, so the caller can encode each image
/// only when its first chunk comes and drop it after its last.
pub type ImageSource<'a> = &'a mut dyn FnMut(usize, usize) -> anyhow::Result<Vec<ImageRows>>;

/// One sequence slice packed into [`Model::prefill_packed`].
#[derive(Debug)]
pub struct PackedPrefill<'a> {
    /// Target sequence slot (must be distinct across slices in one call).
    pub slot: usize,
    /// Prompt tokens to prefill for this slice (non-empty).
    pub tokens: &'a [u32],
    /// Image rows overlapping this slice's prompt positions.
    pub images: Vec<ImageRows>,
    /// Whether this slice finishes its prompt and needs its first output token.
    pub need_first_token: bool,
    /// Sampling parameters used to draw the first token when `need_first_token` is true.
    pub sampling: Sampling,
}

/// Outputs of [`Model::step_hybrid`]: one next token per decode row (in input order) and
/// an optional first token per piggybacked prefill slice (present iff `need_first_token`
/// was set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridStepResult {
    /// Predicted tokens in the order of the decode rows.
    pub decode_tokens: Vec<u32>,
    /// First reply tokens for prefill slices that requested them, in input order.
    pub prefill_tokens: Vec<Option<u32>>,
}

/// Outputs of [`Model::verify_hybrid`] / [`Model::finish_verify_hybrid`]: one speculative
/// [`Verdict`] per verified sequence and an optional first token per piggybacked prefill
/// slice (present iff `need_first_token` was set).
#[derive(Clone, Debug)]
pub struct HybridVerifyResult {
    /// Verification verdicts in slot order as supplied to the pass.
    pub verdicts: Vec<Verdict>,
    /// First reply tokens for prefill slices that requested them, in input order.
    pub prefill_tokens: Vec<Option<u32>>,
}

/// An in-flight hybrid verify and prefill pass, consumed by [`Model::finish_verify_hybrid`].
#[must_use = "the slots' positions advance only in finish_verify_hybrid"]
#[derive(Debug)]
pub struct PendingHybridVerify {
    verify_slots: Vec<(usize, usize)>,
    width: usize,
    prefill_slots: Vec<(usize, usize, usize, bool)>,
}

/// Callback receiving each packed slice's `(slot, start_position, taps)` on the model stream.
pub(crate) type PackedTapsCallback<'a> =
    &'a mut dyn FnMut(usize, usize, CudaView<'_, bf16>) -> anyhow::Result<()>;

/// Host-side metadata for one slice inside [`Ctx::prefill_packed_enqueue`].
struct PackedSliceMeta<'a> {
    slot: usize,
    offset: usize,
    len: usize,
    start: usize,
    images: &'a [ImageRows],
    need_first_token: bool,
    sampling: Sampling,
}

/// Device tables for ragged multi-slice [`Model::prefill_packed`], allocated on first
/// packed call and reused across calls.
struct PackedBuffers {
    /// Number of visits `tables` is sized for.
    visits: usize,
    /// Per-visit state pointer table, `[visits, BATCH_ROWS, BATCH_STATE_WORDS]`.
    tables: CudaSlice<u64>,
    /// Slice metadata table, `[BATCH_ROWS, PACKED_SLICE_WORDS]`:
    /// `[row_start, row_len, kv_start, state_idx]`.
    slices: CudaSlice<u32>,
    /// Global `(local_block_m << 8) | slice_idx` descriptors for `prefill_attention_packed`.
    attn_blocks: CudaSlice<u32>,
    /// Global `(local_tile << 8) | slice_idx` descriptors for `moe_conv_residual_rows_packed`.
    moe_tiles: CudaSlice<u32>,
    /// Atomic segment counters for `prefill_attention_packed`, returned to zero after each call.
    attn_counters: CudaSlice<u32>,
    /// Multi-slice relative bias buffer (`[rows, heads * rel_extent]`), lazily allocated only
    /// when a multi-slice (`num_slices > 1`) packed prefill runs.
    bias: Option<CudaSlice<bf16>>,
}

impl PackedBuffers {
    fn new(stream: &Arc<CudaStream>, visits: usize) -> anyhow::Result<Self> {
        Ok(Self {
            visits,
            tables: zeros(stream, visits * BATCH_ROWS * BATCH_STATE_WORDS)?,
            slices: zeros(stream, BATCH_ROWS * PACKED_SLICE_WORDS)?,
            attn_blocks: zeros(stream, PREFILL_PACKED_MAX_BLOCKS)?,
            moe_tiles: zeros(stream, MOE_PACKED_MAX_TILES)?,
            attn_counters: zeros(stream, PREFILL_PACKED_MAX_BLOCKS * KV_HEADS)?,
            bias: None,
        })
    }
}

/// Host-side counts for the uploaded [`PackedBuffers`] tables of one packed pass.
#[derive(Clone, Copy)]
struct PackedPlan {
    num_slices: usize,
    /// Entries in `attn_blocks[..bf16_blocks]` using [`Products::Bf16`].
    bf16_blocks: usize,
    /// Entries in `attn_blocks[bf16_blocks..bf16_blocks + fp8_blocks]` using [`Products::Fp8`].
    fp8_blocks: usize,
    /// Total 8-row MoE tiles in `moe_tiles[..moe_tiles]`.
    moe_tiles: usize,
}

/// Which logits [`Model::prefill`] produces.
pub enum PrefillLogits<'a> {
    /// The last row's only, which [`Model::logits`] then returns.
    Last,
    /// Also every row's F32 logits after the softcap (`[unpadded_vocab]`), passed with the
    /// row's position in order. [`Model::logits`] returns the last row's afterwards.
    All(&'a mut dyn FnMut(usize, &[f32]) -> anyhow::Result<()>),
    /// [`PrefillLogits::All`] for the rows whose position is a multiple of the count only.
    Every(
        usize,
        &'a mut dyn FnMut(usize, &[f32]) -> anyhow::Result<()>,
    ),
}

/// Per-visit tree topology and KV staging slices passed to [`Ctx::attention_block_rows`].
struct TreeAttentionVisit<'a> {
    conv_anc: &'a CudaSlice<i32>,
    depth: &'a CudaSlice<u32>,
    attn_anc: &'a CudaSlice<i32>,
    k_stage: &'a mut CudaSlice<u8>,
    v_stage: &'a mut CudaSlice<u8>,
}

/// Owned inter-layer state storage: F32 on invariant (verify/batch) chunks for bit-exact
/// parity, BF16 on non-invariant prefill chunks to halve inter-layer state memory traffic.
enum StateSlice {
    F32(CudaSlice<f32>),
    Bf16(CudaSlice<bf16>),
}

/// Arena-backed inter-layer state storage (F32 invariant, BF16 non-invariant prefill).
enum StateArena {
    F32(ArenaSlice<f32>),
    Bf16(ArenaSlice<bf16>),
}

/// Borrowed immutable view of inter-layer state storage.
enum StateView<'a> {
    F32(CudaView<'a, f32>),
    Bf16(CudaView<'a, bf16>),
}

/// Borrowed mutable view of inter-layer state storage.
enum StateViewMut<'a> {
    F32(CudaViewMut<'a, f32>),
    Bf16(CudaViewMut<'a, bf16>),
}

impl StateSlice {
    fn rows(&self, m: usize, width: usize) -> StateView<'_> {
        match self {
            Self::F32(s) => StateView::F32(rows(s, m, width)),
            Self::Bf16(s) => StateView::Bf16(rows(s, m, width)),
        }
    }

    fn rows_mut(&mut self, m: usize, width: usize) -> StateViewMut<'_> {
        match self {
            Self::F32(s) => StateViewMut::F32(rows_mut(s, m, width)),
            Self::Bf16(s) => StateViewMut::Bf16(rows_mut(s, m, width)),
        }
    }

    fn partial_normalized(&self, m: usize, hidden: usize) -> RowsPartial<'_> {
        match self {
            Self::F32(s) => RowsPartial::Normalized(rows(s, m, hidden)),
            Self::Bf16(s) => RowsPartial::NormalizedBf16(rows(s, m, hidden)),
        }
    }

    fn blocks_rows(&self, blocks: &Blocks, mh: usize) -> anyhow::Result<StateView<'_>> {
        ensure!(blocks.len > 0, "depth attention needs a block state");
        Ok(match self {
            Self::F32(s) => StateView::F32(s.slice(..blocks.len * mh)),
            Self::Bf16(s) => StateView::Bf16(s.slice(..blocks.len * mh)),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "splits blocks/normed/bank for one visit"
    )]
    fn with_visit_slices<R>(
        &mut self,
        bank: Option<&StateSlice>,
        max_blocks: usize,
        bank_capacity: usize,
        bank_rows: usize,
        active_len: usize,
        block_start: bool,
        messages: bool,
        mh: usize,
        f: impl FnOnce(StateView<'_>, Option<StateViewMut<'_>>, StateView<'_>) -> R,
    ) -> R {
        match (self, bank) {
            (Self::F32(b), bank_opt) => {
                let bank_split = if bank_opt.is_none() && messages {
                    (max_blocks - bank_capacity) * mh
                } else {
                    b.len()
                };
                let (mut active_blocks, bank_tail) = b.split_at_mut(bank_split);
                let (states, mut rest) = active_blocks.split_at_mut(active_len * mh);
                let normed = block_start.then(|| StateViewMut::F32(rest.slice_mut(..mh)));
                let bank_view = match bank_opt {
                    Some(Self::F32(bk)) => bk.slice(..bank_rows * mh),
                    None if messages => bank_tail.slice(..bank_rows * mh),
                    None => bank_tail.slice(..0),
                    Some(Self::Bf16(_)) => unreachable!("mismatched bank dtype"),
                };
                f(
                    StateView::F32(states.slice(..)),
                    normed,
                    StateView::F32(bank_view),
                )
            }
            (Self::Bf16(b), bank_opt) => {
                let bank_split = if bank_opt.is_none() && messages {
                    (max_blocks - bank_capacity) * mh
                } else {
                    b.len()
                };
                let (mut active_blocks, bank_tail) = b.split_at_mut(bank_split);
                let (states, mut rest) = active_blocks.split_at_mut(active_len * mh);
                let normed = block_start.then(|| StateViewMut::Bf16(rest.slice_mut(..mh)));
                let bank_view = match bank_opt {
                    Some(Self::Bf16(bk)) => bk.slice(..bank_rows * mh),
                    None if messages => bank_tail.slice(..bank_rows * mh),
                    None => bank_tail.slice(..0),
                    Some(Self::F32(_)) => unreachable!("mismatched bank dtype"),
                };
                f(
                    StateView::Bf16(states.slice(..)),
                    normed,
                    StateView::Bf16(bank_view),
                )
            }
        }
    }
}

impl StateArena {
    fn rows(&self, m: usize, width: usize) -> StateView<'_> {
        match self {
            Self::F32(s) => StateView::F32(rows(s, m, width)),
            Self::Bf16(s) => StateView::Bf16(rows(s, m, width)),
        }
    }

    fn rows_mut(&mut self, m: usize, width: usize) -> StateViewMut<'_> {
        match self {
            Self::F32(s) => StateViewMut::F32(rows_mut(s, m, width)),
            Self::Bf16(s) => StateViewMut::Bf16(rows_mut(s, m, width)),
        }
    }

    fn slice_mut(&mut self, len: usize) -> StateViewMut<'_> {
        match self {
            Self::F32(s) => StateViewMut::F32(s.slice_mut(..len)),
            Self::Bf16(s) => StateViewMut::Bf16(s.slice_mut(..len)),
        }
    }
}

impl StateView<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Bf16(v) => v.len(),
        }
    }

    fn slice(&self) -> StateView<'_> {
        match self {
            Self::F32(v) => StateView::F32(v.slice(..)),
            Self::Bf16(v) => StateView::Bf16(v.slice(..)),
        }
    }
}

/// Intermediates of the message gates for a chunk.
struct GateRows {
    /// Whether the products run in a fixed order for any row count (see
    /// [`PrefillScratch::new`]).
    invariant: bool,
    /// Per slot, the normalized state and message side by side, BF16 `[rows, 2 * hidden]`.
    /// Slots 0..3 live only through Phase A (attention gates) and are arena-backed; slot 3
    /// (MLP gate) is filled by `message_bank_inputs_rows` before attention and read after
    /// attention, so it stays persistent across the visit.
    inputs: [ArenaBuf<bf16>; MESSAGE_SLOTS],
    /// The down projections, BF16 `[slots, rows, rank]`.
    down: ArenaSlice<bf16>,
    /// A gate's output, F32 `[GATE_SLOTS, rows, hidden]` in invariant chunks or BF16
    /// `[rows, hidden]` in non-invariant prefill chunks.
    out: StateArena,
    /// The MXFP8 inputs of `Products::Fp8` dense products: up to three inputs of
    /// `2 * hidden` values per row in prefill, or `max(3 * hidden, q_dims)` per row in
    /// invariant chunks with at least [`BATCH_FP8_DENSE_MIN_ROWS`] rows. The attention
    /// projections (`qkv`, `W_o`) and batched LM head borrow it too.
    dense: Fp8Rows,
}

/// Intermediates of attention for a chunk, `[rows, ...]` versions of `AttentionTemps`.
struct AttentionRows {
    /// Whether the products and attention run in a fixed order for any row count (see
    /// [`PrefillScratch::new`]).
    invariant: bool,
    /// The partials of the multi-row attention, which only invariant chunks run.
    rows: Option<attention::RowsAttentionScratch>,
    k_raw: ArenaBuf<bf16>,
    v_raw: ArenaBuf<bf16>,
    k_dynamic: ArenaSlice<bf16>,
    v_dynamic: ArenaSlice<bf16>,
    q_raw: ArenaSlice<bf16>,
    r_raw: ArenaSlice<bf16>,
    gate: ArenaSlice<bf16>,
    sinks: ArenaSlice<bf16>,
    q: ArenaSlice<bf16>,
    k: ArenaSlice<bf16>,
    v: ArenaSlice<bf16>,
    r: ArenaSlice<bf16>,
    bias: ArenaSlice<bf16>,
    /// Flash prefill attention partials, only allocated for non-invariant prefill chunks.
    partials: Option<attention::PrefillScratch>,
    /// Un-gated attention output, only used by non-invariant prefill chunks.
    out: Option<ArenaSlice<bf16>>,
    gated: ArenaSlice<bf16>,
    proj: ArenaBuf<bf16>,
}

/// Reusable single-projection device staging arena for prefill (`expert_matmul`) on layers
/// whose MoE experts live in device-mapped host RAM. Stages `w13`, then reuses the same
/// arena for `w2` via async UVA DMA so tensor-core / Blackwell TMA prefill always reads
/// real device memory.
struct ExpertStage {
    off_w: usize,
    off_s: usize,
    off_hi2: usize,
    arena: DeviceArena,
}

impl ExpertStage {
    fn new(stream: &Arc<CudaStream>, max_bytes: (usize, usize, usize)) -> anyhow::Result<Self> {
        let (max_w, max_s, max_hi2) = max_bytes;
        let mut cursor = ArenaCursor::at(0);
        let off_w = cursor.alloc::<u8>(max_w);
        let off_s = cursor.alloc::<u8>(max_s);
        let off_hi2 = if max_hi2 > 0 {
            cursor.alloc::<u8>(max_hi2)
        } else {
            0
        };
        let arena = DeviceArena::new(stream, cursor.end())?;
        Ok(Self {
            off_w,
            off_s,
            off_hi2,
            arena,
        })
    }

    fn stage_split<'a>(
        &self,
        stream: &Arc<CudaStream>,
        src: experts::SplitExpertWeights<'a>,
    ) -> anyhow::Result<StagedExpert<'a>> {
        let total_w = src.dev_weight.map_or(0, CudaSlice::len) + src.host_weight.len();
        let total_s = src.dev_scales.map_or(0, CudaSlice::len) + src.host_scales.len();
        let mut weight = self.arena.slice::<u8>(stream, self.off_w, total_w);
        let mut scales = self.arena.slice::<u8>(stream, self.off_s, total_s);
        if let Some(dw) = src.dev_weight {
            copy_uva_async(stream, dw, &mut weight.slice_mut(..dw.len()))?;
            copy_uva_async(stream, src.host_weight, &mut weight.slice_mut(dw.len()..))?;
        } else {
            copy_uva_async(stream, src.host_weight, &mut weight)?;
        }
        if let Some(ds) = src.dev_scales {
            copy_uva_async(stream, ds, &mut scales.slice_mut(..ds.len()))?;
            copy_uva_async(stream, src.host_scales, &mut scales.slice_mut(ds.len()..))?;
        } else {
            copy_uva_async(stream, src.host_scales, &mut scales)?;
        }
        let (hi2, format) = match src.format {
            experts::SplitExpertFormat::Nvfp4 {
                global_scale,
                scale_base,
            } => (
                None,
                experts::ExpertFormat::Nvfp4 {
                    global_scale,
                    scale_base,
                },
            ),
            experts::SplitExpertFormat::Mxfp8 => (None, experts::ExpertFormat::Mxfp8),
            experts::SplitExpertFormat::Mxfp6 => {
                let hh = src.host_hi2.context("missing host_hi2 for MXFP6 staging")?;
                let total_h = src.dev_hi2.map_or(0, CudaSlice::len) + hh.len();
                let mut dst = self.arena.slice::<u8>(stream, self.off_hi2, total_h);
                if let Some(dh) = src.dev_hi2 {
                    copy_uva_async(stream, dh, &mut dst.slice_mut(..dh.len()))?;
                    copy_uva_async(stream, hh, &mut dst.slice_mut(dh.len()..))?;
                } else {
                    copy_uva_async(stream, hh, &mut dst)?;
                }
                (Some(dst), experts::ExpertFormat::Mxfp6 { hi2: hh })
            }
        };
        Ok(StagedExpert {
            weight,
            scales,
            hi2,
            format,
            n: src.n,
            k: src.k,
        })
    }
}

struct StagedExpert<'a> {
    weight: ArenaSlice<u8>,
    scales: ArenaSlice<u8>,
    hi2: Option<ArenaSlice<u8>>,
    format: experts::ExpertFormat<'a>,
    n: usize,
    k: usize,
}

impl StagedExpert<'_> {
    fn weights(&self) -> experts::ExpertWeights<'_> {
        let format = match (self.format, self.hi2.as_ref()) {
            (experts::ExpertFormat::Mxfp6 { .. }, Some(hi2)) => {
                experts::ExpertFormat::Mxfp6 { hi2 }
            }
            (other, _) => other,
        };
        experts::ExpertWeights {
            format,
            weight: &self.weight,
            scales: &self.scales,
            n: self.n,
            k: self.k,
        }
    }
}

/// Intermediates of the MoE block for a chunk.
struct MoeRows {
    /// Whether the router and experts run the multi-row step kernels, whose rows are the
    /// same bit for bit for any row count (see [`PrefillScratch::new`]).
    invariant: bool,
    /// The counters of the multi-row expert kernel, left zero by each call.
    expert_sync: CudaSlice<u32>,
    logits: ArenaSlice<f32>,
    /// Prefill router scratch, only allocated for non-invariant chunks.
    router: Option<RouterRowsScratch>,
    indices: ArenaSlice<i32>,
    weights: ArenaSlice<f32>,
    /// BF16 / invariant `w13` SwiGLU output (`[rows, top_k, width]`).
    act: ArenaSlice<bf16>,
    /// BF16 / invariant `w2` output (`[rows, top_k, hidden]`), non-overlapping with `act`.
    down: ArenaSlice<bf16>,
    /// Quantized-activation (`ExpertActivations != Bf16`) `w13` output; aliases `down_quant`
    /// because `act_quant` is dead once `quantize_rows` finishes before `w2` writes `down_quant`.
    act_quant: ArenaSlice<bf16>,
    /// Quantized-activation (`ExpertActivations != Bf16`) `w2` output, disjoint from `quantized`.
    down_quant: ArenaSlice<bf16>,
    /// The combined expert outputs, the post-MLP conv's input.
    combined: ArenaSlice<bf16>,
    /// Fused `w2` weighted-combine F32 output (`[rows, hidden]`, non-invariant prefill only),
    /// aliasing `down_quant` (quantized mode) or `down` (BF16 mode) with zero extra arena bytes.
    combined_f32: Option<ArenaSlice<f32>>,
    /// Fused `w2` weighted-combine FP16 output (`[rows, hidden]`, Blackwell quantized/FP8
    /// prefill), aliasing `combined_f32` (`down_quant`) with zero extra arena bytes.
    combined_f16: Option<ArenaSlice<f16>>,
    /// Grouping of the (row, slot) pairs by expert, shared by w13 and w2 (prefill only).
    experts: Option<ExpertScratch>,
    /// The quantized `w13` inputs of `ExpertActivations::Quantized` / `Fp8` (prefill only).
    quantized_in: Option<QuantizedRows>,
    /// The quantized `w2` inputs of `ExpertActivations::Quantized` / `Fp8` (prefill only).
    quantized: Option<QuantizedRows>,
    /// Reusable device staging buffer for `expert_matmul` on host-offloaded expert layers.
    stage: Option<ExpertStage>,
}

/// Partial `(max_val, max_idx)` scratch for the fused greedy LM head (`verify_head`,
/// `batch_head`, and greedy `prefill_packed`).
pub(super) struct HeadArgmaxScratch {
    pub(super) vals: CudaSlice<f32>,
    pub(super) idxs: CudaSlice<i32>,
}

impl HeadArgmaxScratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        rows: usize,
        vocab: usize,
        fp8_wide: bool,
    ) -> anyhow::Result<Self> {
        let single_tiles = vocab.div_ceil(16);
        let pair_tiles = single_tiles.div_ceil(2);
        let wide_tiles = if fp8_wide {
            vocab.div_ceil(linear_fp8::GEMM_TILE)
        } else {
            pair_tiles
        };
        // m <= 16 uses single_tiles (kT = 1); 17..=32 uses pair_tiles (kT = 2);
        // m > 32 uses wide_tiles (128-wide FP8 GEMM on Blackwell, or pair_tiles fallback).
        let cap = (rows.min(16) * single_tiles)
            .max(rows.min(32) * pair_tiles)
            .max(rows * wide_tiles);
        Ok(Self {
            vals: zeros(stream, cap.max(1))?,
            idxs: zeros(stream, cap.max(1))?,
        })
    }
}

/// Every intermediate of a chunk of up to `rows` rows. Names follow [`Scratch`].
pub(super) struct PrefillScratch {
    pub(super) rows: usize,
    /// Whether the arena was sized for quantized/FP8 expert activations (omitting BF16
    /// non-overlapping `act` + `down` headroom).
    quantized_experts: bool,
    /// Whether a chunk records its feature taps into `taps`.
    pub(super) record_taps: bool,
    /// Which feature taps `taps` holds.
    pub(super) tap_layout: TapLayout,
    /// The feature taps of every row, BF16 `[rows, taps, hidden]`: the partial block
    /// entering each visit of the layout, then the final normed hidden state if it asks.
    pub(super) taps: Option<CudaSlice<bf16>>,
    /// The verify pass's own state, in the verify scratch only.
    pub(super) verify: Option<VerifyBuffers>,
    /// A batched step's own state, in the batch scratch only: each row is then the next
    /// token of its own sequence (see `model/batch.rs`).
    pub(super) batch: Option<BatchBuffers>,
    /// With sampling on ([`Model::enable_sampling`]), the settings of each row, by which
    /// the verify and batch heads pick tokens instead of taking the argmax.
    pub(super) sample: Option<SampleBuffers>,
    pub(super) tokens: CudaSlice<i32>,
    /// The position of the chunk's first row.
    pub(super) start: CudaSlice<u32>,
    /// Device metadata tables for [`Model::prefill_packed`], allocated lazily on first use.
    packed: Option<PackedBuffers>,
    /// Starting positions of piggybacked prefill slices in [`Model::step_hybrid`] /
    /// [`Model::verify_hybrid`], `[BATCH_ROWS]`.
    packed_starts: CudaSlice<u32>,
    /// First-token argmax/sample outputs of [`Model::prefill_packed`], `[BATCH_ROWS]`.
    packed_argmax: CudaSlice<i32>,
    embedded: ArenaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    prelude_hidden: CudaSlice<bf16>,
    blocks: StateSlice,
    max_blocks: usize,
    /// Number of block states the message bank can hold (`core_blocks - 1`).
    bank_capacity: usize,
    /// Separate message-bank buffer only when `bank_capacity > coda_blocks`; otherwise `None`
    /// and the bank aliases the unused tail `blocks[(max_blocks - bank_capacity)..]` during core
    /// passes (dead during coda, where `blocks` uses those tail slots).
    bank: Option<StateSlice>,
    bank_normed: StateSlice,
    /// Block states in the bank, the candidates of the messages besides `bank_normed`.
    bank_rows: usize,
    /// The weights of the messages over their candidates, F32 `[rows, 4, bank_rows + 1]`;
    /// the message gates rebuild the messages from them. Invariant chunks hold every looped
    /// layer's, one after another (see `message_x`).
    message_probs: CudaSlice<f32>,
    /// In invariant chunks, every looped layer's normalized messages, BF16
    /// `[4 slots, looped layers, rows, hidden]`: one launch per pass computes them all
    /// instead of one per visit. Other chunks put them into the gate inputs' second halves.
    message_x: Option<CudaSlice<bf16>>,
    /// In non-invariant Blackwell prefill, every looped layer's precomputed message-half
    /// down projection `W_down[:, hidden..] @ x_m`, BF16 `[looped, 4, rows, rank]`: computed
    /// once per pass while the message bank stays L2-resident, then added to the state-half
    /// down projection `W_down[:, ..hidden] @ x_h` inside `message_gate_out_rows*`.
    gate_down_msg: Option<CudaSlice<bf16>>,
    /// Arena-aliased scratch for linearized message-bank precompute (aliases `attention_inputs`,
    /// 0 extra VRAM): per-row candidate Gram matrix (`[rows, 16]` F32), RMS-normalized linear
    /// weights (`[looped * 4, rows, 4]` F32), and per-candidate down projections (`[4, 8, rows, rank]` BF16).
    bank_gram: Option<ArenaSlice<f32>>,
    bank_norm_probs: Option<ArenaSlice<f32>>,
    bank_cand_down: Option<ArenaSlice<bf16>>,
    /// `[rows, 1 or 3, hidden]` (F32 invariant, BF16 non-invariant prefill).
    attention_inputs: StateArena,
    gate: GateRows,
    qkv_in: [ArenaSlice<bf16>; 3],
    attention: AttentionRows,
    residual: ArenaSlice<f32>,
    mlp_input: StateArena,
    mlp_x: ArenaSlice<bf16>,
    moe: MoeRows,
    pub(super) final_hidden: ArenaSlice<bf16>,
    /// BF16 LM-head logits (`[rows, vocab_size]`): allocated for prefill chunks and for
    /// sampled invariant chunks; omitted on greedy invariant chunks (which use
    /// `head_partials` directly).
    pub(super) head_logits: Option<ArenaBuf<bf16>>,
    /// F32 softcapped logits (`[HEAD_ROWS, unpadded_vocab]`): allocated for prefill
    /// `PrefillLogits::All`/`Every` only; never allocated on invariant verify/batch chunks.
    head_capped: Option<ArenaBuf<f32>>,
    /// Tile-argmax partial buffers for the fused greedy LM head.
    pub(super) head_partials: Option<HeadArgmaxScratch>,
    /// MXFP8 quantized `final_hidden` scratch for native FP8 LM head (`m > 32`).
    pub(super) head_fp8: Option<Fp8Rows>,
    /// NVFP4 quantized `final_hidden` scratch for native Blackwell NVFP4 LM head (`m > 32`).
    pub(super) head_nvfp4: Option<Nvfp4Rows>,
    /// Host copy of `head_capped` (non-invariant prefill only).
    head_host: Vec<f32>,
    /// Backing allocation for all phase-aliased `ArenaSlice` fields above. MUST remain the
    /// last field so Rust drops/leaks all derived views before freeing the backing memory.
    _arena: DeviceArena,
}

impl PrefillScratch {
    /// Buffers for chunks of up to `rows` rows. With `invariant`, each row's results depend
    /// only on its position, its token and the state before it, bit for bit: not on the
    /// chunk's start, its row count (up to 8 in a verify, 32 in a batched step) or its other
    /// rows. The dense products then run
    /// the multi-row kernels of `ops::linear_rows` (on the FP8 copies when the model has
    /// them), the router and experts those of `Routing::moe_router_step_rows` and
    /// `ops::experts_rows`, and attention those of `Attention::attention_rows`. The verify
    /// pass sets it, so that each of its rows equals a verify of that row alone.
    #[expect(
        clippy::too_many_lines,
        reason = "plans phase-aliased arena layout and allocates prefill scratch buffers together"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "stream, config, sizing, and mode flags for prefill scratch allocation"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "invariant, sampler, fp8_wide, and quantized_experts configure arena layout"
    )]
    #[expect(
        clippy::similar_names,
        reason = "offset bindings mirror q/k/v/r projection tensor names"
    )]
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cfg: &TextConfig,
        max_blocks: usize,
        rows: usize,
        invariant: bool,
        sampler: bool,
        fp8_wide: bool,
        quantized_experts: bool,
    ) -> anyhow::Result<Self> {
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let q_dims = heads * cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dims = heads * cfg.d_rel;
        let bias_dims = heads * cfg.rel_extent;
        let dynamic = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let top_k = cfg.num_experts_per_tok;
        let width = cfg.intermediate_size;
        let rank = cfg.loop_config.gate_rank;
        let looped = cfg.loop_config.core_end - cfg.loop_config.core_start;
        let starts = |r: std::ops::Range<usize>| {
            r.filter(|l| l.is_multiple_of(cfg.n_layers_per_attn_res_block))
                .count()
        };
        let core_blocks = starts(cfg.loop_config.core_start..cfg.loop_config.core_end);
        let coda_blocks = starts(cfg.loop_config.core_end..cfg.num_hidden_layers);
        let bank_capacity = core_blocks.saturating_sub(1);
        let separate_bank = bank_capacity > coda_blocks;

        // Plan the two-region phase-aliased transient arena.
        // Region A holds buffers live across a sub-phase boundary:
        //   - Phase A -> B1: qkv_in[0..3]
        //   - Phase B2:      q, k, v
        //   - Phase C:       residual, mlp_x
        //   - Phase D:       final_hidden, head_logits
        let mut a_qkv_in = ArenaCursor::at(0);
        let off_qkv_in = [
            a_qkv_in.alloc::<bf16>(rows * hidden),
            a_qkv_in.alloc::<bf16>(rows * hidden),
            a_qkv_in.alloc::<bf16>(rows * hidden),
        ];
        let mut a_qkv = ArenaCursor::at(0);
        let off_q = a_qkv.alloc::<bf16>(rows * q_dims);
        let off_k = a_qkv.alloc::<bf16>(rows * kv_dims);
        let off_v = a_qkv.alloc::<bf16>(rows * kv_dims);
        let mut a_mlp = ArenaCursor::at(0);
        let off_residual = a_mlp.alloc::<f32>(rows * hidden);
        let off_mlp_x = a_mlp.alloc::<bf16>(rows * hidden);
        let mut a_head = ArenaCursor::at(0);
        let off_final_hidden = a_head.alloc::<bf16>(rows * hidden);
        let head_logits_len = if invariant {
            if sampler { rows * cfg.vocab_size } else { 0 }
        } else {
            HEAD_ROWS * cfg.vocab_size
        };
        let off_head_logits = (head_logits_len > 0).then(|| a_head.alloc::<bf16>(head_logits_len));
        let region_b_base = a_qkv_in
            .end()
            .max(a_qkv.end())
            .max(a_mlp.end())
            .max(a_head.end());

        // Region B holds strictly disjoint per-phase buffers.
        let mut b_embed = ArenaCursor::at(region_b_base);
        let off_embedded = b_embed.alloc::<bf16>(rows * hidden);

        let sm_blocks = if invariant {
            0
        } else {
            attention::PrefillScratch::sm_count(stream)?
        };
        let pairs = rows * top_k;
        let q_vals = pairs * width.max(hidden / top_k);
        let q_in_vals = rows * hidden;
        let prefill_dense_vals = rows * (MESSAGE_SLOTS * hidden).max(q_dims);
        let prefill_bias_rows = rows.min(STEP_ROWS);

        let (
            off_dense,
            off_proj,
            off_gate_down,
            gate_down_len,
            off_gate_out,
            gate_out_slots,
            off_attention_inputs,
            off_gate_in0,
            off_gate_in1,
            off_gate_in2,
            off_gate_in3,
            off_mlp_input,
            off_gate,
            off_sinks,
            off_r,
            off_bias,
            bias_rows,
            off_q_raw,
            off_r_raw,
            off_k_raw,
            off_v_raw,
            off_k_dynamic,
            off_v_dynamic,
            off_attn_partials,
            off_attn_out,
            off_attn_gated,
            off_logits,
            off_indices,
            off_weights,
            off_act,
            off_down,
            off_act_quant,
            off_down_quant,
            off_combined,
            off_combined_f32,
            off_router,
            off_quantized,
            off_quantized_in,
            off_head_capped,
            off_bank_linear,
            arena_bytes,
        ) = if invariant {
            let mut b_gate_shared = ArenaCursor::at(region_b_base);
            let off_gate_out = b_gate_shared.alloc::<f32>(GATE_SLOTS * rows * hidden);
            let off_gate_down = b_gate_shared.alloc::<bf16>(MESSAGE_SLOTS * rows * rank);
            let mut b_gate_a = ArenaCursor::at(b_gate_shared.end());
            let off_attention_inputs = b_gate_a.alloc::<f32>(rows * 3 * hidden);
            let off_gate_in0 = b_gate_a.alloc::<bf16>(rows * 2 * hidden);
            let off_gate_in1 = b_gate_a.alloc::<bf16>(rows * 2 * hidden);
            let off_gate_in2 = b_gate_a.alloc::<bf16>(rows * 2 * hidden);
            let mut b_gate_c1 = ArenaCursor::at(b_gate_shared.end());
            let off_mlp_input = b_gate_c1.alloc::<f32>(rows * hidden);

            let mut b_attn = ArenaCursor::at(region_b_base);
            let off_gate = b_attn.alloc::<bf16>(rows * q_dims);
            let off_sinks = b_attn.alloc::<bf16>(rows * heads);
            let off_r = b_attn.alloc::<bf16>(rows * rel_dims);
            let off_bias = b_attn.alloc::<bf16>(rows * bias_dims);
            let b_attn_post_bias = b_attn.end();
            let mut b_attn_raw = ArenaCursor::at(b_attn_post_bias);
            let off_q_raw = b_attn_raw.alloc::<bf16>(rows * q_dims);
            let off_r_raw = b_attn_raw.alloc::<bf16>(rows * rel_dims);
            let off_k_dynamic = b_attn_raw.alloc::<bf16>(rows * dynamic);
            let off_v_dynamic = b_attn_raw.alloc::<bf16>(rows * dynamic);
            let mut b_attn_out = ArenaCursor::at(b_attn_post_bias);
            let off_attn_gated = b_attn_out.alloc::<bf16>(rows * q_dims);
            let b_attn_end = b_attn_raw.end().max(b_attn_out.end());

            let mut b_moe = ArenaCursor::at(region_b_base);
            let off_logits = b_moe.alloc::<f32>(rows * cfg.n_routed_experts);
            let off_indices = b_moe.alloc::<i32>(rows * top_k);
            let off_weights = b_moe.alloc::<f32>(rows * top_k);
            let b_moe_post_hdr = b_moe.end();
            let mut b_router = ArenaCursor::at(b_moe_post_hdr);
            let off_router = b_router.alloc::<f32>(
                crate::ops::routing::ROUTER_SPLITS * rows * crate::ops::routing::EXPERTS,
            );
            let off_act = b_moe.alloc::<bf16>(rows * top_k * width);
            let off_down = b_moe.alloc::<bf16>(rows * top_k * hidden);
            let off_combined = b_moe.alloc::<bf16>(rows * hidden);
            let b_moe_end = b_moe.end().max(b_router.end());

            let arena_bytes = b_embed
                .end()
                .max(b_gate_a.end())
                .max(b_gate_c1.end())
                .max(b_attn_end)
                .max(b_moe_end);
            (
                None,
                None,
                off_gate_down,
                MESSAGE_SLOTS * rows * rank,
                off_gate_out,
                GATE_SLOTS,
                off_attention_inputs,
                off_gate_in0,
                off_gate_in1,
                off_gate_in2,
                None,
                off_mlp_input,
                off_gate,
                off_sinks,
                off_r,
                off_bias,
                rows,
                off_q_raw,
                off_r_raw,
                None,
                None,
                off_k_dynamic,
                off_v_dynamic,
                None,
                None,
                off_attn_gated,
                off_logits,
                off_indices,
                off_weights,
                off_act,
                off_down,
                off_act,
                off_down,
                off_combined,
                Some(off_router),
                None,
                None,
                None,
                None,
                None,
                arena_bytes,
            )
        } else {
            // Non-invariant prefill: `gate.dense` sits at the start of Region B for Phases A/B/C1
            // (dead in Phase C2 MoE). Phase A (`b_gdown`, `attention_inputs`, 1 reused `gate.inputs`
            // slot) aliases `proj` (dead in Phase A); `proj` lives at `b_dense.end()` during Phase B
            // and Phase C1a (shifted before Phase C1b writes `gate.down`). `gate.out` aliases
            // `gate.inputs[0]` (Phase A) / `gate.inputs[3]` (Phase C1).
            let mut b_dense = ArenaCursor::at(region_b_base);
            let off_dense_vals = b_dense.alloc::<u8>(prefill_dense_vals);
            let off_dense_scales = b_dense.alloc::<u8>((prefill_dense_vals / 32).max(1));
            let mut b_gdown = ArenaCursor::at(b_dense.end());
            let off_gate_down = b_gdown.alloc::<bf16>(GATE_SLOTS * rows * rank);
            let mut b_proj = ArenaCursor::at(b_dense.end());
            let off_proj = b_proj.alloc::<bf16>(rows * hidden);

            let mut b_gate_a = ArenaCursor::at(b_gdown.end());
            let off_attention_inputs = b_gate_a.alloc::<bf16>(rows * 3 * hidden);
            let mut b_bank_pre = ArenaCursor::at(off_attention_inputs);
            let off_bank_gram = b_bank_pre.alloc::<f32>(rows * 16);
            let off_bank_norm_probs =
                b_bank_pre.alloc::<f32>(looped * MESSAGE_SLOTS * rows * MESSAGE_SLOTS);
            let off_bank_cand_down = b_bank_pre.alloc::<bf16>(MESSAGE_SLOTS * 8 * rows * rank);
            let off_bank_linear = Some((off_bank_gram, off_bank_norm_probs, off_bank_cand_down));
            let gate_in_base = b_gate_a.end().max(b_bank_pre.end());
            let mut b_gate_a_tail = ArenaCursor::at(gate_in_base);
            let off_gate_in0 = b_gate_a_tail.alloc::<bf16>(rows * 2 * hidden);
            let off_gate_in1 = off_gate_in0;
            let off_gate_in2 = off_gate_in0;
            // `gate.out` (1 BF16 slot = rows * hidden * 2 <= rows * 2 * hidden * 2) aliases
            // `gate.inputs[0]` in Phase A and `gate.inputs[3]` in Phase C1.
            let mut b_gate_c1 = ArenaCursor::at(b_proj.end());
            let off_mlp_input = b_gate_c1.alloc::<bf16>(rows * hidden);
            // `b_proj + mlp_input` (4 * hidden B/row) < `b_gdown + attention_inputs` (6 * hidden + 6 * rank B/row),
            // so `off_gate_in3 == off_gate_out == off_gate_in0` never overlaps `proj` or `mlp_input`.
            debug_assert!(b_gate_c1.end() <= off_gate_in0);
            let off_gate_in3 = off_gate_in0;
            let off_gate_out = off_gate_in0;
            let mut b_gate_c1_end_cur = ArenaCursor::at(off_gate_in3);
            let _ = b_gate_c1_end_cur.alloc::<bf16>(rows * 2 * hidden);
            let b_gate_c1_end = b_gate_c1_end_cur.end();

            let mut b_attn = ArenaCursor::at(b_proj.end());
            let off_gate = b_attn.alloc::<bf16>(rows * q_dims);
            let off_sinks = b_attn.alloc::<bf16>(rows * heads);
            let off_r = b_attn.alloc::<bf16>(rows * rel_dims);
            let off_bias = b_attn.alloc::<bf16>(prefill_bias_rows * bias_dims);
            let b_attn_sub = b_attn.end();
            let mut b_attn_raw = ArenaCursor::at(b_attn_sub);
            let off_q_raw = b_attn_raw.alloc::<bf16>(rows * q_dims);
            let off_r_raw = b_attn_raw.alloc::<bf16>(rows * rel_dims);
            let off_k_raw = b_attn_raw.alloc::<bf16>(rows * kv_dims);
            let off_v_raw = b_attn_raw.alloc::<bf16>(rows * kv_dims);
            let off_k_dynamic = b_attn_raw.alloc::<bf16>(rows * dynamic);
            let off_v_dynamic = b_attn_raw.alloc::<bf16>(rows * dynamic);
            let mut b_attn_exec = ArenaCursor::at(b_attn_sub);
            let off_attn_partials =
                b_attn_exec.alloc::<f32>(2 * sm_blocks * attention::PREFILL_SLOT);
            let off_attn_out = b_attn_exec.alloc::<bf16>(rows * q_dims);
            let off_attn_gated = b_attn_exec.alloc::<bf16>(rows * q_dims);
            let b_attn_end = b_attn_raw.end().max(b_attn_exec.end());

            // Phase C2 (MoE): dual non-overlapping views inside one unified region:
            //   - BF16 mode (`!quantized_experts`): `act` then `down`; `combined` aliases `act`.
            //   - Quantized/FP8 mode (`act_quant` and `quantized_in` are dead before `w2` writes
            //     `down_quant`): `quantized` then `max(router, act_quant + quantized_in, down_quant)`.
            //   - `quantized_in` sits after `max(b_act_q, b_gate_c1_end)` so Blackwell fused
            //     Phase C1 norm-quant can write `quantized_in` without touching Phase C1 or `act_quant`.
            let mut b_moe_hdr = ArenaCursor::at(region_b_base);
            let off_logits = b_moe_hdr.alloc::<f32>(rows * cfg.n_routed_experts);
            let off_indices = b_moe_hdr.alloc::<i32>(rows * top_k);
            let off_weights = b_moe_hdr.alloc::<f32>(rows * top_k);

            let mut b_combined = ArenaCursor::at(b_moe_hdr.end());
            let off_combined = b_combined.alloc::<bf16>(rows * hidden);

            let mut b_moe_q = ArenaCursor::at(b_moe_hdr.end());
            let off_q_vals = b_moe_q.alloc::<u8>(q_vals);
            let off_q_scales = b_moe_q.alloc::<u8>((q_vals / 16).max(1));
            let off_q_outer = b_moe_q.alloc::<f32>(pairs);
            let b_moe_q_body_base = b_moe_q.end();
            let mut b_router = ArenaCursor::at(b_moe_q_body_base);
            let off_router = b_router.alloc::<f32>(
                crate::ops::routing::ROUTER_SPLITS * rows * crate::ops::routing::EXPERTS,
            );
            let mut b_act_q = ArenaCursor::at(b_moe_q_body_base);
            let off_act_quant = b_act_q.alloc::<bf16>(rows * top_k * width);
            let mut b_down_q = ArenaCursor::at(b_moe_q_body_base);
            let off_down_quant = b_down_q.alloc::<bf16>(rows * top_k * hidden);
            let mut b_q_in = ArenaCursor::at(b_act_q.end().max(b_gate_c1_end));
            let off_qin_vals = b_q_in.alloc::<u8>(q_in_vals);
            let off_qin_scales = b_q_in.alloc::<u8>((q_in_vals / 16).max(1));
            let off_qin_outer = b_q_in.alloc::<f32>(rows);
            let b_moe_q_end = b_router.end().max(b_down_q.end()).max(b_q_in.end());

            let (off_act, off_down, off_combined_f32, b_moe_end) = if quantized_experts {
                (
                    off_act_quant,
                    off_down_quant,
                    Some(off_down_quant),
                    b_moe_q_end,
                )
            } else {
                let mut b_moe_bf16 = ArenaCursor::at(b_moe_hdr.end());
                let off_act = b_moe_bf16.alloc::<bf16>(rows * top_k * width);
                let off_down = b_moe_bf16.alloc::<bf16>(rows * top_k * hidden);
                debug_assert!(b_combined.end() <= off_down);
                (
                    off_act,
                    off_down,
                    Some(off_down),
                    b_moe_bf16.end().max(b_moe_q_end),
                )
            };

            let mut b_head = ArenaCursor::at(region_b_base);
            let off_head_capped = b_head.alloc::<f32>(HEAD_ROWS * cfg.unpadded_vocab_size);

            let arena_bytes = b_embed
                .end()
                .max(b_gate_a_tail.end())
                .max(b_gate_c1_end)
                .max(b_attn_end)
                .max(b_moe_end)
                .max(b_head.end());
            (
                Some((off_dense_vals, off_dense_scales)),
                Some(off_proj),
                off_gate_down,
                GATE_SLOTS * rows * rank,
                off_gate_out,
                1,
                off_attention_inputs,
                off_gate_in0,
                off_gate_in1,
                off_gate_in2,
                Some(off_gate_in3),
                off_mlp_input,
                off_gate,
                off_sinks,
                off_r,
                off_bias,
                prefill_bias_rows,
                off_q_raw,
                off_r_raw,
                Some(off_k_raw),
                Some(off_v_raw),
                off_k_dynamic,
                off_v_dynamic,
                Some(off_attn_partials),
                Some(off_attn_out),
                off_attn_gated,
                off_logits,
                off_indices,
                off_weights,
                off_act,
                off_down,
                off_act_quant,
                off_down_quant,
                off_combined,
                off_combined_f32,
                Some(off_router),
                Some((off_q_vals, off_q_scales, off_q_outer)),
                Some((off_qin_vals, off_qin_scales, off_qin_outer)),
                Some(off_head_capped),
                off_bank_linear,
                arena_bytes,
            )
        };
        let arena = DeviceArena::new(stream, arena_bytes)?;

        let gate_dense = if let Some((off_v, off_s)) = off_dense {
            Fp8Rows::from_arena(
                arena.slice(stream, off_v, prefill_dense_vals),
                arena.slice(stream, off_s, (prefill_dense_vals / 32).max(1)),
            )
        } else {
            let dense_len = if rows >= 64 && crate::BLOCK_SCALED_MMA {
                rows * GATE_SLOTS * 2 * hidden
            } else if rows >= 64 {
                rows * (MESSAGE_SLOTS * hidden).max(q_dims)
            } else if rows >= BATCH_FP8_DENSE_MIN_ROWS {
                rows * (3 * hidden).max(q_dims)
            } else {
                0
            };
            Fp8Rows::new(stream, dense_len)?
        };
        let head_logits =
            off_head_logits.map(|off| ArenaBuf::Arena(arena.slice(stream, off, head_logits_len)));
        let head_capped = off_head_capped.map(|off| {
            ArenaBuf::Arena(arena.slice(stream, off, HEAD_ROWS * cfg.unpadded_vocab_size))
        });
        let head_partials = if invariant {
            (!sampler)
                .then(|| HeadArgmaxScratch::new(stream, rows, cfg.unpadded_vocab_size, fp8_wide))
                .transpose()?
        } else {
            Some(HeadArgmaxScratch::new(
                stream,
                HEAD_ROWS,
                cfg.unpadded_vocab_size,
                false,
            )?)
        };
        let head_fp8 = (invariant && !sampler && rows > 32 && fp8_wide)
            .then(|| Fp8Rows::new(stream, rows * hidden))
            .transpose()?;
        let head_nvfp4 = (invariant && rows > 32)
            .then(|| Nvfp4Rows::new(stream, rows, hidden))
            .transpose()?;
        let head_host = if invariant {
            Vec::new()
        } else {
            vec![0.0; HEAD_ROWS * cfg.unpadded_vocab_size]
        };

        Ok(Self {
            rows,
            quantized_experts,
            record_taps: false,
            tap_layout: TapLayout::stock(),
            taps: None,
            verify: None,
            batch: None,
            sample: None,
            tokens: zeros(stream, rows)?,
            start: zeros(stream, 1)?,
            packed: None,
            packed_starts: zeros(stream, BATCH_ROWS)?,
            packed_argmax: zeros(stream, BATCH_ROWS)?,
            embedded: arena.slice(stream, off_embedded, rows * hidden),
            hidden: zeros(stream, rows * hidden)?,
            prelude_hidden: zeros(stream, rows * hidden)?,
            blocks: if invariant {
                StateSlice::F32(zeros(stream, rows * max_blocks * hidden)?)
            } else {
                StateSlice::Bf16(zeros(stream, rows * max_blocks * hidden)?)
            },
            max_blocks,
            bank_capacity,
            bank: separate_bank
                .then(|| {
                    Ok::<_, anyhow::Error>(if invariant {
                        StateSlice::F32(zeros(stream, rows * bank_capacity * hidden)?)
                    } else {
                        StateSlice::Bf16(zeros(stream, rows * bank_capacity * hidden)?)
                    })
                })
                .transpose()?,
            bank_normed: if invariant {
                StateSlice::F32(zeros(stream, rows * hidden)?)
            } else {
                StateSlice::Bf16(zeros(stream, rows * hidden)?)
            },
            bank_rows: 0,
            message_probs: zeros(stream, looped * rows * MESSAGE_SLOTS * FUSED_MAX_CANDIDATES)?,
            message_x: invariant
                .then(|| zeros(stream, MESSAGE_SLOTS * looped * rows * hidden))
                .transpose()?,
            gate_down_msg: (!invariant || (!crate::BLOCK_SCALED_MMA && rows >= 64))
                .then(|| zeros(stream, looped * MESSAGE_SLOTS * rows * rank))
                .transpose()?,
            bank_gram: off_bank_linear.map(|(og, _, _)| arena.slice(stream, og, rows * 16)),
            bank_norm_probs: off_bank_linear.map(|(_, onp, _)| {
                arena.slice(stream, onp, looped * MESSAGE_SLOTS * rows * MESSAGE_SLOTS)
            }),
            bank_cand_down: off_bank_linear
                .map(|(_, _, ocd)| arena.slice(stream, ocd, MESSAGE_SLOTS * 8 * rows * rank)),
            attention_inputs: if invariant {
                StateArena::F32(arena.slice(stream, off_attention_inputs, rows * 3 * hidden))
            } else {
                StateArena::Bf16(arena.slice(stream, off_attention_inputs, rows * 3 * hidden))
            },
            gate: GateRows {
                invariant,
                inputs: [
                    ArenaBuf::Arena(arena.slice(stream, off_gate_in0, rows * 2 * hidden)),
                    ArenaBuf::Arena(arena.slice(stream, off_gate_in1, rows * 2 * hidden)),
                    ArenaBuf::Arena(arena.slice(stream, off_gate_in2, rows * 2 * hidden)),
                    match off_gate_in3 {
                        Some(off) => ArenaBuf::Arena(arena.slice(stream, off, rows * 2 * hidden)),
                        None => ArenaBuf::Owned(zeros(stream, rows * 2 * hidden)?),
                    },
                ],
                down: arena.slice(stream, off_gate_down, gate_down_len),
                out: if invariant {
                    StateArena::F32(arena.slice(
                        stream,
                        off_gate_out,
                        gate_out_slots * rows * hidden,
                    ))
                } else {
                    StateArena::Bf16(arena.slice(
                        stream,
                        off_gate_out,
                        gate_out_slots * rows * hidden,
                    ))
                },
                dense: gate_dense,
            },
            qkv_in: [
                arena.slice(stream, off_qkv_in[0], rows * hidden),
                arena.slice(stream, off_qkv_in[1], rows * hidden),
                arena.slice(stream, off_qkv_in[2], rows * hidden),
            ],
            attention: AttentionRows {
                invariant,
                rows: invariant
                    .then(|| {
                        attention::RowsAttentionScratch::new(
                            stream,
                            rows.min(BATCH_VERIFY_MAX_ROWS),
                        )
                    })
                    .transpose()?,
                k_raw: match off_k_raw {
                    Some(off) => ArenaBuf::Arena(arena.slice(stream, off, rows * kv_dims)),
                    None => ArenaBuf::Owned(zeros(stream, rows * kv_dims)?),
                },
                v_raw: match off_v_raw {
                    Some(off) => ArenaBuf::Arena(arena.slice(stream, off, rows * kv_dims)),
                    None => ArenaBuf::Owned(zeros(stream, rows * kv_dims)?),
                },
                k_dynamic: arena.slice(stream, off_k_dynamic, rows * dynamic),
                v_dynamic: arena.slice(stream, off_v_dynamic, rows * dynamic),
                q_raw: arena.slice(stream, off_q_raw, rows * q_dims),
                r_raw: arena.slice(stream, off_r_raw, rows * rel_dims),
                gate: arena.slice(stream, off_gate, rows * q_dims),
                sinks: arena.slice(stream, off_sinks, rows * heads),
                q: arena.slice(stream, off_q, rows * q_dims),
                k: arena.slice(stream, off_k, rows * kv_dims),
                v: arena.slice(stream, off_v, rows * kv_dims),
                r: arena.slice(stream, off_r, rows * rel_dims),
                bias: arena.slice(stream, off_bias, bias_rows * bias_dims),
                partials: off_attn_partials
                    .map(|off| {
                        attention::PrefillScratch::from_arena(
                            stream,
                            rows,
                            sm_blocks,
                            arena.slice(stream, off, 2 * sm_blocks * attention::PREFILL_SLOT),
                        )
                    })
                    .transpose()?,
                out: off_attn_out.map(|off| arena.slice(stream, off, rows * q_dims)),
                gated: arena.slice(stream, off_attn_gated, rows * q_dims),
                proj: match off_proj {
                    Some(off) => ArenaBuf::Arena(arena.slice(stream, off, rows * hidden)),
                    None => ArenaBuf::Owned(zeros(stream, rows * hidden)?),
                },
            },
            residual: arena.slice(stream, off_residual, rows * hidden),
            mlp_input: if invariant {
                StateArena::F32(arena.slice(stream, off_mlp_input, rows * hidden))
            } else {
                StateArena::Bf16(arena.slice(stream, off_mlp_input, rows * hidden))
            },
            mlp_x: arena.slice(stream, off_mlp_x, rows * hidden),
            moe: MoeRows {
                invariant,
                expert_sync: zeros(
                    stream,
                    crate::ops::experts_rows::ExpertsRows::sync_len(rows),
                )?,
                logits: arena.slice(stream, off_logits, rows * cfg.n_routed_experts),
                router: off_router.map(|off| {
                    RouterRowsScratch::from_arena(
                        rows,
                        arena.slice(
                            stream,
                            off,
                            crate::ops::routing::ROUTER_SPLITS
                                * rows
                                * crate::ops::routing::EXPERTS,
                        ),
                    )
                }),
                indices: arena.slice(stream, off_indices, rows * top_k),
                weights: arena.slice(stream, off_weights, rows * top_k),
                act: arena.slice(stream, off_act, rows * top_k * width),
                down: arena.slice(stream, off_down, rows * top_k * hidden),
                act_quant: arena.slice(stream, off_act_quant, rows * top_k * width),
                down_quant: arena.slice(stream, off_down_quant, rows * top_k * hidden),
                combined: arena.slice(stream, off_combined, rows * hidden),
                combined_f32: off_combined_f32.map(|off| arena.slice(stream, off, rows * hidden)),
                combined_f16: off_combined_f32.map(|off| arena.slice(stream, off, rows * hidden)),
                experts: (!invariant || rows > crate::ops::routing::STEP_ROUTER_ROWS)
                    .then(|| ExpertScratch::new(stream, rows, cfg.n_routed_experts))
                    .transpose()?,
                quantized_in: off_quantized_in.map(|(ov, os, oo)| {
                    QuantizedRows::from_arena(
                        arena.slice(stream, ov, q_in_vals),
                        arena.slice(stream, os, (q_in_vals / 16).max(1)),
                        arena.slice(stream, oo, rows),
                    )
                }),
                quantized: off_quantized.map(|(ov, os, oo)| {
                    QuantizedRows::from_arena(
                        arena.slice(stream, ov, q_vals),
                        arena.slice(stream, os, (q_vals / 16).max(1)),
                        arena.slice(stream, oo, pairs),
                    )
                }),
                stage: None,
            },
            final_hidden: arena.slice(stream, off_final_hidden, rows * hidden),
            head_logits,
            head_capped,
            head_partials,
            head_fp8,
            head_nvfp4,
            head_host,
            _arena: arena,
        })
    }

    /// Allocates the reusable single-projection device staging buffer when any expert layer
    /// is offloaded to mapped host memory.
    pub(super) fn reserve_expert_stage(
        &mut self,
        stream: &Arc<CudaStream>,
        max_bytes: (usize, usize, usize),
    ) -> anyhow::Result<()> {
        if max_bytes.0 > 0 && self.moe.stage.is_none() {
            self.moe.stage = Some(ExpertStage::new(stream, max_bytes)?);
        }
        Ok(())
    }

    /// Copies the message-bank block states from `blocks[src_start..src_end]` into the bank
    /// (either `self.bank` or the unused tail of `self.blocks`).
    fn copy_bank(
        &mut self,
        stream: &Arc<CudaStream>,
        src_start: usize,
        src_end: usize,
        mh: usize,
    ) -> anyhow::Result<()> {
        let len = (src_end - src_start) * mh;
        let bank_off = (self.max_blocks - self.bank_capacity) * mh;
        match (&mut self.blocks, &mut self.bank) {
            (StateSlice::F32(blocks), Some(StateSlice::F32(bank))) => {
                stream.memcpy_dtod(
                    &blocks.slice(src_start * mh..src_end * mh),
                    &mut bank.slice_mut(..len),
                )?;
            }
            (StateSlice::Bf16(blocks), Some(StateSlice::Bf16(bank))) => {
                stream.memcpy_dtod(
                    &blocks.slice(src_start * mh..src_end * mh),
                    &mut bank.slice_mut(..len),
                )?;
            }
            (StateSlice::F32(blocks), None) => {
                ensure!(
                    src_end * mh <= bank_off,
                    "message bank tail overlaps active core blocks"
                );
                let (src, mut dst) = blocks.split_at_mut(bank_off);
                stream.memcpy_dtod(
                    &src.slice(src_start * mh..src_end * mh),
                    &mut dst.slice_mut(..len),
                )?;
            }
            (StateSlice::Bf16(blocks), None) => {
                ensure!(
                    src_end * mh <= bank_off,
                    "message bank tail overlaps active core blocks"
                );
                let (src, mut dst) = blocks.split_at_mut(bank_off);
                stream.memcpy_dtod(
                    &src.slice(src_start * mh..src_end * mh),
                    &mut dst.slice_mut(..len),
                )?;
            }
            _ => unreachable!("mismatched blocks/bank dtype"),
        }
        Ok(())
    }

    /// Ensures `head_logits` and `head_capped` are allocated for opt-in margin acceptance
    /// (`accept_margin > 0.0`). Unused on the default exact-acceptance path (0 bytes).
    pub(super) fn ensure_capped_head(
        &mut self,
        stream: &Arc<CudaStream>,
        cfg: &TextConfig,
    ) -> anyhow::Result<()> {
        if self.head_logits.is_none() {
            self.head_logits = Some(ArenaBuf::Owned(zeros(stream, self.rows * cfg.vocab_size)?));
        }
        if self.head_capped.is_none() {
            self.head_capped = Some(ArenaBuf::Owned(zeros(
                stream,
                self.rows * cfg.unpadded_vocab_size,
            )?));
        }
        Ok(())
    }
}

/// Immutable view of the `bank_rows` message-bank block states (`[bank_rows, m, hidden]`)
/// borrowed directly from `blocks` / `bank` so callers can mutably borrow sibling fields of
/// [`PrefillScratch`].
fn bank_slice<'a>(
    blocks: &'a StateSlice,
    bank: Option<&'a StateSlice>,
    max_blocks: usize,
    bank_capacity: usize,
    bank_rows: usize,
    mh: usize,
) -> StateView<'a> {
    let len = bank_rows * mh;
    let bank_off = (max_blocks - bank_capacity) * mh;
    match (blocks, bank) {
        (_, Some(StateSlice::F32(b))) => StateView::F32(b.slice(..len)),
        (_, Some(StateSlice::Bf16(b))) => StateView::Bf16(b.slice(..len)),
        (StateSlice::F32(b), None) => StateView::F32(b.slice(bank_off..bank_off + len)),
        (StateSlice::Bf16(b), None) => StateView::Bf16(b.slice(bank_off..bank_off + len)),
    }
}

/// The first `rows` rows of `width` elements.
fn rows<T>(x: &CudaSlice<T>, rows: usize, width: usize) -> CudaView<'_, T> {
    x.slice(..rows * width)
}

fn rows_mut<T>(x: &mut CudaSlice<T>, rows: usize, width: usize) -> CudaViewMut<'_, T> {
    x.slice_mut(..rows * width)
}

/// Column block `offset..offset + width` of `rows` rows that are `stride` apart: a view
/// from the first row's block to the end of the last row's.
fn strided_mut<T>(
    x: &mut CudaSlice<T>,
    rows: usize,
    stride: usize,
    offset: usize,
    width: usize,
) -> CudaViewMut<'_, T> {
    x.slice_mut(offset..offset + (rows - 1) * stride + width)
}

impl Model {
    /// Consumes prompt tokens in chunks and predicts the token after the prompt.
    ///
    /// Appends to slot 0 from its current position using the model's [`Self::sampling`]
    /// parameters. It advances [`Self::position`] by `tokens.len()` so [`Self::step`]
    /// can continue. Set `chunk` between 1 and [`MAX_PREFILL_CHUNK`].
    /// Whether any routed-expert layer splits its experts between GPU memory and host RAM.
    #[must_use]
    pub fn has_split_offloaded_experts(&self) -> bool {
        self.ctx.weights.has_split_offloaded_experts()
    }

    /// Runs a short prefill pass over `tokens` to observe empirical expert routing counts on
    /// split-offloaded layers, then rebalances hot/cold experts in place across GPU and host
    /// buffers so the most frequently selected experts reside in VRAM.
    ///
    /// Returns the total number of experts promoted from host RAM into GPU VRAM across all
    /// split layers (or `0` if no layer is split-offloaded or `tokens` is empty). Leaves the
    /// model reset to position 0.
    ///
    /// # Errors
    ///
    /// Returns an error if the calibration prefill, weight rebalance, or model reset fails.
    pub fn calibrate_offloaded_experts(
        &mut self,
        tokens: &[u32],
        chunk: usize,
    ) -> anyhow::Result<usize> {
        if !self.has_split_offloaded_experts() || tokens.is_empty() {
            return Ok(0);
        }
        self.reset()?;
        let n_layers = self.ctx.weights.layers.len();
        *self.ctx.route_counts.borrow_mut() = Some(vec![[0u32; 128]; n_layers]);
        let prefill_res = self.prefill_chunks(
            tokens,
            chunk.clamp(1, MAX_PREFILL_CHUNK),
            PrefillLogits::Last,
            None,
            None,
        );
        let counts = self.ctx.route_counts.borrow_mut().take();
        prefill_res?;
        let promoted = if let Some(counts) = counts {
            self.ctx
                .weights
                .rebalance_offloaded_experts(&self.ctx.stream, &counts)?
        } else {
            0
        };
        self.reset()?;
        Ok(promoted)
    }

    /// Prefills `tokens` in chunks of `chunk` rows and returns the greedy next token.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty prompt, an invalid chunk size, insufficient
    /// cache capacity, a failing logits callback, or a CUDA failure.
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        chunk: usize,
        logits: PrefillLogits<'_>,
    ) -> anyhow::Result<u32> {
        self.prefill_chunks(tokens, chunk, logits, None, None)
    }

    /// Prefills while passing decoder feature taps to a callback for each chunk.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prefill`], or an error from the tap callback or
    /// CUDA tap-buffer allocation.
    pub fn prefill_with_taps(
        &mut self,
        tokens: &[u32],
        chunk: usize,
        logits: PrefillLogits<'_>,
        taps: TapsCallback<'_>,
    ) -> anyhow::Result<u32> {
        self.prefill_chunks(tokens, chunk, logits, Some(taps), None)
    }

    /// [`Model::prefill_with_taps`], with taps if `taps` is `Some`, for a prompt with
    /// images: before each chunk it asks `images` for the images that overlap the chunk's
    /// positions, and writes their rows over the chunk's normed embeddings. The tokens at
    /// those positions are the images' placeholders; their own embeddings are discarded.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prefill`] or a failure while retrieving or copying
    /// image rows or recording taps.
    pub fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        chunk: usize,
        logits: PrefillLogits<'_>,
        taps: Option<TapsCallback<'_>>,
        images: ImageSource<'_>,
    ) -> anyhow::Result<u32> {
        self.prefill_chunks(tokens, chunk, logits, taps, Some(images))
    }

    /// The normed embedding rows of `tokens`, BF16 `[tokens, hidden]`: the rows prefill
    /// starts from. Image rows replace these, so a test can stand an image in for text.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty token slice, a token that cannot fit in the kernel's
    /// signed input type, or a CUDA failure.
    pub fn embedding_rows(&self, tokens: &[u32]) -> anyhow::Result<CudaSlice<bf16>> {
        ensure!(!tokens.is_empty(), "no tokens to embed");
        let ctx = &self.ctx;
        let hidden = ctx.hidden();
        let ids = tokens
            .iter()
            .map(|&t| Ok(i32::try_from(t)?))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let ids = ctx.stream.clone_htod(&ids)?;
        let mut embedded = zeros::<bf16>(&ctx.stream, tokens.len() * hidden)?;
        let mut normed = zeros::<bf16>(&ctx.stream, tokens.len() * hidden)?;
        ctx.kernels.elementwise.embedding(
            &ctx.stream,
            &ids,
            ctx.weights.embed.slice(),
            &mut embedded,
        )?;
        ctx.kernels.norm.rms_norm(
            &ctx.stream,
            &embedded,
            &ctx.weights.embed_norm,
            &mut normed,
            ctx.eps(),
        )?;
        Ok(normed)
    }

    /// Allocates the prefill buffers for chunks of `rows` rows now, unless buffers at least
    /// that large exist. Prefill otherwise allocates them on first use, sized by its first
    /// chunk; a server reserves the full chunk at startup so that its memory is known.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` is outside 1 through [`MAX_PREFILL_CHUNK`] or
    /// the buffers cannot be allocated.
    pub fn reserve_prefill(&mut self, rows: usize) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_PREFILL_CHUNK).contains(&rows),
            "rows is {rows}, expected 1 to {MAX_PREFILL_CHUNK}"
        );
        let quantized_experts = self.ctx.expert_activations != ExpertActivations::Bf16;
        if self
            .prefill
            .as_ref()
            .is_none_or(|p| p.rows < rows || p.quantized_experts != quantized_experts)
        {
            // Reuse any already-allocated offloaded-expert staging arena so growing the
            // prefill chunk (e.g. warmup prompt -> full chunk) does not drop and re-allocate
            // a 344+ MiB staging buffer in the default CUDA memory pool.
            let existing_stage = self.prefill.take().and_then(|p| p.moe.stage);
            let mut p = PrefillScratch::new(
                &self.ctx.stream,
                &self.ctx.config,
                self.max_blocks,
                rows,
                false,
                false,
                false,
                quantized_experts,
            )?;
            if let Some(stage) = existing_stage {
                p.moe.stage = Some(stage);
            } else {
                p.reserve_expert_stage(
                    &self.ctx.stream,
                    self.ctx.weights.max_offloaded_proj_bytes(),
                )?;
            }
            self.prefill = Some(p);
        }
        Ok(())
    }

    fn prefill_chunks(
        &mut self,
        tokens: &[u32],
        chunk: usize,
        mut logits: PrefillLogits<'_>,
        mut taps: Option<TapsCallback<'_>>,
        mut images: Option<ImageSource<'_>>,
    ) -> anyhow::Result<u32> {
        ensure!(!tokens.is_empty(), "nothing to prefill");
        ensure!(
            (1..=MAX_PREFILL_CHUNK).contains(&chunk),
            "chunk is {chunk}, expected 1 to {MAX_PREFILL_CHUNK}"
        );
        let last = self.position + tokens.len() - 1;
        ensure!(
            self.visits.iter().all(|v| v.kv.holds(last)),
            "the global KV caches cannot hold position {last}"
        );
        super::map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            last + 1,
            &Arc::clone(&self.ctx.stream),
        )?;
        u32::try_from(last).context("position does not fit the kernels")?;
        let chunk_rows = chunk.min(tokens.len());
        self.reserve_prefill(chunk_rows)?;
        let hidden = self.ctx.hidden();
        let p = self
            .prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        p.record_taps = taps.is_some();
        if p.record_taps && (p.taps.is_none() || p.tap_layout != self.tap_layout) {
            p.taps = None;
            p.tap_layout = self.tap_layout.clone();
            p.taps = Some(zeros(
                &self.ctx.stream,
                p.rows * p.tap_layout.len() * hidden,
            )?);
        }
        let row_len = p.tap_layout.len() * hidden;
        let pieces = tokens.chunks(chunk);
        let count = pieces.len();
        for (i, piece) in pieces.enumerate() {
            let start = self.position;
            let runs = match images.as_mut() {
                Some(images) => images(start, start + piece.len())?,
                None => Vec::new(),
            };
            for run in &runs {
                ensure!(
                    !run.rows.is_empty() && run.rows.len().is_multiple_of(hidden),
                    "image rows hold {} values, not whole rows of {hidden}",
                    run.rows.len()
                );
            }
            self.prefill_chunk(piece, &mut logits, i + 1 == count, &runs)?;
            if let Some(taps) = taps.as_mut() {
                let p = self
                    .prefill
                    .as_ref()
                    .context("the prefill buffers are missing")?;
                let buffer = p.taps.as_ref().context("the taps buffer is missing")?;
                taps(start, rows(buffer, piece.len(), row_len))?;
            }
        }
        self.next_token()
    }

    /// Enqueues one chunk, with the rows of the `images` that overlap it. Only the final
    /// chunk computes the last row's logits.
    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        logits: &mut PrefillLogits<'_>,
        final_chunk: bool,
        images: &[ImageRows],
    ) -> anyhow::Result<()> {
        let m = tokens.len();
        let start = self.position;
        let Self {
            ctx,
            passes,
            visits,
            scratch,
            max_blocks,
            prefill,
            rounded_below,
            ..
        } = self;
        let rounding = ctx.kv_rounding;
        if rounding.recent > 0 {
            // Rows that left the recent window since the last chunk take the 4-bit format.
            let mut end = start.saturating_sub(rounding.recent);
            if rounding.keys_per_channel {
                end -= end % rounding.channel_rows();
            }
            if end > *rounded_below {
                for v in visits.iter_mut().filter(|v| v.round) {
                    ctx.kernels.attention.age_rows(
                        &ctx.stream,
                        &mut v.kv,
                        *rounded_below,
                        end - *rounded_below,
                        rounding,
                    )?;
                }
                *rounded_below = end;
            }
        }
        let p = prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        let ids = tokens
            .iter()
            .map(|&t| Ok(i32::try_from(t)?))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let first = u32::try_from(start)?;
        ctx.chunk_attention = ctx.prefill_attention.products(start + m);
        ctx.stream
            .memcpy_htod(&ids, &mut rows_mut(&mut p.tokens, m, 1))?;
        ctx.stream.memcpy_htod(&[first], &mut p.start)?;
        ctx.prefill_enqueue(
            p,
            visits,
            *passes,
            *max_blocks,
            scratch,
            m,
            start,
            logits,
            final_chunk,
            images,
        )?;
        self.position += m;
        self.capped_valid = true;
        Ok(())
    }

    /// Prefills multiple independent sequence slices packed into a single pass of up to
    /// `chunk` (`<= MAX_PREFILL_CHUNK`) total rows. All row-independent heavy ops (dense
    /// projections, depth attention, message gates, MoE router + experts, and batched LM
    /// head for finishing slices) run once across all `m = sum(tokens.len())` rows while
    /// attention and short convolutions execute per slice against each slot's own KV cache
    /// and conv states.
    ///
    /// Returns one entry per slice, in input order. An entry is `None` when that
    /// slice did not request its first reply token.
    ///
    /// # Errors
    ///
    /// Returns an error for empty slices, invalid or repeated slots, a row count
    /// exceeding the chunk or cache limits, or a CUDA failure.
    pub fn prefill_packed(
        &mut self,
        slices: &[PackedPrefill<'_>],
        chunk: usize,
    ) -> anyhow::Result<Vec<Option<u32>>> {
        self.prefill_packed_with_taps(slices, chunk, None)
    }

    /// [`Self::prefill_packed`] that also records feature taps for every packed row and
    /// passes each slice's `(slot, start_position, taps)` to `taps` on the model stream.
    #[expect(
        clippy::too_many_lines,
        reason = "validates slices, enqueues packed pass, reads tokens"
    )]
    pub(crate) fn prefill_packed_with_taps(
        &mut self,
        slices: &[PackedPrefill<'_>],
        chunk: usize,
        mut taps: Option<PackedTapsCallback<'_>>,
    ) -> anyhow::Result<Vec<Option<u32>>> {
        ensure!(!slices.is_empty(), "nothing to prefill");
        ensure!(
            slices.len() <= BATCH_ROWS,
            "at most {BATCH_ROWS} slices can be packed, got {}",
            slices.len()
        );
        ensure!(
            (1..=MAX_PREFILL_CHUNK).contains(&chunk),
            "chunk is {chunk}, expected 1 to {MAX_PREFILL_CHUNK}"
        );
        ensure!(
            self.ctx.kv_rounding.recent == 0,
            "packed prefill does not support recent-window kv rounding"
        );
        let hidden = self.ctx.hidden();
        let mut total_rows = 0usize;
        let mut meta = Vec::with_capacity(slices.len());
        let mut ids = Vec::new();
        for (i, s) in slices.iter().enumerate() {
            ensure!(!s.tokens.is_empty(), "packed slice {i} is empty");
            ensure!(
                slices[..i].iter().all(|prev| prev.slot != s.slot),
                "slot {} appears twice in packed prefill",
                s.slot
            );
            let start = self.slot_position(s.slot)?;
            let last = start + s.tokens.len() - 1;
            ensure!(
                self.visits.iter().all(|v| v.kv.holds(last)),
                "slot {}: the global KV caches cannot hold position {last}",
                s.slot
            );
            self.map_slot(s.slot, last + 1)?;
            u32::try_from(last).context("position does not fit the kernels")?;
            for run in &s.images {
                ensure!(
                    !run.rows.is_empty() && run.rows.len().is_multiple_of(hidden),
                    "image rows hold {} values, not whole rows of {hidden}",
                    run.rows.len()
                );
            }
            meta.push(PackedSliceMeta {
                slot: s.slot,
                offset: total_rows,
                len: s.tokens.len(),
                start,
                images: &s.images,
                need_first_token: s.need_first_token,
                sampling: s.sampling,
            });
            total_rows += s.tokens.len();
            for &t in s.tokens {
                ids.push(i32::try_from(t)?);
            }
        }
        ensure!(
            total_rows <= chunk,
            "packed prefill has {total_rows} rows, exceeding chunk {chunk}"
        );
        self.reserve_prefill(total_rows)?;
        let p = self
            .prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        p.record_taps = taps.is_some();
        if p.record_taps && (p.taps.is_none() || p.tap_layout != self.tap_layout) {
            p.taps = None;
            p.tap_layout = self.tap_layout.clone();
            p.taps = Some(zeros(
                &self.ctx.stream,
                p.rows * p.tap_layout.len() * hidden,
            )?);
        }
        let row_len = p.tap_layout.len() * hidden;
        self.ctx
            .stream
            .memcpy_htod(&ids, &mut rows_mut(&mut p.tokens, total_rows, 1))?;
        let Self {
            ctx,
            passes,
            visits,
            slots,
            scratch,
            max_blocks,
            prefill,
            sample_one,
            sampler,
            ..
        } = self;
        let p = prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        let mut by_slice: Vec<Option<&mut [VisitState]>> =
            (0..slices.len()).map(|_| None).collect();
        if let Some(pos) = slices.iter().position(|s| s.slot == 0) {
            by_slice[pos] = Some(visits.as_mut_slice());
        }
        for (idx, slot_state) in slots.iter_mut().enumerate() {
            if let Some(pos) = slices.iter().position(|s| s.slot == idx + 1) {
                by_slice[pos] = Some(slot_state.visits.as_mut_slice());
            }
        }
        let mut slice_visits: Vec<&mut [VisitState]> = by_slice
            .into_iter()
            .map(|v| v.context("missing visit states for packed slot"))
            .collect::<anyhow::Result<_>>()?;
        let num_visits = slice_visits[0].len();
        let num_slices = meta.len();
        for (si, sv) in slice_visits.iter().enumerate() {
            ensure!(
                sv.len() == num_visits,
                "packed slice {si} has {} visits, expected {num_visits}",
                sv.len()
            );
        }
        for v in 0..num_visits {
            let proto = &slice_visits[0][v];
            for (si, sv) in slice_visits.iter().enumerate().skip(1) {
                let other = &sv[v];
                ensure!(
                    other.kv.format() == proto.kv.format()
                        && other.kv.slots() == proto.kv.slots()
                        && other.kv.window() == proto.kv.window()
                        && other.round == proto.round,
                    "packed slice {si} visit {v} cache metadata differs from slice 0"
                );
            }
        }
        if p.packed.as_ref().is_none_or(|b| b.visits < num_visits) {
            p.packed = Some(PackedBuffers::new(&ctx.stream, num_visits)?);
        }
        let mut host_tables = Vec::with_capacity(num_visits * num_slices * BATCH_STATE_WORDS);
        for v in 0..num_visits {
            for sv in &slice_visits {
                host_tables.extend_from_slice(&state_words(&ctx.stream, &sv[v]));
            }
        }
        let mut host_slices = Vec::with_capacity(num_slices * PACKED_SLICE_WORDS);
        let mut bf16_descs = Vec::new();
        let mut fp8_descs = Vec::new();
        let mut host_moe_tiles = Vec::new();
        for (si, s) in meta.iter().enumerate() {
            host_slices.extend_from_slice(&[
                u32::try_from(s.offset)?,
                u32::try_from(s.len)?,
                u32::try_from(s.start)?,
                u32::try_from(si)?,
            ]);
            let blocks_m = prefill_blocks(s.len);
            let dst = match ctx.prefill_attention.products(s.start + s.len) {
                Products::Bf16 => &mut bf16_descs,
                Products::Fp8 | Products::Fp4 => &mut fp8_descs,
            };
            for bm in 0..blocks_m {
                dst.push(u32::try_from((bm << 8) | si)?);
            }
            let tiles = s.len.div_ceil(MOE_CONV_ROWS);
            for tile in 0..tiles {
                host_moe_tiles.push(u32::try_from((tile << 8) | si)?);
            }
        }
        let bf16_blocks = bf16_descs.len();
        let fp8_blocks = fp8_descs.len();
        let mut host_attn_blocks = bf16_descs;
        host_attn_blocks.extend_from_slice(&fp8_descs);
        ensure!(
            host_attn_blocks.len() <= PREFILL_PACKED_MAX_BLOCKS,
            "packed prefill has {} attention blocks, exceeding {PREFILL_PACKED_MAX_BLOCKS}",
            host_attn_blocks.len()
        );
        ensure!(
            host_moe_tiles.len() <= MOE_PACKED_MAX_TILES,
            "packed prefill has {} MoE tiles, exceeding {MOE_PACKED_MAX_TILES}",
            host_moe_tiles.len()
        );
        let packed_buf = p
            .packed
            .as_mut()
            .context("the packed buffers are missing")?;
        ctx.stream.memcpy_htod(
            &host_tables,
            &mut packed_buf.tables.slice_mut(..host_tables.len()),
        )?;
        ctx.stream.memcpy_htod(
            &host_slices,
            &mut packed_buf.slices.slice_mut(..host_slices.len()),
        )?;
        ctx.stream.memcpy_htod(
            &host_attn_blocks,
            &mut packed_buf.attn_blocks.slice_mut(..host_attn_blocks.len()),
        )?;
        ctx.stream.memcpy_htod(
            &host_moe_tiles,
            &mut packed_buf.moe_tiles.slice_mut(..host_moe_tiles.len()),
        )?;
        let plan = PackedPlan {
            num_slices,
            bf16_blocks,
            fp8_blocks,
            moe_tiles: host_moe_tiles.len(),
        };
        ctx.prefill_packed_enqueue(
            p,
            &mut slice_visits,
            &scratch.message_queries,
            *passes,
            *max_blocks,
            &meta,
            plan,
            total_rows,
            sample_one,
            *sampler,
        )?;
        for s in slices {
            if s.slot == 0 {
                self.position += s.tokens.len();
            } else {
                self.slots[s.slot - 1].position += s.tokens.len();
            }
        }
        if let Some(taps) = taps.as_mut() {
            let p = self
                .prefill
                .as_ref()
                .context("the prefill buffers are missing")?;
            let buffer = p.taps.as_ref().context("the taps buffer is missing")?;
            for m_info in &meta {
                let view =
                    buffer.slice(m_info.offset * row_len..(m_info.offset + m_info.len) * row_len);
                taps(m_info.slot, m_info.start, view)?;
            }
        }
        let finishing: Vec<usize> = meta
            .iter()
            .enumerate()
            .filter(|(_, s)| s.need_first_token)
            .map(|(i, _)| i)
            .collect();
        let mut out = vec![None; slices.len()];
        if !finishing.is_empty() {
            let p = self
                .prefill
                .as_ref()
                .context("the prefill buffers are missing")?;
            let raw = self
                .ctx
                .stream
                .clone_dtoh(&p.packed_argmax.slice(..finishing.len()))?;
            for (idx, tok) in finishing.into_iter().zip(raw) {
                out[idx] = Some(u32::try_from(tok).context("argmax returned a negative index")?);
            }
        }
        Ok(out)
    }

    /// Updates `self.batch` or `self.batch_verify`'s per-visit state address table when
    /// `slots` changed since the last pass (or when the previous pass used bucket padding).
    fn update_batch_tables(&mut self, slots: &[usize], verify: bool) -> anyhow::Result<()> {
        let stream = Arc::clone(&self.ctx.stream);
        let (needs_update, max_seqs) = {
            let holder = if verify {
                self.batch_verify.as_ref()
            } else {
                self.batch.as_ref()
            };
            let b = holder
                .and_then(|p| p.batch.as_ref())
                .context("the batch buffers are missing")?;
            (
                b.members.as_slice() != slots || b.padded_seqs != slots.len(),
                b.max_seqs,
            )
        };
        if !needs_update {
            return Ok(());
        }
        let mut table = vec![0u64; self.visits.len() * max_seqs * BATCH_STATE_WORDS];
        for (r, &slot) in slots.iter().enumerate() {
            let visits = if slot == 0 {
                &self.visits
            } else {
                &self.slots[slot - 1].visits
            };
            for (i, v) in visits.iter().enumerate() {
                let at = (i * max_seqs + r) * BATCH_STATE_WORDS;
                table[at..at + BATCH_STATE_WORDS].copy_from_slice(&state_words(&stream, v));
            }
        }
        let holder = if verify {
            self.batch_verify.as_mut()
        } else {
            self.batch.as_mut()
        };
        let b = holder
            .and_then(|p| p.batch.as_mut())
            .context("the batch buffers are missing")?;
        stream.memcpy_htod(&table, &mut b.tables)?;
        b.members = slots.to_vec();
        b.padded_seqs = slots.len();
        Ok(())
    }

    /// Runs `decode_rows` (`1..=BATCH_ROWS` single-token decode steps) and `prefill_slices`
    /// (`1..=BATCH_ROWS` multi-token prompt chunks, all distinct slots) in ONE shared forward
    /// pass of up to `chunk` (`<= MAX_PREFILL_CHUNK`) total rows.
    ///
    /// Dense projections, depth attention, message gates, relative bias, attention gate,
    /// MoE router/experts, and final norm execute once across all `decode_rows.len() +
    /// sum(prefill_slices)` rows. The decode rows run through the single-launch batched
    /// attention and conv kernels (`attention_post_rows`, `attention_batch`,
    /// `conv_residual_batch`, `moe_conv_residual_batch`), while each prefill slice runs its
    /// causal short convs and flash prefill attention against its own slot's KV cache and
    /// conv states. Copies the decode rows' final hidden states into `self.batch` so
    /// [`Model::batch_logits`] returns their logits on demand.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible row and sampling counts, invalid or repeated
    /// slots, exhaustion of cache capacity, or a CUDA failure.
    pub fn step_hybrid(
        &mut self,
        decode_rows: &[(usize, u32)],
        decode_sampling: &[Sampling],
        prefill_slices: &[PackedPrefill<'_>],
        chunk: usize,
    ) -> anyhow::Result<HybridStepResult> {
        self.step_hybrid_with_taps(decode_rows, decode_sampling, prefill_slices, chunk, None)
    }

    /// [`Self::step_hybrid`] that also records feature taps for every row, copying the
    /// decode rows' taps into `self.batch` when [`Model::set_batch_taps`] is enabled and
    /// invoking `prefill_taps` for each prefill slice on the model stream.
    #[expect(
        clippy::too_many_lines,
        reason = "validates decode + prefill slots, enqueues hybrid pass, reads tokens"
    )]
    pub(crate) fn step_hybrid_with_taps(
        &mut self,
        decode_rows: &[(usize, u32)],
        decode_sampling: &[Sampling],
        prefill_slices: &[PackedPrefill<'_>],
        chunk: usize,
        mut prefill_taps: Option<PackedTapsCallback<'_>>,
    ) -> anyhow::Result<HybridStepResult> {
        let decode_len = decode_rows.len();
        ensure!(
            (1..=BATCH_ROWS).contains(&decode_len),
            "hybrid step takes 1 to {BATCH_ROWS} decode rows, not {decode_len}"
        );
        ensure!(
            decode_sampling.len() == decode_len,
            "one sampling per decode row"
        );
        ensure!(!prefill_slices.is_empty(), "no prefill slices to piggyback");
        ensure!(
            prefill_slices.len() <= BATCH_ROWS,
            "at most {BATCH_ROWS} prefill slices can be piggybacked, got {}",
            prefill_slices.len()
        );
        ensure!(
            (1..=MAX_PREFILL_CHUNK).contains(&chunk),
            "chunk is {chunk}, expected 1 to {MAX_PREFILL_CHUNK}"
        );
        ensure!(
            self.ctx.kv_rounding.recent == 0,
            "hybrid step does not support recent-window kv rounding"
        );
        ensure!(
            self.sampler
                || (decode_sampling.iter().all(Sampling::is_greedy)
                    && prefill_slices
                        .iter()
                        .all(|s| !s.need_first_token || s.sampling.is_greedy())),
            "sampling in a hybrid step needs enable_sampling"
        );
        let hidden = self.ctx.hidden();
        let mut decode_positions = Vec::with_capacity(decode_len);
        let mut decode_members = Vec::with_capacity(decode_len);
        let mut ids = Vec::new();
        for (i, &(slot, token)) in decode_rows.iter().enumerate() {
            ensure!(
                decode_rows[..i].iter().all(|&(s, _)| s != slot),
                "slot {slot} appears twice in hybrid decode rows"
            );
            let pos = self.slot_position(slot)?;
            ensure!(
                self.visits.iter().all(|v| v.kv.holds(pos)),
                "slot {slot}: the global KV caches are full at {pos} tokens"
            );
            self.map_slot(slot, pos + 1)?;
            decode_positions.push(u32::try_from(pos).context("position does not fit the kernels")?);
            decode_members.push(slot);
            ids.push(i32::try_from(token)?);
        }
        let mut total_rows = decode_len;
        let mut meta = Vec::with_capacity(prefill_slices.len());
        let mut starts_u32 = Vec::with_capacity(prefill_slices.len());
        for (i, s) in prefill_slices.iter().enumerate() {
            ensure!(!s.tokens.is_empty(), "piggybacked slice {i} is empty");
            ensure!(
                !decode_members.contains(&s.slot),
                "slot {} appears in both decode and prefill slices of hybrid step",
                s.slot
            );
            ensure!(
                prefill_slices[..i].iter().all(|prev| prev.slot != s.slot),
                "slot {} appears twice in piggybacked prefill slices",
                s.slot
            );
            let start = self.slot_position(s.slot)?;
            let last = start + s.tokens.len() - 1;
            ensure!(
                self.visits.iter().all(|v| v.kv.holds(last)),
                "slot {}: the global KV caches cannot hold position {last}",
                s.slot
            );
            self.map_slot(s.slot, last + 1)?;
            u32::try_from(last).context("position does not fit the kernels")?;
            for run in &s.images {
                ensure!(
                    !run.rows.is_empty() && run.rows.len().is_multiple_of(hidden),
                    "image rows hold {} values, not whole rows of {hidden}",
                    run.rows.len()
                );
            }
            starts_u32.push(u32::try_from(start)?);
            meta.push(PackedSliceMeta {
                slot: s.slot,
                offset: total_rows,
                len: s.tokens.len(),
                start,
                images: &s.images,
                need_first_token: s.need_first_token,
                sampling: s.sampling,
            });
            total_rows += s.tokens.len();
            for &t in s.tokens {
                ids.push(i32::try_from(t)?);
            }
        }
        ensure!(
            total_rows <= chunk,
            "hybrid step has {total_rows} rows, exceeding chunk {chunk}"
        );
        self.reserve_prefill(total_rows)?;
        self.ensure_batch(decode_len)?;
        self.update_batch_tables(&decode_members, false)?;
        let record_taps = prefill_taps.is_some() || self.batch_taps;
        let stream = Arc::clone(&self.ctx.stream);
        {
            let p = self
                .prefill
                .as_mut()
                .context("the prefill buffers are missing")?;
            p.record_taps = record_taps;
            if p.record_taps && (p.taps.is_none() || p.tap_layout != self.tap_layout) {
                p.taps = None;
                p.tap_layout = self.tap_layout.clone();
                p.taps = Some(zeros(&stream, p.rows * p.tap_layout.len() * hidden)?);
            }
            stream.memcpy_htod(&ids, &mut rows_mut(&mut p.tokens, total_rows, 1))?;
            stream.memcpy_htod(
                &starts_u32,
                &mut p.packed_starts.slice_mut(..prefill_slices.len()),
            )?;
        }
        {
            let batch_p = self
                .batch
                .as_mut()
                .context("the batch buffers are missing")?;
            let b = batch_p
                .batch
                .as_mut()
                .context("the batch buffers are missing")?;
            stream.memcpy_htod(&decode_positions, &mut b.positions.slice_mut(..decode_len))?;
            if let Some(sample) = batch_p.sample.as_mut() {
                let settings: Vec<(Sampling, usize)> = decode_sampling
                    .iter()
                    .zip(&decode_positions)
                    .map(|(&s, &pos)| (s, pos as usize + 1))
                    .collect();
                sample.upload(&stream, &settings)?;
            }
        }
        let Self {
            ctx,
            passes,
            visits,
            slots,
            scratch,
            max_blocks,
            prefill,
            batch,
            sample_one,
            sampler,
            batch_taps,
            ..
        } = self;
        let p = prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        let batch_p = batch.as_mut().context("the batch buffers are missing")?;
        let mut by_slice: Vec<Option<&mut [VisitState]>> =
            (0..prefill_slices.len()).map(|_| None).collect();
        if let Some(pos) = prefill_slices.iter().position(|s| s.slot == 0) {
            by_slice[pos] = Some(visits.as_mut_slice());
        }
        for (idx, slot_state) in slots.iter_mut().enumerate() {
            if let Some(pos) = prefill_slices.iter().position(|s| s.slot == idx + 1) {
                by_slice[pos] = Some(slot_state.visits.as_mut_slice());
            }
        }
        let mut slice_visits: Vec<&mut [VisitState]> = by_slice
            .into_iter()
            .map(|v| v.context("missing visit states for piggybacked slot"))
            .collect::<anyhow::Result<_>>()?;
        ctx.hybrid_enqueue(
            p,
            batch_p,
            &mut slice_visits,
            &scratch.message_queries,
            *passes,
            *max_blocks,
            decode_len,
            &meta,
            total_rows,
            sample_one,
            *sampler,
        )?;
        let row_len = p.tap_layout.len() * hidden;
        if *batch_taps && let (Some(src), Some(dst)) = (p.taps.as_ref(), batch_p.taps.as_mut()) {
            stream.memcpy_dtod(
                &src.slice(..decode_len * row_len),
                &mut dst.slice_mut(..decode_len * row_len),
            )?;
        }
        if let Some(taps) = prefill_taps.as_mut() {
            let buffer = p.taps.as_ref().context("the taps buffer is missing")?;
            for m_info in &meta {
                let view =
                    buffer.slice(m_info.offset * row_len..(m_info.offset + m_info.len) * row_len);
                taps(m_info.slot, m_info.start, view)?;
            }
        }
        for &(slot, _) in decode_rows {
            if slot == 0 {
                self.position += 1;
            } else {
                self.slots[slot - 1].position += 1;
            }
        }
        for s in prefill_slices {
            if s.slot == 0 {
                self.position += s.tokens.len();
            } else {
                self.slots[s.slot - 1].position += s.tokens.len();
            }
        }
        let b = self
            .batch
            .as_ref()
            .and_then(|p| p.batch.as_ref())
            .context("the batch buffers are missing")?;
        let raw_decode = stream.clone_dtoh(&b.argmax.slice(..decode_len))?;
        let decode_tokens: Vec<u32> = raw_decode
            .into_iter()
            .map(|t| u32::try_from(t).context("argmax returned a negative index"))
            .collect::<anyhow::Result<_>>()?;
        let finishing: Vec<usize> = meta
            .iter()
            .enumerate()
            .filter(|(_, s)| s.need_first_token)
            .map(|(i, _)| i)
            .collect();
        let mut prefill_tokens = vec![None; prefill_slices.len()];
        if !finishing.is_empty() {
            let p = self
                .prefill
                .as_ref()
                .context("the prefill buffers are missing")?;
            let raw = stream.clone_dtoh(&p.packed_argmax.slice(..finishing.len()))?;
            for (idx, tok) in finishing.into_iter().zip(raw) {
                prefill_tokens[idx] =
                    Some(u32::try_from(tok).context("argmax returned a negative index")?);
            }
        }
        Ok(HybridStepResult {
            decode_tokens,
            prefill_tokens,
        })
    }

    /// Runs a batched verify pass over `verify_slots` (`seqs * width <= BATCH_VERIFY_MAX_ROWS`)
    /// with piggybacked `prefill_slices` in one forward pass, returning the verify verdicts
    /// and finishing prefill first tokens.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible row or sampling counts, invalid or repeated
    /// slots, exhaustion of cache capacity, or a CUDA failure.
    pub fn verify_hybrid(
        &mut self,
        verify_slots: &[usize],
        verify_tokens: BatchVerifyTokens<'_>,
        accept: &[Accept],
        verify_sampling: &[Sampling],
        prefill_slices: &[PackedPrefill<'_>],
        chunk: usize,
    ) -> anyhow::Result<HybridVerifyResult> {
        let pending = self.start_verify_hybrid(
            verify_slots,
            verify_tokens,
            accept,
            verify_sampling,
            prefill_slices,
            chunk,
            None,
        )?;
        self.finish_verify_hybrid(pending)
    }

    /// Launches a hybrid batched verify + piggybacked prefill pass without synchronizing.
    /// Copies the verified rows' feature taps into `self.batch_verify` so
    /// [`Model::batch_verify_taps`], [`Model::batch_verify_results`] and
    /// [`Model::batch_verify_anchors`] can feed `Draft::batch_commit_and_draft` directly on
    /// the model stream, and invokes `prefill_taps` for each prefill slice on the stream.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "validates verify + prefill slots, uploads inputs and enqueues hybrid verify"
    )]
    pub(crate) fn start_verify_hybrid(
        &mut self,
        verify_slots: &[usize],
        verify_tokens: BatchVerifyTokens<'_>,
        accept: &[Accept],
        verify_sampling: &[Sampling],
        prefill_slices: &[PackedPrefill<'_>],
        chunk: usize,
        mut prefill_taps: Option<PackedTapsCallback<'_>>,
    ) -> anyhow::Result<PendingHybridVerify> {
        let seqs = verify_slots.len();
        ensure!(
            (1..=BATCH_ROWS).contains(&seqs),
            "hybrid verify takes 1 to {BATCH_ROWS} verify sequences, not {seqs}"
        );
        ensure!(accept.len() == seqs, "one accept mode per verify sequence");
        ensure!(
            verify_sampling.len() == seqs,
            "one sampling per verify sequence"
        );
        ensure!(!prefill_slices.is_empty(), "no prefill slices to piggyback");
        ensure!(
            prefill_slices.len() <= BATCH_ROWS,
            "at most {BATCH_ROWS} prefill slices can be piggybacked, got {}",
            prefill_slices.len()
        );
        ensure!(
            (1..=MAX_PREFILL_CHUNK).contains(&chunk),
            "chunk is {chunk}, expected 1 to {MAX_PREFILL_CHUNK}"
        );
        ensure!(
            self.ctx.kv_rounding.recent == 0,
            "hybrid verify does not support recent-window kv rounding"
        );
        ensure!(
            self.sampler
                || (verify_sampling.iter().all(Sampling::is_greedy)
                    && prefill_slices
                        .iter()
                        .all(|s| !s.need_first_token || s.sampling.is_greedy())),
            "sampling in a hybrid verify needs enable_sampling"
        );
        let width = match &verify_tokens {
            BatchVerifyTokens::Host(rows) => {
                ensure!(rows.len() == seqs, "one token slice per verify sequence");
                let w = rows[0].len();
                ensure!(
                    rows.iter().all(|r| r.len() == w),
                    "every sequence in a hybrid verify must have the same width"
                );
                w
            }
            BatchVerifyTokens::Device { tokens: d, width } => {
                ensure!(
                    d.len() == seqs * *width,
                    "device tokens has {} elements, expected {seqs} x {width}",
                    d.len()
                );
                *width
            }
        };
        ensure!(
            (1..=VERIFY_ROWS).contains(&width),
            "hybrid verify takes width 1 to {VERIFY_ROWS}, not {width}"
        );
        let verify_rows = seqs * width;
        ensure!(
            verify_rows <= BATCH_VERIFY_MAX_ROWS,
            "{seqs} sequences x {width} rows = {verify_rows} exceeds {BATCH_VERIFY_MAX_ROWS}"
        );
        let hidden = self.ctx.hidden();
        let mut verify_positions = Vec::with_capacity(seqs);
        let mut slot_starts = Vec::with_capacity(seqs);
        let mut keeps = Vec::with_capacity(seqs);
        for (i, &slot) in verify_slots.iter().enumerate() {
            ensure!(
                verify_slots[..i].iter().all(|&s| s != slot),
                "slot {slot} appears twice in hybrid verify"
            );
            let start = self.slot_position(slot)?;
            let last = start + width - 1;
            ensure!(
                self.visits.iter().all(|v| v.kv.holds(last)),
                "slot {slot}: the global KV caches cannot hold position {last}"
            );
            self.map_slot(slot, last + 1)?;
            verify_positions
                .push(u32::try_from(start).context("position does not fit the kernels")?);
            slot_starts.push((slot, start));
            let keep = match accept[i] {
                Accept::Greedy => 0,
                Accept::Rows(n) => {
                    ensure!((1..=width).contains(&n), "cannot keep {n} of {width} rows");
                    u32::try_from(n)?
                }
            };
            keeps.push(keep);
        }
        let mut total_rows = verify_rows;
        let mut meta = Vec::with_capacity(prefill_slices.len());
        let mut starts_u32 = Vec::with_capacity(prefill_slices.len());
        let mut prefill_ids = Vec::new();
        let mut prefill_slots = Vec::with_capacity(prefill_slices.len());
        for (i, s) in prefill_slices.iter().enumerate() {
            ensure!(!s.tokens.is_empty(), "piggybacked slice {i} is empty");
            ensure!(
                !verify_slots.contains(&s.slot),
                "slot {} appears in both verify and prefill slices of hybrid verify",
                s.slot
            );
            ensure!(
                prefill_slices[..i].iter().all(|prev| prev.slot != s.slot),
                "slot {} appears twice in piggybacked prefill slices",
                s.slot
            );
            let start = self.slot_position(s.slot)?;
            let last = start + s.tokens.len() - 1;
            ensure!(
                self.visits.iter().all(|v| v.kv.holds(last)),
                "slot {}: the global KV caches cannot hold position {last}",
                s.slot
            );
            self.map_slot(s.slot, last + 1)?;
            u32::try_from(last).context("position does not fit the kernels")?;
            for run in &s.images {
                ensure!(
                    !run.rows.is_empty() && run.rows.len().is_multiple_of(hidden),
                    "image rows hold {} values, not whole rows of {hidden}",
                    run.rows.len()
                );
            }
            starts_u32.push(u32::try_from(start)?);
            prefill_slots.push((s.slot, start, s.tokens.len(), s.need_first_token));
            meta.push(PackedSliceMeta {
                slot: s.slot,
                offset: total_rows,
                len: s.tokens.len(),
                start,
                images: &s.images,
                need_first_token: s.need_first_token,
                sampling: s.sampling,
            });
            total_rows += s.tokens.len();
            for &t in s.tokens {
                prefill_ids.push(i32::try_from(t)?);
            }
        }
        ensure!(
            total_rows <= chunk,
            "hybrid verify has {total_rows} rows, exceeding chunk {chunk}"
        );
        self.reserve_prefill(total_rows)?;
        self.ensure_batch_verify(seqs, verify_rows)?;
        {
            let bv = self
                .batch_verify
                .as_ref()
                .and_then(|p| p.batch.as_ref())
                .and_then(|b| b.verify.as_ref())
                .context("the batch verify state is missing")?;
            ensure!(
                !bv.pending,
                "the last batched verify's verdicts were not read"
            );
        }
        self.update_batch_tables(verify_slots, true)?;
        let stream = Arc::clone(&self.ctx.stream);
        {
            let p = self
                .prefill
                .as_mut()
                .context("the prefill buffers are missing")?;
            p.record_taps = true;
            if p.taps.is_none() || p.tap_layout != self.tap_layout {
                p.taps = None;
                p.tap_layout = self.tap_layout.clone();
                p.taps = Some(zeros(&stream, p.rows * p.tap_layout.len() * hidden)?);
            }
            match verify_tokens {
                BatchVerifyTokens::Host(rows) => {
                    let mut ids = Vec::with_capacity(total_rows);
                    for row in rows {
                        for &tok in *row {
                            ids.push(i32::try_from(tok)?);
                        }
                    }
                    ids.extend_from_slice(&prefill_ids);
                    stream.memcpy_htod(&ids, &mut rows_mut(&mut p.tokens, total_rows, 1))?;
                }
                BatchVerifyTokens::Device { tokens: d, .. } => {
                    stream.memcpy_dtod(&d, &mut p.tokens.slice_mut(..verify_rows))?;
                    stream.memcpy_htod(
                        &prefill_ids,
                        &mut p.tokens.slice_mut(verify_rows..total_rows),
                    )?;
                }
            }
            stream.memcpy_htod(
                &starts_u32,
                &mut p.packed_starts.slice_mut(..prefill_slices.len()),
            )?;
        }
        {
            let bv_p = self
                .batch_verify
                .as_mut()
                .context("the batch verify buffers are missing")?;
            let b = bv_p
                .batch
                .as_mut()
                .context("the batch verify buffers are missing")?;
            let bv = b
                .verify
                .as_mut()
                .context("the batch verify state is missing")?;
            stream.memcpy_htod(&verify_positions, &mut b.positions.slice_mut(..seqs))?;
            stream.memcpy_htod(&keeps, &mut bv.keep.slice_mut(..seqs))?;
            if let Some(sample) = bv_p.sample.as_mut() {
                let mut settings = Vec::with_capacity(verify_rows);
                for (seq, &pos) in verify_positions.iter().enumerate() {
                    for j in 0..width {
                        settings.push((verify_sampling[seq], pos as usize + j + 1));
                    }
                }
                sample.upload(&stream, &settings)?;
            }
            bv.width = width;
            bv.last_seqs = seqs;
            bv.padded_seqs = seqs;
        }
        let Self {
            ctx,
            passes,
            visits,
            slots,
            scratch,
            max_blocks,
            prefill,
            batch_verify,
            sample_one,
            sampler,
            ..
        } = self;
        let p = prefill
            .as_mut()
            .context("the prefill buffers are missing")?;
        let bv_p = batch_verify
            .as_mut()
            .context("the batch verify buffers are missing")?;
        let mut by_slice: Vec<Option<&mut [VisitState]>> =
            (0..prefill_slices.len()).map(|_| None).collect();
        if let Some(pos) = prefill_slices.iter().position(|s| s.slot == 0) {
            by_slice[pos] = Some(visits.as_mut_slice());
        }
        for (idx, slot_state) in slots.iter_mut().enumerate() {
            if let Some(pos) = prefill_slices.iter().position(|s| s.slot == idx + 1) {
                by_slice[pos] = Some(slot_state.visits.as_mut_slice());
            }
        }
        let mut slice_visits: Vec<&mut [VisitState]> = by_slice
            .into_iter()
            .map(|v| v.context("missing visit states for piggybacked slot"))
            .collect::<anyhow::Result<_>>()?;
        ctx.hybrid_enqueue(
            p,
            bv_p,
            &mut slice_visits,
            &scratch.message_queries,
            *passes,
            *max_blocks,
            verify_rows,
            &meta,
            total_rows,
            sample_one,
            *sampler,
        )?;
        let row_len = p.tap_layout.len() * hidden;
        if let (Some(src), Some(dst)) = (p.taps.as_ref(), bv_p.taps.as_mut()) {
            stream.memcpy_dtod(
                &src.slice(..verify_rows * row_len),
                &mut dst.slice_mut(..verify_rows * row_len),
            )?;
        }
        if let Some(taps) = prefill_taps.as_mut() {
            let buffer = p.taps.as_ref().context("the taps buffer is missing")?;
            for m_info in &meta {
                let view =
                    buffer.slice(m_info.offset * row_len..(m_info.offset + m_info.len) * row_len);
                taps(m_info.slot, m_info.start, view)?;
            }
        }
        bv_p.batch
            .as_mut()
            .and_then(|b| b.verify.as_mut())
            .context("the batch verify state is missing")?
            .pending = true;
        Ok(PendingHybridVerify {
            verify_slots: slot_starts,
            width,
            prefill_slots,
        })
    }

    /// Waits for `pending`, reads every verified sequence's verdict and every finishing
    /// piggybacked prefill slice's first token, and advances every slot's position.
    ///
    /// # Errors
    ///
    /// Returns an error if a slot moved after launch, the readback is invalid, or CUDA
    /// cannot read the output.
    pub fn finish_verify_hybrid(
        &mut self,
        pending: PendingHybridVerify,
    ) -> anyhow::Result<HybridVerifyResult> {
        let PendingHybridVerify {
            verify_slots,
            width,
            prefill_slots,
        } = pending;
        let seqs = verify_slots.len();
        for &(slot, start) in &verify_slots {
            ensure!(
                self.slot_position(slot)? == start,
                "slot {slot}'s position moved before finish_verify_hybrid"
            );
        }
        for &(slot, start, _, _) in &prefill_slots {
            ensure!(
                self.slot_position(slot)? == start,
                "slot {slot}'s position moved before finish_verify_hybrid"
            );
        }
        let stream = Arc::clone(&self.ctx.stream);
        let bv = self
            .batch_verify
            .as_mut()
            .and_then(|p| p.batch.as_mut())
            .and_then(|b| b.verify.as_mut())
            .context("the batch verify state is missing")?;
        ensure!(
            bv.pending && bv.last_seqs == seqs && bv.width == width,
            "the verdicts belong to another batched verify"
        );
        bv.pending = false;
        let raw = stream.clone_dtoh(&bv.results.slice(..seqs * RESULT_LEN))?;
        let ids = |r: &[i32]| -> anyhow::Result<Vec<u32>> {
            r.iter()
                .map(|&t| u32::try_from(t).context("a negative token id"))
                .collect()
        };
        let mut verdicts = Vec::with_capacity(seqs);
        for (seq, &(slot, start)) in verify_slots.iter().enumerate() {
            let result = &raw[seq * RESULT_LEN..(seq + 1) * RESULT_LEN];
            let accepted = usize::try_from(result[0])?;
            ensure!(
                accepted < width,
                "slot {slot}: accepted {accepted} of {} drafts",
                width - 1
            );
            if slot == 0 {
                self.position = start + accepted + 1;
            } else {
                self.slots[slot - 1].position = start + accepted + 1;
            }
            verdicts.push(Verdict {
                accepted,
                tokens: ids(&result[1..=width])?,
                argmax: ids(&result[1 + VERIFY_ROWS..1 + VERIFY_ROWS + width])?,
            });
        }
        let finishing: Vec<usize> = prefill_slots
            .iter()
            .enumerate()
            .filter(|(_, (_, _, _, need))| *need)
            .map(|(i, _)| i)
            .collect();
        let mut prefill_tokens = vec![None; prefill_slots.len()];
        if !finishing.is_empty() {
            let p = self
                .prefill
                .as_ref()
                .context("the prefill buffers are missing")?;
            let raw_prefill = stream.clone_dtoh(&p.packed_argmax.slice(..finishing.len()))?;
            for (idx, tok) in finishing.into_iter().zip(raw_prefill) {
                prefill_tokens[idx] =
                    Some(u32::try_from(tok).context("argmax returned a negative index")?);
            }
        }
        for &(slot, _, len, _) in &prefill_slots {
            if slot == 0 {
                self.position += len;
            } else {
                self.slots[slot - 1].position += len;
            }
        }
        Ok(HybridVerifyResult {
            verdicts,
            prefill_tokens,
        })
    }
}

/// The messages of a chunk, as their candidates and weights: `bank_rows` block states of
/// `[rows, hidden]` and the normalized bank, with the weights `[rows, 4, bank_rows + 1]`.
struct Messages<'a> {
    bank: StateView<'a>,
    normed: StateView<'a>,
    probs: CudaView<'a, f32>,
    /// Number of message slots stored per row in `probs` (4 for invariant or split-down
    /// prefill, 3 for fallback prefill attention gates, 1 for fallback prefill MLP gate).
    probs_slots: usize,
    /// When `true`, `probs` is stored slot-major (`[slot, rows, candidates]`) rather than
    /// row-major (`[rows, slot, candidates]`), as produced by 1-slot Phase A prefill.
    probs_planar: bool,
    /// In invariant chunks, the normalized message of each slot, BF16 `[rows, hidden]`;
    /// other chunks hold them in the gate inputs.
    x: Option<[CudaView<'a, bf16>; MESSAGE_SLOTS]>,
    /// Precomputed message-half down projections `[rows, rank]` per slot (`W_down_R @ x_m`)
    /// for split-down Blackwell prefill.
    down_msg: Option<[CudaView<'a, bf16>; MESSAGE_SLOTS]>,
}

impl<'a> Messages<'a> {
    /// The messages of looped layer `i` of `looped` for a chunk of `m` rows, from
    /// [`PrefillScratch`]'s bank view, `bank_normed`, `message_probs`, `message_x`, and
    /// optional `gate_down_msg`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the scratch fields they come from"
    )]
    fn new(
        bank: StateView<'a>,
        bank_rows: usize,
        normed: &'a StateSlice,
        probs: &'a CudaSlice<f32>,
        x: Option<&'a CudaSlice<bf16>>,
        down_msg: Option<&'a CudaSlice<bf16>>,
        m: usize,
        hidden: usize,
        rank: usize,
        probs_slots: usize,
        (i, looped): (usize, usize),
    ) -> Self {
        let mh = m * hidden;
        let mr = m * rank;
        let precomputed = x.is_some() || down_msg.is_some();
        let slots = if precomputed {
            MESSAGE_SLOTS
        } else {
            probs_slots
        };
        let set = m * slots * (bank_rows + 1);
        let first = if precomputed { i * set } else { 0 };
        Self {
            bank,
            normed: normed.rows(m, hidden),
            probs: probs.slice(first..first + set),
            probs_slots: slots,
            probs_planar: false,
            x: x.map(|x| {
                std::array::from_fn(|k| x.slice((k * looped + i) * mh..(k * looped + i + 1) * mh))
            }),
            down_msg: down_msg.map(|dm| {
                std::array::from_fn(|k| {
                    let at = (i * MESSAGE_SLOTS + k) * mr;
                    dm.slice(at..at + mr)
                })
            }),
        }
    }
}

/// Message-bank inputs handed to [`Ctx::attention_inputs_rows`] on looped passes.
struct AttentionMessages<'a> {
    gates: &'a [MessageGateWeights; MESSAGE_SLOTS],
    bank: StateView<'a>,
    bank_rows: usize,
    bank_normed: &'a StateSlice,
    message_probs: &'a mut CudaSlice<f32>,
    message_x: Option<&'a CudaSlice<bf16>>,
    gate_down_msg: Option<&'a CudaSlice<bf16>>,
    looped: (usize, usize),
}

/// What [`Ctx::attention_inputs_rows`] reads and writes, as `AttentionInputs` for a chunk.
struct AttentionInputsRows<'a> {
    x: CudaView<'a, bf16>,
    states: StateView<'a>,
    /// Receives the normalized visit input at a block start.
    normed: Option<StateViewMut<'a>>,
    inputs: &'a mut StateArena,
    qkv_in: &'a mut [ArenaSlice<bf16>; 3],
    gate: &'a mut GateRows,
    messages: Option<AttentionMessages<'a>>,
}

/// State (`h`) buffer handed to [`Ctx::message_gate_rows`].
enum GateState<'a> {
    /// Single-slot MLP gate (`[rows, hidden]`, read-only).
    Single(StateView<'a>),
    /// Three attention-side gates (`p.attention_inputs`, `[rows, 3, hidden]` capacity):
    /// when `shared` (sliding layer), `inputs[..m*hidden]` holds `h` and `inputs[m*hidden..3*m*hidden]`
    /// provides two output scratch slots alongside `GateRows::out`; otherwise `inputs[..3*m*hidden]`
    /// is overwritten in-place by each thread with its gate output before RMSNorm.
    Attention {
        inputs: &'a mut StateArena,
        shared: bool,
    },
}

/// Where [`Ctx::message_gate_rows`] writes each gate's normalized output.
enum GateNorms<'a> {
    /// BF16 normalized rows (invariant chunks and non-quantized prefill).
    Bf16(Vec<(&'a CudaSlice<bf16>, CudaViewMut<'a, bf16>)>),
    /// MXFP8 quantized rows written directly into `GateRows::dense` slots `0..n` (no BF16 copy).
    DenseFp8(Vec<&'a CudaSlice<bf16>>),
    /// Both BF16 and quantized rows for a single gate (e.g., MLP `p.mlp_x` + `p.moe.quantized`).
    Quant {
        weight: &'a CudaSlice<bf16>,
        normed: CudaViewMut<'a, bf16>,
        quant: QuantDest<'a>,
    },
}

impl Ctx {
    fn unweighted_rms_norm_state(
        &self,
        x: &CudaView<'_, bf16>,
        out: &mut StateViewMut<'_>,
    ) -> anyhow::Result<()> {
        match out {
            StateViewMut::F32(dst) => {
                self.kernels
                    .norm
                    .unweighted_rms_norm_bf16(&self.stream, x, dst, self.eps())
            }
            StateViewMut::Bf16(dst) => {
                self.kernels
                    .norm
                    .unweighted_rms_norm_bf16_to_bf16(&self.stream, x, dst, self.eps())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches DepthRows / DepthRowsBf16"
    )]
    fn depth_attention_state(
        &self,
        blocks: StateView<'_>,
        partial: RowsPartial<'_>,
        normed_partial: Option<StateViewMut<'_>>,
        queries: &dyn DeviceIn<f32>,
        out: Option<StateViewMut<'_>>,
        probs: Option<CudaViewMut<'_, f32>>,
        dests: [Option<NormDest<'_>>; 4],
        dst_stride: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        match blocks {
            StateView::F32(blocks) => self.kernels.routing.depth_attention_rows(
                &self.stream,
                DepthRows {
                    blocks,
                    partial,
                    normed_partial: normed_partial.map(|v| match v {
                        StateViewMut::F32(x) => x,
                        StateViewMut::Bf16(_) => unreachable!("mismatched normed_partial dtype"),
                    }),
                    queries,
                    out: out.map(|v| match v {
                        StateViewMut::F32(x) => x,
                        StateViewMut::Bf16(_) => unreachable!("mismatched out dtype"),
                    }),
                    probs,
                    dests,
                    dst_stride,
                    rows,
                },
                self.eps(),
            ),
            StateView::Bf16(blocks) => self.kernels.routing.depth_attention_rows_bf16(
                &self.stream,
                DepthRowsBf16 {
                    blocks,
                    partial,
                    normed_partial: normed_partial.map(|v| match v {
                        StateViewMut::Bf16(x) => x,
                        StateViewMut::F32(_) => unreachable!("mismatched normed_partial dtype"),
                    }),
                    queries,
                    out: out.map(|v| match v {
                        StateViewMut::Bf16(x) => x,
                        StateViewMut::F32(_) => unreachable!("mismatched out dtype"),
                    }),
                    probs,
                    dests,
                    dst_stride,
                    rows,
                },
                self.eps(),
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches DepthRowsQuant / DepthRowsQuantBf16"
    )]
    fn depth_attention_quant_state(
        &self,
        blocks: StateView<'_>,
        partial: RowsPartial<'_>,
        normed_partial: Option<StateViewMut<'_>>,
        queries: &dyn DeviceIn<f32>,
        out: Option<StateViewMut<'_>>,
        probs: Option<CudaViewMut<'_, f32>>,
        dests: [Option<QuantNormDest<'_>>; 4],
        dst_stride: usize,
        quant_col_offset: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        match blocks {
            StateView::F32(blocks) => self.kernels.routing.depth_attention_rows_quant(
                &self.stream,
                DepthRowsQuant {
                    blocks,
                    partial,
                    normed_partial: normed_partial.map(|v| match v {
                        StateViewMut::F32(x) => x,
                        StateViewMut::Bf16(_) => unreachable!("mismatched normed_partial dtype"),
                    }),
                    queries,
                    out: out.map(|v| match v {
                        StateViewMut::F32(x) => x,
                        StateViewMut::Bf16(_) => unreachable!("mismatched out dtype"),
                    }),
                    probs,
                    dests,
                    dst_stride,
                    quant_col_offset,
                    rows,
                },
                self.eps(),
            ),
            StateView::Bf16(blocks) => self.kernels.routing.depth_attention_rows_quant_bf16(
                &self.stream,
                DepthRowsQuantBf16 {
                    blocks,
                    partial,
                    normed_partial: normed_partial.map(|v| match v {
                        StateViewMut::Bf16(x) => x,
                        StateViewMut::F32(_) => unreachable!("mismatched normed_partial dtype"),
                    }),
                    queries,
                    out: out.map(|v| match v {
                        StateViewMut::Bf16(x) => x,
                        StateViewMut::F32(_) => unreachable!("mismatched out dtype"),
                    }),
                    probs,
                    dests,
                    dst_stride,
                    quant_col_offset,
                    rows,
                },
                self.eps(),
            ),
        }
    }

    /// One chunk of `m` rows through the model, as `Model::enqueue` for one row. On the
    /// final chunk, the last row's logits and greedy token go to the decode scratch's
    /// `capped` and `next`. Other chunks skip the final norm and the LM head unless
    /// `logits` asks for every row or the chunk records its taps.
    ///
    /// In the verify scratch, the chunk is a verify pass instead: it backs up the ring
    /// slots it will overwrite, records each visit's conv inputs while leaving conv states
    /// untouched, and ends with every row's logits and greedy token, the acceptance and the
    /// in-place rollback (see `src/ops/spec/spec.cu`). The decode scratch is left alone.
    ///
    /// In the batch scratch, the chunk is a batched step instead: row r is the next token of
    /// its own sequence, whose caches, conv states and position the batch's state tables
    /// give, and `visits` only gives each visit's cache sizes and formats. It ends with
    /// every row's logits and greedy token. The decode scratch is left alone.
    ///
    /// The rows of `images` that fall in the chunk replace its normed embeddings. Only a
    /// prompt's prefill has images; verify passes and batched steps pass none.
    #[expect(clippy::too_many_arguments, reason = "the parts of Model a chunk uses")]
    #[expect(
        clippy::too_many_lines,
        reason = "one chunk reads top to bottom like _run_loop"
    )]
    pub(super) fn prefill_enqueue(
        &self,
        p: &mut PrefillScratch,
        visits: &mut [VisitState],
        passes: usize,
        max_blocks: usize,
        s: &mut Scratch,
        m: usize,
        start: usize,
        logits: &mut PrefillLogits<'_>,
        final_chunk: bool,
        images: &[ImageRows],
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let (core_start, core_end) = (cfg.loop_config.core_start, cfg.loop_config.core_end);
        let hidden = self.hidden();
        let mh = m * hidden;
        // A verify pass with FP8 dense weights prefetches each visit's dense weights into L2
        // beside the main stream, as a decode step does (see `Ctx::visit`). With BF16
        // weights the prefetch made every width slower, paced or not: at 10,674 tokens and
        // 1, 4 and 8 rows, 5.61, 7.68 and 9.89 ms with it against 5.38, 7.20 and 9.29
        // without.
        let prefetch = (p.verify.is_some() || p.batch.is_some())
            && m < 64
            && self.weights.layers.first().is_some_and(|l| l.fp8.is_some());
        let plan = visit_plan(cfg, passes);
        if prefetch {
            let (layer, messages) = plan.first().context("no visits")?.0;
            self.kernels.linear.prefetch(
                &self.stream,
                &self.visit_prefetch(layer, messages, true),
                self.prefetch_pace(layer, true),
            )?;
        }
        // The sliding rings as decode prefetches them (see `Ctx::prefetch_rest`), from the
        // first row's position. A batched step's rows read rings of their own slots, which
        // `visits` does not hold, so it prefetches none.
        let position = p.start.device_ptr(&self.stream).0;
        let windows: Vec<Option<Window>> = visits
            .iter()
            .filter(|_| p.batch.is_none())
            .map(|v| {
                v.kv.ring_buffers(&self.stream)
                    .map(|(buffers, slot_bytes)| Window {
                        buffers,
                        slot_bytes,
                        position,
                    })
            })
            .collect();
        let mut plan = plan.iter().enumerate().map(|(v, &(_, upcoming))| {
            prefetch.then_some(Upcoming {
                next_window: windows.get(v + 1).copied().flatten(),
                after_window: windows.get(v + 2).copied().flatten(),
                ..upcoming
            })
        });
        let num_visits = visits.len();
        let mut visits = visits.iter_mut().enumerate();
        let mut next_visit = || {
            let visit = visits.next().context("fewer visit caches than visits")?;
            Ok::<_, anyhow::Error>((visit, plan.next().flatten()))
        };
        if let Some(v) = p.verify.as_mut()
            && !v.tree_active
        {
            self.kernels.spec.ring_backup(
                &self.stream,
                &v.rings,
                v.ring_slots,
                &p.start,
                m,
                &mut v.ring_backup,
                v.ring_row_bytes,
            )?;
        }
        if let Some(b) = p.batch.as_mut()
            && let Some(bv) = b.verify.as_mut()
        {
            let width = bv.width;
            let seqs = m / width;
            self.kernels.spec.ring_backup_batch(
                &self.stream,
                &b.tables,
                &bv.sliding_visits,
                num_visits,
                b.max_seqs,
                seqs,
                bv.ring_slots,
                &b.positions.slice(..seqs),
                width,
                &mut bv.ring_backup,
                bv.ring_row_bytes,
            )?;
        }
        self.kernels.elementwise.embedding(
            &self.stream,
            &rows(&p.tokens, m, 1),
            self.weights.embed.slice(),
            &mut rows_mut(&mut p.embedded, m, hidden),
        )?;
        self.kernels.norm.rms_norm(
            &self.stream,
            &rows(&p.embedded, m, hidden),
            &self.weights.embed_norm,
            &mut rows_mut(&mut p.hidden, m, hidden),
            self.eps(),
        )?;
        for image in images {
            let first = image.position.max(start);
            let end = (image.position + image.len(hidden)).min(start + m);
            if first < end {
                let from = (first - image.position) * hidden;
                let to = (first - start) * hidden;
                let len = (end - first) * hidden;
                self.stream.memcpy_dtod(
                    &image.rows.slice(from..from + len),
                    &mut p.hidden.slice_mut(to..to + len),
                )?;
            }
        }

        let mut blocks = Blocks {
            len: 0,
            max: max_blocks,
        };
        for layer in 0..core_start {
            self.visit_rows(p, next_visit()?, layer, &mut blocks, false, m)?;
        }
        self.stream.memcpy_dtod(
            &rows(&p.hidden, m, hidden),
            &mut rows_mut(&mut p.prelude_hidden, m, hidden),
        )?;
        let prelude_blocks = blocks.len;
        for pass in 0..passes {
            if pass > 0 {
                self.unweighted_rms_norm_state(
                    &rows(&p.hidden, m, hidden),
                    &mut p.bank_normed.rows_mut(m, hidden),
                )?;
                p.bank_rows = blocks.len.saturating_sub(prelude_blocks + 1);
                ensure!(p.bank_rows > 0, "the message bank needs a block state");
                ensure!(
                    p.bank_rows < FUSED_MAX_CANDIDATES,
                    "{} bank states; at most {} fit",
                    p.bank_rows,
                    FUSED_MAX_CANDIDATES - 1
                );
                p.copy_bank(&self.stream, prelude_blocks + 1, blocks.len, mh)?;
                self.stream.memcpy_dtod(
                    &rows(&p.prelude_hidden, m, hidden),
                    &mut rows_mut(&mut p.hidden, m, hidden),
                )?;
                blocks.len = prelude_blocks;
            }
            let use_prequant_gates = self.prequant_message_gates(p.gate.invariant, m);
            if pass > 0 && p.message_x.is_some() && !use_prequant_gates {
                // Every looped layer's messages in one launch: they attend over the bank,
                // which stays the same for the whole pass. (Invariant chunks only -> F32.)
                let looped = core_end - core_start;
                let bank_rows = p.bank_rows;
                let StateView::F32(bank_view) = bank_slice(
                    &p.blocks,
                    p.bank.as_ref(),
                    p.max_blocks,
                    p.bank_capacity,
                    bank_rows,
                    mh,
                ) else {
                    unreachable!("message_x is only allocated on invariant F32 chunks");
                };
                let x = p.message_x.as_mut().context("message_x")?;
                let (x0, mut rest) = x.split_at_mut(looped * mh);
                let (x1, mut rest) = rest.split_at_mut(looped * mh);
                let (x2, x3) = rest.split_at_mut(looped * mh);
                let dests = [x0, x1, x2, x3].map(|out| Some(NormDest { out, weight: None }));
                let probs_set = m * MESSAGE_SLOTS * (bank_rows + 1);
                self.kernels.routing.depth_attention_rows_batch(
                    &self.stream,
                    DepthRows {
                        blocks: bank_view,
                        partial: p.bank_normed.partial_normalized(m, hidden),
                        normed_partial: None,
                        queries: &s.message_queries,
                        out: None,
                        probs: Some(p.message_probs.slice_mut(..looped * probs_set)),
                        dests,
                        dst_stride: hidden,
                        rows: m,
                    },
                    RowsBatch {
                        count: looped,
                        probs_stride: probs_set,
                        dst_stride: mh,
                    },
                    self.eps(),
                )?;
            } else if pass > 0
                && p.gate_down_msg.is_some()
                && self.prequant_message_gates(p.gate.invariant, m)
            {
                self.precompute_message_bank_down_rows(p, &s.message_queries, m)?;
            }
            for (i, layer) in (core_start..core_end).enumerate() {
                if pass > 0 && p.gate_down_msg.is_none() && use_prequant_gates {
                    self.message_bank_attn_inputs_rows(p, i, m)?;
                }
                self.visit_rows(p, next_visit()?, layer, &mut blocks, pass > 0, m)?;
            }
        }
        for layer in core_end..cfg.num_hidden_layers {
            self.visit_rows(p, next_visit()?, layer, &mut blocks, false, m)?;
        }
        let verify = p.verify.is_some();
        if prefetch {
            self.kernels.linear.join_prefetch(&self.stream)?;
        }
        let skip_logits = !final_chunk && matches!(logits, PrefillLogits::Last);
        if skip_logits && !verify && !p.record_taps {
            return Ok(());
        }

        self.depth_attention_state(
            p.blocks.blocks_rows(&blocks, mh)?,
            RowsPartial::Bf16(rows(&p.hidden, m, hidden)),
            None,
            &self.weights.final_query,
            None,
            None,
            [
                Some(NormDest {
                    out: rows_mut(&mut p.final_hidden, m, hidden),
                    weight: Some(&self.weights.norm),
                }),
                None,
                None,
                None,
            ],
            hidden,
            m,
        )?;
        if p.record_taps && p.tap_layout.final_hidden {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.final_hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                count - 1,
                count,
            )?;
        }
        if verify {
            return self.verify_head(p, m);
        }
        if p.batch.is_some() {
            return self.batch_head(p, m, num_visits);
        }
        if skip_logits {
            return Ok(());
        }

        // The last row's logits and greedy token, in the decode buffers. With FP8/NVFP4
        // LM head the BF16 LM head is in host memory, so the head reads its quantized copy
        // through the verify pass's products: the token a one-row verify at that position
        // would give.
        let quantized_head =
            self.weights.lm_head_nvfp4.is_some() || self.weights.lm_head_fp8.is_some();
        self.lm_head_rows(
            p.final_hidden.slice((m - 1) * hidden..mh),
            s.logits.as_view_mut(),
            1,
            quantized_head,
            None,
            None,
        )?;
        self.kernels.elementwise.logit_softcap(
            &self.stream,
            &s.logits,
            &mut s.capped,
            cfg.final_logit_softcapping,
        )?;
        self.kernels.misc.argmax_f32(
            &self.stream,
            &s.capped,
            &mut s.next,
            cfg.unpadded_vocab_size,
        )?;

        let (every, callback) = match logits {
            PrefillLogits::Last => return Ok(()),
            PrefillLogits::All(callback) => (1, callback),
            PrefillLogits::Every(every, callback) => (*every, callback),
        };
        ensure!(every > 0, "logits every 0 rows");
        let (vocab, padded) = (cfg.unpadded_vocab_size, cfg.vocab_size);
        let step = if quantized_head {
            HEAD_ROWS.min(linear_rows::MAX_ROWS)
        } else {
            HEAD_ROWS
        };
        let head_logits = p
            .head_logits
            .as_mut()
            .context("the head_logits buffer is missing")?;
        let head_capped = p
            .head_capped
            .as_mut()
            .context("the head_capped buffer is missing")?;
        for first in (0..m).step_by(step) {
            let n = step.min(m - first);
            let wanted = (first..first + n).filter(|&i| (start + i).is_multiple_of(every));
            if wanted.clone().next().is_none() {
                continue;
            }
            self.lm_head_rows(
                p.final_hidden.slice(first * hidden..(first + n) * hidden),
                rows_mut(head_logits, n, padded),
                n,
                quantized_head,
                None,
                None,
            )?;
            self.kernels.elementwise.logit_softcap(
                &self.stream,
                &rows(head_logits, n, padded),
                &mut rows_mut(head_capped, n, vocab),
                cfg.final_logit_softcapping,
            )?;
            if every == 1 {
                let host = &mut p.head_host[..n * vocab];
                self.stream
                    .memcpy_dtoh(&rows(head_capped, n, vocab), host)?;
                for (i, row) in host.chunks_exact(vocab).enumerate() {
                    callback(start + first + i, row)?;
                }
            } else {
                for i in wanted {
                    let row = i - first;
                    let host = &mut p.head_host[..vocab];
                    self.stream
                        .memcpy_dtoh(&head_capped.slice(row * vocab..(row + 1) * vocab), host)?;
                    callback(start + i, host)?;
                }
            }
        }
        Ok(())
    }

    /// Multi-row LM head product (`out = x @ lm_head^T`) over `m` rows: dispatches to native
    /// Blackwell `LinearNvfp4::gemm` (`64 x 128` Tensor Cores) for `m > 32` with `--lm-head nvfp4`
    /// and `--prefill-dense fp8`, to `LinearRows` NVFP4 otherwise for NVFP4 LM heads, or to
    /// `Ctx::gemm_rows`.
    fn lm_head_rows(
        &self,
        x: CudaView<'_, bf16>,
        mut out: CudaViewMut<'_, bf16>,
        m: usize,
        invariant: bool,
        dense: Option<&mut Fp8Rows>,
        head_nvfp4: Option<&mut Nvfp4Rows>,
    ) -> anyhow::Result<()> {
        if let Some(nvfp4) = self.weights.lm_head_nvfp4.as_ref() {
            if m > 32
                && self.prefill_dense == Products::Fp8
                && let Some(scratch) = head_nvfp4
            {
                return self.kernels.linear_nvfp4.gemm(
                    &self.stream,
                    nvfp4,
                    &x,
                    &mut out,
                    self.config.unpadded_vocab_size,
                    self.config.vocab_size,
                    scratch,
                    m,
                );
            }
            return self.kernels.linear_rows.run(
                &self.stream,
                &mut [RowsProduct::nvfp4(nvfp4, &x, &mut out)],
                m,
                Start::Early,
            );
        }
        self.gemm_rows(
            &mut [RowProduct {
                weight: Some(self.weights.lm_head.slice()),
                fp8: self.weights.lm_head_fp8.as_ref(),
                mxfp8: None,
                x,
                out,
            }],
            m,
            invariant,
            dense,
        )
    }

    /// Whether wide (`m > 32`) greedy LM heads can use the native FP8 tensor-core GEMM.
    pub(super) fn fp8_wide_head(&self) -> bool {
        self.prefill_dense == Products::Fp8
            && self.weights.lm_head_nvfp4.is_none()
            && self.weights.lm_head_fp8.is_some()
    }

    /// Fused greedy LM head: computes each row's argmax over `0..unpadded_vocab_size`
    /// directly from `x` (`[m, hidden]`) into `out` (`[m]`) without writing `head_logits`
    /// or `head_capped`.
    ///
    /// - `m > 32` with NVFP4 weights, `prefill_dense == Fp8` on `sm_120a`: native NVFP4
    ///   tensor-core `LinearNvfp4::gemm_argmax` (64 x 128 tiles) + PDL `argmax_partials`.
    /// - Other NVFP4 LM heads: `LinearRows::run_argmax` (`rows_nvfp4_k2304_argmax`) + PDL
    ///   `argmax_partials`.
    /// - `m <= 32` (or BF16 weights / `sm_89`): `LinearRows::run_argmax` (0-ULP bit-exact
    ///   with `linear_rows -> logit_softcap_bf16_f32 -> argmax_f32`) + PDL `argmax_partials`.
    /// - `m > 32` with FP8 weights and `prefill_dense == Fp8` on `sm_120a`: native FP8
    ///   tensor-core `LinearFp8::gemm_argmax` (128 x 128 tiles, ~12.5 KB/row partials) + PDL
    ///   `argmax_partials`. Otherwise (`prefill_dense == Bf16`) falls back to `linear_rows` so
    ///   greedy tokens stay 0-ULP bit-exact with `batch_logits` and `verify`.
    fn greedy_head_argmax(
        &self,
        x: &CudaView<'_, bf16>,
        m: usize,
        partials: &mut HeadArgmaxScratch,
        head_fp8: Option<&mut Fp8Rows>,
        head_nvfp4: Option<&mut Nvfp4Rows>,
        out: &mut CudaViewMut<'_, i32>,
    ) -> anyhow::Result<()> {
        let vocab = self.config.unpadded_vocab_size;
        let n_partials = if let Some(nvfp4) = self.weights.lm_head_nvfp4.as_ref() {
            if m > 32
                && self.prefill_dense == Products::Fp8
                && let Some(scratch) = head_nvfp4
            {
                self.kernels.linear_nvfp4.gemm_argmax(
                    &self.stream,
                    nvfp4,
                    x,
                    vocab,
                    scratch,
                    &mut partials.vals,
                    &mut partials.idxs,
                    m,
                )?
            } else {
                self.kernels.linear_rows.run_argmax(
                    &self.stream,
                    &RowsWeight::Nvfp4(nvfp4),
                    x,
                    vocab,
                    &mut partials.vals,
                    &mut partials.idxs,
                    m,
                    Start::Early,
                )?
            }
        } else if m > 32
            && self.prefill_dense == Products::Fp8
            && let (Some(fp8), Some(scratch)) = (self.weights.lm_head_fp8.as_ref(), head_fp8)
        {
            self.kernels.linear_fp8.gemm_argmax(
                &self.stream,
                fp8,
                x,
                vocab,
                scratch,
                &mut partials.vals,
                &mut partials.idxs,
                m,
            )?
        } else {
            let weight = if let Some(fp8) = self.weights.lm_head_fp8.as_ref() {
                RowsWeight::Fp8(fp8)
            } else {
                RowsWeight::Bf16(self.weights.lm_head.slice().as_view())
            };
            self.kernels.linear_rows.run_argmax(
                &self.stream,
                &weight,
                x,
                vocab,
                &mut partials.vals,
                &mut partials.idxs,
                m,
                Start::Early,
            )?
        };
        self.kernels.misc.argmax_partials(
            &self.stream,
            &partials.vals.slice(..m * n_partials),
            &partials.idxs.slice(..m * n_partials),
            out,
            n_partials,
            n_partials,
        )
    }

    /// Computes softcapped F32 logits `[m, unpadded_vocab]` on demand from `final_hidden`
    /// (`[m, hidden]`) using the invariant `linear_rows` head + `logit_softcap`, for tests
    /// and diagnostics (`verify_logits`, `batch_logits`, `batch_verify_logits`).
    pub(super) fn compute_capped_logits(
        &self,
        final_hidden: &CudaSlice<bf16>,
        m: usize,
    ) -> anyhow::Result<Vec<f32>> {
        if m == 0 {
            return Ok(Vec::new());
        }
        let cfg = &self.config;
        let (hidden, vocab, padded) = (self.hidden(), cfg.unpadded_vocab_size, cfg.vocab_size);
        let step = m.min(HEAD_ROWS);
        let mut tmp_logits = zeros::<bf16>(&self.stream, step * padded)?;
        let mut tmp_capped = zeros::<f32>(&self.stream, step * vocab)?;
        let mut out = vec![0.0f32; m * vocab];
        for first in (0..m).step_by(step) {
            let n = step.min(m - first);
            self.lm_head_rows(
                final_hidden.slice(first * hidden..(first + n) * hidden),
                rows_mut(&mut tmp_logits, n, padded),
                n,
                true,
                None,
                None,
            )?;
            self.kernels.elementwise.logit_softcap(
                &self.stream,
                &rows(&tmp_logits, n, padded),
                &mut rows_mut(&mut tmp_capped, n, vocab),
                cfg.final_logit_softcapping,
            )?;
            self.stream.memcpy_dtoh(
                &rows(&tmp_capped, n, vocab),
                &mut out[first * vocab..(first + n) * vocab],
            )?;
        }
        Ok(out)
    }

    /// The end of a verify pass of `m` rows: every row's token (fused greedy argmax or
    /// BF16 inline-softcap sampling), the acceptance, and the rollback of the conv states
    /// and ring slots of rejected rows.
    #[expect(
        clippy::too_many_lines,
        reason = "handles fused greedy, BF16 inline-softcap sampling, and opt-in margin acceptance"
    )]
    fn verify_head(&self, p: &mut PrefillScratch, m: usize) -> anyhow::Result<()> {
        let cfg = &self.config;
        let (vocab, padded) = (cfg.unpadded_vocab_size, cfg.vocab_size);
        let v = p
            .verify
            .as_mut()
            .context("the verify buffers are missing")?;
        let spec = &self.kernels.spec;
        if let (Some(beta), true, Some(sample)) = (self.spec_beta, v.tree_active, p.sample.as_mut())
        {
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                None,
                None,
            )?;
            let tv = v
                .tree
                .as_mut()
                .context("the tree verify buffers are missing")?;
            self.kernels.sample.run_beta_tree_bf16(
                &self.stream,
                &rows(head_logits, m, padded),
                vocab,
                padded,
                cfg.final_logit_softcapping,
                &rows(&p.tokens, m, 1),
                &tv.primary_child,
                &tv.secondary_child,
                &tv.draft_cand,
                &tv.draft_q,
                beta,
                sample,
                &mut v.argmax.slice_mut(..m),
            )?;
            spec.accept_tree_beta(
                &self.stream,
                &rows(&p.tokens, m, 1),
                &v.argmax.slice(..m),
                &sample.accept_flags(m),
                &tv.primary_child,
                &tv.secondary_child,
                &tv.forced_path,
                &tv.forced_len,
                m,
                &mut v.result,
                &mut tv.path,
                &mut v.anchor,
            )?;
            spec.kv_commit_tree(
                &self.stream,
                &tv.kv_caches,
                &tv.kv_stages,
                &tv.kv_slots,
                &tv.kv_row_bytes,
                &p.start,
                &v.result,
                &tv.path,
                m,
            )?;
            spec.conv_commit_tree(&self.stream, &v.states, &v.inputs, &v.result, &tv.path)?;
            if let Some(taps) = p.taps.as_ref() {
                spec.taps_compact_tree(
                    &self.stream,
                    taps,
                    &mut tv.taps_compact,
                    &v.result,
                    &tv.path,
                    p.tap_layout.len(),
                    m,
                )?;
            }
            return Ok(());
        } else if let (Some(beta), false, Some(sample)) =
            (self.spec_beta, v.tree_active, p.sample.as_mut())
        {
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                None,
                None,
            )?;
            self.kernels.sample.run_beta_bf16(
                &self.stream,
                &rows(head_logits, m, padded),
                vocab,
                padded,
                cfg.final_logit_softcapping,
                &rows(&p.tokens, m, 1),
                &v.keep,
                m,
                &v.draft_cand,
                &v.draft_q,
                crate::draft::STEPS,
                beta,
                sample,
                &mut v.argmax.slice_mut(..m),
            )?;
            spec.accept_beta(
                &self.stream,
                &rows(&p.tokens, m, 1),
                &v.argmax.slice(..m),
                &sample.accept_flags(m),
                &v.keep,
                m,
                &mut v.result,
                &mut v.anchor,
            )?;
        } else if self.accept_margin > 0.0 && !v.tree_active {
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            let head_capped = p
                .head_capped
                .as_mut()
                .context("the head_capped buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                None,
                None,
            )?;
            self.kernels.elementwise.logit_softcap(
                &self.stream,
                &rows(head_logits, m, padded),
                &mut rows_mut(head_capped, m, vocab),
                cfg.final_logit_softcapping,
            )?;
            match p.sample.as_mut() {
                Some(sample) => self.kernels.sample.run(
                    &self.stream,
                    &rows(head_capped, m, vocab),
                    vocab,
                    sample,
                    &mut v.argmax.slice_mut(..m),
                )?,
                None => self.kernels.misc.argmax_f32(
                    &self.stream,
                    &rows(head_capped, m, vocab),
                    &mut v.argmax.slice_mut(..m),
                    vocab,
                )?,
            }
            spec.accept_margin(
                &self.stream,
                &rows(&p.tokens, m, 1),
                &v.argmax.slice(..m),
                &rows(head_capped, m, vocab),
                vocab,
                &v.keep,
                m,
                self.accept_margin,
                &mut v.result,
                &mut v.anchor,
            )?;
        } else {
            if let Some(sample) = p.sample.as_mut() {
                let head_logits = p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                self.lm_head_rows(
                    rows(&p.final_hidden, m, self.hidden()),
                    rows_mut(head_logits, m, padded),
                    m,
                    true,
                    None,
                    None,
                )?;
                self.kernels.sample.run_bf16(
                    &self.stream,
                    &rows(head_logits, m, padded),
                    vocab,
                    padded,
                    cfg.final_logit_softcapping,
                    sample,
                    &mut v.argmax.slice_mut(..m),
                )?;
            } else {
                let partials = p
                    .head_partials
                    .as_mut()
                    .context("the head_partials buffer is missing")?;
                self.greedy_head_argmax(
                    &rows(&p.final_hidden, m, self.hidden()),
                    m,
                    partials,
                    p.head_fp8.as_mut(),
                    p.head_nvfp4.as_mut(),
                    &mut v.argmax.slice_mut(..m),
                )?;
            }
            if v.tree_active {
                let tv = v
                    .tree
                    .as_mut()
                    .context("the tree verify buffers are missing")?;
                spec.accept_tree(
                    &self.stream,
                    &rows(&p.tokens, m, 1),
                    &v.argmax.slice(..m),
                    &tv.primary_child,
                    &tv.secondary_child,
                    &tv.forced_path,
                    &tv.forced_len,
                    m,
                    &mut v.result,
                    &mut tv.path,
                    &mut v.anchor,
                )?;
                spec.kv_commit_tree(
                    &self.stream,
                    &tv.kv_caches,
                    &tv.kv_stages,
                    &tv.kv_slots,
                    &tv.kv_row_bytes,
                    &p.start,
                    &v.result,
                    &tv.path,
                    m,
                )?;
                spec.conv_commit_tree(&self.stream, &v.states, &v.inputs, &v.result, &tv.path)?;
                if let Some(taps) = p.taps.as_ref() {
                    spec.taps_compact_tree(
                        &self.stream,
                        taps,
                        &mut tv.taps_compact,
                        &v.result,
                        &tv.path,
                        p.tap_layout.len(),
                        m,
                    )?;
                }
                return Ok(());
            }
            spec.accept_greedy(
                &self.stream,
                &rows(&p.tokens, m, 1),
                &v.argmax.slice(..m),
                &v.keep,
                m,
                &mut v.result,
                &mut v.anchor,
            )?;
        }
        spec.conv_rollback(&self.stream, &v.states, &v.inputs, &v.result)?;
        spec.ring_restore(
            &self.stream,
            &v.rings,
            v.ring_slots,
            &p.start,
            m,
            &v.ring_backup,
            &v.result,
            v.ring_row_bytes,
        )
    }

    /// The end of a batched step or batched verify of `m` rows: every row's token (fused
    /// greedy argmax or BF16 inline-softcap sampling), plus per-sequence acceptance and
    /// rollback for a batched verify.
    #[expect(
        clippy::too_many_lines,
        reason = "handles fused greedy, BF16 inline-softcap sampling, and opt-in margin acceptance"
    )]
    fn batch_head(
        &self,
        p: &mut PrefillScratch,
        m: usize,
        num_visits: usize,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let (vocab, padded) = (cfg.unpadded_vocab_size, cfg.vocab_size);
        let b = p.batch.as_mut().context("the batch buffers are missing")?;
        let use_beta = b.verify.is_some() && self.spec_beta.is_some() && p.sample.is_some();
        let use_margin = b.verify.is_some() && self.accept_margin > 0.0;
        if use_beta {
            let beta = self.spec_beta.context("spec_beta missing")?;
            let width = b.verify.as_ref().context("verify state missing")?.width;
            let seqs = m / width;
            let cand_n = seqs * crate::draft::STEPS * crate::ops::sample::BETA_CAND_K;
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                Some(&mut p.gate.dense),
                p.head_nvfp4.as_mut(),
            )?;
            let bv = b.verify.as_ref().context("verify state missing")?;
            let sample = p.sample.as_mut().context("sample buffers missing")?;
            self.kernels.sample.run_beta_bf16(
                &self.stream,
                &rows(head_logits, m, padded),
                vocab,
                padded,
                cfg.final_logit_softcapping,
                &rows(&p.tokens, m, 1),
                &bv.keep.slice(..seqs),
                width,
                &bv.draft_cand.slice(..cand_n),
                &bv.draft_q.slice(..cand_n),
                crate::draft::STEPS,
                beta,
                sample,
                &mut b.argmax.slice_mut(..m),
            )?;
        } else if use_margin {
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            let head_capped = p
                .head_capped
                .as_mut()
                .context("the head_capped buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                Some(&mut p.gate.dense),
                p.head_nvfp4.as_mut(),
            )?;
            self.kernels.elementwise.logit_softcap(
                &self.stream,
                &rows(head_logits, m, padded),
                &mut rows_mut(head_capped, m, vocab),
                cfg.final_logit_softcapping,
            )?;
            match p.sample.as_mut() {
                Some(sample) => self.kernels.sample.run(
                    &self.stream,
                    &rows(head_capped, m, vocab),
                    vocab,
                    sample,
                    &mut b.argmax.slice_mut(..m),
                )?,
                None => self.kernels.misc.argmax_f32(
                    &self.stream,
                    &rows(head_capped, m, vocab),
                    &mut b.argmax.slice_mut(..m),
                    vocab,
                )?,
            }
        } else if let Some(sample) = p.sample.as_mut() {
            let head_logits = p
                .head_logits
                .as_mut()
                .context("the head_logits buffer is missing")?;
            self.lm_head_rows(
                rows(&p.final_hidden, m, self.hidden()),
                rows_mut(head_logits, m, padded),
                m,
                true,
                Some(&mut p.gate.dense),
                p.head_nvfp4.as_mut(),
            )?;
            self.kernels.sample.run_bf16(
                &self.stream,
                &rows(head_logits, m, padded),
                vocab,
                padded,
                cfg.final_logit_softcapping,
                sample,
                &mut b.argmax.slice_mut(..m),
            )?;
        } else {
            let partials = p
                .head_partials
                .as_mut()
                .context("the head_partials buffer is missing")?;
            self.greedy_head_argmax(
                &rows(&p.final_hidden, m, self.hidden()),
                m,
                partials,
                p.head_fp8.as_mut(),
                p.head_nvfp4.as_mut(),
                &mut b.argmax.slice_mut(..m),
            )?;
        }
        if let Some(bv) = b.verify.as_mut() {
            let width = bv.width;
            let seqs = m / width;
            let spec = &self.kernels.spec;
            let (tokens, argmax) = (rows(&p.tokens, m, 1), b.argmax.slice(..m));
            let keep = bv.keep.slice(..seqs);
            let mut results = bv.results.slice_mut(..seqs * RESULT_LEN);
            let mut anchors = bv.anchors.slice_mut(..seqs);
            if use_beta {
                let sample = p.sample.as_ref().context("sample buffers missing")?;
                spec.accept_beta_batch(
                    &self.stream,
                    &tokens,
                    &argmax,
                    &sample.accept_flags(m),
                    &keep,
                    seqs,
                    width,
                    &mut results,
                    &mut anchors,
                )?;
            } else if use_margin {
                let head_capped = p
                    .head_capped
                    .as_ref()
                    .context("the head_capped buffer is missing")?;
                spec.accept_margin_batch(
                    &self.stream,
                    &tokens,
                    &argmax,
                    &rows(head_capped, m, vocab),
                    vocab,
                    &keep,
                    seqs,
                    width,
                    self.accept_margin,
                    &mut results,
                    &mut anchors,
                )?;
            } else {
                spec.accept_greedy_batch(
                    &self.stream,
                    &tokens,
                    &argmax,
                    &keep,
                    seqs,
                    width,
                    &mut results,
                    &mut anchors,
                )?;
            }
            spec.conv_rollback_batch(
                &self.stream,
                &b.tables,
                num_visits,
                b.max_seqs,
                seqs,
                &bv.inputs,
                &bv.results.slice(..seqs * RESULT_LEN),
            )?;
            spec.ring_restore_batch(
                &self.stream,
                &b.tables,
                &bv.sliding_visits,
                num_visits,
                b.max_seqs,
                seqs,
                bv.ring_slots,
                &b.positions.slice(..seqs),
                width,
                &bv.ring_backup,
                &bv.results.slice(..seqs * RESULT_LEN),
                bv.ring_row_bytes,
            )?;
        }
        Ok(())
    }

    /// One decoder-layer visit for a chunk, as [`Ctx::visit`] for one row, from
    /// `p.hidden` to `p.out`; the two then swap.
    #[expect(
        clippy::too_many_lines,
        reason = "follows DecoderLayer.__call__ op by op"
    )]
    fn visit_rows(
        &self,
        p: &mut PrefillScratch,
        ((index, state), upcoming): ((usize, &mut VisitState), Option<Upcoming>),
        layer: usize,
        blocks: &mut Blocks,
        messages: bool,
        m: usize,
    ) -> anyhow::Result<()> {
        let w = &self.weights.layers[layer];
        let sliding = self.config.is_sliding(layer);
        let hidden = self.hidden();
        let kv_dims = self.config.num_key_value_heads * self.config.head_dim;
        let mh = m * hidden;
        let batch = p.batch.as_ref().map(|b| b.rows(index, m));
        ensure!(
            batch.is_none() || m <= BATCH_VERIFY_MAX_ROWS,
            "a batched step takes at most {BATCH_VERIFY_MAX_ROWS} rows"
        );
        if p.record_taps
            && let Some(tap) = p.tap_layout.visits.iter().position(|&v| v == index)
        {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                tap,
                count,
            )?;
        }
        let block_start = layer.is_multiple_of(self.config.n_layers_per_attn_res_block);
        ensure!(
            !block_start || blocks.len < blocks.max,
            "more block states than planned"
        );
        let gates = if messages {
            w.message_gates.as_ref()
        } else {
            None
        };
        // This layer's index among the looped layers, and their count.
        let loops = self.config.loop_config;
        let looped = (
            layer.saturating_sub(loops.core_start),
            loops.core_end - loops.core_start,
        );
        // The first visit starts prefetching the rest of its own weights; later visits had
        // theirs started by the visit before.
        if let Some(next) = upcoming
            && index == 0
        {
            self.prefetch_rest(layer, gates.is_some(), next.next, true, next.next_window)?;
        }

        let prequant_gates = self.prequant_message_gates(p.gate.invariant, m);
        let split_down = p.gate_down_msg.is_some() && prequant_gates;
        // The normalized visit input goes straight into the new block state at a block start.
        // Elsewhere nothing reads it.
        let (one_input, prequant_qkv) = p.blocks.with_visit_slices(
            p.bank.as_ref(),
            p.max_blocks,
            p.bank_capacity,
            p.bank_rows,
            blocks.len,
            block_start,
            messages,
            mh,
            |states, normed, bank_view| {
                self.attention_inputs_rows(
                    w,
                    AttentionInputsRows {
                        x: rows(&p.hidden, m, hidden),
                        states,
                        normed,
                        inputs: &mut p.attention_inputs,
                        qkv_in: &mut p.qkv_in,
                        gate: &mut p.gate,
                        messages: gates.map(|gates| AttentionMessages {
                            gates,
                            bank: bank_view,
                            bank_rows: p.bank_rows,
                            bank_normed: &p.bank_normed,
                            message_probs: &mut p.message_probs,
                            message_x: p.message_x.as_ref().filter(|_| !prequant_gates),
                            gate_down_msg: p.gate_down_msg.as_ref().filter(|_| split_down),
                            looped,
                        }),
                    },
                    sliding,
                    m,
                )
            },
        )?;
        if block_start {
            blocks.len += 1;
        }
        let [q_in, k_in, v_in] = &p.qkv_in;
        let (k_in, v_in) = if one_input {
            (q_in, q_in)
        } else {
            (k_in, v_in)
        };
        let tree_active = p.verify.as_ref().is_some_and(|v| v.tree_active);
        let tree_attn = p
            .verify
            .as_mut()
            .filter(|v| v.tree_active)
            .and_then(|v| v.tree.as_mut())
            .map(|tv| TreeAttentionVisit {
                conv_anc: &tv.conv_anc,
                depth: &tv.depth,
                attn_anc: &tv.attn_anc,
                k_stage: &mut tv.stage_k[index],
                v_stage: &mut tv.stage_v[index],
            });
        // Invariant chunks (verify / batch / batch_verify) keep `k_raw`/`v_raw`/`proj` persistent
        // and shift every conv state in the fused kernel that ends the visit. Non-invariant
        // prefill chunks alias `k_raw`/`v_raw`/`proj` in Region B and shift `k`/`v` right after
        // `attention_post_rows` and `proj` right after MLP depth attention (before MoE overwrites
        // Region B).
        let step = (m <= STEP_ROWS && p.attention.invariant) || batch.is_some();
        self.attention_block_rows(
            state,
            &mut p.attention,
            &mut p.gate.dense,
            &p.start,
            w,
            sliding,
            [q_in, k_in, v_in].map(|x| rows(x, m, hidden)),
            prequant_qkv.then_some(one_input),
            m,
            batch.as_ref(),
            tree_attn,
            !step && !tree_active,
        )?;

        let partial = if let Some(batch) = batch {
            RowsPartial::ConvResidualBatch {
                x: rows(&p.attention.proj, m, hidden),
                weight: &w.post_attention_conv,
                states: batch.states,
                rows_per_seq: batch.rows_per_seq,
                hidden: (!block_start).then(|| rows(&p.hidden, m, hidden)),
                residual: rows_mut(&mut p.residual, m, hidden),
            }
        } else if tree_active {
            let conv_anc = &p
                .verify
                .as_ref()
                .and_then(|v| v.tree.as_ref())
                .context("the tree verify buffers are missing")?
                .conv_anc;
            self.kernels.conv.short_conv_residual_tree(
                &self.stream,
                &rows(&p.attention.proj, m, hidden),
                &w.post_attention_conv,
                &state.conv[2],
                (!block_start).then(|| rows(&p.hidden, m, hidden)).as_ref(),
                &mut rows_mut(&mut p.residual, m, hidden),
                conv_anc,
                m,
            )?;
            RowsPartial::F32(rows(&p.residual, m, hidden))
        } else {
            RowsPartial::ConvResidual {
                x: rows(&p.attention.proj, m, hidden),
                weight: &w.post_attention_conv,
                state: state.conv[2].as_view(),
                hidden: (!block_start).then(|| rows(&p.hidden, m, hidden)),
                residual: rows_mut(&mut p.residual, m, hidden),
            }
        };
        // Non-invariant prefill with quantized expert activations fuses w13 activation
        // quantization directly into the MLP RMSNorm epilogue (writing both BF16 `p.mlp_x`
        // for the router and quantized `p.moe.quantized` for `w13`).
        let w13_quant = (!p.moe.invariant && self.expert_activations != ExpertActivations::Bf16)
            .then(|| self.expert_quant_format(w));
        // The post-attention conv and residual add run inside the MLP's depth attention.
        // Without message gates, its output goes straight to the router input after the
        // MLP norm; with them, the gate normalizes its output into the router input.
        if gates.is_none()
            && let Some(qfmt) = w13_quant
        {
            let q_in = p
                .moe
                .quantized_in
                .as_mut()
                .context("prefill quantized_in scratch missing")?;
            let quant = q_in.as_quant_dest(m, hidden, qfmt)?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                partial,
                None,
                &w.mlp_query,
                None,
                None,
                [
                    Some(QuantNormDest {
                        out: Some(rows_mut(&mut p.mlp_x, m, hidden)),
                        weight: Some(&w.mlp_norm),
                        quant,
                    }),
                    None,
                    None,
                    None,
                ],
                hidden,
                0,
                m,
            )?;
            q_in.mark_quantized(&self.stream, m, hidden, qfmt);
        } else if gates.is_some() && self.prequant_message_gates(p.gate.invariant, m) {
            let slot_width = if split_down { hidden } else { 2 * hidden };
            let mut slots = p.gate.dense.split_slots_range_mut(m, slot_width, 0, 1)?;
            let (values, scales) = slots.pop().context("missing mlp gate dense slot")?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                partial,
                None,
                &w.mlp_query,
                Some(p.mlp_input.rows_mut(m, hidden)),
                None,
                [
                    None,
                    None,
                    None,
                    Some(QuantNormDest {
                        out: None,
                        weight: None,
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    }),
                ],
                slot_width,
                0,
                m,
            )?;
        } else {
            let (mlp_out, dests) = match gates {
                Some(_) => (
                    Some(p.mlp_input.rows_mut(m, hidden)),
                    [
                        None,
                        None,
                        None,
                        Some(NormDest {
                            out: strided_mut(&mut p.gate.inputs[3], m, 2 * hidden, 0, hidden),
                            weight: None,
                        }),
                    ],
                ),
                None => (
                    None,
                    [
                        Some(NormDest {
                            out: rows_mut(&mut p.mlp_x, m, hidden),
                            weight: Some(&w.mlp_norm),
                        }),
                        None,
                        None,
                        None,
                    ],
                ),
            };
            self.depth_attention_state(
                p.blocks.blocks_rows(blocks, mh)?,
                partial,
                None,
                &w.mlp_query,
                mlp_out,
                None,
                dests,
                if gates.is_some() { 2 * hidden } else { hidden },
                m,
            )?;
        }
        if !step && !tree_active {
            self.kernels.conv.shift_state(
                &self.stream,
                &rows(&p.attention.proj, m, hidden),
                &mut state.conv[2],
                hidden,
                m,
            )?;
        }
        if let Some(gates) = gates {
            if !split_down && (!p.gate.invariant || prequant_gates) {
                self.message_bank_mlp_input_rows(p, looped.0, m)?;
            }
            let norms = match w13_quant {
                Some(qfmt) => GateNorms::Quant {
                    weight: &w.mlp_norm,
                    normed: rows_mut(&mut p.mlp_x, m, hidden),
                    quant: p
                        .moe
                        .quantized_in
                        .as_mut()
                        .context("prefill quantized_in scratch missing")?
                        .as_quant_dest(m, hidden, qfmt)?,
                },
                None => GateNorms::Bf16(vec![(&w.mlp_norm, rows_mut(&mut p.mlp_x, m, hidden))]),
            };
            let bank_view = bank_slice(
                &p.blocks,
                p.bank.as_ref(),
                p.max_blocks,
                p.bank_capacity,
                p.bank_rows,
                mh,
            );
            self.message_gate_rows(
                &gates[3..],
                &mut p.gate,
                3,
                GateState::Single(p.mlp_input.rows(m, hidden)),
                &Messages::new(
                    bank_view,
                    p.bank_rows,
                    &p.bank_normed,
                    &p.message_probs,
                    p.message_x.as_ref().filter(|_| !prequant_gates),
                    p.gate_down_msg.as_ref().filter(|_| split_down),
                    m,
                    hidden,
                    loops.gate_rank,
                    1,
                    looped,
                ),
                norms,
                m,
            )?;
            if let Some(qfmt) = w13_quant {
                p.moe
                    .quantized_in
                    .as_mut()
                    .context("prefill quantized_in scratch missing")?
                    .mark_quantized(&self.stream, m, hidden, qfmt);
            }
        }
        // Keep `w2` separate from the weighted combine during prefill: the fused combine
        // kernels use non-deterministic floating-point `red.global.add` across active experts,
        // which causes run-to-run prefill drift and breaks bit-exact single-vs-batched parity.
        let fuse_w2_combine = false;
        let use_f16_combine = fuse_w2_combine
            && crate::BLOCK_SCALED_MMA
            && self.expert_activations != ExpertActivations::Bf16
            && !Self::expert_is_mxfp6(w);
        self.moe_block_rows(
            w,
            &mut p.moe,
            &p.mlp_x,
            w13_quant.is_some(),
            fuse_w2_combine,
            m,
        )?;
        // The experts are the visit's last DRAM stream, so the next visits' weights start
        // as soon as they finish.
        if let Some(Upcoming {
            next: Some((layer, messages)),
            after,
            after_window,
            ..
        }) = upcoming
        {
            self.kernels.linear.join_prefetch(&self.stream)?;
            self.prefetch_rest(layer, messages, after, true, after_window)?;
        }

        let moe_down = if !p.moe.invariant && self.expert_activations != ExpertActivations::Bf16 {
            &p.moe.down_quant
        } else {
            &p.moe.down
        };
        if let Some(b) = p.batch.as_mut() {
            let max_seqs = b.max_seqs;
            let at = index * max_seqs * BATCH_STATE_WORDS;
            if let Some(bv) = b.verify.as_mut() {
                let width = bv.width;
                let seqs = m / width;
                let visit_len = max_seqs * VERIFY_ROWS * VISIT_CHANNELS;
                self.kernels.conv.moe_conv_residual_batch_verify(
                    &self.stream,
                    &rows(moe_down, m, 8 * hidden),
                    &rows(&p.moe.weights, m, 8),
                    &w.post_mlp_conv,
                    &rows(&p.residual, m, hidden),
                    &mut rows_mut(&mut p.hidden, m, hidden),
                    [
                        rows(&p.attention.proj, m, hidden),
                        rows(&p.attention.k_raw, m, kv_dims),
                        rows(&p.attention.v_raw, m, kv_dims),
                    ],
                    &b.tables.slice(at..at + seqs * BATCH_STATE_WORDS),
                    Some(
                        bv.inputs
                            .slice_mut(index * visit_len..(index + 1) * visit_len),
                    ),
                    seqs,
                    width,
                )?;
            } else {
                self.kernels.conv.moe_conv_residual_batch(
                    &self.stream,
                    &rows(moe_down, m, 8 * hidden),
                    &rows(&p.moe.weights, m, 8),
                    &w.post_mlp_conv,
                    &rows(&p.residual, m, hidden),
                    &mut rows_mut(&mut p.hidden, m, hidden),
                    [
                        rows(&p.attention.proj, m, hidden),
                        rows(&p.attention.k_raw, m, kv_dims),
                        rows(&p.attention.v_raw, m, kv_dims),
                    ],
                    &b.tables.slice(at..at + m * BATCH_STATE_WORDS),
                    m,
                )?;
            }
            return Ok(());
        }
        if tree_active {
            let v = p
                .verify
                .as_mut()
                .context("the verify buffers are missing")?;
            let conv_anc = &v
                .tree
                .as_ref()
                .context("the tree verify buffers are missing")?
                .conv_anc;
            let len = VERIFY_ROWS * VISIT_CHANNELS;
            let mut visit_inputs = v.inputs.slice_mut(index * len..(index + 1) * len);
            self.kernels.conv.moe_conv_residual_tree_rows(
                &self.stream,
                &rows(moe_down, m, 8 * hidden),
                &rows(&p.moe.weights, m, 8),
                &w.post_mlp_conv,
                &state.conv[3],
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                [
                    rows(&p.attention.proj, m, hidden),
                    rows(&p.attention.k_raw, m, kv_dims),
                    rows(&p.attention.v_raw, m, kv_dims),
                ],
                &mut visit_inputs,
                conv_anc,
                m,
            )?;
            return Ok(());
        }
        if step {
            let [k_state, v_state, proj_state, moe_state] = &mut state.conv;
            let len = VERIFY_ROWS * VISIT_CHANNELS;
            self.kernels.conv.moe_conv_residual_step_rows(
                &self.stream,
                &rows(moe_down, m, 8 * hidden),
                &rows(&p.moe.weights, m, 8),
                &w.post_mlp_conv,
                moe_state,
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                VisitConvs {
                    proj: rows(&p.attention.proj, m, hidden),
                    proj_state,
                    k_raw: rows(&p.attention.k_raw, m, kv_dims),
                    v_raw: rows(&p.attention.v_raw, m, kv_dims),
                    k_state,
                    v_state,
                    inputs: p
                        .verify
                        .as_mut()
                        .map(|v| v.inputs.slice_mut(index * len..(index + 1) * len)),
                },
                m,
            )?;
            return Ok(());
        }
        if use_f16_combine {
            let combined_f16 = p
                .moe
                .combined_f16
                .as_ref()
                .context("prefill combined_f16 scratch missing")?;
            self.kernels.conv.moe_conv_residual_rows_combined_f16(
                &self.stream,
                &rows(combined_f16, m, hidden),
                &w.post_mlp_conv,
                &mut state.conv[3],
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                m,
            )?;
        } else if fuse_w2_combine {
            let combined_f32 = p
                .moe
                .combined_f32
                .as_ref()
                .context("prefill combined_f32 scratch missing")?;
            self.kernels.conv.moe_conv_residual_rows_combined(
                &self.stream,
                &rows(combined_f32, m, hidden),
                &w.post_mlp_conv,
                &mut state.conv[3],
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                m,
            )?;
        } else {
            self.kernels.conv.moe_conv_residual_rows(
                &self.stream,
                &rows(moe_down, m, 8 * hidden),
                &rows(&p.moe.weights, m, 8),
                &w.post_mlp_conv,
                &mut state.conv[3],
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.moe.combined, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                m,
            )?;
        }
        Ok(())
    }

    /// Whether FP8 prefill or wide (`m >= 96`, Blackwell only) batched verify can fuse FP8
    /// quantization of message-gate inputs directly into `depth_attention_rows_quant` ->
    /// `GateRows::dense` and run the tensor-core message-gate kernels
    /// (`message_gate_out_rows[_3]` + `message_gate_norm_rows[_3]`).
    ///
    /// On Ada (`sm_89`), both non-invariant prefill and wide invariant batches (`rows >= 64`)
    /// allocate `gate_down_msg` and use split-down, so every quantized destination is a full
    /// `hidden`-wide row matching per-row F32 scaling. On Blackwell (`BLOCK_SCALED_MMA`), wide
    /// invariant batches write strided `[0..2304] + [2304..4608]` halves with block scales.
    fn prequant_message_gates(&self, invariant: bool, m: usize) -> bool {
        let loops = self.config.loop_config;
        let eligible = if invariant { m >= 64 } else { m > 1 };
        eligible
            && self.prefill_dense == Products::Fp8
            && self.weights.layers[loops.core_start..loops.core_end]
                .iter()
                .all(|l| {
                    l.message_gates
                        .as_ref()
                        .is_some_and(|g| g.iter().all(|mg| mg.fp8.is_some()))
                })
    }

    /// Precomputes every looped layer's 4 message weights (`p.message_probs`) and message-half
    /// down projections (`W_down[:, hidden..] @ x_m` -> `p.gate_down_msg`) once at the start
    /// of a core pass.
    ///
    /// When `bank_rows <= 3`, exploits linearity of `x_m = inv_rms * sum_c p_c * cand_c`:
    /// quantizes each of the `C = bank_rows + 1` candidates ONCE (plus their per-row Gram
    /// matrix), computes all `looped * 4` softmax weights + `p_c * inv_rms` in one tiled pass,
    /// runs batched 8-slot strided FP8 GEMMs sharing each L2-hot candidate, and linearly
    /// combines the rank-64 outputs.
    #[expect(
        clippy::too_many_lines,
        reason = "handles linearized message-bank precompute and fallback"
    )]
    fn precompute_message_bank_down_rows(
        &self,
        p: &mut PrefillScratch,
        message_queries: &CudaSlice<f32>,
        m: usize,
    ) -> anyhow::Result<()> {
        let loops = self.config.loop_config;
        let looped = loops.core_end - loops.core_start;
        let hidden = self.hidden();
        let rank = loops.gate_rank;
        let mh = m * hidden;
        let mr = m * rank;
        let bank_rows = p.bank_rows;
        let c_count = bank_rows + 1;
        let probs_set = m * MESSAGE_SLOTS * c_count;
        let gate_down_msg = p
            .gate_down_msg
            .as_mut()
            .context("precompute_message_bank_down_rows needs gate_down_msg")?;

        if (1..=3).contains(&bank_rows)
            && rank == 64
            && let (
                Some(bank_gram),
                Some(bank_norm_probs),
                Some(bank_cand_down),
                StateView::Bf16(bank_normed_bf16),
            ) = (
                p.bank_gram.as_mut(),
                p.bank_norm_probs.as_mut(),
                p.bank_cand_down.as_mut(),
                p.bank_normed.rows(m, hidden),
            )
            && let StateView::Bf16(bank_bf16) = bank_slice(
                &p.blocks,
                p.bank.as_ref(),
                p.max_blocks,
                p.bank_capacity,
                bank_rows,
                mh,
            )
        {
            let total_q = looped * MESSAGE_SLOTS;
            let mut q_slots = p.gate.dense.split_slots_mut(m, c_count * hidden, 1)?;
            let (mut q_vals, mut q_scales) = q_slots.pop().context("missing bank dense slots")?;
            self.kernels.routing.message_bank_quant_gram_bf16(
                &self.stream,
                &bank_bf16,
                &bank_normed_bf16,
                &mut q_vals,
                &mut q_scales,
                &mut bank_gram.slice_mut(..m * 16),
                m,
            )?;
            self.kernels.routing.message_bank_probs_bf16(
                &self.stream,
                &bank_bf16,
                &bank_normed_bf16,
                message_queries,
                &bank_gram.slice(..m * 16),
                &mut p.message_probs.slice_mut(..looped * probs_set),
                &mut bank_norm_probs.slice_mut(..total_q * m * c_count),
                m,
                self.eps(),
            )?;

            let gate_weight = |li: usize, slot: usize| -> anyhow::Result<&Fp8Matrix> {
                self.weights.layers[loops.core_start + li]
                    .message_gates
                    .as_ref()
                    .context("looped layer missing message gates")?[slot]
                    .fp8
                    .as_ref()
                    .map(|f| &f[0])
                    .context("missing FP8 message gate down weight")
            };

            let mut layer_idx = 0usize;
            while layer_idx < looped {
                let take_layers = (looped - layer_idx).min(2);
                let take_slots = take_layers * MESSAGE_SLOTS;
                let slot_rows = take_slots * m;
                let cand_stride = slot_rows * rank;
                for c in 0..c_count {
                    let mut cand_slice =
                        bank_cand_down.slice_mut(c * cand_stride..(c + 1) * cand_stride);
                    let x_offset = c * mh;
                    if take_layers == 2 {
                        let (o0, mut r) = cand_slice.split_at_mut(mr);
                        let (o1, mut r) = r.split_at_mut(mr);
                        let (o2, mut r) = r.split_at_mut(mr);
                        let (o3, mut r) = r.split_at_mut(mr);
                        let (o4, mut r) = r.split_at_mut(mr);
                        let (o5, mut r) = r.split_at_mut(mr);
                        let (o6, o7) = r.split_at_mut(mr);
                        self.kernels.linear_fp8.gemm_quantized_strided(
                            &self.stream,
                            &mut [
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 0)?,
                                    x_offset,
                                    out: o0,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 1)?,
                                    x_offset,
                                    out: o1,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 2)?,
                                    x_offset,
                                    out: o2,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 3)?,
                                    x_offset,
                                    out: o3,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx + 1, 0)?,
                                    x_offset,
                                    out: o4,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx + 1, 1)?,
                                    x_offset,
                                    out: o5,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx + 1, 2)?,
                                    x_offset,
                                    out: o6,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx + 1, 3)?,
                                    x_offset,
                                    out: o7,
                                },
                            ],
                            m,
                            hidden,
                            hidden,
                            &p.gate.dense,
                        )?;
                    } else {
                        let (o0, mut r) = cand_slice.split_at_mut(mr);
                        let (o1, mut r) = r.split_at_mut(mr);
                        let (o2, o3) = r.split_at_mut(mr);
                        self.kernels.linear_fp8.gemm_quantized_strided(
                            &self.stream,
                            &mut [
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 0)?,
                                    x_offset,
                                    out: o0,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 1)?,
                                    x_offset,
                                    out: o1,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 2)?,
                                    x_offset,
                                    out: o2,
                                },
                                Fp8GemmQuantized {
                                    weight: gate_weight(layer_idx, 3)?,
                                    x_offset,
                                    out: o3,
                                },
                            ],
                            m,
                            hidden,
                            hidden,
                            &p.gate.dense,
                        )?;
                    }
                }
                let q_base = layer_idx * MESSAGE_SLOTS;
                self.kernels.routing.message_bank_combine_down_bf16(
                    &self.stream,
                    &bank_cand_down.slice(..c_count * cand_stride),
                    &bank_norm_probs
                        .slice(q_base * m * c_count..(q_base + take_slots) * m * c_count),
                    &mut gate_down_msg.slice_mut(q_base * mr..(q_base + take_slots) * mr),
                    slot_rows,
                    c_count,
                )?;
                layer_idx += take_layers;
            }
            return Ok(());
        }

        for layer_idx in 0..looped {
            let bank_view = bank_slice(
                &p.blocks,
                p.bank.as_ref(),
                p.max_blocks,
                p.bank_capacity,
                bank_rows,
                mh,
            );
            let [s0, s1, s2, s3]: [_; MESSAGE_SLOTS] = p
                .gate
                .dense
                .split_slots_range_mut(m, hidden, 0, MESSAGE_SLOTS)?
                .try_into()
                .ok()
                .context("expected 4 message bank dense slots")?;
            let [d0, d1, d2, d3] = [s0, s1, s2, s3].map(|(values, scales)| {
                Some(QuantNormDest {
                    out: None,
                    weight: None,
                    quant: QuantDest {
                        format: QuantFormat::Mxfp8,
                        values,
                        scales,
                        outer: None,
                    },
                })
            });
            self.depth_attention_quant_state(
                bank_view,
                p.bank_normed.partial_normalized(m, hidden),
                None,
                &self.weights.message_queries[layer_idx],
                None,
                Some(
                    p.message_probs
                        .slice_mut(layer_idx * probs_set..(layer_idx + 1) * probs_set),
                ),
                [d0, d1, d2, d3],
                hidden,
                0,
                m,
            )?;
            let gates = self.weights.layers[loops.core_start + layer_idx]
                .message_gates
                .as_ref()
                .context("looped layer missing message gates")?;
            let w0 = gates[0]
                .fp8
                .as_ref()
                .map(|f| &f[0])
                .context("missing FP8 message gate 0 down weight")?;
            let w1 = gates[1]
                .fp8
                .as_ref()
                .map(|f| &f[0])
                .context("missing FP8 message gate 1 down weight")?;
            let w2 = gates[2]
                .fp8
                .as_ref()
                .map(|f| &f[0])
                .context("missing FP8 message gate 2 down weight")?;
            let w3 = gates[3]
                .fp8
                .as_ref()
                .map(|f| &f[0])
                .context("missing FP8 message gate 3 down weight")?;
            let layer_base = layer_idx * MESSAGE_SLOTS * mr;
            let mut layer_out =
                gate_down_msg.slice_mut(layer_base..layer_base + MESSAGE_SLOTS * mr);
            let (o0, mut rest) = layer_out.split_at_mut(mr);
            let (o1, mut rest) = rest.split_at_mut(mr);
            let (o2, o3) = rest.split_at_mut(mr);
            self.kernels.linear_fp8.gemm_quantized_strided(
                &self.stream,
                &mut [
                    Fp8GemmQuantized {
                        weight: w0,
                        x_offset: 0,
                        out: o0,
                    },
                    Fp8GemmQuantized {
                        weight: w1,
                        x_offset: mh,
                        out: o1,
                    },
                    Fp8GemmQuantized {
                        weight: w2,
                        x_offset: 2 * mh,
                        out: o2,
                    },
                    Fp8GemmQuantized {
                        weight: w3,
                        x_offset: 3 * mh,
                        out: o3,
                    },
                ],
                m,
                hidden,
                hidden,
                &p.gate.dense,
            )?;
        }
        Ok(())
    }

    /// Computes a looped layer's 3 attention message weights and normalized message halves
    /// (offset `hidden` of each `2 * hidden` row), fusing MXFP8 quantization directly into
    /// `p.gate.dense` slots `0..3` when `prequant_message_gates` is active.
    fn message_bank_attn_inputs_rows(
        &self,
        p: &mut PrefillScratch,
        layer_idx: usize,
        m: usize,
    ) -> anyhow::Result<()> {
        let hidden = self.hidden();
        let mh = m * hidden;
        let bank_rows = p.bank_rows;
        let bank_view = bank_slice(
            &p.blocks,
            p.bank.as_ref(),
            p.max_blocks,
            p.bank_capacity,
            bank_rows,
            mh,
        );
        let queries = self.weights.message_queries[layer_idx].slice(..GATE_SLOTS * hidden);
        if self.prequant_message_gates(p.gate.invariant, m) {
            let [s0, s1, s2]: [_; GATE_SLOTS] = p
                .gate
                .dense
                .split_slots_range_mut(m, 2 * hidden, 0, GATE_SLOTS)?
                .try_into()
                .ok()
                .context("expected 3 message gate dense slots")?;
            let [d0, d1, d2] = [s0, s1, s2].map(|(values, scales)| {
                Some(QuantNormDest {
                    out: None,
                    weight: None,
                    quant: QuantDest {
                        format: QuantFormat::Mxfp8,
                        values,
                        scales,
                        outer: None,
                    },
                })
            });
            return self.depth_attention_quant_state(
                bank_view,
                p.bank_normed.partial_normalized(m, hidden),
                None,
                &queries,
                None,
                Some(rows_mut(
                    &mut p.message_probs,
                    m,
                    GATE_SLOTS * (bank_rows + 1),
                )),
                [d0, d1, d2, None],
                2 * hidden,
                hidden,
                m,
            );
        }
        let [g0, g1, g2, _] = &mut p.gate.inputs;
        let [d0, d1, d2] = [g0, g1, g2].map(|x| {
            Some(NormDest {
                out: strided_mut(x, m, 2 * hidden, hidden, hidden),
                weight: None,
            })
        });
        self.depth_attention_state(
            bank_view,
            p.bank_normed.partial_normalized(m, hidden),
            None,
            &queries,
            None,
            Some(rows_mut(
                &mut p.message_probs,
                m,
                GATE_SLOTS * (bank_rows + 1),
            )),
            [d0, d1, d2, None],
            2 * hidden,
            m,
        )
    }

    /// Computes a looped layer's MLP message weight and normalized message half (slot 3) in
    /// Phase C1 right before the MLP message gate, allowing `gate.inputs[3]` and `gate.dense`
    /// to live entirely inside Region B.
    fn message_bank_mlp_input_rows(
        &self,
        p: &mut PrefillScratch,
        layer_idx: usize,
        m: usize,
    ) -> anyhow::Result<()> {
        let hidden = self.hidden();
        let mh = m * hidden;
        let bank_rows = p.bank_rows;
        let bank_view = bank_slice(
            &p.blocks,
            p.bank.as_ref(),
            p.max_blocks,
            p.bank_capacity,
            bank_rows,
            mh,
        );
        let queries = self.weights.message_queries[layer_idx]
            .slice(GATE_SLOTS * hidden..MESSAGE_SLOTS * hidden);
        if self.prequant_message_gates(p.gate.invariant, m) {
            let mut slots = p.gate.dense.split_slots_range_mut(m, 2 * hidden, 0, 1)?;
            let (values, scales) = slots.pop().context("missing mlp message dense slot")?;
            return self.depth_attention_quant_state(
                bank_view,
                p.bank_normed.partial_normalized(m, hidden),
                None,
                &queries,
                None,
                Some(rows_mut(&mut p.message_probs, m, bank_rows + 1)),
                [
                    Some(QuantNormDest {
                        out: None,
                        weight: None,
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    }),
                    None,
                    None,
                    None,
                ],
                2 * hidden,
                hidden,
                m,
            );
        }
        self.depth_attention_state(
            bank_view,
            p.bank_normed.partial_normalized(m, hidden),
            None,
            &queries,
            None,
            Some(rows_mut(&mut p.message_probs, m, bank_rows + 1)),
            [
                Some(NormDest {
                    out: strided_mut(&mut p.gate.inputs[3], m, 2 * hidden, hidden, hidden),
                    weight: None,
                }),
                None,
                None,
                None,
            ],
            2 * hidden,
            m,
        )
    }

    /// Runs `attention_gate` + `W_o` output projection for non-invariant prefill, fusing
    /// `attention_gate_quant_mxfp8` directly into `dense` slot 0 when `W_o` uses FP8/MXFP8
    /// tensor cores.
    fn attention_gate_and_output_rows(
        &self,
        w: &LayerWeights,
        t: &mut AttentionRows,
        dense: &mut Fp8Rows,
        m: usize,
    ) -> anyhow::Result<()> {
        let q_dims = self.config.num_attention_heads * self.config.head_dim;
        let hidden = self.hidden();
        let attn_out = t.out.as_ref().context("prefill attention out missing")?;
        let use_fp8_o = self.prefill_dense == Products::Fp8 && m > 1;
        if use_fp8_o
            && self.prefill_dense_o == Products::Fp8
            && let Some(mxfp8_o) = w.mxfp8_o.as_ref()
        {
            let mut slots = dense.split_slots_mut(m, q_dims, 1)?;
            let (mut values, mut scales) = slots.pop().context("missing dense slot")?;
            self.kernels.elementwise.attention_gate_quant_mxfp8(
                &self.stream,
                &rows(attn_out, m, q_dims),
                &rows(&t.gate, m, q_dims),
                &mut values,
                &mut scales,
            )?;
            return self.kernels.linear_fp8.gemm_mxfp8_quantized(
                &self.stream,
                &mut [Mxfp8GemmQuantized {
                    weight: mxfp8_o,
                    x_offset: 0,
                    out: rows_mut(&mut t.proj, m, hidden),
                }],
                m,
                dense,
            );
        }
        if use_fp8_o && let Some(fp8_o) = w.fp8.as_ref().and_then(|f| f.o.as_ref()) {
            let mut slots = dense.split_slots_mut(m, q_dims, 1)?;
            let (mut values, mut scales) = slots.pop().context("missing dense slot")?;
            self.kernels.elementwise.attention_gate_quant_mxfp8(
                &self.stream,
                &rows(attn_out, m, q_dims),
                &rows(&t.gate, m, q_dims),
                &mut values,
                &mut scales,
            )?;
            return self.kernels.linear_fp8.gemm_quantized(
                &self.stream,
                &mut [Fp8GemmQuantized {
                    weight: fp8_o,
                    x_offset: 0,
                    out: rows_mut(&mut t.proj, m, hidden),
                }],
                m,
                dense,
            );
        }
        self.kernels.elementwise.attention_gate(
            &self.stream,
            &rows(attn_out, m, q_dims),
            &rows(&t.gate, m, q_dims),
            &mut rows_mut(&mut t.gated, m, q_dims),
        )?;
        self.gemm_rows(
            &mut [RowProduct {
                weight: w.attention.o.as_ref(),
                fp8: w.fp8.as_ref().and_then(|f| f.o.as_ref()),
                mxfp8: w.mxfp8_o.as_ref(),
                x: rows(&t.gated, m, q_dims),
                out: rows_mut(&mut t.proj, m, hidden),
            }],
            m,
            false,
            Some(dense),
        )
    }

    /// [`Ctx::attention_inputs`] for a chunk of `m` rows. Returns `(one_input, prequant_qkv)`:
    /// when `prequant_qkv` is true, MXFP8 attention inputs are already written into
    /// `a.gate.dense` slots `0..` (1 slot when `one_input`, 3 otherwise) directly from the
    /// RMSNorm epilogue, skipping `a.qkv_in` BF16 writes and `quantize_rows_mxfp8_dense`.
    #[expect(clippy::too_many_lines, reason = "follows attention_inputs")]
    fn attention_inputs_rows(
        &self,
        w: &LayerWeights,
        mut a: AttentionInputsRows<'_>,
        sliding: bool,
        m: usize,
    ) -> anyhow::Result<(bool, bool)> {
        let hidden = self.hidden();
        let mh = m * hidden;
        let norms: [&CudaSlice<bf16>; 3] = match &w.input_norms {
            InputNorms::Shared(norm) => [norm; 3],
            InputNorms::Separate { q, k, v } => [q, k, v],
        };
        let shared = matches!(w.input_norms, InputNorms::Shared(_));
        let prequant_gates = self.prequant_message_gates(a.gate.invariant, m);
        let prequant_qkv = self.prefill_dense == Products::Fp8
            && w.fp8.is_some()
            && if a.gate.invariant {
                (a.messages.is_none() && m >= BATCH_FP8_DENSE_MIN_ROWS) || prequant_gates
            } else {
                m > 1
            };
        let Some(query) = &w.attention_query else {
            ensure!(
                a.messages.is_none(),
                "layer without depth attention got messages"
            );
            let mut normed = a
                .normed
                .context("a layer without depth attention must start a block")?;
            self.unweighted_rms_norm_state(&a.x, &mut normed)?;
            if prequant_qkv {
                let mut slots = a.gate.dense.split_slots_mut(m, hidden, 1)?;
                let (values, scales) = slots.pop().context("missing dense slot")?;
                self.kernels.norm.rms_norm_quant(
                    &self.stream,
                    &a.x,
                    norms[0],
                    None,
                    QuantDest {
                        format: QuantFormat::Mxfp8,
                        values,
                        scales,
                        outer: None,
                    },
                    self.eps(),
                )?;
            } else {
                self.kernels.norm.rms_norm(
                    &self.stream,
                    &a.x,
                    norms[0],
                    &mut a.qkv_in[0].slice_mut(..mh),
                    self.eps(),
                )?;
            }
            return Ok((true, prequant_qkv));
        };
        let count = if sliding { 1 } else { 3 };
        ensure!(
            shared == (count == 1),
            "shared input norms must go with one depth-attention query"
        );
        if a.messages.is_none() && prequant_qkv {
            let dests = if shared {
                let mut slots = a.gate.dense.split_slots_mut(m, hidden, 1)?;
                let (values, scales) = slots.pop().context("missing dense slot")?;
                [
                    Some(QuantNormDest {
                        out: None,
                        weight: Some(norms[0]),
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    }),
                    None,
                    None,
                    None,
                ]
            } else {
                let [s0, s1, s2]: [_; 3] = a
                    .gate
                    .dense
                    .split_slots_mut(m, hidden, 3)?
                    .try_into()
                    .ok()
                    .context("expected 3 dense slots")?;
                let [d0, d1, d2] = [(s0, norms[0]), (s1, norms[1]), (s2, norms[2])].map(
                    |((values, scales), norm)| {
                        Some(QuantNormDest {
                            out: None,
                            weight: Some(norm),
                            quant: QuantDest {
                                format: QuantFormat::Mxfp8,
                                values,
                                scales,
                                outer: None,
                            },
                        })
                    },
                );
                [d0, d1, d2, None]
            };
            self.depth_attention_quant_state(
                a.states,
                RowsPartial::Bf16(a.x),
                a.normed,
                query,
                None,
                None,
                dests,
                hidden,
                0,
                m,
            )?;
            return Ok((shared, true));
        }
        let split_down = a
            .messages
            .as_ref()
            .is_some_and(|am| am.gate_down_msg.is_some());
        let single_slot_phase_a = !a.gate.invariant && !prequant_gates && a.messages.is_some();
        if a.messages.is_some() && prequant_gates {
            if split_down {
                let dests = if shared {
                    let mut slots = a.gate.dense.split_slots_mut(m, hidden, 1)?;
                    let (values, scales) =
                        slots.pop().context("missing attention gate dense slot")?;
                    [
                        Some(QuantNormDest {
                            out: None,
                            weight: None,
                            quant: QuantDest {
                                format: QuantFormat::Mxfp8,
                                values,
                                scales,
                                outer: None,
                            },
                        }),
                        None,
                        None,
                        None,
                    ]
                } else {
                    let [s0, s1, s2]: [_; 3] = a
                        .gate
                        .dense
                        .split_slots_mut(m, hidden, GATE_SLOTS)?
                        .try_into()
                        .ok()
                        .context("expected 3 attention gate dense slots")?;
                    let [d0, d1, d2] = [s0, s1, s2].map(|(values, scales)| {
                        Some(QuantNormDest {
                            out: None,
                            weight: None,
                            quant: QuantDest {
                                format: QuantFormat::Mxfp8,
                                values,
                                scales,
                                outer: None,
                            },
                        })
                    });
                    [d0, d1, d2, None]
                };
                self.depth_attention_quant_state(
                    a.states,
                    RowsPartial::Bf16(a.x),
                    a.normed,
                    query,
                    Some(a.inputs.slice_mut(m * count * hidden)),
                    None,
                    dests,
                    hidden,
                    0,
                    m,
                )?;
            } else {
                let [s0, s1, s2]: [_; 3] = a
                    .gate
                    .dense
                    .split_slots_range_mut(m, 2 * hidden, 0, GATE_SLOTS)?
                    .try_into()
                    .ok()
                    .context("expected 3 attention gate dense slots")?;
                let [d0, d1, d2] = [s0, s1, s2].map(|(values, scales)| {
                    Some(QuantNormDest {
                        out: None,
                        weight: None,
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    })
                });
                self.depth_attention_quant_state(
                    a.states,
                    RowsPartial::Bf16(a.x),
                    a.normed,
                    query,
                    Some(a.inputs.slice_mut(m * count * hidden)),
                    None,
                    [d0, d1, d2, None],
                    2 * hidden,
                    0,
                    m,
                )?;
            }
        } else if single_slot_phase_a {
            // Non-invariant prefill without fused MXFP8 message-gate prequantization reuses a
            // single `gate.inputs[0]` slot across Q, K, V to cut Phase A arena footprint by 36 MiB.
            self.depth_attention_state(
                a.states.slice(),
                RowsPartial::Bf16(a.x.slice(..)),
                a.normed,
                query,
                Some(a.inputs.slice_mut(m * count * hidden)),
                None,
                [
                    Some(NormDest {
                        out: strided_mut(&mut a.gate.inputs[0], m, 2 * hidden, 0, hidden),
                        weight: None,
                    }),
                    None,
                    None,
                    None,
                ],
                2 * hidden,
                m,
            )?;
            let am = a.messages.as_mut().context("missing attention messages")?;
            let candidates = am.bank_rows + 1;
            let mr = m * self.config.loop_config.gate_rank;
            for slot in 0..GATE_SLOTS {
                if !shared && slot > 0 {
                    let q_slot = query.slice(slot * hidden..(slot + 1) * hidden);
                    self.depth_attention_state(
                        a.states.slice(),
                        RowsPartial::Bf16(a.x.slice(..)),
                        None,
                        &q_slot,
                        None,
                        None,
                        [
                            Some(NormDest {
                                out: strided_mut(&mut a.gate.inputs[0], m, 2 * hidden, 0, hidden),
                                weight: None,
                            }),
                            None,
                            None,
                            None,
                        ],
                        2 * hidden,
                        m,
                    )?;
                }
                let msg_q = self.weights.message_queries[am.looped.0]
                    .slice(slot * hidden..(slot + 1) * hidden);
                self.depth_attention_state(
                    am.bank.slice(),
                    am.bank_normed.partial_normalized(m, hidden),
                    None,
                    &msg_q,
                    None,
                    Some(
                        am.message_probs
                            .slice_mut(slot * m * candidates..(slot + 1) * m * candidates),
                    ),
                    [
                        Some(NormDest {
                            out: strided_mut(&mut a.gate.inputs[0], m, 2 * hidden, hidden, hidden),
                            weight: None,
                        }),
                        None,
                        None,
                        None,
                    ],
                    2 * hidden,
                    m,
                )?;
                self.gemm_rows(
                    &mut [RowProduct {
                        weight: am.gates[slot].down.as_ref(),
                        fp8: am.gates[slot].fp8.as_ref().map(|f| &f[0]),
                        mxfp8: None,
                        x: rows(&a.gate.inputs[0], m, 2 * hidden),
                        out: a.gate.down.slice_mut(slot * mr..(slot + 1) * mr),
                    }],
                    m,
                    false,
                    Some(&mut a.gate.dense),
                )?;
            }
        } else {
            let [g0, g1, g2, _] = &mut a.gate.inputs;
            let [q0, q1, q2] = &mut *a.qkv_in;
            let (dests, dst_stride) = if a.messages.is_some() {
                (
                    [g0, g1, g2].map(|g| {
                        Some(NormDest {
                            out: strided_mut(g, m, 2 * hidden, 0, hidden),
                            weight: None,
                        })
                    }),
                    2 * hidden,
                )
            } else if shared {
                (
                    [
                        Some(NormDest {
                            out: q0.slice_mut(..mh),
                            weight: Some(norms[0]),
                        }),
                        None,
                        None,
                    ],
                    hidden,
                )
            } else {
                (
                    [(q0, norms[0]), (q1, norms[1]), (q2, norms[2])].map(|(q, norm)| {
                        Some(NormDest {
                            out: q.slice_mut(..mh),
                            weight: Some(norm),
                        })
                    }),
                    hidden,
                )
            };
            let [d0, d1, d2] = dests;
            self.depth_attention_state(
                a.states,
                RowsPartial::Bf16(a.x),
                a.normed,
                query,
                a.messages
                    .is_some()
                    .then(|| a.inputs.slice_mut(m * count * hidden)),
                None,
                [d0, d1, d2, None],
                dst_stride,
                m,
            )?;
        }
        let Some(am) = a.messages else {
            return Ok((shared, false));
        };
        let gates = am.gates;
        let mut messages = Messages::new(
            am.bank,
            am.bank_rows,
            am.bank_normed,
            am.message_probs,
            am.message_x,
            am.gate_down_msg,
            m,
            hidden,
            self.config.loop_config.gate_rank,
            GATE_SLOTS,
            am.looped,
        );
        messages.probs_planar = single_slot_phase_a;
        // The three gates of the attention inputs, each into its input norm (or fused directly
        // into `a.gate.dense` MXFP8 slots when `prequant_qkv` is set).
        let [q0, q1, q2] = &mut *a.qkv_in;
        let gate_norms = if prequant_qkv {
            GateNorms::DenseFp8(vec![norms[0], norms[1], norms[2]])
        } else {
            GateNorms::Bf16(
                [norms[0], norms[1], norms[2]]
                    .into_iter()
                    .zip([q0, q1, q2])
                    .map(|(norm, q)| (norm, q.slice_mut(..mh)))
                    .collect(),
            )
        };
        self.message_gate_rows(
            &gates[..GATE_SLOTS],
            a.gate,
            0,
            GateState::Attention {
                inputs: a.inputs,
                shared,
            },
            &messages,
            gate_norms,
            m,
        )?;
        Ok((false, prequant_qkv))
    }

    /// Runs the attention input projections directly from MXFP8 activations already written
    /// into `dense` slots `0..` (1 slot when `one_input`, 3 otherwise).
    fn attention_input_projections_quant(
        &self,
        w: &LayerWeights,
        t: &mut AttentionRows,
        dense: &Fp8Rows,
        one_input: bool,
        m: usize,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let a = &w.attention;
        let hidden = self.hidden();
        let q_dims = cfg.num_attention_heads * cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dims = cfg.num_attention_heads * cfg.d_rel;
        let heads = cfg.num_attention_heads;
        let taps = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let fp8 = w
            .fp8
            .as_ref()
            .context("prequantized attention inputs need FP8 weights")?;
        let q_off = 0usize;
        let k_off = if one_input { 0 } else { m * hidden };
        let v_off = if one_input { 0 } else { 2 * m * hidden };
        let mut gemms = vec![
            Fp8GemmQuantized {
                weight: &fp8.inputs[0],
                x_offset: q_off,
                out: rows_mut(&mut t.q_raw, m, q_dims),
            },
            Fp8GemmQuantized {
                weight: &fp8.inputs[1],
                x_offset: q_off,
                out: rows_mut(&mut t.r_raw, m, rel_dims),
            },
            Fp8GemmQuantized {
                weight: &fp8.inputs[2],
                x_offset: q_off,
                out: rows_mut(&mut t.gate, m, q_dims),
            },
            Fp8GemmQuantized {
                weight: &fp8.inputs[3],
                x_offset: q_off,
                out: rows_mut(&mut t.sinks, m, heads),
            },
            Fp8GemmQuantized {
                weight: &fp8.inputs[4],
                x_offset: k_off,
                out: rows_mut(&mut t.k_raw, m, kv_dims),
            },
            Fp8GemmQuantized {
                weight: &fp8.inputs[5],
                x_offset: v_off,
                out: rows_mut(&mut t.v_raw, m, kv_dims),
            },
        ];
        if matches!(&a.kv_conv, KvConv::Dynamic { .. }) {
            gemms.push(Fp8GemmQuantized {
                weight: &fp8.inputs[6],
                x_offset: k_off,
                out: rows_mut(&mut t.k_dynamic, m, taps),
            });
            gemms.push(Fp8GemmQuantized {
                weight: &fp8.inputs[7],
                x_offset: v_off,
                out: rows_mut(&mut t.v_dynamic, m, taps),
            });
        }
        self.kernels
            .linear_fp8
            .gemm_quantized(&self.stream, &mut gemms, m, dense)
    }

    /// [`Ctx::attention`] for a chunk of `m` rows. `start` holds the first row's position.
    /// With `batch`, each row is the next token of its own sequence instead, with the
    /// caches, conv states and position `batch` gives; `state` then only gives the cache's
    /// size and format. When `prequant_qkv` is `Some(one_input)`, `dense` already holds the
    /// MXFP8 inputs. With `tree`, rows form a speculative tree whose K/V are staged.
    #[expect(
        clippy::too_many_arguments,
        reason = "the attention inputs and outputs"
    )]
    #[expect(clippy::too_many_lines, reason = "follows Ctx::attention op by op")]
    fn attention_block_rows(
        &self,
        state: &mut VisitState,
        t: &mut AttentionRows,
        dense: &mut Fp8Rows,
        start: &CudaSlice<u32>,
        w: &LayerWeights,
        sliding: bool,
        [q_in, k_in, v_in]: [CudaView<'_, bf16>; 3],
        prequant_qkv: Option<bool>,
        m: usize,
        batch: Option<&BatchRows<'_>>,
        tree: Option<TreeAttentionVisit<'_>>,
        shift_kv: bool,
    ) -> anyhow::Result<()> {
        fn product<'a>(
            (weight, fp8): (Option<&'a CudaSlice<bf16>>, Option<&'a Fp8Matrix>),
            x: &'a CudaView<'_, bf16>,
            out: CudaViewMut<'a, bf16>,
        ) -> RowProduct<'a> {
            RowProduct {
                weight,
                fp8,
                mxfp8: None,
                x: x.slice(..),
                out,
            }
        }
        let cfg = &self.config;
        let a = &w.attention;
        let hidden = self.hidden();
        let q_dims = cfg.num_attention_heads * cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dims = cfg.num_attention_heads * cfg.d_rel;
        let heads = cfg.num_attention_heads;
        let taps = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let invariant = t.invariant;
        // Up to STEP_ROWS rows, and in a batched step, `attention_post_rows` also computes
        // the relative bias, and the kernel that ends the visit shifts the conv states.
        let step = m <= STEP_ROWS || batch.is_some();
        if let Some(one_input) = prequant_qkv {
            self.attention_input_projections_quant(w, t, dense, one_input, m)?;
        } else {
            // The FP8 copies in `input_projections` order, which the multi-row products read.
            let fp8 = |i: usize| w.fp8.as_ref().map(|f| &f.inputs[i]);

            let mut products = vec![
                product(
                    (a.q.as_ref(), fp8(0)),
                    &q_in,
                    rows_mut(&mut t.q_raw, m, q_dims),
                ),
                product(
                    (a.r.as_ref(), fp8(1)),
                    &q_in,
                    rows_mut(&mut t.r_raw, m, rel_dims),
                ),
                product(
                    (a.gate.as_ref(), fp8(2)),
                    &q_in,
                    rows_mut(&mut t.gate, m, q_dims),
                ),
                product(
                    (a.sink.as_ref(), fp8(3)),
                    &q_in,
                    rows_mut(&mut t.sinks, m, heads),
                ),
                product(
                    (a.k.as_ref(), fp8(4)),
                    &k_in,
                    rows_mut(&mut t.k_raw, m, kv_dims),
                ),
                product(
                    (a.v.as_ref(), fp8(5)),
                    &v_in,
                    rows_mut(&mut t.v_raw, m, kv_dims),
                ),
            ];
            if let KvConv::Dynamic { k_proj, v_proj, .. } = &a.kv_conv {
                products.push(product(
                    (k_proj.as_ref(), fp8(6)),
                    &k_in,
                    rows_mut(&mut t.k_dynamic, m, taps),
                ));
                products.push(product(
                    (v_proj.as_ref(), fp8(7)),
                    &v_in,
                    rows_mut(&mut t.v_dynamic, m, taps),
                ));
            }
            self.gemm_rows(&mut products, m, invariant, Some(&mut *dense))?;
        }

        let conv = match &a.kv_conv {
            KvConv::Static { k, v } => KvConvWeights::Static { k, v },
            KvConv::Dynamic {
                k_static, v_static, ..
            } => KvConvWeights::Dynamic {
                k_dynamic: rows(&t.k_dynamic, m, taps),
                v_dynamic: rows(&t.v_dynamic, m, taps),
                k_static,
                v_static,
            },
        };
        let post_args = AttentionPostRows {
            k_raw: rows(&t.k_raw, m, kv_dims),
            v_raw: rows(&t.v_raw, m, kv_dims),
            conv,
            k_state: &state.conv[0],
            v_state: &state.conv[1],
            q_raw: rows(&t.q_raw, m, q_dims),
            q_scale: &a.q_clip_scale,
            r_raw: rows(&t.r_raw, m, rel_dims),
            r_scale: &a.rel_clip_scale,
            k: rows_mut(&mut t.k, m, kv_dims),
            v: rows_mut(&mut t.v, m, kv_dims),
            q: rows_mut(&mut t.q, m, q_dims),
            r: rows_mut(&mut t.r, m, rel_dims),
            log_scale: (!sliding).then_some((
                start.as_view(),
                cfg.log_scaling_alpha,
                cfg.log_scaling_n_floor as f32,
            )),
            qk_threshold: cfg.qk_l2_clip_threshold,
            rel_threshold: cfg.rel_l2_clip_threshold,
            eps: self.eps(),
            bias: step.then(|| {
                (
                    &a.rel_table,
                    rows_mut(&mut t.bias, m, heads * cfg.rel_extent),
                )
            }),
            batch,
        };
        let fused_kv_round_mode = if state.round
            && tree.is_none()
            && batch.is_none()
            && step
            && !self.kv_rounding.rotate
            && self.kv_rounding.recent == 0
        {
            match self.kv_rounding.quant {
                attention::KvQuant::Nvfp4 => 1,
                attention::KvQuant::Nvfp4G32 => 4,
                _ => 0,
            }
        } else {
            0
        };
        if let Some(tv) = &tree {
            self.kernels.norm.attention_post_rows_tree(
                &self.stream,
                post_args,
                tv.conv_anc,
                tv.depth,
                m,
            )?;
        } else {
            self.kernels.norm.attention_post_rows_rounded(
                &self.stream,
                post_args,
                m,
                fused_kv_round_mode,
            )?;
        }
        if shift_kv {
            let [k_state, v_state, ..] = &mut state.conv;
            self.kernels.conv.shift_state(
                &self.stream,
                &rows(&t.k_raw, m, kv_dims),
                k_state,
                kv_dims,
                m,
            )?;
            self.kernels.conv.shift_state(
                &self.stream,
                &rows(&t.v_raw, m, kv_dims),
                v_state,
                kv_dims,
                m,
            )?;
        }
        let fuse_bias = !step && !invariant && batch.is_none() && tree.is_none() && m > 1;
        if !step && !fuse_bias {
            self.kernels.attention.relative_bias_rows(
                &self.stream,
                &rows(&t.r, m, rel_dims),
                &a.rel_table,
                &mut rows_mut(&mut t.bias, m, heads * cfg.rel_extent),
            )?;
        }

        if state.round && fused_kv_round_mode == 0 {
            self.kernels.attention.round_rows(
                &self.stream,
                &mut rows_mut(&mut t.k, m, kv_dims),
                &mut rows_mut(&mut t.v, m, kv_dims),
                m,
                self.kv_rounding,
            )?;
        }
        if let Some(batch) = batch {
            ensure!(invariant, "a batched step runs the invariant kernels");
            let attn_rows = t
                .rows
                .as_mut()
                .context("invariant attention rows scratch missing")?;
            self.kernels.attention.attention_batch(
                &self.stream,
                &rows(&t.q, m, q_dims),
                &rows(&t.k, m, kv_dims),
                &rows(&t.v, m, kv_dims),
                &state.kv,
                batch,
                m,
                &rows(&t.bias, m, heads * cfg.rel_extent),
                &rows(&t.sinks, m, heads),
                Some(&rows(&t.gate, m, q_dims)),
                attn_rows,
                &mut rows_mut(&mut t.gated, m, q_dims),
            )?;
        } else if let Some(tv) = tree {
            ensure!(invariant, "a tree verify runs the invariant kernels");
            let attn_rows = t
                .rows
                .as_mut()
                .context("invariant attention rows scratch missing")?;
            self.kernels.attention.attention_rows_tree(
                &self.stream,
                &rows(&t.q, m, q_dims),
                &rows(&t.k, m, kv_dims),
                &rows(&t.v, m, kv_dims),
                &state.kv,
                start,
                m,
                &rows(&t.bias, m, heads * cfg.rel_extent),
                &rows(&t.sinks, m, heads),
                Some(&rows(&t.gate, m, q_dims)),
                attn_rows,
                &mut rows_mut(&mut t.gated, m, q_dims),
                tv.depth,
                tv.attn_anc,
                tv.k_stage,
                tv.v_stage,
            )?;
        } else if invariant {
            let attn_rows = t
                .rows
                .as_mut()
                .context("invariant attention rows scratch missing")?;
            self.kernels.attention.attention_rows(
                &self.stream,
                &rows(&t.q, m, q_dims),
                &rows(&t.k, m, kv_dims),
                &rows(&t.v, m, kv_dims),
                &mut state.kv,
                start,
                m,
                &rows(&t.bias, m, heads * cfg.rel_extent),
                &rows(&t.sinks, m, heads),
                Some(&rows(&t.gate, m, q_dims)),
                attn_rows,
                &mut rows_mut(&mut t.gated, m, q_dims),
            )?;
        } else {
            let partials = t
                .partials
                .as_mut()
                .context("prefill attention partials missing")?;
            let attn_out = t.out.as_mut().context("prefill attention out missing")?;
            if fuse_bias {
                self.kernels.attention.prefill_attention_fused_bias(
                    &self.stream,
                    &rows(&t.q, m, q_dims),
                    &rows(&t.k, m, kv_dims),
                    &rows(&t.v, m, kv_dims),
                    &mut state.kv,
                    start,
                    m,
                    &rows(&t.r, m, rel_dims),
                    &a.rel_table_t,
                    cfg.rel_extent,
                    &rows(&t.sinks, m, heads),
                    partials,
                    &mut rows_mut(attn_out, m, q_dims),
                    self.chunk_attention,
                )?;
            } else {
                self.attention_rows(
                    &rows(&t.q, m, q_dims),
                    &rows(&t.k, m, kv_dims),
                    &rows(&t.v, m, kv_dims),
                    &mut state.kv,
                    start,
                    m,
                    &rows(&t.bias, m, heads * cfg.rel_extent),
                    &rows(&t.sinks, m, heads),
                    partials,
                    &mut rows_mut(attn_out, m, q_dims),
                )?;
            }
            return self.attention_gate_and_output_rows(w, t, dense, m);
        }
        self.gemm_rows(
            &mut [RowProduct {
                weight: a.o.as_ref(),
                fp8: w.fp8.as_ref().and_then(|f| f.o.as_ref()),
                mxfp8: w.mxfp8_o.as_ref(),
                x: rows(&t.gated, m, q_dims),
                out: rows_mut(&mut t.proj, m, hidden),
            }],
            m,
            invariant,
            Some(&mut *dense),
        )
    }

    /// [`Ctx::message_gate`] for a chunk of `m` rows and the gates of slots
    /// `first .. first + g.len()`, one, or three at once. Each gate normalizes its output
    /// according to `norms`.
    #[expect(clippy::too_many_arguments, reason = "the gates' inputs and outputs")]
    #[expect(
        clippy::too_many_lines,
        reason = "handles 1-slot, 3-slot batched, and fused quant epilogues"
    )]
    fn message_gate_rows(
        &self,
        weights: &[MessageGateWeights],
        t: &mut GateRows,
        first: usize,
        state: GateState<'_>,
        messages: &Messages<'_>,
        norms: GateNorms<'_>,
        m: usize,
    ) -> anyhow::Result<()> {
        let hidden = self.hidden();
        let rank = self.config.loop_config.gate_rank;
        let mh = m * hidden;
        let mr = m * rank;
        let n = weights.len();
        let invariant = t.invariant;
        let norm_count = match &norms {
            GateNorms::Bf16(v) => v.len(),
            GateNorms::DenseFp8(v) => v.len(),
            GateNorms::Quant { .. } => 1,
        };
        ensure!(n == norm_count, "{n} gates with {norm_count} norms");
        if invariant && !self.prequant_message_gates(invariant, m) {
            let GateNorms::Bf16(norms) = norms else {
                anyhow::bail!("invariant message gates write BF16 outputs");
            };
            let (state_view, h_stride, h_slot_stride) = match state {
                GateState::Single(StateView::F32(view)) => (view, hidden, 0),
                GateState::Attention {
                    inputs: StateArena::F32(inputs),
                    shared,
                } => (
                    inputs.slice(..),
                    if shared { hidden } else { GATE_SLOTS * hidden },
                    if shared { 0 } else { hidden },
                ),
                _ => unreachable!("invariant chunks always use F32 state buffers"),
            };
            // One launch for the gates: down projections, outputs and norms, as below.
            return self.message_gate_launch(
                weights,
                t,
                first,
                (state_view, h_stride, h_slot_stride),
                messages,
                norms,
                m,
            );
        }
        if !messages.probs_planar {
            let mut down = t.down.slice_mut(..n * mr);
            if self.prequant_message_gates(invariant, m) {
                let split_down = messages.down_msg.is_some();
                match n {
                    1 => {
                        let weight = weights[0]
                            .fp8
                            .as_ref()
                            .map(|f| &f[0])
                            .context("prequantized message gate needs FP8 down weight")?;
                        if split_down {
                            self.kernels.linear_fp8.gemm_quantized_strided(
                                &self.stream,
                                &mut [Fp8GemmQuantized {
                                    weight,
                                    x_offset: 0,
                                    out: down.slice_mut(..),
                                }],
                                m,
                                hidden,
                                0,
                                &t.dense,
                            )?;
                        } else {
                            self.kernels.linear_fp8.gemm_quantized(
                                &self.stream,
                                &mut [Fp8GemmQuantized {
                                    weight,
                                    x_offset: 0,
                                    out: down.slice_mut(..),
                                }],
                                m,
                                &t.dense,
                            )?;
                        }
                    }
                    3 => {
                        let (d0, mut rest) = down.split_at_mut(mr);
                        let (d1, d2) = rest.split_at_mut(mr);
                        let w0 = weights[0]
                            .fp8
                            .as_ref()
                            .map(|f| &f[0])
                            .context("prequantized message gate 0 needs FP8 down weight")?;
                        let w1 = weights[1]
                            .fp8
                            .as_ref()
                            .map(|f| &f[0])
                            .context("prequantized message gate 1 needs FP8 down weight")?;
                        let w2 = weights[2]
                            .fp8
                            .as_ref()
                            .map(|f| &f[0])
                            .context("prequantized message gate 2 needs FP8 down weight")?;
                        if split_down {
                            let shared_h =
                                matches!(state, GateState::Attention { shared: true, .. });
                            let [x0, x1, x2] = if shared_h { [0, 0, 0] } else { [0, mh, 2 * mh] };
                            self.kernels.linear_fp8.gemm_quantized_strided(
                                &self.stream,
                                &mut [
                                    Fp8GemmQuantized {
                                        weight: w0,
                                        x_offset: x0,
                                        out: d0,
                                    },
                                    Fp8GemmQuantized {
                                        weight: w1,
                                        x_offset: x1,
                                        out: d1,
                                    },
                                    Fp8GemmQuantized {
                                        weight: w2,
                                        x_offset: x2,
                                        out: d2,
                                    },
                                ],
                                m,
                                hidden,
                                0,
                                &t.dense,
                            )?;
                        } else {
                            let slot_vals = m * 2 * hidden;
                            self.kernels.linear_fp8.gemm_quantized(
                                &self.stream,
                                &mut [
                                    Fp8GemmQuantized {
                                        weight: w0,
                                        x_offset: 0,
                                        out: d0,
                                    },
                                    Fp8GemmQuantized {
                                        weight: w1,
                                        x_offset: slot_vals,
                                        out: d1,
                                    },
                                    Fp8GemmQuantized {
                                        weight: w2,
                                        x_offset: 2 * slot_vals,
                                        out: d2,
                                    },
                                ],
                                m,
                                &t.dense,
                            )?;
                        }
                    }
                    _ => anyhow::bail!("{n} gates; one or three run at once"),
                }
            } else {
                match n {
                    1 => self.gemm_rows(
                        &mut [RowProduct {
                            weight: weights[0].down.as_ref(),
                            fp8: weights[0].fp8.as_ref().map(|f| &f[0]),
                            mxfp8: None,
                            x: rows(&t.inputs[first], m, 2 * hidden),
                            out: down.slice_mut(..),
                        }],
                        m,
                        invariant,
                        Some(&mut t.dense),
                    )?,
                    3 if !crate::BLOCK_SCALED_MMA => {
                        let (d0, mut rest) = down.split_at_mut(mr);
                        let (d1, d2) = rest.split_at_mut(mr);
                        for (i, d_out) in [d0, d1, d2].into_iter().enumerate() {
                            self.gemm_rows(
                                &mut [RowProduct {
                                    weight: weights[i].down.as_ref(),
                                    fp8: weights[i].fp8.as_ref().map(|f| &f[0]),
                                    mxfp8: None,
                                    x: rows(&t.inputs[first + i], m, 2 * hidden),
                                    out: d_out,
                                }],
                                m,
                                invariant,
                                Some(&mut t.dense),
                            )?;
                        }
                    }
                    3 => {
                        let (d0, mut rest) = down.split_at_mut(mr);
                        let (d1, d2) = rest.split_at_mut(mr);
                        let [x0, x1, x2] =
                            [0, 1, 2].map(|i| rows(&t.inputs[first + i], m, 2 * hidden));
                        self.gemm_rows(
                            &mut [
                                RowProduct {
                                    weight: weights[0].down.as_ref(),
                                    fp8: weights[0].fp8.as_ref().map(|f| &f[0]),
                                    mxfp8: None,
                                    x: x0,
                                    out: d0,
                                },
                                RowProduct {
                                    weight: weights[1].down.as_ref(),
                                    fp8: weights[1].fp8.as_ref().map(|f| &f[0]),
                                    mxfp8: None,
                                    x: x1,
                                    out: d1,
                                },
                                RowProduct {
                                    weight: weights[2].down.as_ref(),
                                    fp8: weights[2].fp8.as_ref().map(|f| &f[0]),
                                    mxfp8: None,
                                    x: x2,
                                    out: d2,
                                },
                            ],
                            m,
                            invariant,
                            Some(&mut t.dense),
                        )?;
                    }
                    _ => anyhow::bail!("{n} gates; one or three run at once"),
                }
            }
        }
        let candidates = messages.bank.len() / mh + 1;
        let (probs_stride, probs_slot_offset) = if messages.probs_planar {
            (candidates, m * candidates)
        } else {
            (messages.probs_slots * candidates, candidates)
        };
        let prob_base = if messages.down_msg.is_some() {
            first
        } else {
            0
        };
        if let (StateView::F32(bank_f32), StateView::F32(normed_f32), StateArena::F32(out_f32)) =
            (&messages.bank, &messages.normed, &mut t.out)
        {
            if n == GATE_SLOTS
                && let GateState::Attention {
                    inputs: StateArena::F32(inputs),
                    shared,
                } = state
            {
                let bank_view = bank_f32.slice(..);
                let down_bias_3 = messages.down_msg.as_ref().map(|dm| {
                    [
                        dm[first].slice(..),
                        dm[first + 1].slice(..),
                        dm[first + 2].slice(..),
                    ]
                });
                let run_gate3 = |buffers: &mut GateOut3Buffers<'_>| match norms {
                    GateNorms::Bf16(norms) => {
                        let [(n0, o0), (n1, o1), (n2, o2)]: [_; GATE_SLOTS] = norms
                            .try_into()
                            .ok()
                            .context("expected 3 BF16 gate norms")?;
                        let mut slots =
                            [(0, n0, o0), (1, n1, o1), (2, n2, o2)].map(|(i, norm, normed)| {
                                GateOut3Slot {
                                    down: t.down.slice(i * mr..(i + 1) * mr),
                                    forget: &weights[i].forget,
                                    gain: &weights[i].gain,
                                    probs: Some(
                                        messages.probs.slice((prob_base + i) * probs_slot_offset..),
                                    ),
                                    norm_weight: norm,
                                    normed: Some(normed),
                                    q_values: None,
                                    q_scales: None,
                                }
                            });
                        self.kernels.misc.message_gate_out_rows_3(
                            &self.stream,
                            &mut slots,
                            down_bias_3.as_ref(),
                            buffers,
                            (normed_f32, hidden),
                            Some(&bank_view),
                            probs_stride,
                            None,
                            self.eps(),
                            m,
                        )
                    }
                    GateNorms::DenseFp8(norm_weights) => {
                        let [(v0, s0), (v1, s1), (v2, s2)]: [_; GATE_SLOTS] = t
                            .dense
                            .split_slots_mut(m, hidden, GATE_SLOTS)?
                            .try_into()
                            .ok()
                            .context("expected 3 dense slots")?;
                        let mut slots =
                            [(0, v0, s0), (1, v1, s1), (2, v2, s2)].map(|(i, values, scales)| {
                                GateOut3Slot {
                                    down: t.down.slice(i * mr..(i + 1) * mr),
                                    forget: &weights[i].forget,
                                    gain: &weights[i].gain,
                                    probs: Some(
                                        messages.probs.slice((prob_base + i) * probs_slot_offset..),
                                    ),
                                    norm_weight: norm_weights[i],
                                    normed: None,
                                    q_values: Some(values),
                                    q_scales: Some(scales),
                                }
                            });
                        self.kernels.misc.message_gate_out_rows_3(
                            &self.stream,
                            &mut slots,
                            down_bias_3.as_ref(),
                            buffers,
                            (normed_f32, hidden),
                            Some(&bank_view),
                            probs_stride,
                            Some(QuantFormat::Mxfp8),
                            self.eps(),
                            m,
                        )
                    }
                    GateNorms::Quant { .. } => unreachable!("3 gates cannot use single Quant"),
                };
                if shared {
                    let (h_slice, mut rest) = inputs.split_at_mut(mh);
                    let (out1, mut rest2) = rest.split_at_mut(mh);
                    let out2 = rest2.slice_mut(..mh);
                    let out0 = rows_mut(out_f32, m, hidden);
                    let mut buffers = GateOut3Buffers::Shared {
                        h: h_slice.slice(..),
                        out: [out0, out1, out2],
                    };
                    return run_gate3(&mut buffers);
                }
                let mut buffers = GateOut3Buffers::InPlace {
                    h_and_out: inputs.slice_mut(..GATE_SLOTS * mh),
                };
                return run_gate3(&mut buffers);
            }
            let (state_view, h_stride, h_slot_stride) = match state {
                GateState::Single(StateView::F32(view)) => (view, hidden, 0),
                GateState::Attention {
                    inputs: StateArena::F32(inputs),
                    shared,
                } => (
                    inputs.slice(..),
                    if shared { hidden } else { GATE_SLOTS * hidden },
                    if shared { 0 } else { hidden },
                ),
                _ => unreachable!("invariant prefill message gates use F32 state buffers"),
            };
            match norms {
                GateNorms::Bf16(norms) => {
                    for (i, (w, (norm, mut normed))) in weights.iter().zip(norms).enumerate() {
                        self.kernels.misc.message_gate_out_rows(
                            &self.stream,
                            &t.down.slice(i * mr..(i + 1) * mr),
                            messages.down_msg.as_ref().map(|dm| &dm[first + i]),
                            &w.forget,
                            &w.gain,
                            (&state_view.slice(i * h_slot_stride..), h_stride),
                            (normed_f32, hidden),
                            Some(&MessageMix {
                                blocks: bank_f32.slice(..),
                                probs: messages.probs.slice((prob_base + i) * candidates..),
                                probs_stride,
                            }),
                            &mut rows_mut(out_f32, m, hidden),
                            Some((norm, &mut normed)),
                            self.eps(),
                            m,
                        )?;
                    }
                }
                GateNorms::DenseFp8(norm_weights) => {
                    let slots = t.dense.split_slots_mut(m, hidden, n)?;
                    for (i, ((w, norm), (values, scales))) in
                        weights.iter().zip(norm_weights).zip(slots).enumerate()
                    {
                        self.kernels.misc.message_gate_out_rows_quant(
                            &self.stream,
                            &t.down.slice(i * mr..(i + 1) * mr),
                            messages.down_msg.as_ref().map(|dm| &dm[first + i]),
                            &w.forget,
                            &w.gain,
                            (&state_view.slice(i * h_slot_stride..), h_stride),
                            (normed_f32, hidden),
                            Some(&MessageMix {
                                blocks: bank_f32.slice(..),
                                probs: messages.probs.slice((prob_base + i) * candidates..),
                                probs_stride,
                            }),
                            &mut rows_mut(out_f32, m, hidden),
                            GateNormQuant {
                                weight: norm,
                                normed: None,
                                quant: QuantDest {
                                    format: QuantFormat::Mxfp8,
                                    values,
                                    scales,
                                    outer: None,
                                },
                            },
                            self.eps(),
                            m,
                        )?;
                    }
                }
                GateNorms::Quant {
                    weight,
                    normed,
                    quant,
                } => {
                    let w = &weights[0];
                    self.kernels.misc.message_gate_out_rows_quant(
                        &self.stream,
                        &t.down.slice(..mr),
                        messages.down_msg.as_ref().map(|dm| &dm[first]),
                        &w.forget,
                        &w.gain,
                        (&state_view, h_stride),
                        (normed_f32, hidden),
                        Some(&MessageMix {
                            blocks: bank_f32.slice(..),
                            probs: messages.probs.slice(prob_base * candidates..),
                            probs_stride,
                        }),
                        &mut rows_mut(out_f32, m, hidden),
                        GateNormQuant {
                            weight,
                            normed: Some(normed),
                            quant,
                        },
                        self.eps(),
                        m,
                    )?;
                }
            }
            return Ok(());
        }
        let (StateView::Bf16(bank_bf16), StateView::Bf16(normed_bf16), StateArena::Bf16(out_bf16)) =
            (&messages.bank, &messages.normed, &mut t.out)
        else {
            unreachable!("non-invariant prefill message gates use BF16 state buffers");
        };
        if n == GATE_SLOTS
            && let GateState::Attention {
                inputs: StateArena::Bf16(inputs),
                shared,
            } = state
        {
            let bank_view = bank_bf16.slice(..);
            let down_bias_3 = messages.down_msg.as_ref().map(|dm| {
                [
                    dm[first].slice(..),
                    dm[first + 1].slice(..),
                    dm[first + 2].slice(..),
                ]
            });
            let run_gate3 = |buffers: &mut GateOut3BuffersBf16<'_>| match norms {
                GateNorms::Bf16(norms) => {
                    let [(n0, o0), (n1, o1), (n2, o2)]: [_; GATE_SLOTS] = norms
                        .try_into()
                        .ok()
                        .context("expected 3 BF16 gate norms")?;
                    let mut slots =
                        [(0, n0, o0), (1, n1, o1), (2, n2, o2)].map(|(i, norm, normed)| {
                            GateOut3Slot {
                                down: t.down.slice(i * mr..(i + 1) * mr),
                                forget: &weights[i].forget,
                                gain: &weights[i].gain,
                                probs: Some(
                                    messages.probs.slice((prob_base + i) * probs_slot_offset..),
                                ),
                                norm_weight: norm,
                                normed: Some(normed),
                                q_values: None,
                                q_scales: None,
                            }
                        });
                    self.kernels.misc.message_gate_out_rows_3_bf16(
                        &self.stream,
                        &mut slots,
                        down_bias_3.as_ref(),
                        buffers,
                        (normed_bf16, hidden),
                        Some(&bank_view),
                        probs_stride,
                        None,
                        self.eps(),
                        m,
                    )
                }
                GateNorms::DenseFp8(norm_weights) => {
                    let [(v0, s0), (v1, s1), (v2, s2)]: [_; GATE_SLOTS] = t
                        .dense
                        .split_slots_mut(m, hidden, GATE_SLOTS)?
                        .try_into()
                        .ok()
                        .context("expected 3 dense slots")?;
                    let mut slots =
                        [(0, v0, s0), (1, v1, s1), (2, v2, s2)].map(|(i, values, scales)| {
                            GateOut3Slot {
                                down: t.down.slice(i * mr..(i + 1) * mr),
                                forget: &weights[i].forget,
                                gain: &weights[i].gain,
                                probs: Some(
                                    messages.probs.slice((prob_base + i) * probs_slot_offset..),
                                ),
                                norm_weight: norm_weights[i],
                                normed: None,
                                q_values: Some(values),
                                q_scales: Some(scales),
                            }
                        });
                    self.kernels.misc.message_gate_out_rows_3_bf16(
                        &self.stream,
                        &mut slots,
                        down_bias_3.as_ref(),
                        buffers,
                        (normed_bf16, hidden),
                        Some(&bank_view),
                        probs_stride,
                        Some(QuantFormat::Mxfp8),
                        self.eps(),
                        m,
                    )
                }
                GateNorms::Quant { .. } => unreachable!("3 gates cannot use single Quant"),
            };
            if shared {
                let (h_slice, mut rest) = inputs.split_at_mut(mh);
                let (out1, mut rest2) = rest.split_at_mut(mh);
                let out2 = rest2.slice_mut(..mh);
                let out0 = rows_mut(out_bf16, m, hidden);
                let mut buffers = GateOut3BuffersBf16::Shared {
                    h: h_slice.slice(..),
                    out: [out0, out1, out2],
                };
                return run_gate3(&mut buffers);
            }
            let mut buffers = GateOut3BuffersBf16::InPlace {
                h_and_out: inputs.slice_mut(..GATE_SLOTS * mh),
            };
            return run_gate3(&mut buffers);
        }
        let (state_view, h_stride, h_slot_stride) = match state {
            GateState::Single(StateView::Bf16(view)) => (view, hidden, 0),
            GateState::Attention {
                inputs: StateArena::Bf16(inputs),
                shared,
            } => (
                inputs.slice(..),
                if shared { hidden } else { GATE_SLOTS * hidden },
                if shared { 0 } else { hidden },
            ),
            _ => unreachable!("non-invariant prefill message gates use BF16 state buffers"),
        };
        // Sequential per-gate path (1-slot MLP gate).
        match norms {
            GateNorms::Bf16(norms) => {
                for (i, (w, (norm, mut normed))) in weights.iter().zip(norms).enumerate() {
                    self.kernels.misc.message_gate_out_rows_bf16(
                        &self.stream,
                        &t.down.slice(i * mr..(i + 1) * mr),
                        messages.down_msg.as_ref().map(|dm| &dm[first + i]),
                        &w.forget,
                        &w.gain,
                        (&state_view.slice(i * h_slot_stride..), h_stride),
                        (normed_bf16, hidden),
                        Some(&MessageMixBf16 {
                            blocks: bank_bf16.slice(..),
                            probs: messages.probs.slice((prob_base + i) * candidates..),
                            probs_stride,
                        }),
                        &mut rows_mut(out_bf16, m, hidden),
                        Some((norm, &mut normed)),
                        self.eps(),
                        m,
                    )?;
                }
            }
            GateNorms::DenseFp8(norm_weights) => {
                // `t.dense` is free now that the down projections finished above; each gate's
                // norm epilogue writes MXFP8 directly into its slot for `LinearFp8::gemm_quantized`.
                let slots = t.dense.split_slots_mut(m, hidden, n)?;
                for (i, ((w, norm), (values, scales))) in
                    weights.iter().zip(norm_weights).zip(slots).enumerate()
                {
                    self.kernels.misc.message_gate_out_rows_quant_bf16(
                        &self.stream,
                        &t.down.slice(i * mr..(i + 1) * mr),
                        messages.down_msg.as_ref().map(|dm| &dm[first + i]),
                        &w.forget,
                        &w.gain,
                        (&state_view.slice(i * h_slot_stride..), h_stride),
                        (normed_bf16, hidden),
                        Some(&MessageMixBf16 {
                            blocks: bank_bf16.slice(..),
                            probs: messages.probs.slice((prob_base + i) * candidates..),
                            probs_stride,
                        }),
                        &mut rows_mut(out_bf16, m, hidden),
                        GateNormQuant {
                            weight: norm,
                            normed: None,
                            quant: QuantDest {
                                format: QuantFormat::Mxfp8,
                                values,
                                scales,
                                outer: None,
                            },
                        },
                        self.eps(),
                        m,
                    )?;
                }
            }
            GateNorms::Quant {
                weight,
                normed,
                quant,
            } => {
                let w = &weights[0];
                self.kernels.misc.message_gate_out_rows_quant_bf16(
                    &self.stream,
                    &t.down.slice(..mr),
                    messages.down_msg.as_ref().map(|dm| &dm[first]),
                    &w.forget,
                    &w.gain,
                    (&state_view, h_stride),
                    (normed_bf16, hidden),
                    Some(&MessageMixBf16 {
                        blocks: bank_bf16.slice(..),
                        probs: messages.probs.slice(prob_base * candidates..),
                        probs_stride,
                    }),
                    &mut rows_mut(out_bf16, m, hidden),
                    GateNormQuant {
                        weight,
                        normed: Some(normed),
                        quant,
                    },
                    self.eps(),
                    m,
                )?;
            }
        }
        Ok(())
    }

    /// [`Ctx::message_gate_rows`] for an invariant chunk: every gate's down projection,
    /// outputs and norm in one launch of [`crate::ops::misc::Misc::message_gate_rows`],
    /// which sums as the separate launches do.
    #[expect(clippy::too_many_arguments, reason = "the gates' inputs and outputs")]
    fn message_gate_launch(
        &self,
        weights: &[MessageGateWeights],
        t: &mut GateRows,
        first: usize,
        (state, h_stride, h_slot_stride): (CudaView<'_, f32>, usize, usize),
        messages: &Messages<'_>,
        norms: Vec<(&CudaSlice<bf16>, CudaViewMut<'_, bf16>)>,
        m: usize,
    ) -> anyhow::Result<()> {
        let hidden = self.hidden();
        let n = weights.len();
        let mh = m * hidden;
        let candidates = messages.bank.len() / mh + 1;
        let fp8 = weights.iter().all(|w| w.fp8.is_some());
        let StateArena::F32(out_f32) = &mut t.out else {
            unreachable!("message_gate_launch is invariant F32 only");
        };
        let (o0, mut rest) = out_f32.split_at_mut(mh);
        let (o1, mut rest) = rest.split_at_mut(mh);
        let mut outs = vec![o0, o1, rest.slice_mut(..mh)];
        outs.truncate(n);
        let inputs = &t.inputs;
        let x_message_stride = if messages.x.is_some() {
            hidden
        } else {
            2 * hidden
        };
        let mut gates: Vec<GateRowsSlot<'_>> = weights
            .iter()
            .zip(norms)
            .zip(outs)
            .enumerate()
            .map(|(i, ((w, norm), out))| {
                let slot = first + i;
                GateRowsSlot {
                    down: w.down.as_ref(),
                    fp8: w.fp8.as_ref().filter(|_| fp8),
                    forget: &w.forget,
                    gain: &w.gain,
                    x_state: rows(&inputs[slot], m, 2 * hidden),
                    x_message: match &messages.x {
                        Some(x) => x[slot].slice(..),
                        None => inputs[slot].slice(hidden..m * 2 * hidden),
                    },
                    h: state.slice(i * h_slot_stride..),
                    probs: messages.probs.slice(slot * candidates..),
                    norm,
                    out: (!fp8).then_some(out),
                }
            })
            .collect();
        let (StateView::F32(msg_normed), StateView::F32(msg_bank)) =
            (&messages.normed, &messages.bank)
        else {
            unreachable!("message_gate_launch is invariant F32 only");
        };
        self.kernels.misc.message_gate_rows(
            &self.stream,
            &mut gates,
            [2 * hidden, x_message_stride],
            h_stride,
            (msg_normed, hidden),
            msg_bank,
            MESSAGE_SLOTS * candidates,
            self.eps(),
            m,
        )
    }

    /// [`Ctx::moe`] for a chunk of `m` rows from the MLP input `x` after its norm: the
    /// router, then the expert products and SwiGLU into `t.down` (or `t.down_quant` for
    /// non-invariant quantized-activation prefill), or directly into `t.combined_f32` when
    /// `combine` is true. When `w13_prequantized` is true, `t.quantized_in` already holds
    /// the fused-norm-quantized `w13` inputs.
    #[expect(
        clippy::too_many_lines,
        reason = "handles invariant, fused quantized SwiGLU, fused combine, and BF16 MoE paths"
    )]
    fn moe_block_rows(
        &self,
        w: &LayerWeights,
        t: &mut MoeRows,
        x: &CudaSlice<bf16>,
        w13_prequantized: bool,
        combine: bool,
        m: usize,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let width = cfg.intermediate_size;
        let top_k = cfg.num_experts_per_tok;
        if t.invariant {
            // Up to `STEP_ROUTER_ROWS` (256), route each row as a step and stream each distinct
            // expert once via `expert_mlp_rows[_wide64]`. Above 256 rows (`B=64, W=6..8`,
            // `m = 257..512`), `moe_router_rows_pruned` (TF32 TC) and grouped BF16 tensor-core
            // `expert_matmul[_swiglu]_grouped` avoid compute-bound warp-level dequant saturation.
            let use_tc_wide = m > crate::ops::routing::STEP_ROUTER_ROWS;
            if use_tc_wide {
                let router = t
                    .router
                    .as_mut()
                    .context("invariant router scratch missing")?;
                self.kernels.routing.moe_router_rows_pruned(
                    &self.stream,
                    &rows(x, m, hidden),
                    &w.router,
                    &w.router_bias,
                    &mut rows_mut(&mut t.logits, m, cfg.n_routed_experts),
                    &mut rows_mut(&mut t.indices, m, top_k),
                    &mut rows_mut(&mut t.weights, m, top_k),
                    router,
                    cfg.route_scale,
                    m,
                    self.moe_pruning,
                )?;
                let split = self.expert_weights_split(w);
                let experts_scratch = t
                    .experts
                    .as_mut()
                    .context("invariant expert scratch missing for m > 256")?;
                let experts = &self.kernels.experts;
                experts.expert_group(
                    &self.stream,
                    &rows(&t.indices, m, top_k),
                    cfg.n_routed_experts,
                    experts_scratch,
                )?;
                {
                    let staged = if let Some((w13_s, _)) = split {
                        Some(
                            t.stage
                                .as_ref()
                                .context("expert staging buffer missing for offloaded layer")?
                                .stage_split(&self.stream, w13_s)?,
                        )
                    } else {
                        None
                    };
                    let w13_dev = staged
                        .as_ref()
                        .map_or_else(|| self.expert_weights(w).0, StagedExpert::weights);
                    experts.expert_matmul_swiglu_grouped(
                        &self.stream,
                        &rows(x, m, hidden),
                        &w13_dev,
                        &mut rows_mut(&mut t.act, m, top_k * width),
                        experts_scratch,
                        cfg.mlp_gate_softcap,
                        cfg.mlp_up_softcap,
                    )?;
                }
                let staged = if let Some((_, w2_s)) = split {
                    Some(
                        t.stage
                            .as_ref()
                            .context("expert staging buffer missing for offloaded layer")?
                            .stage_split(&self.stream, w2_s)?,
                    )
                } else {
                    None
                };
                let w2_dev = staged
                    .as_ref()
                    .map_or_else(|| self.expert_weights(w).1, StagedExpert::weights);
                return experts.expert_matmul_grouped(
                    &self.stream,
                    &rows(&t.act, m, top_k * width),
                    &w2_dev,
                    &mut rows_mut(&mut t.down, m, top_k * hidden),
                    experts_scratch,
                );
            }
            self.kernels.routing.moe_router_step_rows_pruned(
                &self.stream,
                &rows(x, m, hidden),
                &w.router,
                &w.router_bias,
                &mut rows_mut(&mut t.logits, m, cfg.n_routed_experts),
                &mut rows_mut(&mut t.indices, m, top_k),
                &mut rows_mut(&mut t.weights, m, top_k),
                cfg.route_scale,
                m,
                self.moe_pruning,
            )?;
            if let Some((w13, w2)) = self.expert_weights_split(w) {
                return self.kernels.experts_rows.expert_mlp_rows_split(
                    &self.stream,
                    &rows(x, m, hidden),
                    &rows(&t.indices, m, top_k),
                    &w13,
                    &w2,
                    &mut rows_mut(&mut t.act, m, top_k * width),
                    &mut rows_mut(&mut t.down, m, top_k * hidden),
                    &mut t.expert_sync,
                    cfg.mlp_gate_softcap,
                    cfg.mlp_up_softcap,
                );
            }
            let (w13, w2) = self.expert_weights(w);
            return self.kernels.experts_rows.expert_mlp_rows(
                &self.stream,
                &rows(x, m, hidden),
                &rows(&t.indices, m, top_k),
                &w13,
                &w2,
                &mut rows_mut(&mut t.act, m, top_k * width),
                &mut rows_mut(&mut t.down, m, top_k * hidden),
                &mut t.expert_sync,
                cfg.mlp_gate_softcap,
                cfg.mlp_up_softcap,
            );
        }
        let router = t
            .router
            .as_mut()
            .context("prefill router scratch missing")?;
        self.kernels.routing.moe_router_rows_pruned(
            &self.stream,
            &rows(x, m, hidden),
            &w.router,
            &w.router_bias,
            &mut rows_mut(&mut t.logits, m, cfg.n_routed_experts),
            &mut rows_mut(&mut t.indices, m, top_k),
            &mut rows_mut(&mut t.weights, m, top_k),
            router,
            cfg.route_scale,
            m,
            self.moe_pruning,
        )?;
        if w.experts.is_split()
            && let Some(counts) = self.route_counts.borrow_mut().as_mut()
            && let Some(layer_idx) = self
                .weights
                .layers
                .iter()
                .position(|lw| std::ptr::eq(lw, w))
            && let Some(dst) = counts.get_mut(layer_idx)
        {
            let host_idx = self.stream.clone_dtoh(&rows(&t.indices, m, top_k))?;
            for &e in &host_idx {
                if let Ok(ei) = usize::try_from(e)
                    && ei < dst.len()
                {
                    dst[ei] = dst[ei].saturating_add(1);
                }
            }
        }
        let split = self.expert_weights_split(w);
        let stage = t.stage.as_ref();
        let experts_scratch = t
            .experts
            .as_mut()
            .context("prefill expert scratch missing")?;
        let quantized_in = t
            .quantized_in
            .as_mut()
            .context("prefill quantized_in scratch missing")?;
        let quantized = t
            .quantized
            .as_mut()
            .context("prefill quantized scratch missing")?;
        self.group_rows(&rows(&t.indices, m, top_k), experts_scratch, m)?;
        let use_quant = self.expert_activations != ExpertActivations::Bf16;
        if crate::BLOCK_SCALED_MMA && use_quant && !Self::expert_is_mxfp6(w) {
            let experts = &self.kernels.experts;
            let stream = &self.stream;
            {
                let staged = if let Some((w13_s, _)) = split {
                    Some(
                        stage
                            .context("expert staging buffer missing for offloaded layer")?
                            .stage_split(stream, w13_s)?,
                    )
                } else {
                    None
                };
                let w13_dev = staged
                    .as_ref()
                    .map_or_else(|| self.expert_weights(w).0, StagedExpert::weights);
                if !w13_prequantized {
                    if self.expert_activations == ExpertActivations::Fp8 {
                        if crate::BLOCK_SCALED_MMA {
                            experts.quantize_rows_fp8(
                                stream,
                                &rows(x, m, hidden),
                                w13_dev.k,
                                w13_dev.format,
                                quantized_in,
                            )?;
                        } else {
                            experts.quantize_rows_fp8_per_row(
                                stream,
                                &rows(x, m, hidden),
                                w13_dev.k,
                                w13_dev.format,
                                quantized_in,
                            )?;
                        }
                    } else {
                        experts.quantize_rows(
                            stream,
                            &rows(x, m, hidden),
                            w13_dev.k,
                            w13_dev.format,
                            quantized_in,
                        )?;
                    }
                }
                experts.expert_matmul_quantized_swiglu_quant_grouped(
                    stream,
                    quantized_in,
                    &w13_dev,
                    quantized,
                    experts_scratch,
                    cfg.mlp_gate_softcap,
                    cfg.mlp_up_softcap,
                )?;
            }
            let staged = if let Some((_, w2_s)) = split {
                Some(
                    stage
                        .context("expert staging buffer missing for offloaded layer")?
                        .stage_split(stream, w2_s)?,
                )
            } else {
                None
            };
            let w2_dev = staged
                .as_ref()
                .map_or_else(|| self.expert_weights(w).1, StagedExpert::weights);
            if combine {
                let combined_f16 = t
                    .combined_f16
                    .as_mut()
                    .context("prefill combined_f16 scratch missing")?;
                return experts.expert_matmul_quantized_combine_f16_grouped(
                    stream,
                    quantized,
                    &rows(&t.weights, m, top_k),
                    &w2_dev,
                    &mut rows_mut(combined_f16, m, hidden),
                    experts_scratch,
                );
            }
            return experts.expert_matmul_quantized_grouped(
                stream,
                quantized,
                &w2_dev,
                &mut rows_mut(&mut t.down_quant, m, top_k * hidden),
                experts_scratch,
            );
        }
        let (act_buf, down_buf) = if use_quant {
            (&mut t.act_quant, &mut t.down_quant)
        } else {
            (&mut t.act, &mut t.down)
        };
        {
            let staged = if let Some((w13_s, _)) = split {
                Some(
                    stage
                        .context("expert staging buffer missing for offloaded layer")?
                        .stage_split(&self.stream, w13_s)?,
                )
            } else {
                None
            };
            let w13_dev = staged
                .as_ref()
                .map_or_else(|| self.expert_weights(w).0, StagedExpert::weights);
            self.moe_rows(
                &rows(x, m, hidden),
                &w13_dev,
                &mut rows_mut(act_buf, m, top_k * width),
                experts_scratch,
                true,
                w13_prequantized,
                quantized_in,
            )?;
        }
        let staged = if let Some((_, w2_s)) = split {
            Some(
                stage
                    .context("expert staging buffer missing for offloaded layer")?
                    .stage_split(&self.stream, w2_s)?,
            )
        } else {
            None
        };
        let w2_dev = staged
            .as_ref()
            .map_or_else(|| self.expert_weights(w).1, StagedExpert::weights);
        if combine {
            let experts = &self.kernels.experts;
            let stream = &self.stream;
            let combined_f32 = t
                .combined_f32
                .as_mut()
                .context("prefill combined_f32 scratch missing")?;
            let act_view = rows(act_buf, m, top_k * width);
            if use_quant {
                if self.expert_activations == ExpertActivations::Fp8 {
                    if crate::BLOCK_SCALED_MMA {
                        experts.quantize_rows_fp8(
                            stream,
                            &act_view,
                            w2_dev.k,
                            w2_dev.format,
                            quantized,
                        )?;
                    } else {
                        experts.quantize_rows_fp8_per_row(
                            stream,
                            &act_view,
                            w2_dev.k,
                            w2_dev.format,
                            quantized,
                        )?;
                    }
                } else {
                    experts.quantize_rows(stream, &act_view, w2_dev.k, w2_dev.format, quantized)?;
                }
                return experts.expert_matmul_quantized_combine_grouped(
                    stream,
                    quantized,
                    &rows(&t.weights, m, top_k),
                    &w2_dev,
                    &mut rows_mut(combined_f32, m, hidden),
                    experts_scratch,
                );
            }
            return experts.expert_matmul_combine_grouped(
                stream,
                &act_view,
                &rows(&t.weights, m, top_k),
                &w2_dev,
                &mut rows_mut(combined_f32, m, hidden),
                experts_scratch,
            );
        }
        self.moe_rows(
            &rows(act_buf, m, top_k * width),
            &w2_dev,
            &mut rows_mut(down_buf, m, top_k * hidden),
            experts_scratch,
            false,
            false,
            quantized,
        )
    }

    /// Packed multi-prompt prefill forward pass: executes all row-independent ops once across
    /// all `m` packed rows and per-slice attention and short convolutions against each slot's
    /// own KV cache and conv states.
    #[expect(clippy::too_many_arguments, reason = "packed prefill state and slices")]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors prefill_enqueue top to bottom"
    )]
    fn prefill_packed_enqueue(
        &self,
        p: &mut PrefillScratch,
        slice_visits: &mut [&mut [VisitState]],
        message_queries: &CudaSlice<f32>,
        passes: usize,
        max_blocks: usize,
        meta: &[PackedSliceMeta<'_>],
        plan: PackedPlan,
        m: usize,
        sample_one: &mut SampleBuffers,
        sampler: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let (core_start, core_end) = (cfg.loop_config.core_start, cfg.loop_config.core_end);
        let hidden = self.hidden();
        let mh = m * hidden;
        self.kernels.elementwise.embedding(
            &self.stream,
            &rows(&p.tokens, m, 1),
            self.weights.embed.slice(),
            &mut rows_mut(&mut p.embedded, m, hidden),
        )?;
        self.kernels.norm.rms_norm(
            &self.stream,
            &rows(&p.embedded, m, hidden),
            &self.weights.embed_norm,
            &mut rows_mut(&mut p.hidden, m, hidden),
            self.eps(),
        )?;
        for s in meta {
            for image in s.images {
                let first = image.position.max(s.start);
                let end = (image.position + image.len(hidden)).min(s.start + s.len);
                if first < end {
                    let from = (first - image.position) * hidden;
                    let to = (s.offset + first - s.start) * hidden;
                    let len = (end - first) * hidden;
                    self.stream.memcpy_dtod(
                        &image.rows.slice(from..from + len),
                        &mut p.hidden.slice_mut(to..to + len),
                    )?;
                }
            }
        }
        let mut blocks = Blocks {
            len: 0,
            max: max_blocks,
        };
        let mut visit_index = 0usize;
        for layer in 0..core_start {
            self.visit_packed_rows(
                p,
                slice_visits,
                visit_index,
                layer,
                &mut blocks,
                false,
                meta,
                plan,
                m,
            )?;
            visit_index += 1;
        }
        self.stream.memcpy_dtod(
            &rows(&p.hidden, m, hidden),
            &mut rows_mut(&mut p.prelude_hidden, m, hidden),
        )?;
        let prelude_blocks = blocks.len;
        for pass in 0..passes {
            if pass > 0 {
                self.unweighted_rms_norm_state(
                    &rows(&p.hidden, m, hidden),
                    &mut p.bank_normed.rows_mut(m, hidden),
                )?;
                p.bank_rows = blocks.len.saturating_sub(prelude_blocks + 1);
                ensure!(p.bank_rows > 0, "the message bank needs a block state");
                ensure!(
                    p.bank_rows < FUSED_MAX_CANDIDATES,
                    "{} bank states; at most {} fit",
                    p.bank_rows,
                    FUSED_MAX_CANDIDATES - 1
                );
                p.copy_bank(&self.stream, prelude_blocks + 1, blocks.len, mh)?;
                self.stream.memcpy_dtod(
                    &rows(&p.prelude_hidden, m, hidden),
                    &mut rows_mut(&mut p.hidden, m, hidden),
                )?;
                blocks.len = prelude_blocks;
                if p.gate_down_msg.is_some() && self.prequant_message_gates(p.gate.invariant, m) {
                    self.precompute_message_bank_down_rows(p, message_queries, m)?;
                }
            }
            for (i, layer) in (core_start..core_end).enumerate() {
                if pass > 0
                    && p.gate_down_msg.is_none()
                    && self.prequant_message_gates(p.gate.invariant, m)
                {
                    self.message_bank_attn_inputs_rows(p, i, m)?;
                }
                self.visit_packed_rows(
                    p,
                    slice_visits,
                    visit_index,
                    layer,
                    &mut blocks,
                    pass > 0,
                    meta,
                    plan,
                    m,
                )?;
                visit_index += 1;
            }
        }
        for layer in core_end..cfg.num_hidden_layers {
            self.visit_packed_rows(
                p,
                slice_visits,
                visit_index,
                layer,
                &mut blocks,
                false,
                meta,
                plan,
                m,
            )?;
            visit_index += 1;
        }
        let finishing: Vec<usize> = meta
            .iter()
            .enumerate()
            .filter(|(_, s)| s.need_first_token)
            .map(|(i, _)| i)
            .collect();
        if finishing.is_empty() && !p.record_taps {
            return Ok(());
        }
        self.depth_attention_state(
            p.blocks.blocks_rows(&blocks, mh)?,
            RowsPartial::Bf16(rows(&p.hidden, m, hidden)),
            None,
            &self.weights.final_query,
            None,
            None,
            [
                Some(NormDest {
                    out: rows_mut(&mut p.final_hidden, m, hidden),
                    weight: Some(&self.weights.norm),
                }),
                None,
                None,
                None,
            ],
            hidden,
            m,
        )?;
        if p.record_taps && p.tap_layout.final_hidden {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.final_hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                count - 1,
                count,
            )?;
        }
        if finishing.is_empty() {
            return Ok(());
        }
        // Gather each finishing slice's final hidden row into contiguous `p.hidden[..finishing.len()]`
        // (`p.hidden` is dead after `p.final_hidden` was computed above).
        for (k, &si) in finishing.iter().enumerate() {
            let last_row = meta[si].offset + meta[si].len - 1;
            self.stream.memcpy_dtod(
                &p.final_hidden
                    .slice(last_row * hidden..(last_row + 1) * hidden),
                &mut p.hidden.slice_mut(k * hidden..(k + 1) * hidden),
            )?;
        }
        let quantized_head =
            self.weights.lm_head_nvfp4.is_some() || self.weights.lm_head_fp8.is_some();
        let (vocab, padded) = (cfg.unpadded_vocab_size, cfg.vocab_size);
        let step = if quantized_head {
            HEAD_ROWS.min(linear_rows::MAX_ROWS)
        } else {
            HEAD_ROWS
        };
        for first in (0..finishing.len()).step_by(step) {
            let n = step.min(finishing.len() - first);
            let all_greedy = !sampler
                || finishing[first..first + n]
                    .iter()
                    .all(|&si| meta[si].sampling.is_greedy());
            if all_greedy {
                let partials = p
                    .head_partials
                    .as_mut()
                    .context("the head_partials buffer is missing")?;
                self.greedy_head_argmax(
                    &p.hidden.slice(first * hidden..(first + n) * hidden),
                    n,
                    partials,
                    None,
                    None,
                    &mut p.packed_argmax.slice_mut(first..first + n),
                )?;
            } else {
                let head_logits = p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                self.lm_head_rows(
                    p.hidden.slice(first * hidden..(first + n) * hidden),
                    rows_mut(head_logits, n, padded),
                    n,
                    quantized_head,
                    None,
                    None,
                )?;
                for (j, &si) in finishing[first..first + n].iter().enumerate() {
                    let s = &meta[si];
                    let row_logits = head_logits.slice(j * padded..(j + 1) * padded);
                    let mut dst = p.packed_argmax.slice_mut((first + j)..=(first + j));
                    sample_one.upload(&self.stream, &[(s.sampling, s.start + s.len)])?;
                    self.kernels.sample.run_bf16(
                        &self.stream,
                        &row_logits,
                        vocab,
                        padded,
                        cfg.final_logit_softcapping,
                        sample_one,
                        &mut dst,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// One decoder-layer visit for a packed multi-prompt prefill pass.
    #[expect(clippy::too_many_arguments, reason = "packed visit state")]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors visit_rows with ragged packed kernels"
    )]
    fn visit_packed_rows(
        &self,
        p: &mut PrefillScratch,
        slice_visits: &mut [&mut [VisitState]],
        index: usize,
        layer: usize,
        blocks: &mut Blocks,
        messages: bool,
        meta: &[PackedSliceMeta<'_>],
        plan: PackedPlan,
        m: usize,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let layer_w = &self.weights.layers[layer];
        let attn_w = &layer_w.attention;
        let sliding = cfg.is_sliding(layer);
        let hidden = self.hidden();
        let heads = cfg.num_attention_heads;
        let q_dims = heads * cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dims = heads * cfg.d_rel;
        let bias_w = heads * cfg.rel_extent;
        let taps_w = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let mh = m * hidden;

        if p.record_taps
            && let Some(tap) = p.tap_layout.visits.iter().position(|&v| v == index)
        {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                tap,
                count,
            )?;
        }
        let block_start = layer.is_multiple_of(cfg.n_layers_per_attn_res_block);
        ensure!(
            !block_start || blocks.len < blocks.max,
            "more block states than planned"
        );
        let gates = if messages {
            layer_w.message_gates.as_ref()
        } else {
            None
        };
        let loops = cfg.loop_config;
        let looped = (
            layer.saturating_sub(loops.core_start),
            loops.core_end - loops.core_start,
        );

        let prequant_gates = self.prequant_message_gates(p.gate.invariant, m);
        let split_down = p.gate_down_msg.is_some() && prequant_gates;
        let (one_input, prequant_qkv) = p.blocks.with_visit_slices(
            p.bank.as_ref(),
            p.max_blocks,
            p.bank_capacity,
            p.bank_rows,
            blocks.len,
            block_start,
            messages,
            mh,
            |states, normed, bank_view| {
                self.attention_inputs_rows(
                    layer_w,
                    AttentionInputsRows {
                        x: rows(&p.hidden, m, hidden),
                        states,
                        normed,
                        inputs: &mut p.attention_inputs,
                        qkv_in: &mut p.qkv_in,
                        gate: &mut p.gate,
                        messages: gates.map(|gates| AttentionMessages {
                            gates,
                            bank: bank_view,
                            bank_rows: p.bank_rows,
                            bank_normed: &p.bank_normed,
                            message_probs: &mut p.message_probs,
                            message_x: p.message_x.as_ref().filter(|_| !prequant_gates),
                            gate_down_msg: p.gate_down_msg.as_ref().filter(|_| split_down),
                            looped,
                        }),
                    },
                    sliding,
                    m,
                )
            },
        )?;
        if block_start {
            blocks.len += 1;
        }
        let [q_in, k_in, v_in] = &p.qkv_in;
        let (k_in, v_in) = if one_input {
            (q_in, q_in)
        } else {
            (k_in, v_in)
        };
        let [q_in, k_in, v_in] = [q_in, k_in, v_in].map(|x| rows(x, m, hidden));

        // 1. Attention input projections once across all `m` packed rows.
        let attn = &mut p.attention;
        if prequant_qkv {
            self.attention_input_projections_quant(layer_w, attn, &p.gate.dense, one_input, m)?;
        } else {
            let fp8 = |i: usize| layer_w.fp8.as_ref().map(|f| &f.inputs[i]);
            let mut products = vec![
                RowProduct {
                    weight: attn_w.q.as_ref(),
                    fp8: fp8(0),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.q_raw, m, q_dims),
                },
                RowProduct {
                    weight: attn_w.r.as_ref(),
                    fp8: fp8(1),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.r_raw, m, rel_dims),
                },
                RowProduct {
                    weight: attn_w.gate.as_ref(),
                    fp8: fp8(2),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.gate, m, q_dims),
                },
                RowProduct {
                    weight: attn_w.sink.as_ref(),
                    fp8: fp8(3),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.sinks, m, heads),
                },
                RowProduct {
                    weight: attn_w.k.as_ref(),
                    fp8: fp8(4),
                    mxfp8: None,
                    x: k_in.slice(..),
                    out: rows_mut(&mut attn.k_raw, m, kv_dims),
                },
                RowProduct {
                    weight: attn_w.v.as_ref(),
                    fp8: fp8(5),
                    mxfp8: None,
                    x: v_in.slice(..),
                    out: rows_mut(&mut attn.v_raw, m, kv_dims),
                },
            ];
            if let KvConv::Dynamic { k_proj, v_proj, .. } = &attn_w.kv_conv {
                products.push(RowProduct {
                    weight: k_proj.as_ref(),
                    fp8: fp8(6),
                    mxfp8: None,
                    x: k_in.slice(..),
                    out: rows_mut(&mut attn.k_dynamic, m, taps_w),
                });
                products.push(RowProduct {
                    weight: v_proj.as_ref(),
                    fp8: fp8(7),
                    mxfp8: None,
                    x: v_in.slice(..),
                    out: rows_mut(&mut attn.v_dynamic, m, taps_w),
                });
            }
            self.gemm_rows(&mut products, m, false, Some(&mut p.gate.dense))?;
        }

        // 2. Ragged packed attention_post_rows across all `m` rows in 1 launch
        //    (all 4 conv states shift in 1 launch at the end of the visit).
        let state_off = index * plan.num_slices * BATCH_STATE_WORDS;
        let state_end = state_off + plan.num_slices * BATCH_STATE_WORDS;
        let slice_words = plan.num_slices * PACKED_SLICE_WORDS;
        {
            let packed_buf = p
                .packed
                .as_ref()
                .context("the packed buffers are missing")?;
            let packed_rows = PackedRows {
                states: packed_buf.tables.slice(state_off..state_end),
                slices: packed_buf.slices.slice(..slice_words),
                num_slices: plan.num_slices,
            };
            let conv = match &attn_w.kv_conv {
                KvConv::Static { k, v } => KvConvWeights::Static { k, v },
                KvConv::Dynamic {
                    k_static, v_static, ..
                } => KvConvWeights::Dynamic {
                    k_dynamic: rows(&attn.k_dynamic, m, taps_w),
                    v_dynamic: rows(&attn.v_dynamic, m, taps_w),
                    k_static,
                    v_static,
                },
            };
            self.kernels.norm.attention_post_rows_packed(
                &self.stream,
                AttentionPostRowsPacked {
                    k_raw: rows(&attn.k_raw, m, kv_dims),
                    v_raw: rows(&attn.v_raw, m, kv_dims),
                    conv,
                    q_raw: rows(&attn.q_raw, m, q_dims),
                    q_scale: &attn_w.q_clip_scale,
                    r_raw: rows(&attn.r_raw, m, rel_dims),
                    r_scale: &attn_w.rel_clip_scale,
                    k: rows_mut(&mut attn.k, m, kv_dims),
                    v: rows_mut(&mut attn.v, m, kv_dims),
                    q: rows_mut(&mut attn.q, m, q_dims),
                    r: rows_mut(&mut attn.r, m, rel_dims),
                    log_scale: (!sliding)
                        .then_some((cfg.log_scaling_alpha, cfg.log_scaling_n_floor as f32)),
                    qk_threshold: cfg.qk_l2_clip_threshold,
                    rel_threshold: cfg.rel_l2_clip_threshold,
                    eps: self.eps(),
                    bias: None,
                    packed: &packed_rows,
                },
                m,
            )?;
            // Shift K/V conv states immediately before Phase B2/C2 overwrites arena `k_raw`/`v_raw`.
            self.kernels.conv.shift_visit_states_packed(
                &self.stream,
                [
                    Some(rows(&attn.k_raw, m, kv_dims)),
                    Some(rows(&attn.v_raw, m, kv_dims)),
                    None,
                    None,
                ],
                &packed_rows,
                m,
            )?;
        }

        // 3. Relative bias and optional KV rounding once across all `m` rows.
        // Single-slice multi-row packed prefill uses the same fused relative-bias attention
        // path as `prefill_slot`, keeping it bit-for-bit identical and skipping the bias buffer.
        // Multi-slice packed prefill lazily allocates `packed.bias` (`p.rows * bias_w`).
        let single_fused_bias = plan.num_slices == 1 && m > 1;
        let single_row_bias = plan.num_slices == 1 && m == 1;
        if single_row_bias {
            self.kernels.attention.relative_bias_rows(
                &self.stream,
                &rows(&attn.r, m, rel_dims),
                &attn_w.rel_table,
                &mut rows_mut(&mut attn.bias, m, bias_w),
            )?;
        } else if !single_fused_bias {
            let packed_buf = p
                .packed
                .as_mut()
                .context("the packed buffers are missing")?;
            let need = p.rows * bias_w;
            if packed_buf.bias.as_ref().is_none_or(|b| b.len() < need) {
                packed_buf.bias = Some(zeros(&self.stream, need)?);
            }
            let packed_bias = packed_buf
                .bias
                .as_mut()
                .context("the packed bias buffer is missing")?;
            self.kernels.attention.relative_bias_rows(
                &self.stream,
                &rows(&attn.r, m, rel_dims),
                &attn_w.rel_table,
                &mut rows_mut(packed_bias, m, bias_w),
            )?;
        }
        if slice_visits[0][index].round {
            self.kernels.attention.round_rows(
                &self.stream,
                &mut rows_mut(&mut attn.k, m, kv_dims),
                &mut rows_mut(&mut attn.v, m, kv_dims),
                m,
                self.kv_rounding,
            )?;
        }

        // 4. Ragged packed flash prefill attention + KV append across all S slices.
        {
            let packed_buf = p
                .packed
                .as_mut()
                .context("the packed buffers are missing")?;
            let partials = attn
                .partials
                .as_mut()
                .context("prefill attention partials missing")?;
            let attn_out = attn.out.as_mut().context("prefill attention out missing")?;
            let total_blocks = plan.bf16_blocks + plan.fp8_blocks;
            if single_fused_bias {
                self.kernels.attention.prefill_attention_fused_bias(
                    &self.stream,
                    &rows(&attn.q, m, q_dims),
                    &rows(&attn.k, m, kv_dims),
                    &rows(&attn.v, m, kv_dims),
                    &mut slice_visits[0][index].kv,
                    &packed_buf.slices.slice(2..=2),
                    m,
                    &rows(&attn.r, m, rel_dims),
                    &attn_w.rel_table_t,
                    cfg.rel_extent,
                    &rows(&attn.sinks, m, heads),
                    partials,
                    &mut rows_mut(attn_out, m, q_dims),
                    self.prefill_attention.products(meta[0].start + m),
                )?;
            } else if plan.num_slices == 1
                && meta[0].len == 1
                && !matches!(
                    slice_visits[0][index].kv.format(),
                    attention::KvFormat::Nvfp4 | attention::KvFormat::Nvfp4G32
                )
            {
                // Single 1-token slice: match `prefill_slot` bit-for-bit via decode attention.
                self.kernels.attention.prefill_attention(
                    &self.stream,
                    &rows(&attn.q, m, q_dims),
                    &rows(&attn.k, m, kv_dims),
                    &rows(&attn.v, m, kv_dims),
                    &mut slice_visits[0][index].kv,
                    &packed_buf.slices.slice(2..=2),
                    1,
                    &rows(&attn.bias, m, bias_w),
                    &rows(&attn.sinks, m, heads),
                    partials,
                    &mut rows_mut(attn_out, m, q_dims),
                    self.prefill_attention.products(meta[0].start + 1),
                )?;
            } else {
                let packed_rows = PackedRows {
                    states: packed_buf.tables.slice(state_off..state_end),
                    slices: packed_buf.slices.slice(..slice_words),
                    num_slices: plan.num_slices,
                };
                let bias_slice = if single_row_bias {
                    rows(&attn.bias, m, bias_w)
                } else {
                    rows(
                        packed_buf
                            .bias
                            .as_ref()
                            .context("the packed bias buffer is missing")?,
                        m,
                        bias_w,
                    )
                };
                let proto_kv = &slice_visits[0][index].kv;
                if proto_kv.format() == attention::KvFormat::Fp8
                    && plan.bf16_blocks > 0
                    && plan.fp8_blocks > 0
                {
                    // Mixed Auto FP8 batch (some slices <= 16K, some > 16K): append once and
                    // run each product group in one packed launch.
                    let sliding_kv = proto_kv.window().is_some();
                    if !sliding_kv {
                        self.kernels.attention.append_rows_packed(
                            &self.stream,
                            proto_kv,
                            &packed_rows,
                            m,
                            &rows(&attn.k, m, kv_dims),
                            &rows(&attn.v, m, kv_dims),
                        )?;
                    }
                    self.kernels.attention.prefill_attention_packed_kernel(
                        &self.stream,
                        &rows(&attn.q, m, q_dims),
                        &rows(&attn.k, m, kv_dims),
                        &rows(&attn.v, m, kv_dims),
                        proto_kv,
                        &packed_rows,
                        &packed_buf.attn_blocks.slice(..plan.bf16_blocks),
                        m,
                        &bias_slice,
                        &rows(&attn.sinks, m, heads),
                        partials,
                        &mut packed_buf.attn_counters,
                        &mut rows_mut(attn_out, m, q_dims),
                        Products::Bf16,
                    )?;
                    self.kernels.attention.prefill_attention_packed_kernel(
                        &self.stream,
                        &rows(&attn.q, m, q_dims),
                        &rows(&attn.k, m, kv_dims),
                        &rows(&attn.v, m, kv_dims),
                        proto_kv,
                        &packed_rows,
                        &packed_buf.attn_blocks.slice(plan.bf16_blocks..total_blocks),
                        m,
                        &bias_slice,
                        &rows(&attn.sinks, m, heads),
                        partials,
                        &mut packed_buf.attn_counters,
                        &mut rows_mut(attn_out, m, q_dims),
                        Products::Fp8,
                    )?;
                    if sliding_kv {
                        self.kernels.attention.append_rows_packed(
                            &self.stream,
                            proto_kv,
                            &packed_rows,
                            m,
                            &rows(&attn.k, m, kv_dims),
                            &rows(&attn.v, m, kv_dims),
                        )?;
                    }
                } else {
                    let products = if plan.fp8_blocks > 0 && plan.bf16_blocks == 0 {
                        Products::Fp8
                    } else {
                        Products::Bf16
                    };
                    self.kernels.attention.prefill_attention_packed(
                        &self.stream,
                        &rows(&attn.q, m, q_dims),
                        &rows(&attn.k, m, kv_dims),
                        &rows(&attn.v, m, kv_dims),
                        proto_kv,
                        &packed_rows,
                        &packed_buf.attn_blocks.slice(..total_blocks),
                        m,
                        &bias_slice,
                        &rows(&attn.sinks, m, heads),
                        partials,
                        &mut packed_buf.attn_counters,
                        &mut rows_mut(attn_out, m, q_dims),
                        products,
                    )?;
                }
            }
        }

        // 5. Attention gate + output projection once across all `m` rows.
        self.attention_gate_and_output_rows(layer_w, attn, &mut p.gate.dense, m)?;

        // 6. Ragged packed post-attention conv + residual add across all `m` rows in 1 launch,
        //    shift `proj` conv state before MoE overwrites Region B, then run MLP depth attention.
        {
            let packed_buf = p
                .packed
                .as_ref()
                .context("the packed buffers are missing")?;
            let packed_rows = PackedRows {
                states: packed_buf.tables.slice(state_off..state_end),
                slices: packed_buf.slices.slice(..slice_words),
                num_slices: plan.num_slices,
            };
            let hidden_view = (!block_start).then(|| rows(&p.hidden, m, hidden));
            self.kernels.conv.short_conv_residual_rows_packed(
                &self.stream,
                &rows(&p.attention.proj, m, hidden),
                &layer_w.post_attention_conv,
                &packed_rows,
                hidden_view.as_ref(),
                &mut rows_mut(&mut p.residual, m, hidden),
                m,
            )?;
            self.kernels.conv.shift_visit_states_packed(
                &self.stream,
                [None, None, Some(rows(&p.attention.proj, m, hidden)), None],
                &packed_rows,
                m,
            )?;
        }
        let w13_quant = (!p.moe.invariant && self.expert_activations != ExpertActivations::Bf16)
            .then(|| self.expert_quant_format(layer_w));
        if gates.is_none()
            && let Some(qfmt) = w13_quant
        {
            let q_in = p
                .moe
                .quantized_in
                .as_mut()
                .context("prefill quantized_in scratch missing")?;
            let quant = q_in.as_quant_dest(m, hidden, qfmt)?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                None,
                None,
                [
                    Some(QuantNormDest {
                        out: Some(rows_mut(&mut p.mlp_x, m, hidden)),
                        weight: Some(&layer_w.mlp_norm),
                        quant,
                    }),
                    None,
                    None,
                    None,
                ],
                hidden,
                0,
                m,
            )?;
            q_in.mark_quantized(&self.stream, m, hidden, qfmt);
        } else if gates.is_some() && self.prequant_message_gates(p.gate.invariant, m) {
            let slot_width = if split_down { hidden } else { 2 * hidden };
            let mut slots = p.gate.dense.split_slots_range_mut(m, slot_width, 0, 1)?;
            let (values, scales) = slots.pop().context("missing mlp gate dense slot")?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                Some(p.mlp_input.rows_mut(m, hidden)),
                None,
                [
                    None,
                    None,
                    None,
                    Some(QuantNormDest {
                        out: None,
                        weight: None,
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    }),
                ],
                slot_width,
                0,
                m,
            )?;
        } else {
            let (mlp_out, dests) = match gates {
                Some(_) => (
                    Some(p.mlp_input.rows_mut(m, hidden)),
                    [
                        None,
                        None,
                        None,
                        Some(NormDest {
                            out: strided_mut(&mut p.gate.inputs[3], m, 2 * hidden, 0, hidden),
                            weight: None,
                        }),
                    ],
                ),
                None => (
                    None,
                    [
                        Some(NormDest {
                            out: rows_mut(&mut p.mlp_x, m, hidden),
                            weight: Some(&layer_w.mlp_norm),
                        }),
                        None,
                        None,
                        None,
                    ],
                ),
            };
            self.depth_attention_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                mlp_out,
                None,
                dests,
                if gates.is_some() { 2 * hidden } else { hidden },
                m,
            )?;
        }
        if let Some(gates) = gates {
            if !split_down {
                self.message_bank_mlp_input_rows(p, looped.0, m)?;
            }
            let norms = match w13_quant {
                Some(qfmt) => GateNorms::Quant {
                    weight: &layer_w.mlp_norm,
                    normed: rows_mut(&mut p.mlp_x, m, hidden),
                    quant: p
                        .moe
                        .quantized_in
                        .as_mut()
                        .context("prefill quantized_in scratch missing")?
                        .as_quant_dest(m, hidden, qfmt)?,
                },
                None => {
                    GateNorms::Bf16(vec![(&layer_w.mlp_norm, rows_mut(&mut p.mlp_x, m, hidden))])
                }
            };
            let bank_view = bank_slice(
                &p.blocks,
                p.bank.as_ref(),
                p.max_blocks,
                p.bank_capacity,
                p.bank_rows,
                mh,
            );
            self.message_gate_rows(
                &gates[3..],
                &mut p.gate,
                3,
                GateState::Single(p.mlp_input.rows(m, hidden)),
                &Messages::new(
                    bank_view,
                    p.bank_rows,
                    &p.bank_normed,
                    &p.message_probs,
                    p.message_x.as_ref(),
                    p.gate_down_msg.as_ref().filter(|_| split_down),
                    m,
                    hidden,
                    loops.gate_rank,
                    1,
                    looped,
                ),
                norms,
                m,
            )?;
            if let Some(qfmt) = w13_quant {
                p.moe
                    .quantized_in
                    .as_mut()
                    .context("prefill quantized_in scratch missing")?
                    .mark_quantized(&self.stream, m, hidden, qfmt);
            }
        }

        // 7. MoE router + grouping + expert GEMMs once across all `m` rows.
        self.moe_block_rows(layer_w, &mut p.moe, &p.mlp_x, w13_quant.is_some(), false, m)?;

        // 8. Ragged packed post-MLP conv + residual add across all S slices in 1 launch,
        //    writing directly into `p.hidden`, then shift post-MLP conv state.
        {
            let packed_buf = p
                .packed
                .as_ref()
                .context("the packed buffers are missing")?;
            let packed_rows = PackedRows {
                states: packed_buf.tables.slice(state_off..state_end),
                slices: packed_buf.slices.slice(..slice_words),
                num_slices: plan.num_slices,
            };
            let moe_down = if !p.moe.invariant && self.expert_activations != ExpertActivations::Bf16
            {
                &p.moe.down_quant
            } else {
                &p.moe.down
            };
            self.kernels.conv.moe_conv_residual_rows_packed(
                &self.stream,
                &rows(moe_down, m, 8 * hidden),
                &rows(&p.moe.weights, m, 8),
                &layer_w.post_mlp_conv,
                &packed_rows,
                &packed_buf.moe_tiles.slice(..plan.moe_tiles),
                &rows(&p.residual, m, hidden),
                &mut rows_mut(&mut p.moe.combined, m, hidden),
                &mut rows_mut(&mut p.hidden, m, hidden),
                m,
            )?;
            self.kernels.conv.shift_visit_states_packed(
                &self.stream,
                [None, None, None, Some(rows(&p.moe.combined, m, hidden))],
                &packed_rows,
                m,
            )?;
        }
        Ok(())
    }

    /// Hybrid forward pass combining `batch_rows` contiguous decode or batched-verify rows
    /// (`0..batch_rows`, backed by `batch_p.batch`) with one or more piggybacked prefill
    /// slices (`batch_rows..m`, backed by `slice_visits`).
    #[expect(
        clippy::too_many_arguments,
        reason = "hybrid forward pass state and slices"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors prefill_packed_enqueue + batch_head top to bottom"
    )]
    fn hybrid_enqueue(
        &self,
        p: &mut PrefillScratch,
        batch_p: &mut PrefillScratch,
        slice_visits: &mut [&mut [VisitState]],
        message_queries: &CudaSlice<f32>,
        passes: usize,
        max_blocks: usize,
        batch_rows: usize,
        meta: &[PackedSliceMeta<'_>],
        m: usize,
        sample_one: &mut SampleBuffers,
        sampler: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let (core_start, core_end) = (cfg.loop_config.core_start, cfg.loop_config.core_end);
        let hidden = self.hidden();
        let mh = m * hidden;
        let num_visits = slice_visits[0].len();

        if let Some(b) = batch_p.batch.as_mut()
            && let Some(bv) = b.verify.as_mut()
        {
            let width = bv.width;
            let seqs = batch_rows / width;
            self.kernels.spec.ring_backup_batch(
                &self.stream,
                &b.tables,
                &bv.sliding_visits,
                num_visits,
                b.max_seqs,
                seqs,
                bv.ring_slots,
                &b.positions.slice(..seqs),
                width,
                &mut bv.ring_backup,
                bv.ring_row_bytes,
            )?;
        }

        self.kernels.elementwise.embedding(
            &self.stream,
            &rows(&p.tokens, m, 1),
            self.weights.embed.slice(),
            &mut rows_mut(&mut p.embedded, m, hidden),
        )?;
        self.kernels.norm.rms_norm(
            &self.stream,
            &rows(&p.embedded, m, hidden),
            &self.weights.embed_norm,
            &mut rows_mut(&mut p.hidden, m, hidden),
            self.eps(),
        )?;
        for s in meta {
            for image in s.images {
                let first = image.position.max(s.start);
                let end = (image.position + image.len(hidden)).min(s.start + s.len);
                if first < end {
                    let from = (first - image.position) * hidden;
                    let to = (s.offset + first - s.start) * hidden;
                    let len = (end - first) * hidden;
                    self.stream.memcpy_dtod(
                        &image.rows.slice(from..from + len),
                        &mut p.hidden.slice_mut(to..to + len),
                    )?;
                }
            }
        }
        let mut blocks = Blocks {
            len: 0,
            max: max_blocks,
        };
        let mut visit_index = 0usize;
        for layer in 0..core_start {
            self.visit_hybrid_rows(
                p,
                batch_p,
                slice_visits,
                visit_index,
                layer,
                &mut blocks,
                false,
                batch_rows,
                meta,
                m,
            )?;
            visit_index += 1;
        }
        self.stream.memcpy_dtod(
            &rows(&p.hidden, m, hidden),
            &mut rows_mut(&mut p.prelude_hidden, m, hidden),
        )?;
        let prelude_blocks = blocks.len;
        for pass in 0..passes {
            if pass > 0 {
                self.unweighted_rms_norm_state(
                    &rows(&p.hidden, m, hidden),
                    &mut p.bank_normed.rows_mut(m, hidden),
                )?;
                p.bank_rows = blocks.len.saturating_sub(prelude_blocks + 1);
                ensure!(p.bank_rows > 0, "the message bank needs a block state");
                ensure!(
                    p.bank_rows < FUSED_MAX_CANDIDATES,
                    "{} bank states; at most {} fit",
                    p.bank_rows,
                    FUSED_MAX_CANDIDATES - 1
                );
                p.copy_bank(&self.stream, prelude_blocks + 1, blocks.len, mh)?;
                self.stream.memcpy_dtod(
                    &rows(&p.prelude_hidden, m, hidden),
                    &mut rows_mut(&mut p.hidden, m, hidden),
                )?;
                blocks.len = prelude_blocks;
                if p.gate_down_msg.is_some() && self.prequant_message_gates(p.gate.invariant, m) {
                    self.precompute_message_bank_down_rows(p, message_queries, m)?;
                }
            }
            for (i, layer) in (core_start..core_end).enumerate() {
                if pass > 0
                    && p.gate_down_msg.is_none()
                    && self.prequant_message_gates(p.gate.invariant, m)
                {
                    self.message_bank_attn_inputs_rows(p, i, m)?;
                }
                self.visit_hybrid_rows(
                    p,
                    batch_p,
                    slice_visits,
                    visit_index,
                    layer,
                    &mut blocks,
                    pass > 0,
                    batch_rows,
                    meta,
                    m,
                )?;
                visit_index += 1;
            }
        }
        for layer in core_end..cfg.num_hidden_layers {
            self.visit_hybrid_rows(
                p,
                batch_p,
                slice_visits,
                visit_index,
                layer,
                &mut blocks,
                false,
                batch_rows,
                meta,
                m,
            )?;
            visit_index += 1;
        }

        // Final depth attention + norm across all `m` rows.
        self.depth_attention_state(
            p.blocks.blocks_rows(&blocks, mh)?,
            RowsPartial::Bf16(rows(&p.hidden, m, hidden)),
            None,
            &self.weights.final_query,
            None,
            None,
            [
                Some(NormDest {
                    out: rows_mut(&mut p.final_hidden, m, hidden),
                    weight: Some(&self.weights.norm),
                }),
                None,
                None,
                None,
            ],
            hidden,
            m,
        )?;
        if p.record_taps && p.tap_layout.final_hidden {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.final_hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                count - 1,
                count,
            )?;
        }

        // Keep `batch_p.final_hidden` populated for rows `0..batch_rows` so
        // `Model::batch_logits` / `Model::batch_verify_logits` can compute logits on demand.
        self.stream.memcpy_dtod(
            &p.final_hidden.slice(..batch_rows * hidden),
            &mut batch_p.final_hidden.slice_mut(..batch_rows * hidden),
        )?;

        // 1. Batched LM head, sampling/fused greedy argmax, and (for verify) acceptance +
        //    rollback over rows `0..batch_rows`.
        let (vocab, padded) = (cfg.unpadded_vocab_size, cfg.vocab_size);
        let quantized_head =
            self.weights.lm_head_nvfp4.is_some() || self.weights.lm_head_fp8.is_some();
        {
            let b = batch_p
                .batch
                .as_mut()
                .context("the batch buffers are missing")?;
            let use_beta =
                b.verify.is_some() && self.spec_beta.is_some() && batch_p.sample.is_some();
            let use_margin = b.verify.is_some() && self.accept_margin > 0.0;
            if use_beta {
                let beta = self.spec_beta.context("spec_beta missing")?;
                let width = b.verify.as_ref().context("verify state missing")?.width;
                let seqs = batch_rows / width;
                let cand_n = seqs * crate::draft::STEPS * crate::ops::sample::BETA_CAND_K;
                let head_logits = batch_p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                self.lm_head_rows(
                    p.final_hidden.slice(..batch_rows * hidden),
                    rows_mut(head_logits, batch_rows, padded),
                    batch_rows,
                    true,
                    Some(&mut batch_p.gate.dense),
                    batch_p.head_nvfp4.as_mut(),
                )?;
                let bv = b.verify.as_ref().context("verify state missing")?;
                let sample = batch_p.sample.as_mut().context("sample buffers missing")?;
                self.kernels.sample.run_beta_bf16(
                    &self.stream,
                    &rows(head_logits, batch_rows, padded),
                    vocab,
                    padded,
                    cfg.final_logit_softcapping,
                    &rows(&p.tokens, batch_rows, 1),
                    &bv.keep.slice(..seqs),
                    width,
                    &bv.draft_cand.slice(..cand_n),
                    &bv.draft_q.slice(..cand_n),
                    crate::draft::STEPS,
                    beta,
                    sample,
                    &mut b.argmax.slice_mut(..batch_rows),
                )?;
            } else if use_margin {
                let head_logits = batch_p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                let head_capped = batch_p
                    .head_capped
                    .as_mut()
                    .context("the head_capped buffer is missing")?;
                self.lm_head_rows(
                    p.final_hidden.slice(..batch_rows * hidden),
                    rows_mut(head_logits, batch_rows, padded),
                    batch_rows,
                    true,
                    Some(&mut batch_p.gate.dense),
                    batch_p.head_nvfp4.as_mut(),
                )?;
                self.kernels.elementwise.logit_softcap(
                    &self.stream,
                    &rows(head_logits, batch_rows, padded),
                    &mut rows_mut(head_capped, batch_rows, vocab),
                    cfg.final_logit_softcapping,
                )?;
                match batch_p.sample.as_mut() {
                    Some(sample) => self.kernels.sample.run(
                        &self.stream,
                        &rows(head_capped, batch_rows, vocab),
                        vocab,
                        sample,
                        &mut b.argmax.slice_mut(..batch_rows),
                    )?,
                    None => self.kernels.misc.argmax_f32(
                        &self.stream,
                        &rows(head_capped, batch_rows, vocab),
                        &mut b.argmax.slice_mut(..batch_rows),
                        vocab,
                    )?,
                }
            } else if let Some(sample) = batch_p.sample.as_mut() {
                let head_logits = batch_p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                self.lm_head_rows(
                    p.final_hidden.slice(..batch_rows * hidden),
                    rows_mut(head_logits, batch_rows, padded),
                    batch_rows,
                    true,
                    Some(&mut batch_p.gate.dense),
                    batch_p.head_nvfp4.as_mut(),
                )?;
                self.kernels.sample.run_bf16(
                    &self.stream,
                    &rows(head_logits, batch_rows, padded),
                    vocab,
                    padded,
                    cfg.final_logit_softcapping,
                    sample,
                    &mut b.argmax.slice_mut(..batch_rows),
                )?;
            } else {
                let partials = batch_p
                    .head_partials
                    .as_mut()
                    .context("the head_partials buffer is missing")?;
                self.greedy_head_argmax(
                    &p.final_hidden.slice(..batch_rows * hidden),
                    batch_rows,
                    partials,
                    batch_p.head_fp8.as_mut(),
                    batch_p.head_nvfp4.as_mut(),
                    &mut b.argmax.slice_mut(..batch_rows),
                )?;
            }
            if let Some(bv) = b.verify.as_mut() {
                let width = bv.width;
                let seqs = batch_rows / width;
                let spec = &self.kernels.spec;
                let (tokens, argmax) =
                    (rows(&p.tokens, batch_rows, 1), b.argmax.slice(..batch_rows));
                let keep = bv.keep.slice(..seqs);
                let mut results = bv.results.slice_mut(..seqs * RESULT_LEN);
                let mut anchors = bv.anchors.slice_mut(..seqs);
                if use_beta {
                    let sample = batch_p.sample.as_ref().context("sample buffers missing")?;
                    spec.accept_beta_batch(
                        &self.stream,
                        &tokens,
                        &argmax,
                        &sample.accept_flags(batch_rows),
                        &keep,
                        seqs,
                        width,
                        &mut results,
                        &mut anchors,
                    )?;
                } else if use_margin {
                    let head_capped = batch_p
                        .head_capped
                        .as_ref()
                        .context("the head_capped buffer is missing")?;
                    spec.accept_margin_batch(
                        &self.stream,
                        &tokens,
                        &argmax,
                        &rows(head_capped, batch_rows, vocab),
                        vocab,
                        &keep,
                        seqs,
                        width,
                        self.accept_margin,
                        &mut results,
                        &mut anchors,
                    )?;
                } else {
                    spec.accept_greedy_batch(
                        &self.stream,
                        &tokens,
                        &argmax,
                        &keep,
                        seqs,
                        width,
                        &mut results,
                        &mut anchors,
                    )?;
                }
                spec.conv_rollback_batch(
                    &self.stream,
                    &b.tables,
                    num_visits,
                    b.max_seqs,
                    seqs,
                    &bv.inputs,
                    &bv.results.slice(..seqs * RESULT_LEN),
                )?;
                spec.ring_restore_batch(
                    &self.stream,
                    &b.tables,
                    &bv.sliding_visits,
                    num_visits,
                    b.max_seqs,
                    seqs,
                    bv.ring_slots,
                    &b.positions.slice(..seqs),
                    width,
                    &bv.ring_backup,
                    &bv.results.slice(..seqs * RESULT_LEN),
                    bv.ring_row_bytes,
                )?;
            }
        }

        // 2. Finishing prefill slices: gather last hidden row of each into `p.hidden`
        //    (dead after `p.final_hidden` was computed above) and run fused greedy argmax
        //    or BF16 inline-softcap sampling into `p.packed_argmax`.
        let finishing: Vec<usize> = meta
            .iter()
            .enumerate()
            .filter(|(_, s)| s.need_first_token)
            .map(|(i, _)| i)
            .collect();
        if finishing.is_empty() {
            return Ok(());
        }
        for (k, &si) in finishing.iter().enumerate() {
            let last_row = meta[si].offset + meta[si].len - 1;
            self.stream.memcpy_dtod(
                &p.final_hidden
                    .slice(last_row * hidden..(last_row + 1) * hidden),
                &mut p.hidden.slice_mut(k * hidden..(k + 1) * hidden),
            )?;
        }
        let step = if quantized_head {
            HEAD_ROWS.min(linear_rows::MAX_ROWS)
        } else {
            HEAD_ROWS
        };
        for first in (0..finishing.len()).step_by(step) {
            let n = step.min(finishing.len() - first);
            let all_greedy = !sampler
                || finishing[first..first + n]
                    .iter()
                    .all(|&si| meta[si].sampling.is_greedy());
            if all_greedy {
                let partials = p
                    .head_partials
                    .as_mut()
                    .context("the head_partials buffer is missing")?;
                self.greedy_head_argmax(
                    &p.hidden.slice(first * hidden..(first + n) * hidden),
                    n,
                    partials,
                    None,
                    None,
                    &mut p.packed_argmax.slice_mut(first..first + n),
                )?;
            } else {
                let head_logits = p
                    .head_logits
                    .as_mut()
                    .context("the head_logits buffer is missing")?;
                self.lm_head_rows(
                    p.hidden.slice(first * hidden..(first + n) * hidden),
                    rows_mut(head_logits, n, padded),
                    n,
                    quantized_head,
                    None,
                    None,
                )?;
                for (j, &si) in finishing[first..first + n].iter().enumerate() {
                    let s = &meta[si];
                    let row_logits = head_logits.slice(j * padded..(j + 1) * padded);
                    let mut dst = p.packed_argmax.slice_mut((first + j)..=(first + j));
                    sample_one.upload(&self.stream, &[(s.sampling, s.start + s.len)])?;
                    self.kernels.sample.run_bf16(
                        &self.stream,
                        &row_logits,
                        vocab,
                        padded,
                        cfg.final_logit_softcapping,
                        sample_one,
                        &mut dst,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// One decoder-layer visit for a hybrid decode/verify + piggybacked prefill pass.
    #[expect(clippy::too_many_arguments, reason = "hybrid visit state")]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors visit_packed_rows with single-launch batch kernels on rows 0..batch_rows"
    )]
    fn visit_hybrid_rows(
        &self,
        p: &mut PrefillScratch,
        batch_p: &mut PrefillScratch,
        slice_visits: &mut [&mut [VisitState]],
        index: usize,
        layer: usize,
        blocks: &mut Blocks,
        messages: bool,
        batch_rows: usize,
        meta: &[PackedSliceMeta<'_>],
        m: usize,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let layer_w = &self.weights.layers[layer];
        let attn_w = &layer_w.attention;
        let sliding = cfg.is_sliding(layer);
        let hidden = self.hidden();
        let heads = cfg.num_attention_heads;
        let q_dims = heads * cfg.head_dim;
        let kv_dims = cfg.num_key_value_heads * cfg.head_dim;
        let rel_dims = heads * cfg.d_rel;
        let bias_w = heads * cfg.rel_extent;
        let taps_w = cfg.num_key_value_heads * cfg.sconv_kernel_size;
        let mh = m * hidden;

        if p.record_taps
            && let Some(tap) = p.tap_layout.visits.iter().position(|&v| v == index)
        {
            let count = p.tap_layout.len();
            let taps = p.taps.as_mut().context("the taps buffer is missing")?;
            self.kernels.spec.copy_tap(
                &self.stream,
                &rows(&p.hidden, m, hidden),
                &mut rows_mut(taps, m, count * hidden),
                tap,
                count,
            )?;
        }
        let block_start = layer.is_multiple_of(cfg.n_layers_per_attn_res_block);
        ensure!(
            !block_start || blocks.len < blocks.max,
            "more block states than planned"
        );
        let gates = if messages {
            layer_w.message_gates.as_ref()
        } else {
            None
        };
        let loops = cfg.loop_config;
        let looped = (
            layer.saturating_sub(loops.core_start),
            loops.core_end - loops.core_start,
        );

        let prequant_gates = self.prequant_message_gates(p.gate.invariant, m);
        let split_down = p.gate_down_msg.is_some() && prequant_gates;
        let (one_input, prequant_qkv) = p.blocks.with_visit_slices(
            p.bank.as_ref(),
            p.max_blocks,
            p.bank_capacity,
            p.bank_rows,
            blocks.len,
            block_start,
            messages,
            mh,
            |states, normed, bank_view| {
                self.attention_inputs_rows(
                    layer_w,
                    AttentionInputsRows {
                        x: rows(&p.hidden, m, hidden),
                        states,
                        normed,
                        inputs: &mut p.attention_inputs,
                        qkv_in: &mut p.qkv_in,
                        gate: &mut p.gate,
                        messages: gates.map(|gates| AttentionMessages {
                            gates,
                            bank: bank_view,
                            bank_rows: p.bank_rows,
                            bank_normed: &p.bank_normed,
                            message_probs: &mut p.message_probs,
                            message_x: p.message_x.as_ref().filter(|_| !prequant_gates),
                            gate_down_msg: p.gate_down_msg.as_ref().filter(|_| split_down),
                            looped,
                        }),
                    },
                    sliding,
                    m,
                )
            },
        )?;
        if block_start {
            blocks.len += 1;
        }
        let [q_in, k_in, v_in] = &p.qkv_in;
        let (k_in, v_in) = if one_input {
            (q_in, q_in)
        } else {
            (k_in, v_in)
        };
        let [q_in, k_in, v_in] = [q_in, k_in, v_in].map(|x| rows(x, m, hidden));

        // 1. Attention input projections once across all `m` rows.
        let attn = &mut p.attention;
        if prequant_qkv {
            self.attention_input_projections_quant(layer_w, attn, &p.gate.dense, one_input, m)?;
        } else {
            let fp8 = |i: usize| layer_w.fp8.as_ref().map(|f| &f.inputs[i]);
            let mut products = vec![
                RowProduct {
                    weight: attn_w.q.as_ref(),
                    fp8: fp8(0),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.q_raw, m, q_dims),
                },
                RowProduct {
                    weight: attn_w.r.as_ref(),
                    fp8: fp8(1),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.r_raw, m, rel_dims),
                },
                RowProduct {
                    weight: attn_w.gate.as_ref(),
                    fp8: fp8(2),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.gate, m, q_dims),
                },
                RowProduct {
                    weight: attn_w.sink.as_ref(),
                    fp8: fp8(3),
                    mxfp8: None,
                    x: q_in.slice(..),
                    out: rows_mut(&mut attn.sinks, m, heads),
                },
                RowProduct {
                    weight: attn_w.k.as_ref(),
                    fp8: fp8(4),
                    mxfp8: None,
                    x: k_in.slice(..),
                    out: rows_mut(&mut attn.k_raw, m, kv_dims),
                },
                RowProduct {
                    weight: attn_w.v.as_ref(),
                    fp8: fp8(5),
                    mxfp8: None,
                    x: v_in.slice(..),
                    out: rows_mut(&mut attn.v_raw, m, kv_dims),
                },
            ];
            if let KvConv::Dynamic { k_proj, v_proj, .. } = &attn_w.kv_conv {
                products.push(RowProduct {
                    weight: k_proj.as_ref(),
                    fp8: fp8(6),
                    mxfp8: None,
                    x: k_in.slice(..),
                    out: rows_mut(&mut attn.k_dynamic, m, taps_w),
                });
                products.push(RowProduct {
                    weight: v_proj.as_ref(),
                    fp8: fp8(7),
                    mxfp8: None,
                    x: v_in.slice(..),
                    out: rows_mut(&mut attn.v_dynamic, m, taps_w),
                });
            }
            self.gemm_rows(&mut products, m, false, Some(&mut p.gate.dense))?;
        }

        // 2a. Batched attention_post_rows over rows `0..batch_rows` in one launch
        //     (conv states for these rows are shifted in Step 8).
        {
            let batch_rows_ref = batch_p
                .batch
                .as_ref()
                .context("the batch buffers are missing")?
                .rows(index, batch_rows);
            let like_state = &slice_visits[0][index];
            let conv = match &attn_w.kv_conv {
                KvConv::Static { k, v } => KvConvWeights::Static { k, v },
                KvConv::Dynamic {
                    k_static, v_static, ..
                } => KvConvWeights::Dynamic {
                    k_dynamic: attn.k_dynamic.slice(..batch_rows * taps_w),
                    v_dynamic: attn.v_dynamic.slice(..batch_rows * taps_w),
                    k_static,
                    v_static,
                },
            };
            self.kernels.norm.attention_post_rows(
                &self.stream,
                AttentionPostRows {
                    k_raw: attn.k_raw.slice(..batch_rows * kv_dims),
                    v_raw: attn.v_raw.slice(..batch_rows * kv_dims),
                    conv,
                    k_state: &like_state.conv[0],
                    v_state: &like_state.conv[1],
                    q_raw: attn.q_raw.slice(..batch_rows * q_dims),
                    q_scale: &attn_w.q_clip_scale,
                    r_raw: attn.r_raw.slice(..batch_rows * rel_dims),
                    r_scale: &attn_w.rel_clip_scale,
                    k: attn.k.slice_mut(..batch_rows * kv_dims),
                    v: attn.v.slice_mut(..batch_rows * kv_dims),
                    q: attn.q.slice_mut(..batch_rows * q_dims),
                    r: attn.r.slice_mut(..batch_rows * rel_dims),
                    log_scale: (!sliding).then_some((
                        p.start.as_view(),
                        cfg.log_scaling_alpha,
                        cfg.log_scaling_n_floor as f32,
                    )),
                    qk_threshold: cfg.qk_l2_clip_threshold,
                    rel_threshold: cfg.rel_l2_clip_threshold,
                    eps: self.eps(),
                    bias: None,
                    batch: Some(&batch_rows_ref),
                },
                batch_rows,
            )?;
            // Preserve rows `0..batch_rows` of `k_raw`/`v_raw` in persistent `batch_p` for Step 8a
            // before Phase B2/C2 overwrites arena `p.attention.{k_raw, v_raw}`.
            self.stream.memcpy_dtod(
                &attn.k_raw.slice(..batch_rows * kv_dims),
                &mut batch_p.attention.k_raw.slice_mut(..batch_rows * kv_dims),
            )?;
            self.stream.memcpy_dtod(
                &attn.v_raw.slice(..batch_rows * kv_dims),
                &mut batch_p.attention.v_raw.slice_mut(..batch_rows * kv_dims),
            )?;
        }

        // 2b. Per-slice attention_post_rows + K/V conv state shift for piggybacked prefills.
        for (si, slice) in meta.iter().enumerate() {
            let (off, len) = (slice.offset, slice.len);
            let state = &mut slice_visits[si][index];
            let conv = match &attn_w.kv_conv {
                KvConv::Static { k, v } => KvConvWeights::Static { k, v },
                KvConv::Dynamic {
                    k_static, v_static, ..
                } => KvConvWeights::Dynamic {
                    k_dynamic: attn.k_dynamic.slice(off * taps_w..(off + len) * taps_w),
                    v_dynamic: attn.v_dynamic.slice(off * taps_w..(off + len) * taps_w),
                    k_static,
                    v_static,
                },
            };
            self.kernels.norm.attention_post_rows(
                &self.stream,
                AttentionPostRows {
                    k_raw: attn.k_raw.slice(off * kv_dims..(off + len) * kv_dims),
                    v_raw: attn.v_raw.slice(off * kv_dims..(off + len) * kv_dims),
                    conv,
                    k_state: &state.conv[0],
                    v_state: &state.conv[1],
                    q_raw: attn.q_raw.slice(off * q_dims..(off + len) * q_dims),
                    q_scale: &attn_w.q_clip_scale,
                    r_raw: attn.r_raw.slice(off * rel_dims..(off + len) * rel_dims),
                    r_scale: &attn_w.rel_clip_scale,
                    k: attn.k.slice_mut(off * kv_dims..(off + len) * kv_dims),
                    v: attn.v.slice_mut(off * kv_dims..(off + len) * kv_dims),
                    q: attn.q.slice_mut(off * q_dims..(off + len) * q_dims),
                    r: attn.r.slice_mut(off * rel_dims..(off + len) * rel_dims),
                    log_scale: (!sliding).then_some((
                        p.packed_starts.slice(si..=si),
                        cfg.log_scaling_alpha,
                        cfg.log_scaling_n_floor as f32,
                    )),
                    qk_threshold: cfg.qk_l2_clip_threshold,
                    rel_threshold: cfg.rel_l2_clip_threshold,
                    eps: self.eps(),
                    bias: None,
                    batch: None,
                },
                len,
            )?;
            let [k_state, v_state, ..] = &mut state.conv;
            self.kernels.conv.shift_state(
                &self.stream,
                &attn.k_raw.slice(off * kv_dims..(off + len) * kv_dims),
                k_state,
                kv_dims,
                len,
            )?;
            self.kernels.conv.shift_state(
                &self.stream,
                &attn.v_raw.slice(off * kv_dims..(off + len) * kv_dims),
                v_state,
                kv_dims,
                len,
            )?;
        }

        // 3. Relative bias for `0..batch_rows` (into `batch_p.attention.bias`) and optional KV
        //    rounding across all `m` rows. Piggybacked prefill slices (`len > 1`) fuse relative
        //    bias directly inside `prefill_attention_fused_bias`.
        self.kernels.attention.relative_bias_rows(
            &self.stream,
            &attn.r.slice(..batch_rows * rel_dims),
            &attn_w.rel_table,
            &mut batch_p.attention.bias.slice_mut(..batch_rows * bias_w),
        )?;
        if slice_visits[0][index].round {
            self.kernels.attention.round_rows(
                &self.stream,
                &mut rows_mut(&mut attn.k, m, kv_dims),
                &mut rows_mut(&mut attn.v, m, kv_dims),
                m,
                self.kv_rounding,
            )?;
        }

        // 4a. Batched decode/verify attention over rows `0..batch_rows` in one launch
        //     (ungated so Step 5 gates all `m` rows uniformly).
        {
            let batch_rows_ref = batch_p
                .batch
                .as_ref()
                .context("the batch buffers are missing")?
                .rows(index, batch_rows);
            let like_kv = &slice_visits[0][index].kv;
            let batch_attn_rows = batch_p
                .attention
                .rows
                .as_mut()
                .context("invariant attention rows scratch missing")?;
            let attn_out = attn.out.as_mut().context("prefill attention out missing")?;
            self.kernels.attention.attention_batch(
                &self.stream,
                &attn.q.slice(..batch_rows * q_dims),
                &attn.k.slice(..batch_rows * kv_dims),
                &attn.v.slice(..batch_rows * kv_dims),
                like_kv,
                &batch_rows_ref,
                batch_rows,
                &batch_p.attention.bias.slice(..batch_rows * bias_w),
                &attn.sinks.slice(..batch_rows * heads),
                None,
                batch_attn_rows,
                &mut attn_out.slice_mut(..batch_rows * q_dims),
            )?;
        }

        // 4b. Per-slice flash prefill attention for piggybacked prefills.
        {
            let partials = attn
                .partials
                .as_mut()
                .context("prefill attention partials missing")?;
            let attn_out = attn.out.as_mut().context("prefill attention out missing")?;
            for (si, slice) in meta.iter().enumerate() {
                let (off, len) = (slice.offset, slice.len);
                let state = &mut slice_visits[si][index];
                if len > 1 {
                    self.kernels.attention.prefill_attention_fused_bias(
                        &self.stream,
                        &attn.q.slice(off * q_dims..(off + len) * q_dims),
                        &attn.k.slice(off * kv_dims..(off + len) * kv_dims),
                        &attn.v.slice(off * kv_dims..(off + len) * kv_dims),
                        &mut state.kv,
                        &p.packed_starts.slice(si..=si),
                        len,
                        &attn.r.slice(off * rel_dims..(off + len) * rel_dims),
                        &attn_w.rel_table_t,
                        cfg.rel_extent,
                        &attn.sinks.slice(off * heads..(off + len) * heads),
                        partials,
                        &mut attn_out.slice_mut(off * q_dims..(off + len) * q_dims),
                        self.prefill_attention.products(slice.start + len),
                    )?;
                } else {
                    self.kernels.attention.relative_bias_rows(
                        &self.stream,
                        &attn.r.slice(off * rel_dims..(off + len) * rel_dims),
                        &attn_w.rel_table,
                        &mut attn.bias.slice_mut(..bias_w),
                    )?;
                    self.kernels.attention.prefill_attention(
                        &self.stream,
                        &attn.q.slice(off * q_dims..(off + len) * q_dims),
                        &attn.k.slice(off * kv_dims..(off + len) * kv_dims),
                        &attn.v.slice(off * kv_dims..(off + len) * kv_dims),
                        &mut state.kv,
                        &p.packed_starts.slice(si..=si),
                        len,
                        &attn.bias.slice(..bias_w),
                        &attn.sinks.slice(off * heads..(off + len) * heads),
                        partials,
                        &mut attn_out.slice_mut(off * q_dims..(off + len) * q_dims),
                        self.prefill_attention.products(slice.start + len),
                    )?;
                }
            }
        }

        // 5. Attention gate + output projection once across all `m` rows.
        self.attention_gate_and_output_rows(layer_w, attn, &mut p.gate.dense, m)?;
        // Preserve rows `0..batch_rows` of `proj` in persistent `batch_p` for Step 8a.
        self.stream.memcpy_dtod(
            &p.attention.proj.slice(..batch_rows * hidden),
            &mut batch_p.attention.proj.slice_mut(..batch_rows * hidden),
        )?;

        // 6a. Batched post-attention conv + residual over rows `0..batch_rows`.
        {
            let batch_rows_ref = batch_p
                .batch
                .as_ref()
                .context("the batch buffers are missing")?
                .rows(index, batch_rows);
            let hidden_batch = (!block_start).then(|| p.hidden.slice(..batch_rows * hidden));
            self.kernels.conv.conv_residual_batch(
                &self.stream,
                &p.attention.proj.slice(..batch_rows * hidden),
                &layer_w.post_attention_conv,
                &batch_rows_ref.states,
                hidden_batch.as_ref(),
                &mut p.residual.slice_mut(..batch_rows * hidden),
                batch_rows,
                batch_rows_ref.rows_per_seq,
            )?;
        }

        // 6b. Per-slice post-attention conv + residual (shifts conv[2]) for piggybacked prefills.
        for (si, slice) in meta.iter().enumerate() {
            let (off, len) = (slice.offset, slice.len);
            let state = &mut slice_visits[si][index];
            let hidden_slice =
                (!block_start).then(|| p.hidden.slice(off * hidden..(off + len) * hidden));
            self.kernels.conv.short_conv_residual_rows(
                &self.stream,
                &p.attention.proj.slice(off * hidden..(off + len) * hidden),
                &layer_w.post_attention_conv,
                &mut state.conv[2],
                hidden_slice.as_ref().map(|v| v as &dyn DeviceIn<bf16>),
                &mut p.residual.slice_mut(off * hidden..(off + len) * hidden),
                len,
            )?;
        }

        // MLP depth attention + optional message gate once across all `m` rows.
        let w13_quant = (!p.moe.invariant && self.expert_activations != ExpertActivations::Bf16)
            .then(|| self.expert_quant_format(layer_w));
        if gates.is_none()
            && let Some(qfmt) = w13_quant
        {
            let q_in = p
                .moe
                .quantized_in
                .as_mut()
                .context("prefill quantized_in scratch missing")?;
            let quant = q_in.as_quant_dest(m, hidden, qfmt)?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                None,
                None,
                [
                    Some(QuantNormDest {
                        out: Some(rows_mut(&mut p.mlp_x, m, hidden)),
                        weight: Some(&layer_w.mlp_norm),
                        quant,
                    }),
                    None,
                    None,
                    None,
                ],
                hidden,
                0,
                m,
            )?;
            q_in.mark_quantized(&self.stream, m, hidden, qfmt);
        } else if gates.is_some() && self.prequant_message_gates(p.gate.invariant, m) {
            let slot_width = if split_down { hidden } else { 2 * hidden };
            let mut slots = p.gate.dense.split_slots_range_mut(m, slot_width, 0, 1)?;
            let (values, scales) = slots.pop().context("missing mlp gate dense slot")?;
            self.depth_attention_quant_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                Some(p.mlp_input.rows_mut(m, hidden)),
                None,
                [
                    None,
                    None,
                    None,
                    Some(QuantNormDest {
                        out: None,
                        weight: None,
                        quant: QuantDest {
                            format: QuantFormat::Mxfp8,
                            values,
                            scales,
                            outer: None,
                        },
                    }),
                ],
                slot_width,
                0,
                m,
            )?;
        } else {
            let (mlp_out, dests) = match gates {
                Some(_) => (
                    Some(p.mlp_input.rows_mut(m, hidden)),
                    [
                        None,
                        None,
                        None,
                        Some(NormDest {
                            out: strided_mut(&mut p.gate.inputs[3], m, 2 * hidden, 0, hidden),
                            weight: None,
                        }),
                    ],
                ),
                None => (
                    None,
                    [
                        Some(NormDest {
                            out: rows_mut(&mut p.mlp_x, m, hidden),
                            weight: Some(&layer_w.mlp_norm),
                        }),
                        None,
                        None,
                        None,
                    ],
                ),
            };
            self.depth_attention_state(
                p.blocks.blocks_rows(blocks, mh)?,
                RowsPartial::F32(rows(&p.residual, m, hidden)),
                None,
                &layer_w.mlp_query,
                mlp_out,
                None,
                dests,
                if gates.is_some() { 2 * hidden } else { hidden },
                m,
            )?;
        }
        if let Some(gates) = gates {
            if !split_down {
                self.message_bank_mlp_input_rows(p, looped.0, m)?;
            }
            let norms = match w13_quant {
                Some(qfmt) => GateNorms::Quant {
                    weight: &layer_w.mlp_norm,
                    normed: rows_mut(&mut p.mlp_x, m, hidden),
                    quant: p
                        .moe
                        .quantized_in
                        .as_mut()
                        .context("prefill quantized_in scratch missing")?
                        .as_quant_dest(m, hidden, qfmt)?,
                },
                None => {
                    GateNorms::Bf16(vec![(&layer_w.mlp_norm, rows_mut(&mut p.mlp_x, m, hidden))])
                }
            };
            let bank_view = bank_slice(
                &p.blocks,
                p.bank.as_ref(),
                p.max_blocks,
                p.bank_capacity,
                p.bank_rows,
                mh,
            );
            self.message_gate_rows(
                &gates[3..],
                &mut p.gate,
                3,
                GateState::Single(p.mlp_input.rows(m, hidden)),
                &Messages::new(
                    bank_view,
                    p.bank_rows,
                    &p.bank_normed,
                    &p.message_probs,
                    p.message_x.as_ref(),
                    p.gate_down_msg.as_ref().filter(|_| split_down),
                    m,
                    hidden,
                    loops.gate_rank,
                    1,
                    looped,
                ),
                norms,
                m,
            )?;
            if let Some(qfmt) = w13_quant {
                p.moe
                    .quantized_in
                    .as_mut()
                    .context("prefill quantized_in scratch missing")?
                    .mark_quantized(&self.stream, m, hidden, qfmt);
            }
        }

        // 7. MoE router + grouping + expert GEMMs once across all `m` rows.
        self.moe_block_rows(layer_w, &mut p.moe, &p.mlp_x, w13_quant.is_some(), false, m)?;

        let moe_down = if !p.moe.invariant && self.expert_activations != ExpertActivations::Bf16 {
            &p.moe.down_quant
        } else {
            &p.moe.down
        };
        // 8a. Batched post-MLP conv + residual + 4-stream conv state shift over `0..batch_rows`,
        //     writing directly into `p.hidden`.
        {
            let b = batch_p
                .batch
                .as_mut()
                .context("the batch buffers are missing")?;
            let max_seqs = b.max_seqs;
            let at = index * max_seqs * BATCH_STATE_WORDS;
            if let Some(bv) = b.verify.as_mut() {
                let width = bv.width;
                let seqs = batch_rows / width;
                let visit_len = max_seqs * VERIFY_ROWS * VISIT_CHANNELS;
                self.kernels.conv.moe_conv_residual_batch_verify(
                    &self.stream,
                    &moe_down.slice(..batch_rows * 8 * hidden),
                    &p.moe.weights.slice(..batch_rows * 8),
                    &layer_w.post_mlp_conv,
                    &p.residual.slice(..batch_rows * hidden),
                    &mut p.hidden.slice_mut(..batch_rows * hidden),
                    [
                        batch_p.attention.proj.slice(..batch_rows * hidden),
                        batch_p.attention.k_raw.slice(..batch_rows * kv_dims),
                        batch_p.attention.v_raw.slice(..batch_rows * kv_dims),
                    ],
                    &b.tables.slice(at..at + seqs * BATCH_STATE_WORDS),
                    Some(
                        bv.inputs
                            .slice_mut(index * visit_len..(index + 1) * visit_len),
                    ),
                    seqs,
                    width,
                )?;
            } else {
                self.kernels.conv.moe_conv_residual_batch(
                    &self.stream,
                    &moe_down.slice(..batch_rows * 8 * hidden),
                    &p.moe.weights.slice(..batch_rows * 8),
                    &layer_w.post_mlp_conv,
                    &p.residual.slice(..batch_rows * hidden),
                    &mut p.hidden.slice_mut(..batch_rows * hidden),
                    [
                        batch_p.attention.proj.slice(..batch_rows * hidden),
                        batch_p.attention.k_raw.slice(..batch_rows * kv_dims),
                        batch_p.attention.v_raw.slice(..batch_rows * kv_dims),
                    ],
                    &b.tables.slice(at..at + batch_rows * BATCH_STATE_WORDS),
                    batch_rows,
                )?;
            }
        }

        // 8b. Per-slice post-MLP conv + residual (shifts conv[3]) for piggybacked prefills.
        for (si, slice) in meta.iter().enumerate() {
            let (off, len) = (slice.offset, slice.len);
            let state = &mut slice_visits[si][index];
            self.kernels.conv.moe_conv_residual_rows(
                &self.stream,
                &moe_down.slice(off * 8 * hidden..(off + len) * 8 * hidden),
                &p.moe.weights.slice(off * 8..(off + len) * 8),
                &layer_w.post_mlp_conv,
                &mut state.conv[3],
                &p.residual.slice(off * hidden..(off + len) * hidden),
                &mut p.moe.combined.slice_mut(off * hidden..(off + len) * hidden),
                &mut p.hidden.slice_mut(off * hidden..(off + len) * hidden),
                len,
            )?;
        }
        Ok(())
    }
}
